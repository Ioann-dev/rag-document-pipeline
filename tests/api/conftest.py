"""Fixtures for exercising the REAL ASGI application in-process (no sockets, no network)."""

import asyncio
import secrets
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from rag_pipeline.api import ApiComponents, create_app
from rag_pipeline.embeddings import HashingEmbeddingProvider
from rag_pipeline.infrastructure import Settings
from tests.openai_mock import AnyValue

TOKEN = secrets.token_hex(16)
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def settings_for(**overrides: AnyValue) -> Settings:
    base: dict[str, Any] = {
        "api_auth_token": TOKEN,
        "embedding_dimensions": 256,
        "chunk_strategy": "paragraph",
        "chunk_size": 400,
        "retrieval_mode": "hybrid",
        "api_shutdown_grace_seconds": 0.5,
        "api_rate_limit_per_minute": 0,  # admission control has its own tests
        "api_auth_max_failures": 1000,
    }
    return Settings.model_validate(base | overrides)


class Gate:
    """Lets a test hold ingestion open (and observe that it has started)."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.entered = asyncio.Event()


class GatedEmbedder(HashingEmbeddingProvider):
    """An embedder whose ``embed`` blocks until the test opens the gate."""

    def __init__(self, gate: Gate) -> None:
        super().__init__(dimensions=256)
        self.gate = gate

    async def embed(self, texts):  # type: ignore[no-untyped-def]  # noqa: ANN001, ANN201
        self.gate.entered.set()
        await self.gate.release.wait()  # every call waits for the test to open the gate
        return await super().embed(texts)


@pytest.fixture
def make_client() -> Callable[..., Any]:
    """Factory: ``async with make_client(settings, components) as (client, app)``."""

    class Ctx:
        def __init__(self, settings: Settings, components: ApiComponents | None) -> None:
            self.app: FastAPI = create_app(settings, components=components)
            self.stack = AsyncExitStack()

        async def __aenter__(self) -> tuple[httpx.AsyncClient, FastAPI]:
            await self.stack.enter_async_context(self.app.router.lifespan_context(self.app))
            client = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app), base_url="http://testserver"
            )
            await self.stack.enter_async_context(client)
            return client, self.app

        async def __aexit__(self, *exc: object) -> None:
            await self.stack.aclose()

    def factory(settings: Settings | None = None, components: ApiComponents | None = None) -> Ctx:
        return Ctx(settings or settings_for(), components)

    return factory


@pytest.fixture
async def api(make_client: Callable[..., Any]) -> AsyncIterator[tuple[httpx.AsyncClient, FastAPI]]:
    async with make_client() as pair:
        yield pair


async def wait_task(
    client: httpx.AsyncClient, task_id: str, *, patience: float = 10.0
) -> dict[str, Any]:
    """Poll a task until it reaches a final state."""
    deadline = asyncio.get_running_loop().time() + patience
    while True:
        body = (await client.get(f"/api/v1/tasks/{task_id}", headers=AUTH)).json()
        if body["status"] in ("succeeded", "failed", "cancelled"):
            return body  # type: ignore[no-any-return]
        if asyncio.get_running_loop().time() > deadline:
            pytest.fail(f"task {task_id} did not finish: {body}")
        await asyncio.sleep(0.02)


async def upload(
    client: httpx.AsyncClient,
    name: str,
    data: bytes,
    *,
    content_type: str = "application/octet-stream",
) -> httpx.Response:
    return await client.post(
        "/api/v1/documents", headers=AUTH, files={"file": (name, data, content_type)}
    )


async def ingest(client: httpx.AsyncClient, name: str, data: bytes) -> dict[str, Any]:
    """Upload and wait; returns the finished task."""
    accepted = await upload(client, name, data)
    assert accepted.status_code == 202, accepted.text
    return await wait_task(client, accepted.json()["task_id"])
