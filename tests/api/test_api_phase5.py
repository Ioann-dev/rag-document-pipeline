"""Phase 5: admission control, authenticated metrics, response caps and metric hygiene."""

import asyncio
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from rag_pipeline.api.middleware import (
    ASGIApp,
    Receive,
    RequestContextMiddleware,
    Scope,
    Send,
)
from tests.api.conftest import AUTH, TOKEN, ingest, settings_for
from tests.api.test_api_core import TIDES

BAD = {"Authorization": "Bearer definitely-not-the-token-0000"}


def client_from(app: ASGIApp, ip: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(ip, 5000)), base_url="http://testserver"
    )


class TestRateLimiting:
    async def test_a_peer_exceeding_its_burst_gets_429_with_retry_after(
        self, make_client: Callable[..., Any]
    ) -> None:
        settings = settings_for(api_rate_limit_per_minute=60, api_rate_limit_burst=3)
        async with make_client(settings) as (client, _app):
            codes = [
                (await client.get("/api/v1/documents", headers=AUTH)).status_code for _ in range(5)
            ]
            assert codes == [200, 200, 200, 429, 429]
            limited = await client.get("/api/v1/documents", headers=AUTH)
            assert int(limited.headers["retry-after"]) >= 1
            body = limited.json()["error"]
            assert (body["code"], body["retryable"]) == ("rate_limited", True)
            assert limited.headers["cache-control"] == "no-store"
            assert body["request_id"] == limited.headers["x-request-id"]

    async def test_peers_are_limited_independently_and_probes_are_exempt(
        self, make_client: Callable[..., Any]
    ) -> None:
        settings = settings_for(api_rate_limit_per_minute=60, api_rate_limit_burst=1)
        async with make_client(settings) as (client, app):
            await client.get("/api/v1/documents", headers=AUTH)
            assert (await client.get("/api/v1/documents", headers=AUTH)).status_code == 429
            for _ in range(10):
                assert (await client.get("/health")).status_code == 200
            async with client_from(app, "198.51.100.20") as other:
                assert (await other.get("/api/v1/documents", headers=AUTH)).status_code == 200

    async def test_a_forged_forwarded_header_cannot_evade_the_limit_by_default(
        self, make_client: Callable[..., Any]
    ) -> None:
        settings = settings_for(api_rate_limit_per_minute=60, api_rate_limit_burst=1)
        async with make_client(settings) as (client, _app):
            await client.get("/api/v1/documents", headers=AUTH)
            for i in range(3):
                forged = {**AUTH, "X-Forwarded-For": f"203.0.113.{i}"}
                assert (await client.get("/api/v1/documents", headers=forged)).status_code == 429

    async def test_with_a_trusted_proxy_the_proxy_appended_address_is_the_peer(
        self, make_client: Callable[..., Any]
    ) -> None:
        settings = settings_for(
            api_rate_limit_per_minute=60, api_rate_limit_burst=1, api_trusted_proxy_hops=1
        )
        async with make_client(settings) as (client, _app):

            def hdr(real: str) -> dict[str, str]:
                return {**AUTH, "X-Forwarded-For": f"6.6.6.6, {real}"}  # left entry is forged

            assert (
                await client.get("/api/v1/documents", headers=hdr("198.51.100.1"))
            ).status_code == 200
            assert (
                await client.get("/api/v1/documents", headers=hdr("198.51.100.1"))
            ).status_code == 429
            assert (
                await client.get("/api/v1/documents", headers=hdr("198.51.100.2"))
            ).status_code == 200


class TestAuthenticationLockout:
    async def test_repeated_failures_lock_the_peer_out_even_for_the_right_token(
        self, make_client: Callable[..., Any]
    ) -> None:
        settings = settings_for(api_auth_max_failures=3, api_auth_lockout_seconds=60)
        async with make_client(settings) as (client, app):
            assert [
                (await client.get("/api/v1/documents", headers=BAD)).status_code for _ in range(3)
            ] == [401] * 3
            locked = await client.get("/api/v1/documents", headers=AUTH)
            assert locked.status_code == 429
            assert locked.json()["error"]["code"] == "locked_out"
            assert 1 <= int(locked.headers["retry-after"]) <= 60
            async with client_from(app, "198.51.100.30") as other:  # another peer is unaffected
                assert (await other.get("/api/v1/documents", headers=AUTH)).status_code == 200
            assert (await client.get("/health")).status_code == 200  # probes stay reachable

    async def test_a_successful_login_resets_the_failure_count(
        self, make_client: Callable[..., Any]
    ) -> None:
        settings = settings_for(api_auth_max_failures=3)
        async with make_client(settings) as (client, _app):
            for _ in range(2):
                await client.get("/api/v1/documents", headers=BAD)
            assert (await client.get("/api/v1/documents", headers=AUTH)).status_code == 200
            for _ in range(2):
                assert (await client.get("/api/v1/documents", headers=BAD)).status_code == 401

    async def test_spoofed_forwarded_headers_cannot_dodge_the_lockout(
        self, make_client: Callable[..., Any]
    ) -> None:
        settings = settings_for(api_auth_max_failures=2)
        async with make_client(settings) as (client, _app):
            for i in range(2):
                await client.get(
                    "/api/v1/documents", headers={**BAD, "X-Forwarded-For": f"1.1.1.{i}"}
                )
            fresh = {**AUTH, "X-Forwarded-For": "9.9.9.9"}
            assert (await client.get("/api/v1/documents", headers=fresh)).status_code == 429


class TestMetricsEndpoint:
    async def test_metrics_require_authentication(self, api: tuple[httpx.AsyncClient, Any]) -> None:
        client, _ = api
        assert (await client.get("/metrics")).status_code == 401
        assert (await client.get("/metrics", headers=BAD)).status_code == 401
        ok = await client.get("/metrics", headers=AUTH)
        assert ok.status_code == 200
        assert ok.headers["content-type"].startswith("text/plain; version=0.0.4")
        assert ok.headers["cache-control"] == "no-store"

    async def test_metrics_can_be_disabled(self, make_client: Callable[..., Any]) -> None:
        async with make_client(settings_for(api_metrics_enabled=False)) as (client, _app):
            assert (await client.get("/metrics", headers=AUTH)).status_code == 404

    async def test_metrics_cover_the_workflow_without_leaking_content_or_identifiers(
        self, api: tuple[httpx.AsyncClient, Any]
    ) -> None:
        client, _ = api
        marker = "CONFIDENTIAL-QUESTION-MARKER"
        task = await ingest(client, "confidential-file-name.txt", TIDES)
        doc_id = task["result"]["document_id"]
        await client.get(f"/api/v1/documents/{doc_id}", headers=AUTH)
        await client.post("/api/v1/search", headers=AUTH, json={"query": "spring tides moon"})
        await client.post("/api/v1/search", json={"query": "spring tides moon"})  # 401
        answered = await client.post(
            "/api/v1/query", headers=AUTH, json={"question": "when do spring tides occur"}
        )
        refused = await client.post(
            "/api/v1/query", headers=AUTH, json={"question": f"what is {marker}"}
        )
        assert answered.json()["status"] == "answered"
        assert refused.json()["status"] == "insufficient_evidence"
        text = (await client.get("/metrics", headers=AUTH)).text
        for expected in (
            'rag_http_requests_total{method="GET",route="/api/v1/documents/{document_id}",status_class="2xx"}',
            'rag_http_requests_total{method="POST",route="/api/v1/search",status_class="4xx"}',
            'rag_ingestion_documents_total{disposition="indexed"} 1',
            'rag_answers_total{outcome="answered"} 1',
            'rag_answers_total{outcome="insufficient_evidence"} 1',
            'rag_tokens_total{provider="extractive",direction="input",source="estimated"}',
            "rag_ingest_queue_depth 0",
            "rag_ingest_tasks_active 0",
            "rag_embedding_requests_total",
            "rag_retrieval_duration_seconds_bucket",
            "rag_accepted_chunks_bucket",
        ):
            assert expected in text, expected
        # The simulated provider reports no usage, so no provider-reported tokens are claimed.
        assert 'source="provider_reported"' not in text
        for private in (marker, "confidential-file-name", doc_id, TOKEN, "spring tides", "tmp"):
            assert private not in text, private

    async def test_label_cardinality_stays_bounded_under_hostile_paths(
        self, api: tuple[httpx.AsyncClient, Any]
    ) -> None:
        client, _ = api
        for i in range(200):
            await client.get(f"/no/such/route/{i}", headers=AUTH)
            await client.get(f"/api/v1/documents/doc_{i:016x}", headers=AUTH)
        text = (await client.get("/metrics", headers=AUTH)).text
        series = [ln for ln in text.splitlines() if ln.startswith("rag_http_requests_total")]
        assert len(series) <= 8
        assert "/no/such" not in text


class EchoApp:
    """A tiny ASGI app used to test middleware limits in isolation."""

    def __init__(self, size: int = 10, hold: asyncio.Event | None = None) -> None:
        self.size, self.hold = size, hold

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.hold is not None:
            await self.hold.wait()
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-length", str(self.size).encode())]})  # fmt: skip
        await send({"type": "http.response.body", "body": b"x" * self.size})


class TestMiddlewareLimits:
    async def test_oversized_responses_are_replaced_by_a_generic_error(self) -> None:
        app = RequestContextMiddleware(
            EchoApp(size=5000), default_limit=100, max_response_bytes=1000
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as c:
            r = await c.get("/x")
        assert r.status_code == 500
        assert r.json()["error"]["code"] == "response_too_large"
        assert "x" * 50 not in r.text

    async def test_the_in_flight_cap_sheds_load_with_a_retryable_503(self) -> None:
        hold = asyncio.Event()
        app = RequestContextMiddleware(EchoApp(hold=hold), default_limit=100, max_in_flight=1)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as c:
            first = asyncio.create_task(c.get("/slow"))
            await asyncio.sleep(0.05)
            shed = await c.get("/other")
            assert shed.status_code == 503
            assert shed.json()["error"]["code"] == "overloaded"
            assert shed.headers["retry-after"] == "1"
            hold.set()
            assert (await first).status_code == 200
            assert (await c.get("/again")).status_code == 200  # the slot was released


@pytest.mark.parametrize("path", ["/api/v1/documents", "/metrics", "/api/v1/tasks/abc"])
async def test_every_protected_route_is_no_store_and_requires_a_token(
    api: tuple[httpx.AsyncClient, Any], path: str
) -> None:
    client, _ = api
    response = await client.get(path)
    assert response.status_code == 401
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["www-authenticate"] == "Bearer"
