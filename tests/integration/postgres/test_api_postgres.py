"""The real ASGI application on REAL PostgreSQL (skipped without RAG_TEST_POSTGRES_DSN)."""

import asyncio
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from rag_pipeline.api import ApiComponents
from rag_pipeline.domain import ErrorCode, PipelineException
from rag_pipeline.infrastructure import Settings
from rag_pipeline.infrastructure.ask_cli import main as ask_main
from rag_pipeline.infrastructure.eval_cli import run_abstention
from rag_pipeline.storage.postgres import PostgresVectorStore
from tests.api.conftest import AUTH, Gate, GatedEmbedder, ingest, settings_for, upload, wait_task
from tests.builders import make_pdf
from tests.integration.postgres.conftest import query_rows
from tests.openai_mock import AnyValue

pytestmark = pytest.mark.postgres

TIDES = (
    b"Spring tides occur when the sun and moon line up.\n\nNeap tides occur at the quarter moon."
)


def pg_settings(dsn: str, **overrides: AnyValue) -> Settings:
    return settings_for(store_backend="postgres", postgres_dsn=dsn, **overrides)


async def count(dsn: str, sql: str) -> int:
    value = (await query_rows(dsn, sql))[0][0]
    assert isinstance(value, int)
    return value


def leftovers() -> set[str]:
    return {p for p in os.listdir(tempfile.gettempdir()) if p.startswith("rag-api-")}


async def test_documents_survive_a_restart_and_the_pool_is_closed_at_shutdown(
    make_client: Callable[..., Any], dsn: str
) -> None:
    pdf = make_pdf([["Page one covers indexing."], ["Page two covers citations and offsets."]])
    async with make_client(pg_settings(dsn)) as (client, app):
        first = await ingest(client, "r.pdf", pdf)
        await ingest(client, "t.txt", TIDES)
        assert first["result"]["disposition"] == "indexed"
        store = app.state.rag.store
        assert isinstance(store, PostgresVectorStore)
        listing = (await client.get("/api/v1/documents", headers=AUTH)).json()
        assert listing["total"] == 2
    with pytest.raises(PipelineException) as closed:  # the lifespan closed the connection pool
        await store.count()
    assert closed.value.error.code is ErrorCode.INTERNAL

    before = leftovers()
    async with make_client(pg_settings(dsn)) as (client, app):  # "restart": brand-new app
        restored = (await client.get("/api/v1/documents", headers=AUTH)).json()
        assert restored["items"] == listing["items"]  # state came back from PostgreSQL
        again = await ingest(client, "r.pdf", pdf)
        assert again["result"]["disposition"] == "unchanged"  # idempotent across restarts
        answer = (
            await client.post(
                "/api/v1/query", headers=AUTH, json={"question": "which page covers citations"}
            )
        ).json()
        assert answer["status"] == "answered"
        citation = answer["citations"][0]
        assert (citation["source_uri"], citation["page_start"], citation["page_end"]) == (
            "file:///r.pdf",
            1,
            2,
        )
    assert leftovers() == before


async def test_a_revision_through_the_api_replaces_the_data_atomically(
    make_client: Callable[..., Any], dsn: str
) -> None:
    async with make_client(pg_settings(dsn)) as (client, _):
        v1 = await ingest(client, "doc.txt", b"Original statement about lighthouses and ships.")
        v2 = await ingest(client, "doc.txt", b"Revised statement about windmills and fields.")
        assert v2["result"]["disposition"] == "updated"
        assert v2["result"]["previous_document_id"] == v1["result"]["document_id"]
        gone = (
            await client.post(
                "/api/v1/search",
                headers=AUTH,
                json={"query": "lighthouses ships", "mode": "lexical"},
            )
        ).json()
        assert gone["results"] == []
    assert await count(dsn, "SELECT count(*) FROM documents WHERE is_current") == 1
    assert await count(dsn, "SELECT count(*) FROM documents") == 2  # the revision log


async def test_delete_through_the_api_removes_every_revision_from_the_database(
    make_client: Callable[..., Any], dsn: str
) -> None:
    async with make_client(pg_settings(dsn)) as (client, _):
        await ingest(client, "a.txt", b"first version words")
        latest = await ingest(client, "a.txt", b"second version words here")
        doc_id = latest["result"]["document_id"]
        assert (await client.delete(f"/api/v1/documents/{doc_id}", headers=AUTH)).status_code == 204
    assert await count(dsn, "SELECT count(*) FROM documents") == 0
    assert await count(dsn, "SELECT count(*) FROM chunks") == 0


async def test_concurrent_uploads_and_queries_leave_the_database_consistent(
    make_client: Callable[..., Any], dsn: str
) -> None:
    async with make_client(pg_settings(dsn, api_ingest_workers=4, api_ingest_queue_size=64)) as (
        client,
        _,
    ):
        accepted = await asyncio.gather(
            *(
                upload(
                    client,
                    f"doc{i}.txt",
                    f"Document {i} discusses topic{i} and shared words.".encode(),
                )
                for i in range(20)
            )
        )
        queries = asyncio.gather(
            *(
                client.post("/api/v1/search", headers=AUTH, json={"query": "shared words"})
                for _ in range(20)
            )
        )
        tasks = await asyncio.gather(*(wait_task(client, a.json()["task_id"]) for a in accepted))
        assert {r.status_code for r in await queries} == {200}
        assert {t["status"] for t in tasks} == {"succeeded"}
        listing = (await client.get("/api/v1/documents?limit=100", headers=AUTH)).json()
        assert listing["total"] == 20
    assert await count(dsn, "SELECT count(*) FROM documents WHERE is_current") == 20
    orphans = (
        "SELECT count(*) FROM documents d WHERE NOT EXISTS "
        "(SELECT 1 FROM chunks c WHERE c.document_id = d.document_id)"
    )
    assert await count(dsn, orphans) == 0


async def test_cancelling_ingestion_at_shutdown_leaves_no_partial_database_state(
    make_client: Callable[..., Any], dsn: str
) -> None:
    gate = Gate()
    components = ApiComponents(embedder=GatedEmbedder(gate))
    settings = pg_settings(dsn, api_ingest_workers=1, api_shutdown_grace_seconds=0.1)
    before = leftovers()
    async with make_client(settings, components) as (client, app):
        running = (await upload(client, "run.txt", b"running document words")).json()["task_id"]
        await asyncio.wait_for(gate.entered.wait(), 5)
        tasks = app.state.rag.tasks
    assert tasks.get(running).status == "cancelled"
    assert await count(dsn, "SELECT count(*) FROM documents") == 0
    assert await count(dsn, "SELECT count(*) FROM chunks") == 0
    assert leftovers() == before


async def test_startup_fails_cleanly_on_an_unmigrated_database(
    make_client: Callable[..., Any], raw_database: str
) -> None:
    before = leftovers()
    with pytest.raises(PipelineException) as info:
        async with make_client(pg_settings(raw_database)):
            pass
    assert info.value.error.code is ErrorCode.CONFIGURATION
    assert "migrations" in info.value.error.message
    assert leftovers() == before


async def test_readiness_reports_a_database_outage_and_recovery(
    make_client: Callable[..., Any], dsn: str, admin_dsn: str
) -> None:
    import psycopg  # noqa: PLC0415
    from psycopg.conninfo import conninfo_to_dict  # noqa: PLC0415

    async with make_client(pg_settings(dsn)) as (client, _):
        assert (await client.get("/ready")).status_code == 200
        async with await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin:
            await admin.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = %s AND pid <> pg_backend_pid()",
                (conninfo_to_dict(dsn)["dbname"],),
            )
        statuses = [(await client.get("/ready")).status_code for _ in range(4)]
        assert statuses[-1] == 200  # the pool healed itself
        assert set(statuses) <= {200, 503}
        assert (await client.get("/health")).status_code == 200


def test_the_ask_command_runs_end_to_end_on_postgres(
    dsn: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for key in [k for k in os.environ if k.startswith("RAG_") and k != "RAG_TEST_POSTGRES_DSN"]:
        monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_POSTGRES_DSN", dsn)
    monkeypatch.setenv("RAG_EMBEDDING_DIMENSIONS", "256")
    root = tmp_path / "docs"
    root.mkdir()
    (root / "tides.md").write_text("# Tides\n\nSpring tides occur when the sun and moon line up.\n")
    args = [str(root), "when do spring tides occur", "--store", "postgres", "--mode", "hybrid"]
    assert ask_main(args) == 0
    first = capsys.readouterr().out
    assert "Outcome:  answered from validated evidence" in first
    assert "[1] file:///tides.md" in first
    assert ask_main([str(root), "what is the capital of australia", "--store", "postgres"]) == 3
    assert "INSUFFICIENT EVIDENCE" in capsys.readouterr().out


async def test_abstention_behaviour_holds_on_postgres_and_cleans_up_after_itself(dsn: str) -> None:
    settings = Settings.model_validate({"embedding_dimensions": 256})
    from rag_pipeline.embeddings import HashingEmbeddingProvider  # noqa: PLC0415

    embedder = HashingEmbeddingProvider(dimensions=256)
    async with PostgresVectorStore(dsn, embedder.space) as store:
        report = await run_abstention(settings, store=store, embedder=embedder)
        assert await store.count() == 0  # the evaluation sources were removed
    for mode in report.modes:
        by_category = {c.category: c for c in mode.categories}
        assert by_category["unrelated"].correct == by_category["unrelated"].cases
        assert by_category["original_negative"].correct == by_category["original_negative"].cases
        # The guard catches the long decoy chunk only; the short fragment is a documented gap.
        assert (
            by_category["keyword_stuffed_decoy"].correct
            < by_category["keyword_stuffed_decoy"].cases
        )
