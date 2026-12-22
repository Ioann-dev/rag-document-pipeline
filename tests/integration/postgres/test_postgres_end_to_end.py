"""End-to-end flows on REAL PostgreSQL: ingestion, restart, retrieval, evaluation, CLIs."""

import asyncio
import json
import os
from pathlib import Path

import pytest
from docx.document import Document as DocxDocument
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from rag_pipeline.domain import RetrievalQuery, ScoreKind
from rag_pipeline.embeddings import HashingEmbeddingProvider
from rag_pipeline.infrastructure import Settings
from rag_pipeline.infrastructure.db_cli import main as db_main
from rag_pipeline.infrastructure.eval_cli import run_evaluation
from rag_pipeline.infrastructure.ingest_cli import main as ingest_main
from rag_pipeline.infrastructure.local import build_local_pipeline
from rag_pipeline.infrastructure.wiring import build_retriever
from rag_pipeline.ingestion.report import Disposition
from rag_pipeline.storage.postgres import PostgresVectorStore
from tests.builders import make_docx, make_pdf
from tests.integration.postgres.conftest import query_rows

pytestmark = pytest.mark.postgres


def build_spec(document: DocxDocument) -> None:
    document.add_heading("Specification", 1)
    document.add_paragraph("Retention periods are configured per collection.")


@pytest.fixture
def corpus_dir(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "guide.md").write_text("# Guide\n\nChunking keeps character offsets for citations.\n")
    (root / "guide_copy.md").write_text(
        "# Guide\n\nChunking keeps character offsets for citations.\n"
    )
    (root / "report.pdf").write_bytes(
        make_pdf([["Page one covers indexing."], ["Page two covers citations and offsets."]])
    )
    (root / "spec.docx").write_bytes(make_docx(build_spec))
    return root


def settings_for(**overrides: object) -> Settings:
    return Settings.model_validate(
        {"embedding_dimensions": 32, "chunk_strategy": "paragraph", "chunk_size": 200} | overrides
    )


async def pipeline(settings: Settings, root: Path, store: PostgresVectorStore, **kwargs: int):  # type: ignore[no-untyped-def]  # noqa: ANN201
    embedder = HashingEmbeddingProvider(dimensions=settings.embedding_dimensions)
    return build_local_pipeline(settings, root, embedder=embedder, store=store, **kwargs)


class TestIngestionOnPostgres:
    async def test_real_documents_are_indexed_retrieved_and_cited_with_page_provenance(
        self, dsn: str, corpus_dir: Path
    ) -> None:
        settings = settings_for(retrieval_mode="hybrid")
        embedder = HashingEmbeddingProvider(dimensions=32)
        async with PostgresVectorStore(dsn, embedder.space) as store:
            pipe = build_local_pipeline(
                settings, corpus_dir, embedder=embedder, store=store, preview_chunks=2
            )
            found = await pipe.loader.discover()
            report = await pipe.service.ingest(found.locations)
            assert report.summary()["failed"] == 0
            assert await store.count() == report.total_chunks

            retriever = build_retriever(settings, embedder, store)
            results = await retriever.retrieve(
                RetrievalQuery(text="which page covers citations and offsets", top_k=3, min_score=0)
            )
            assert results[0].chunk.source_uri == "file:///report.pdf"
            assert results[0].score_kind is ScoreKind.FUSED
            assert {c.retriever for c in results[0].components} == {"vector", "lexical"}
            assert (results[0].chunk.page_start, results[0].chunk.page_end) == (1, 2)
            citation = (
                await pipe.generator.generate(
                    __import__(
                        "rag_pipeline.domain", fromlist=["GenerationRequest"]
                    ).GenerationRequest(query="q", contexts=results)
                )
            ).citations[0]
            assert (citation.page_start, citation.page_end) == (1, 2)
            assert (citation.start_char, citation.end_char) == (
                results[0].chunk.start_char,
                results[0].chunk.end_char,
            )

    async def test_repeat_runs_and_new_processes_are_idempotent_and_revisions_replace_data(
        self, dsn: str, corpus_dir: Path
    ) -> None:
        settings = settings_for()
        embedder = HashingEmbeddingProvider(dimensions=32)
        names = ["guide.md", "report.pdf", "spec.docx"]
        async with PostgresVectorStore(dsn, embedder.space) as store:
            first = await (await pipeline(settings, corpus_dir, store)).service.ingest(names)
            assert {o.disposition for o in first.outcomes} == {Disposition.INDEXED}
            chunks = await store.count()

        # "Restart": a brand-new store, pool and service. State comes only from PostgreSQL.
        async with PostgresVectorStore(dsn, embedder.space) as store:
            service = (await pipeline(settings, corpus_dir, store)).service
            assert await service.restore() == 3
            again = await service.ingest(names)
            assert {o.disposition for o in again.outcomes} == {Disposition.UNCHANGED}
            assert await store.count() == chunks

            (corpus_dir / "guide.md").write_text("# Guide\n\nA completely revised paragraph.\n")
            revised = (await service.ingest(["guide.md"])).outcomes[0]
            assert revised.disposition is Disposition.UPDATED
            assert revised.previous_document_id == first.outcomes[0].document_id
            stale = await query_rows(
                dsn, "SELECT count(*) FROM chunks WHERE text LIKE '%character offsets%'"
            )
            assert stale == [(0,)]  # no stale text from the superseded revision

            # A different chunking configuration re-indexes with no leftovers.
            other = settings_for(chunk_size=64, chunk_overlap=0)
            reconfigured = (await pipeline(other, corpus_dir, store)).service
            await reconfigured.restore()
            reindexed = await reconfigured.ingest(names)
            assert all(o.disposition is Disposition.UPDATED for o in reindexed.outcomes)
            assert await store.count() == sum(o.chunk_count for o in reindexed.outcomes)

    async def test_partial_failures_never_leave_partial_data(
        self, dsn: str, corpus_dir: Path
    ) -> None:
        (corpus_dir / "broken.pdf").write_bytes(b"%PDF-1.4 not a real pdf")
        (corpus_dir / "locked.docx").write_bytes(b"PK\x03\x04 truncated")
        embedder = HashingEmbeddingProvider(dimensions=32)
        async with PostgresVectorStore(dsn, embedder.space) as store:
            service = (await pipeline(settings_for(), corpus_dir, store)).service
            report = await service.ingest(
                ["guide.md", "broken.pdf", "report.pdf", "locked.docx", "spec.docx"]
            )
            failed = {o.location for o in report.outcomes if o.disposition is Disposition.FAILED}
            assert failed == {"broken.pdf", "locked.docx"}
            sources = {s.source_uri for s in await store.list_sources()}
            assert sources == {"file:///guide.md", "file:///report.pdf", "file:///spec.docx"}
            orphan_documents = await query_rows(
                dsn,
                "SELECT count(*) FROM documents d WHERE NOT EXISTS "
                "(SELECT 1 FROM chunks c WHERE c.document_id = d.document_id)",
            )
            assert orphan_documents == [(0,)]

    async def test_two_processes_ingesting_the_same_files_concurrently_converge(
        self, dsn: str, corpus_dir: Path
    ) -> None:
        embedder = HashingEmbeddingProvider(dimensions=32)
        names = ["guide.md", "guide_copy.md", "report.pdf", "spec.docx"]

        async def process() -> None:
            async with PostgresVectorStore(dsn, embedder.space) as store:
                service = (await pipeline(settings_for(), corpus_dir, store)).service
                report = await service.ingest(names)
                assert report.summary()["failed"] == 0

        await asyncio.gather(*(process() for _ in range(4)))
        async with PostgresVectorStore(dsn, embedder.space) as store:
            sources = await store.list_sources()
            assert len(sources) == 4
            assert await store.count() == sum(len(s.chunk_ids) for s in sources)
        current = await query_rows(
            dsn, "SELECT count(*) - count(DISTINCT source_uri) FROM documents WHERE is_current"
        )
        assert current == [(0,)]  # exactly one current revision per source

    async def test_duplicate_aware_retrieval_keeps_every_source_on_postgres(
        self, dsn: str, corpus_dir: Path
    ) -> None:
        settings = settings_for(retrieval_mode="hybrid", collapse_duplicates=True)
        embedder = HashingEmbeddingProvider(dimensions=32)
        async with PostgresVectorStore(dsn, embedder.space) as store:
            pipe = await pipeline(settings, corpus_dir, store)
            await pipe.service.ingest(["guide.md", "guide_copy.md"])
            results = await build_retriever(settings, embedder, store).retrieve(
                RetrievalQuery(text="chunking keeps character offsets", top_k=3, min_score=0)
            )
            assert len(results) == 1  # the two identical chunks collapse into one result...
            winner = results[0]
            other = {"file:///guide.md", "file:///guide_copy.md"} - {winner.chunk.source_uri}
            assert {ref.source_uri for ref in winner.also_found_in} == other  # ...with provenance
            assert await store.count() == 2  # and neither copy was discarded from the index

    async def test_remove_deletes_everything_for_a_source(self, dsn: str, corpus_dir: Path) -> None:
        embedder = HashingEmbeddingProvider(dimensions=32)
        async with PostgresVectorStore(dsn, embedder.space) as store:
            service = (await pipeline(settings_for(), corpus_dir, store)).service
            await service.ingest(["guide.md", "report.pdf"])
            assert await service.remove("file:///report.pdf") is True
            assert await service.remove("file:///report.pdf") is False
            assert [s.source_uri for s in await store.list_sources()] == ["file:///guide.md"]


class TestEvaluationOnPostgres:
    async def test_vector_retrieval_metrics_match_the_in_memory_reference(self, dsn: str) -> None:
        settings = Settings.model_validate({"embedding_dimensions": 64})
        embedder = HashingEmbeddingProvider(dimensions=64)
        reference = await run_evaluation(settings)
        async with PostgresVectorStore(dsn, embedder.space) as store:
            on_postgres = await run_evaluation(settings, store=store, embedder=embedder)
            assert await store.count() == 0  # the evaluation sources were cleaned up
        assert on_postgres.chunks_indexed == reference.chunks_indexed
        ref_vector = next(m for m in reference.modes if m.mode == "vector")
        pg_vector = next(m for m in on_postgres.modes if m.mode == "vector")
        assert pg_vector.cutoffs == ref_vector.cutoffs  # exact cosine: identical metrics
        assert pg_vector.negative.with_results == ref_vector.negative.with_results
        for mode in on_postgres.modes:  # lexical/hybrid use PostgreSQL ts_rank: valid, not equal
            assert mode.cutoffs[-1].hit_rate > 0.5

    async def test_float32_storage_may_reorder_near_ties_but_metrics_stay_close(
        self, dsn: str
    ) -> None:
        """At 256 dimensions the hashed vectors have many near-tied scores.

        pgvector stores float32, so a tie that is exact in Python's float64 can be ordered
        differently. The metrics therefore agree closely, not exactly; this pins that bound.
        """
        settings = Settings.model_validate({"embedding_dimensions": 256})
        embedder = HashingEmbeddingProvider(dimensions=256)
        reference = await run_evaluation(settings)
        async with PostgresVectorStore(dsn, embedder.space) as store:
            on_postgres = await run_evaluation(settings, store=store, embedder=embedder)
        ref = next(m for m in reference.modes if m.mode == "vector")
        pg = next(m for m in on_postgres.modes if m.mode == "vector")
        for a, b in zip(ref.cutoffs, pg.cutoffs, strict=True):
            assert a.hit_rate == pytest.approx(b.hit_rate, abs=0.06)
            assert a.mrr == pytest.approx(b.mrr, abs=0.03)
            assert a.ndcg == pytest.approx(b.ndcg, abs=0.03)
        assert ref.negative.with_results == pg.negative.with_results


class TestCommandLines:
    def test_db_cli_migrates_and_reports_status(
        self, raw_database: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv("RAG_POSTGRES_DSN", raw_database)
        assert db_main(["status"]) == 0
        assert "PENDING" in capsys.readouterr().out
        assert db_main(["migrate"]) == 0
        assert "applied migrations: [1]" in capsys.readouterr().out
        assert db_main(["migrate"]) == 0
        assert "already up to date" in capsys.readouterr().out
        assert db_main(["status"]) == 0
        assert "applied" in capsys.readouterr().out

    def test_ingest_cli_uses_postgres_end_to_end_and_is_idempotent(
        self,
        dsn: str,
        corpus_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        for key in [k for k in os.environ if k.startswith("RAG_") and k != "RAG_TEST_POSTGRES_DSN"]:
            monkeypatch.delenv(key)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("RAG_POSTGRES_DSN", dsn)
        monkeypatch.setenv("RAG_EMBEDDING_DIMENSIONS", "32")
        args = [
            str(corpus_dir), "--store", "postgres", "--mode", "hybrid", "--rerank",
            "--collapse-duplicates", "--show-chunks", "0", "--query", "which page covers citations",
        ]  # fmt: skip
        assert ingest_main(args) == 0
        first = capsys.readouterr().out
        assert "Chunks are stored in PostgreSQL/pgvector." in first
        assert "documents=4 indexed=4 updated=0 unchanged=0 failed=0 duplicates=1" in first
        assert "rerank=" in first  # the final ranking comes from the heuristic reranker
        assert ingest_main(args) == 0
        second = capsys.readouterr().out
        assert "documents=4 indexed=0 updated=0 unchanged=4 failed=0 duplicates=1" in second

        report = tmp_path / "report.json"
        assert ingest_main([*args[:6], "--report-json", str(report), "--show-chunks", "0"]) == 0
        payload = json.loads(report.read_text())
        assert {o["disposition"] for o in payload["outcomes"]} == {"unchanged"}

    async def test_connection_failures_never_print_the_connection_string(
        self, dsn: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv("RAG_POSTGRES_DSN", make_conninfo(dsn, port=1))
        code = await asyncio.to_thread(db_main, ["status"])
        captured = capsys.readouterr()
        assert code == 1
        assert captured.out == ""
        assert captured.err == "error: [store/provider_failure] database is unavailable\n"
        assert str(conninfo_to_dict(dsn)["password"]) not in captured.err
