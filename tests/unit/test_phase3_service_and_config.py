"""IngestionService with a transactional ``DocumentIndex`` store (fake, in-process) + settings."""

import asyncio
import os
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_pipeline.chunking import ParagraphChunker
from rag_pipeline.domain import (
    Document,
    DocumentChunk,
    EmbeddingVector,
    ErrorCode,
    PipelineException,
    PipelineStage,
)
from rag_pipeline.embeddings import HashingEmbeddingProvider
from rag_pipeline.infrastructure import Settings, load_settings
from rag_pipeline.ingestion import IngestionService, LocalFileLoader
from rag_pipeline.ingestion.report import Disposition
from rag_pipeline.processing import build_default_parser
from rag_pipeline.storage import (
    DocumentIndex,
    IndexedSource,
    InMemoryVectorStore,
    TextSearchStore,
    VectorStore,
)


class FakeDocumentIndex(InMemoryVectorStore):
    """In-memory store that also implements the transactional ``DocumentIndex`` protocol."""

    def __init__(self) -> None:
        super().__init__()
        self.sources: dict[str, IndexedSource] = {}
        self.calls: list[str] = []
        self.fail_with: Exception | None = None
        self.gate: asyncio.Event | None = None
        self.deleted_sources: list[str] = []

    async def upsert(
        self, chunks: Sequence[DocumentChunk], vectors: Sequence[EmbeddingVector]
    ) -> None:
        raise AssertionError("the transactional path must not use upsert()")

    async def index_document(
        self,
        document: Document,
        chunks: Sequence[DocumentChunk],
        vectors: Sequence[EmbeddingVector],
        *,
        fingerprint: str,
    ) -> None:
        self.calls.append(document.document_id)
        if self.gate is not None:
            await self.gate.wait()  # a cancel here must leave no trace: nothing is written yet
        if self.fail_with is not None:
            raise self.fail_with
        uri = document.source.uri
        if uri in self.sources:
            await self.delete_chunks(self.sources[uri].chunk_ids)
        await InMemoryVectorStore.upsert(self, chunks, vectors)
        self.sources[uri] = IndexedSource(
            source_uri=uri,
            document_id=document.document_id,
            content_hash=document.content_hash,
            source_hash=document.source_hash,
            chunk_ids=tuple(c.chunk_id for c in chunks),
            fingerprint=fingerprint,
        )

    async def delete_source(self, source_uri: str) -> int:
        self.deleted_sources.append(source_uri)
        known = self.sources.pop(source_uri, None)
        return await self.delete_chunks(known.chunk_ids) if known else 0

    async def list_sources(self) -> tuple[IndexedSource, ...]:
        return tuple(sorted(self.sources.values(), key=lambda s: s.source_uri))


def service(root: Path, store: VectorStore, *, max_chars: int = 200) -> IngestionService:
    return IngestionService(
        loader=LocalFileLoader(root, max_bytes=100_000),
        parser=build_default_parser(),
        chunker=ParagraphChunker(max_chars=max_chars),
        embedder=HashingEmbeddingProvider(dimensions=32),
        store=store,
        chunker_fingerprint=f"p{max_chars}",
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    base = tmp_path / "docs"
    base.mkdir()
    return base


class TestProtocols:
    def test_capabilities_are_detected_structurally(self) -> None:
        plain, transactional = InMemoryVectorStore(), FakeDocumentIndex()
        assert isinstance(plain, VectorStore)
        assert isinstance(plain, TextSearchStore)
        assert not isinstance(plain, DocumentIndex)
        assert isinstance(transactional, DocumentIndex)


class TestTransactionalPath:
    async def test_documents_are_indexed_through_index_document(self, root: Path) -> None:
        (root / "a.txt").write_text("alpha text\n\nbravo text")
        store = FakeDocumentIndex()
        (outcome,) = (await service(root, store).ingest(["a.txt"])).outcomes
        assert outcome.disposition is Disposition.INDEXED
        assert store.calls == [outcome.document_id]
        assert await store.count() == outcome.chunk_count

    async def test_unchanged_and_revision_flow(self, root: Path) -> None:
        path = root / "a.txt"
        path.write_text("first version text")
        store = FakeDocumentIndex()
        svc = service(root, store)
        (v1,) = (await svc.ingest(["a.txt"])).outcomes
        (again,) = (await svc.ingest(["a.txt"])).outcomes
        assert again.disposition is Disposition.UNCHANGED
        assert len(store.calls) == 1
        path.write_text("second version text, now different")
        (v2,) = (await svc.ingest(["a.txt"])).outcomes
        assert v2.disposition is Disposition.UPDATED
        assert v2.previous_document_id == v1.document_id
        assert await store.count() == v2.chunk_count

    async def test_failure_keeps_previous_state_and_reports_typed_error(self, root: Path) -> None:
        path = root / "a.txt"
        path.write_text("first version text")
        store = FakeDocumentIndex()
        svc = service(root, store)
        (v1,) = (await svc.ingest(["a.txt"])).outcomes
        path.write_text("second version that fails")
        store.fail_with = PipelineException.of(
            ErrorCode.PROVIDER_FAILURE,
            PipelineStage.STORE,
            "database is unavailable",
            retryable=True,
        )
        (failed,) = (await svc.ingest(["a.txt"])).outcomes
        assert failed.disposition is Disposition.FAILED
        assert failed.error is not None
        assert (failed.error.code, failed.error.retryable) == (ErrorCode.PROVIDER_FAILURE, True)
        assert failed.previous_document_id == v1.document_id
        assert await store.count() == v1.chunk_count
        assert svc.registry.get("file:///a.txt").document_id == v1.document_id  # type: ignore[union-attr]

    async def test_unexpected_store_exception_does_not_leak_its_message(self, root: Path) -> None:
        (root / "a.txt").write_text("some text")
        store = FakeDocumentIndex()
        store.fail_with = RuntimeError("password=hunter2 host=db.internal")
        (outcome,) = (await service(root, store).ingest(["a.txt"])).outcomes
        assert outcome.error is not None
        assert outcome.error.code is ErrorCode.PROVIDER_FAILURE
        assert outcome.error.retryable is True
        assert "hunter2" not in outcome.model_dump_json()

    async def test_cancellation_is_propagated_and_leaves_nothing_registered(
        self, root: Path
    ) -> None:
        (root / "a.txt").write_text("some text")
        store = FakeDocumentIndex()
        store.gate = asyncio.Event()
        svc = service(root, store)
        task = asyncio.create_task(svc.ingest(["a.txt"]))
        for _ in range(100):
            if store.calls:
                break
            await asyncio.sleep(0.01)
        assert store.calls
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (await store.count(), len(svc.registry)) == (0, 0)

    async def test_restore_rebuilds_state_so_a_new_process_stays_idempotent(
        self, root: Path
    ) -> None:
        (root / "a.txt").write_text("persisted text")
        (root / "b.txt").write_text("another persisted text")
        store = FakeDocumentIndex()
        await service(root, store).ingest(["a.txt", "b.txt"])
        fresh = service(root, store)  # new registry, same persistent store
        assert await fresh.restore() == 2
        report = await fresh.ingest(["a.txt", "b.txt"])
        assert [o.disposition for o in report.outcomes] == [Disposition.UNCHANGED] * 2
        assert len(store.calls) == 2  # nothing was re-indexed

    async def test_changed_pipeline_configuration_reindexes_after_restore(self, root: Path) -> None:
        (root / "a.txt").write_text("alpha text\n\nbravo text\n\ncharlie text")
        store = FakeDocumentIndex()
        await service(root, store, max_chars=200).ingest(["a.txt"])
        other = service(root, store, max_chars=12)
        await other.restore()
        (outcome,) = (await other.ingest(["a.txt"])).outcomes
        assert outcome.disposition is Disposition.UPDATED
        assert await store.count() == outcome.chunk_count == 3

    async def test_remove_uses_delete_source_and_restore_is_a_noop_for_plain_stores(
        self, root: Path
    ) -> None:
        (root / "a.txt").write_text("some text")
        store = FakeDocumentIndex()
        svc = service(root, store)
        await svc.ingest(["a.txt"])
        assert await svc.remove("file:///a.txt") is True
        assert store.deleted_sources == ["file:///a.txt"]
        assert await store.count() == 0
        assert await svc.remove("file:///a.txt") is False
        assert await service(root, InMemoryVectorStore()).restore() == 0

    async def test_remove_also_cleans_a_source_unknown_to_the_registry(self, root: Path) -> None:
        (root / "a.txt").write_text("some text")
        store = FakeDocumentIndex()
        await service(root, store).ingest(["a.txt"])
        assert await service(root, store).remove("file:///a.txt") is True  # empty registry


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in [k for k in os.environ if k.startswith("RAG_")]:
        monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)


class TestPhase3Settings:
    def test_defaults_are_offline_in_memory_and_vector(self) -> None:
        s = Settings()
        assert (s.embedding_provider, s.allow_network, s.store_backend, s.retrieval_mode) == (
            "hashing",
            False,
            "memory",
            "vector",
        )
        assert (s.openai_api_key, s.postgres_dsn) == (None, None)
        assert (s.rrf_k, s.hybrid_vector_weight, s.rerank, s.collapse_duplicates) == (
            60,
            1.0,
            False,
            False,
        )

    def test_openai_requires_explicit_network_opt_in_and_a_key(self) -> None:
        with pytest.raises(ValidationError, match="allow_network"):
            Settings.model_validate({"embedding_provider": "openai", "openai_api_key": "k"})
        with pytest.raises(ValidationError, match="openai_api_key"):
            Settings.model_validate({"embedding_provider": "openai", "allow_network": True})
        ok = Settings.model_validate(
            {"embedding_provider": "openai", "allow_network": True, "openai_api_key": "k"}
        )
        assert ok.embedding_provider == "openai"

    def test_postgres_requires_a_dsn_and_sane_pool(self) -> None:
        with pytest.raises(ValidationError, match="postgres_dsn"):
            Settings.model_validate({"store_backend": "postgres"})
        with pytest.raises(ValidationError, match="pool"):
            Settings.model_validate({"postgres_min_pool_size": 5, "postgres_max_pool_size": 2})

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("embedding_provider", "cohere"),
            ("store_backend", "sqlite"),
            ("retrieval_mode", "semantic"),
            ("hybrid_vector_weight", 0),
            ("hybrid_lexical_weight", 101),
            ("rrf_k", 0),
            ("rrf_k", 1001),
            ("embedding_max_retries", 11),
            ("embedding_max_concurrency", 0),
            ("embedding_request_timeout_seconds", 0),
            ("openai_base_url", "ftp://example.org"),
            ("postgres_statement_timeout_seconds", 0),
        ],
    )
    def test_out_of_bounds_values_are_rejected(self, name: str, value: object) -> None:
        with pytest.raises(ValidationError):
            Settings.model_validate({name: value})

    def test_empty_environment_values_are_ignored_not_parsed_as_empty_secrets(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("RAG_OPENAI_API_KEY", "")
        monkeypatch.setenv("RAG_POSTGRES_DSN", "")
        monkeypatch.setenv("RAG_OPENAI_BASE_URL", "")
        s = load_settings()
        assert (s.openai_api_key, s.postgres_dsn, s.openai_base_url) == (None, None, None)

    def test_secrets_load_from_the_environment_without_appearing_in_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("RAG_STORE_BACKEND", "postgres")
        monkeypatch.setenv("RAG_POSTGRES_DSN", "postgresql://u:s3cr3t@127.0.0.1/db")
        monkeypatch.setenv("RAG_RRF_K", "0")  # force a validation error alongside the secret
        with pytest.raises(PipelineException) as info:
            load_settings()
        assert "s3cr3t" not in str(info.value)
        assert "rrf_k" in info.value.error.message
