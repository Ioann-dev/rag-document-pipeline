"""Ingestion lifecycle against real files, real parsers and the offline index."""

import asyncio
import json
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path

import pytest
from docx.document import Document as DocxDocument

from rag_pipeline.chunking import FixedSizeChunker, ParagraphChunker, TextChunker
from rag_pipeline.domain import (
    Document,
    DocumentChunk,
    EmbeddingVector,
    ErrorCode,
    GenerationRequest,
    PipelineException,
    PipelineStage,
    ProcessingRecord,
    ProcessingStatus,
    RawDocument,
    RetrievalQuery,
)
from rag_pipeline.embeddings import HashingEmbeddingProvider
from rag_pipeline.infrastructure import Settings
from rag_pipeline.infrastructure.local import build_local_pipeline
from rag_pipeline.ingestion import IngestionRegistry, LocalFileLoader
from rag_pipeline.ingestion.report import Disposition, DuplicateMatch, IngestionReport
from rag_pipeline.ingestion.service import IngestionLimits, IngestionService, _Prepared
from rag_pipeline.processing import PlainTextParser, build_default_parser
from rag_pipeline.storage import InMemoryVectorStore
from tests.builders import encrypt_pdf, make_docx, make_pdf


def build_spec(document: DocxDocument) -> None:
    document.add_heading("Spec", 1)
    document.add_paragraph("Docx body text.")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    base = tmp_path / "corpus"
    base.mkdir()
    return base


def settings(**overrides: int | str) -> Settings:
    return Settings.model_validate(overrides)


def make_service(
    root: Path,
    *,
    chunker: TextChunker | None = None,
    store: InMemoryVectorStore | None = None,
    embedder: HashingEmbeddingProvider | None = None,
    parser: PlainTextParser | None = None,
    loader: LocalFileLoader | None = None,
    registry: IngestionRegistry | None = None,
    limits: IngestionLimits | None = None,
    fingerprint: str = "t",
) -> IngestionService:
    return IngestionService(
        loader=loader or LocalFileLoader(root, max_bytes=1_000_000),
        parser=parser or build_default_parser(),
        chunker=chunker or ParagraphChunker(max_chars=200, overlap_chars=0),
        embedder=embedder or HashingEmbeddingProvider(dimensions=64),
        store=store or InMemoryVectorStore(),
        limits=limits,
        chunker_fingerprint=fingerprint,
        registry=registry,
    )


def by_location(report: IngestionReport) -> dict[str, object]:
    return {o.location: o for o in report.outcomes}


class CountingEmbedder(HashingEmbeddingProvider):
    def __init__(self) -> None:
        super().__init__(dimensions=64)
        self.calls = 0

    async def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        self.calls += 1
        return await super().embed(texts)


async def test_mixed_formats_are_ingested_with_real_parsers_and_provenance(root: Path) -> None:
    (root / "notes.txt").write_text("Plain notes about retrieval pipelines.\r\n")
    (root / "guide.md").write_text("# Guide\n\nMarkdown body about chunking.\n")
    (root / "report.pdf").write_bytes(
        make_pdf([["Page one discusses embeddings."], ["Page two discusses citations."]], title="R")
    )
    (root / "spec.docx").write_bytes(make_docx(build_spec))
    pipeline = build_local_pipeline(settings(chunk_strategy="paragraph", chunk_size=200), root,
                                    preview_chunks=3)  # fmt: skip
    discovery = await pipeline.loader.discover()
    report = await pipeline.service.ingest(discovery.locations)

    assert [o.location for o in report.outcomes] == [
        "guide.md",
        "notes.txt",
        "report.pdf",
        "spec.docx",
    ]
    assert all(o.disposition is Disposition.INDEXED for o in report.outcomes)
    assert all(o.status is ProcessingStatus.INDEXED for o in report.outcomes)
    pdf = next(o for o in report.outcomes if o.location == "report.pdf")
    assert pdf.media_type == "application/pdf"
    assert [(c.page_start, c.page_end) for c in pdf.chunk_previews] == [(1, 2)]
    docx = next(o for o in report.outcomes if o.location == "spec.docx")
    assert docx.chunk_previews[0].section == ("Spec",)

    results = await pipeline.retriever.retrieve(RetrievalQuery(text="page two citations", top_k=1))
    assert results[0].chunk.source_uri == "file:///report.pdf"
    response = await pipeline.generator.generate(GenerationRequest(query="q", contexts=results))
    assert response.simulated is True
    assert (response.citations[0].page_start, response.citations[0].page_end) == (1, 2)
    assert response.citations[0].source_uri == "file:///report.pdf"


async def test_raw_bytes_hash_and_canonical_hash_are_distinct_and_reported(root: Path) -> None:
    raw_bytes = b"Line one\r\nLine two\r\n"
    (root / "crlf.txt").write_bytes(raw_bytes)
    (root / "lf.txt").write_bytes(b"Line one\nLine two\n")
    report = await make_service(root).ingest(["crlf.txt", "lf.txt"])
    crlf, lf = report.outcomes
    assert crlf.source_hash != lf.source_hash  # different bytes
    assert crlf.content_hash == lf.content_hash  # same canonical text
    assert crlf.source_hash != crlf.content_hash
    assert crlf.source_bytes == len(raw_bytes)
    assert lf.duplicate_of == "file:///crlf.txt"
    assert lf.duplicate_match is DuplicateMatch.IDENTICAL_TEXT
    assert crlf.document_id != lf.document_id  # distinct provenance, distinct identity


async def test_repeated_ingestion_is_idempotent_and_skips_embedding(root: Path) -> None:
    (root / "a.txt").write_text("Alpha document body.")
    (root / "b.md").write_text("# B\n\nBravo document body.")
    embedder, store = CountingEmbedder(), InMemoryVectorStore()
    service = make_service(root, embedder=embedder, store=store)
    first = await service.ingest(["a.txt", "b.md"])
    calls, count = embedder.calls, await store.count()
    second = await service.ingest(["a.txt", "b.md"])

    assert [o.disposition for o in first.outcomes] == [Disposition.INDEXED] * 2
    assert [o.disposition for o in second.outcomes] == [Disposition.UNCHANGED] * 2
    assert [o.document_id for o in first.outcomes] == [o.document_id for o in second.outcomes]
    assert embedder.calls == calls  # nothing was re-embedded
    assert await store.count() == count
    assert second.outcomes[0].chunk_count == first.outcomes[0].chunk_count


async def test_revision_replaces_old_version_and_leaves_no_stale_entries(root: Path) -> None:
    path = root / "doc.txt"
    path.write_text("Original statement about zebras and stripes.")
    store = InMemoryVectorStore()
    service = make_service(root, store=store)
    (v1,) = (await service.ingest(["doc.txt"])).outcomes
    path.write_text("Revised statement about quokkas and smiles.")
    (v2,) = (await service.ingest(["doc.txt"])).outcomes

    assert v2.disposition is Disposition.UPDATED
    assert v2.document_id != v1.document_id  # content change => intentional identity change
    assert v2.previous_document_id == v1.document_id
    assert v2.source_uri == v1.source_uri  # provenance (the URI) is stable
    assert await store.count() == v2.chunk_count
    embedder = HashingEmbeddingProvider(dimensions=64)
    (query,) = await embedder.embed(["zebras stripes"])
    hits = await store.search(query, RetrievalQuery(text="zebras", min_score=0.01))
    assert hits == ()  # the old text is gone from the index
    assert service.registry.get(v1.source_uri or "") is not None
    assert len(service.registry) == 1


async def test_pipeline_configuration_change_reindexes_without_stale_chunks(root: Path) -> None:
    (root / "a.txt").write_text("word " * 120)
    store, registry = InMemoryVectorStore(), IngestionRegistry()
    coarse = make_service(
        root,
        store=store,
        registry=registry,
        chunker=FixedSizeChunker(chunk_size=300, overlap=0),
        fingerprint="c300",
    )
    fine = make_service(
        root,
        store=store,
        registry=registry,
        chunker=FixedSizeChunker(chunk_size=100, overlap=0),
        fingerprint="c100",
    )
    (first,) = (await coarse.ingest(["a.txt"])).outcomes
    (second,) = (await fine.ingest(["a.txt"])).outcomes
    assert second.disposition is Disposition.UPDATED
    assert second.document_id == first.document_id  # same text, same identity
    assert second.previous_document_id is None
    assert await store.count() == second.chunk_count > first.chunk_count


async def test_exact_duplicates_are_flagged_but_both_sources_stay_indexed(root: Path) -> None:
    (root / "a.txt").write_text("Shared content about glaciers.")
    (root / "copy_of_a.txt").write_text("Shared content about glaciers.")
    (root / "other.txt").write_text("Different content about deserts.")
    store = InMemoryVectorStore()
    report = await make_service(root, store=store).ingest(["a.txt", "copy_of_a.txt", "other.txt"])
    a, copy, other = report.outcomes
    assert a.duplicate_of is None
    assert (copy.duplicate_of, copy.duplicate_match) == (
        "file:///a.txt",
        DuplicateMatch.IDENTICAL_BYTES,
    )
    assert other.duplicate_of is None
    assert copy.document_id != a.document_id  # distinct provenance is preserved
    assert report.duplicates == 1
    assert await store.count() == 3  # nothing was discarded
    assert report.summary()["duplicates"] == 1


async def test_duplicate_attribution_is_deterministic_under_reversed_completion_order(
    root: Path,
) -> None:
    (root / "a.txt").write_text("identical body")
    (root / "b.txt").write_text("identical body")

    class SlowFirst(LocalFileLoader):
        async def load(self, location: str) -> RawDocument:
            await asyncio.sleep(0.08 if location == "a.txt" else 0)
            return await super().load(location)

    loader = SlowFirst(root, max_bytes=10_000)
    for _ in range(3):
        report = await make_service(
            root, loader=loader, limits=IngestionLimits(max_concurrency=4)
        ).ingest(["a.txt", "b.txt"])
        assert [o.location for o in report.outcomes] == ["a.txt", "b.txt"]
        assert report.outcomes[0].duplicate_of is None
        assert report.outcomes[1].duplicate_of == "file:///a.txt"


async def test_partial_failures_are_typed_and_leave_only_good_documents_indexed(root: Path) -> None:
    (root / "good.txt").write_text("A perfectly fine document about indexing.")
    (root / "good.pdf").write_bytes(make_pdf([["A fine pdf about indexing."]]))
    (root / "encrypted.pdf").write_bytes(encrypt_pdf(make_pdf([["hidden"]])))
    (root / "broken.pdf").write_bytes(b"%PDF-1.4\n" + b"\x00garbage" * 20)
    (root / "image_only.pdf").write_bytes(make_pdf([[]], image_pages=frozenset({0})))
    (root / "broken.docx").write_bytes(b"PK\x03\x04 truncated")
    (root / "empty.txt").write_bytes(b"")
    (root / "binary.txt").write_bytes(b"abc\x00def")
    (root / "weird.csv").write_text("a,b")
    (root / ".env").write_text("TOKEN=abc")
    (root / "fake.pdf").write_text("this is text, not a pdf")
    (root / "big.txt").write_text("x " * 3000)
    store = InMemoryVectorStore()
    service = make_service(root, store=store, loader=LocalFileLoader(root, max_bytes=5_000))
    names = ["good.txt", "good.pdf", "encrypted.pdf", "broken.pdf", "image_only.pdf", "broken.docx",
             "empty.txt", "binary.txt", "weird.csv", ".env", "fake.pdf", "big.txt", "missing.txt",
             "../outside.txt"]  # fmt: skip
    report = await service.ingest(names)
    found = {o.location: o for o in report.outcomes}
    expected = {
        "encrypted.pdf": ErrorCode.ENCRYPTED,
        "broken.pdf": ErrorCode.CORRUPTED,
        "image_only.pdf": ErrorCode.UNSUPPORTED,
        "broken.docx": ErrorCode.CORRUPTED,
        "empty.txt": ErrorCode.EMPTY,
        "binary.txt": ErrorCode.INVALID_INPUT,
        "weird.csv": ErrorCode.UNSUPPORTED,
        ".env": ErrorCode.ACCESS_DENIED,
        "fake.pdf": ErrorCode.INVALID_INPUT,
        "big.txt": ErrorCode.LIMIT_EXCEEDED,
        "missing.txt": ErrorCode.NOT_FOUND,
        "../outside.txt": ErrorCode.ACCESS_DENIED,
    }
    for name, code in expected.items():
        outcome = found[name]
        assert outcome.disposition is Disposition.FAILED, name
        assert outcome.status is ProcessingStatus.FAILED
        assert outcome.error is not None
        assert outcome.error.code is code, (name, outcome.error)
        assert outcome.chunk_count == 0
    assert found["good.txt"].disposition is Disposition.INDEXED
    assert found["good.pdf"].disposition is Disposition.INDEXED
    assert report.summary()["failed"] == len(expected)
    assert report.summary()["indexed"] == 2
    assert await store.count() == found["good.txt"].chunk_count + found["good.pdf"].chunk_count
    assert len(service.registry) == 2
    assert str(root) not in report.model_dump_json()  # no absolute paths anywhere


async def test_failed_update_keeps_the_previous_version_intact(root: Path) -> None:
    path = root / "report.pdf"
    path.write_bytes(make_pdf([["Version one text about volcanoes."]]))
    store = InMemoryVectorStore()
    service = make_service(root, store=store)
    (v1,) = (await service.ingest(["report.pdf"])).outcomes
    before = await store.count()
    path.write_bytes(b"%PDF-1.4\n" + b"\x01broken" * 30)
    (failed,) = (await service.ingest(["report.pdf"])).outcomes

    assert failed.disposition is Disposition.FAILED
    assert failed.error is not None and failed.error.code is ErrorCode.CORRUPTED
    assert failed.previous_document_id == v1.document_id
    assert await store.count() == before
    assert service.registry.get("file:///report.pdf") is not None
    embedder = HashingEmbeddingProvider(dimensions=64)
    (query,) = await embedder.embed(["volcanoes"])
    assert await store.search(query, RetrievalQuery(text="volcanoes")) != ()


class FailingStore(InMemoryVectorStore):
    """Writes the chunks and then fails, simulating a crash after a partial write."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error
        self.armed = False

    async def upsert(
        self, chunks: Sequence[DocumentChunk], vectors: Sequence[EmbeddingVector]
    ) -> None:
        await super().upsert(chunks, vectors)
        if self.armed:
            raise self.error


@pytest.mark.parametrize(
    ("error", "code", "retryable"),
    [
        (
            PipelineException.of(ErrorCode.PROVIDER_FAILURE, PipelineStage.STORE, "backend down"),
            ErrorCode.PROVIDER_FAILURE,
            False,
        ),
        (RuntimeError("password=hunter2"), ErrorCode.PROVIDER_FAILURE, True),
    ],
)
async def test_store_failure_rolls_back_new_chunks_and_keeps_old_version(
    root: Path, error: Exception, code: ErrorCode, retryable: bool
) -> None:
    path = root / "a.txt"
    path.write_text("First version about lighthouses.")
    store = FailingStore(error)
    service = make_service(root, store=store)
    await service.ingest(["a.txt"])
    before = await store.count()
    path.write_text("Second version about windmills and more words.")
    store.armed = True
    (outcome,) = (await service.ingest(["a.txt"])).outcomes

    assert outcome.disposition is Disposition.FAILED
    assert outcome.error is not None
    assert (outcome.error.code, outcome.error.retryable) == (
        code,
        retryable or outcome.error.retryable,
    )
    assert outcome.error.stage is PipelineStage.STORE
    assert "hunter2" not in outcome.model_dump_json()
    assert await store.count() == before  # the half-written new chunks were removed
    assert (
        next(iter(service.registry._entries.values())).document_id == outcome.previous_document_id
    )


async def test_store_failure_on_first_ingest_leaves_nothing_behind(root: Path) -> None:
    (root / "a.txt").write_text("Some text.")
    store = FailingStore(RuntimeError("boom"))
    store.armed = True
    service = make_service(root, store=store)
    (outcome,) = (await service.ingest(["a.txt"])).outcomes
    assert outcome.disposition is Disposition.FAILED
    assert await store.count() == 0
    assert len(service.registry) == 0


class GatedStore(InMemoryVectorStore):
    """When ``block`` is set, writes then waits so a test can cancel mid-write."""

    def __init__(self) -> None:
        super().__init__()
        self.block = True
        self.written = asyncio.Event()

    async def upsert(
        self, chunks: Sequence[DocumentChunk], vectors: Sequence[EmbeddingVector]
    ) -> None:
        await super().upsert(chunks, vectors)
        if self.block:
            self.written.set()
            await asyncio.sleep(30)


async def test_cancellation_mid_write_rolls_back_and_preserves_previous_state(root: Path) -> None:
    (root / "a.txt").write_text("Stable first version of the text.")
    store = GatedStore()
    service = make_service(root, store=store)
    task = asyncio.create_task(service.ingest(["a.txt"]))
    await asyncio.wait_for(store.written.wait(), 5)
    assert await store.count() > 0
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await store.count() == 0
    assert len(service.registry) == 0


async def test_cancellation_during_revision_keeps_the_old_version(root: Path) -> None:
    path = root / "a.txt"
    path.write_text("Original text for the index.")
    store = GatedStore()
    store.block = False
    service = make_service(root, store=store)
    (v1,) = (await service.ingest(["a.txt"])).outcomes
    before = await store.count()
    path.write_text("Changed text for the index, now noticeably longer than before.")
    store.block = True
    task = asyncio.create_task(service.ingest(["a.txt"]))
    await asyncio.wait_for(store.written.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await store.count() == before
    entry = service.registry.get("file:///a.txt")
    assert entry is not None and entry.document_id == v1.document_id


async def test_document_deadline_produces_a_retryable_timeout_for_that_document_only(
    root: Path,
) -> None:
    (root / "slow.txt").write_text("this one is slow")
    (root / "fast.txt").write_text("this one is fast")

    class SlowParser(PlainTextParser):
        def parse(self, raw: RawDocument) -> Document:
            if raw.source.uri.endswith("slow.txt"):
                time.sleep(0.4)
            return super().parse(raw)

    service = make_service(root, parser=SlowParser(),
                           limits=IngestionLimits(document_timeout_seconds=0.1))  # fmt: skip
    started = time.monotonic()
    report = await service.ingest(["slow.txt", "fast.txt"])
    assert time.monotonic() - started < 0.35  # the event loop was never blocked by the parser
    slow, fast = report.outcomes
    assert slow.error is not None
    assert (slow.error.code, slow.error.retryable) == (ErrorCode.TIMEOUT, True)
    assert fast.disposition is Disposition.INDEXED
    assert len(service.registry) == 1
    await asyncio.sleep(0.4)  # let the abandoned worker thread finish before the loop closes


async def test_concurrency_is_bounded(root: Path) -> None:
    for i in range(8):
        (root / f"f{i}.txt").write_text(f"document number {i} with words")
    state = {"now": 0, "peak": 0}

    class Tracking(LocalFileLoader):
        async def load(self, location: str) -> RawDocument:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
            try:
                await asyncio.sleep(0.02)
                return await super().load(location)
            finally:
                state["now"] -= 1

    service = make_service(root, loader=Tracking(root, max_bytes=10_000),
                           limits=IngestionLimits(max_concurrency=3))  # fmt: skip
    report = await service.ingest([f"f{i}.txt" for i in range(8)])
    assert state["peak"] == 3
    assert [o.location for o in report.outcomes] == [f"f{i}.txt" for i in range(8)]  # input order


async def test_batch_limit_duplicate_locations_and_invalid_locations(root: Path) -> None:
    (root / "a.txt").write_text("alpha text")
    service = make_service(root, limits=IngestionLimits(max_batch_size=4))
    with pytest.raises(PipelineException) as info:
        await service.ingest(["a.txt"] * 5)
    assert info.value.error.code is ErrorCode.LIMIT_EXCEEDED

    service = make_service(root, limits=IngestionLimits(max_batch_size=5))
    report = await service.ingest(["a.txt", "a.txt", "", "x" * 3000, "bad\x00name"])
    assert [o.location for o in report.outcomes][:1] == ["a.txt"]
    assert len(report.outcomes) == 4  # the repeated "a.txt" collapsed
    invalid = report.outcomes[1:]
    assert all(o.disposition is Disposition.FAILED for o in invalid)
    assert all(o.error is not None and o.error.code is ErrorCode.INVALID_INPUT for o in invalid)
    assert all(len(o.location) <= 80 for o in invalid)


async def test_unexpected_collaborator_errors_become_typed_failures_without_leaking(
    root: Path,
) -> None:
    (root / "a.txt").write_text("alpha text")
    (root / "b.txt").write_text("bravo text")

    class Exploding(HashingEmbeddingProvider):
        async def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
            if "alpha" in texts[0]:
                raise RuntimeError("api_key=sk-very-secret")
            return await super().embed(texts)

    service = make_service(root, embedder=Exploding(dimensions=64))
    report = await service.ingest(["a.txt", "b.txt"])
    a, b = report.outcomes
    assert a.error is not None
    assert (a.error.code, a.error.stage) == (ErrorCode.INTERNAL, PipelineStage.PIPELINE)
    assert a.error.message == "unexpected RuntimeError during ingestion"
    assert "sk-very-secret" not in report.model_dump_json()
    assert b.disposition is Disposition.INDEXED


async def test_wrong_vector_count_is_a_provider_failure(root: Path) -> None:
    (root / "a.txt").write_text("alpha text")

    class Short(HashingEmbeddingProvider):
        async def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
            return (await super().embed(texts))[:-1]

    (outcome,) = (
        await make_service(root, embedder=Short(dimensions=64)).ingest(["a.txt"])
    ).outcomes
    assert outcome.error is not None and outcome.error.code is ErrorCode.PROVIDER_FAILURE
    assert outcome.status is ProcessingStatus.FAILED


async def test_text_without_word_characters_is_reported_not_silently_dropped(root: Path) -> None:
    (root / "punct.txt").write_text("?!... ---")
    (root / "mixed.md").write_text("Real words in this part.\n\n---\n\nMore real words here.")
    service = make_service(root, chunker=ParagraphChunker(max_chars=25))
    punct, mixed = (await service.ingest(["punct.txt", "mixed.md"])).outcomes
    assert punct.error is not None
    assert (punct.error.code, punct.error.stage) == (ErrorCode.EMPTY, PipelineStage.CHUNK)
    assert mixed.disposition is Disposition.INDEXED
    assert mixed.chunks_not_indexed == 1
    assert mixed.chunk_count == 2


async def test_embedding_runs_in_bounded_batches(root: Path) -> None:
    (root / "a.txt").write_text("\n\n".join(f"paragraph {i} text" for i in range(10)))
    embedder = CountingEmbedder()
    service = make_service(root, embedder=embedder, chunker=ParagraphChunker(max_chars=20),
                           limits=IngestionLimits(embedding_batch_size=4))  # fmt: skip
    (outcome,) = (await service.ingest(["a.txt"])).outcomes
    assert outcome.chunk_count == 10
    assert embedder.calls == 3  # 4 + 4 + 2


async def test_remove_deletes_chunks_and_registry_entry(root: Path) -> None:
    (root / "a.txt").write_text("alpha text")
    (root / "b.txt").write_text("bravo text")
    store = InMemoryVectorStore()
    service = make_service(root, store=store)
    await service.ingest(["a.txt", "b.txt"])
    assert await service.remove("file:///a.txt") is True
    assert await service.remove("file:///a.txt") is False
    assert await store.count() == 1
    (again,) = (await service.ingest(["a.txt"])).outcomes
    assert again.disposition is Disposition.INDEXED


async def test_stale_unchanged_peek_falls_back_to_full_indexing(root: Path) -> None:
    (root / "a.txt").write_text("alpha text for the index")
    store = InMemoryVectorStore()
    service = make_service(root, store=store)
    await service.ingest(["a.txt"])
    raw = await LocalFileLoader(root, max_bytes=10_000).load("a.txt")
    document = PlainTextParser().parse(raw)
    record = ProcessingRecord(source_uri=document.source.uri)
    record = record.advance(ProcessingStatus.LOADED).advance(ProcessingStatus.PARSED)
    prepared = _Prepared(location="a.txt", record=record, source_bytes=len(raw.data),
                         document=document, peeked_unchanged=True)  # fmt: skip
    await service.remove(document.source.uri)  # the index changed after the "unchanged" peek
    outcome = await service._commit(prepared)
    assert outcome.disposition is Disposition.INDEXED
    assert await store.count() == outcome.chunk_count > 0


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unavailable")
async def test_symlink_and_traversal_attempts_are_failures_not_reads(
    root: Path, tmp_path: Path
) -> None:
    (tmp_path / "secret.txt").write_text("outside secret")
    (root / "ok.txt").write_text("fine content")
    (root / "link.txt").symlink_to(tmp_path / "secret.txt")
    report = await make_service(root).ingest(["ok.txt", "link.txt", "../secret.txt"])
    assert [o.disposition for o in report.outcomes] == [
        Disposition.INDEXED,
        Disposition.FAILED,
        Disposition.FAILED,
    ]
    assert all(
        o.error is not None and o.error.code is ErrorCode.ACCESS_DENIED for o in report.outcomes[1:]
    )
    assert "outside secret" not in report.model_dump_json()
    assert str(tmp_path) not in report.model_dump_json()


async def test_logs_never_contain_document_text_or_absolute_paths(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (root / "a.txt").write_text("highly confidential sentence about project nightingale")
    (root / "bad.pdf").write_bytes(b"%PDF-1.4 broken")
    caplog.set_level(logging.DEBUG)
    await make_service(root).ingest(["a.txt", "bad.pdf"])
    assert caplog.records
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "nightingale" not in logged
    assert str(root) not in logged


async def test_report_json_round_trips_and_is_bounded_without_previews(root: Path) -> None:
    (root / "a.txt").write_text("alpha text " * 50)
    report = await make_service(root).ingest(["a.txt"])
    payload = json.loads(report.model_dump_json())
    assert payload["normalization_version"] == "1"
    assert payload["outcomes"][0]["chunk_previews"] == []
    assert (
        "alpha text" not in report.model_dump_json()
    )  # no document text unless previews requested
    assert IngestionReport.model_validate(payload) == report


def test_limits_and_registry_validation() -> None:
    with pytest.raises(ValueError, match="positive"):
        IngestionLimits(max_concurrency=0)
    with pytest.raises(ValueError, match="positive"):
        IngestionLimits(document_timeout_seconds=0)
    with pytest.raises(ValueError, match="positive"):
        IngestionLimits(preview_chunks=-1)
    registry = IngestionRegistry()
    assert registry.find_duplicate("x", source_hash=None, content_hash="a" * 64) is None
    assert registry.remove("nope") is None
    assert registry.is_current("nope", "doc_" + "0" * 32, "f") is False


async def test_an_outcome_without_a_parsed_document_is_an_internal_error_not_an_assert(
    tmp_path: Path,
) -> None:
    """Replaces an ``assert`` that would vanish under ``python -O``."""
    from rag_pipeline.domain import ErrorCode, PipelineException, ProcessingRecord  # noqa: PLC0415
    from rag_pipeline.ingestion.report import Disposition  # noqa: PLC0415
    from rag_pipeline.ingestion.service import _Prepared  # noqa: PLC0415

    service = make_service(tmp_path)
    prepared = _Prepared(location="x", record=ProcessingRecord(source_uri="x"))
    with pytest.raises(PipelineException) as info:
        service._outcome(prepared, Disposition.INDEXED, previous=None, chunk_count=0)
    assert info.value.error.code is ErrorCode.INTERNAL
