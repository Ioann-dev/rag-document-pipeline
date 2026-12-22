"""End-to-end behaviour of the offline pipeline, wired exactly as the demo wires it."""

import os
from pathlib import Path

import pytest

from rag_pipeline.chunking import TextChunker
from rag_pipeline.domain import (
    Document,
    DocumentChunk,
    ErrorCode,
    GenerationRequest,
    PipelineException,
    PipelineStage,
    ProcessingStatus,
    RetrievalQuery,
)
from rag_pipeline.infrastructure import Settings, build_offline_components, demo, ingest_locations
from rag_pipeline.infrastructure.demo import SAMPLE_CORPUS, main, run_demo


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in [k for k in os.environ if k.startswith("RAG_")]:
        monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)


def settings(**overrides: int) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


async def test_demo_indexes_retrieves_cites_and_evaluates() -> None:
    report = await run_demo(settings())
    assert all(r.status is ProcessingStatus.INDEXED for r in report.records)
    assert report.chunk_count == len(SAMPLE_CORPUS)
    assert report.results[0].chunk.source_uri == "memory://chunking.txt"
    assert report.response.simulated is True
    assert report.response.citations[0].source_uri == "memory://chunking.txt"
    assert report.evaluation.hit_rate == 1.0
    assert report.evaluation.mean_reciprocal_rank == 1.0


async def test_demo_is_fully_deterministic() -> None:
    first, second = await run_demo(settings()), await run_demo(settings())
    assert first.render() == second.render()
    assert [r.chunk.chunk_id for r in first.results] == [r.chunk.chunk_id for r in second.results]


async def test_small_chunks_produce_multiple_chunks_with_exact_citation_spans() -> None:
    cfg = settings(chunk_size=80, chunk_overlap=10)
    components = build_offline_components(cfg, SAMPLE_CORPUS)
    await ingest_locations(components, cfg, list(SAMPLE_CORPUS))
    assert await components.store.count() > len(SAMPLE_CORPUS)

    results = await components.retriever.retrieve(RetrievalQuery(text="cosine similarity", top_k=3))
    response = await components.generator.generate(GenerationRequest(query="q", contexts=results))
    for result, citation in zip(results, response.citations, strict=True):
        raw = await components.loader.load(citation.source_uri.removeprefix("memory://"))
        content = raw.data.decode()
        assert content[citation.start_char : citation.end_char] == result.chunk.text
        assert citation.chunk_id == result.chunk.chunk_id


async def test_reingesting_identical_corpus_is_idempotent() -> None:
    cfg = settings()
    components = build_offline_components(cfg, SAMPLE_CORPUS)
    await ingest_locations(components, cfg, list(SAMPLE_CORPUS))
    before = await components.store.count()
    await ingest_locations(components, cfg, list(SAMPLE_CORPUS))
    assert await components.store.count() == before


async def test_failures_are_recorded_per_source_without_aborting_others() -> None:
    corpus: dict[str, str | bytes] = {
        "good.txt": "a perfectly fine document about retrieval",
        "big.txt": "x " * 600,  # 1200 bytes
        "binary.txt": b"\xff\xfe\xfd",
        "punct.txt": "?!...",
        "blank.txt": "   ",
    }
    cfg = settings(max_document_bytes=1_024)
    components = build_offline_components(cfg, corpus)
    records = await ingest_locations(components, cfg, [*corpus, "missing.txt"])
    by_uri = {r.source_uri: r for r in records}

    assert by_uri["memory://good.txt"].status is ProcessingStatus.INDEXED
    expected = {
        "memory://big.txt": (ErrorCode.LIMIT_EXCEEDED, PipelineStage.LOAD),
        "memory://binary.txt": (ErrorCode.INVALID_INPUT, PipelineStage.PARSE),
        "memory://punct.txt": (ErrorCode.INVALID_INPUT, PipelineStage.EMBED),
        "memory://blank.txt": (ErrorCode.INVALID_INPUT, PipelineStage.PARSE),
        "memory://missing.txt": (ErrorCode.NOT_FOUND, PipelineStage.LOAD),
    }
    for uri, (code, stage) in expected.items():
        error = by_uri[uri].error
        assert by_uri[uri].status is ProcessingStatus.FAILED
        assert error is not None
        assert (error.code, error.stage) == (code, stage)
    assert await components.store.count() == 1  # failed sources left nothing behind


async def test_chunker_producing_nothing_is_a_recorded_failure() -> None:
    class EmptyChunker:
        def chunk(self, document: Document) -> list[DocumentChunk]:
            return []

    cfg = settings()
    base = build_offline_components(cfg, {"a.txt": "some text"})
    components = type(base)(
        loader=base.loader,
        parser=base.parser,
        chunker=EmptyChunker(),
        embedder=base.embedder,
        store=base.store,
        retriever=base.retriever,
        generator=base.generator,
    )
    assert isinstance(components.chunker, TextChunker)
    (record,) = await ingest_locations(components, cfg, ["a.txt"])
    assert record.error is not None
    assert record.error.stage is PipelineStage.CHUNK


async def test_oversized_corpus_respects_embedding_batches_and_concurrency() -> None:
    corpus: dict[str, str | bytes] = {f"d{i}.txt": ("word " * 200) for i in range(6)}
    cfg = settings(chunk_size=64, chunk_overlap=0, embedding_batch_size=2, max_concurrency=2)
    components = build_offline_components(cfg, corpus)
    records = await ingest_locations(components, cfg, list(corpus))
    assert all(r.status is ProcessingStatus.INDEXED for r in records)
    assert [r.source_uri for r in records] == [f"memory://d{i}.txt" for i in range(6)]


async def test_demo_times_out_with_retryable_error() -> None:
    with pytest.raises(PipelineException) as info:
        await run_demo(Settings(_env_file=None, operation_timeout_seconds=1e-9))
    assert info.value.error.code is ErrorCode.TIMEOUT
    assert info.value.error.retryable is True


async def test_demo_surfaces_ingestion_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(demo, "SAMPLE_CORPUS", {**SAMPLE_CORPUS, "bad.txt": b"\xff"})
    with pytest.raises(PipelineException, match=r"memory://bad\.txt"):
        await demo.run_demo(settings())


def test_cli_prints_labelled_simulated_report(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    out = capsys.readouterr().out
    assert out.startswith("SIMULATED OFFLINE DEMO")
    assert "simulated=True" in out
    assert "[SIMULATED" in out
    assert "hit_rate=1.00" in out


def test_cli_accepts_custom_question(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--question", "Where should credentials live?"]) == 0
    assert "Question: Where should credentials live?" in capsys.readouterr().out


def test_cli_reports_invalid_configuration(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RAG_CHUNK_SIZE", "1")
    assert main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "chunk_size" in captured.err


def test_cli_reports_overlong_question(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--question", "q" * 1_001]) == 1
    assert "limit" in capsys.readouterr().err
