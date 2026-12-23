"""``rag-pipeline-eval``: compare lexical, vector and hybrid retrieval on the synthetic dataset."""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_pipeline.chunking import ParagraphChunker
from rag_pipeline.domain import ErrorCode, PipelineException, PipelineStage
from rag_pipeline.embeddings import EmbeddingProvider, HashingEmbeddingProvider
from rag_pipeline.evaluation import (
    AbstentionDataset,
    AbstentionReport,
    EvalDataset,
    EvalSuite,
    EvalThresholds,
    EvaluationReport,
    SuiteReport,
    abstention_dataset,
    default_dataset,
    evaluate_abstention,
    evaluate_modes,
    evaluate_suite,
    independent_suite,
)
from rag_pipeline.evaluation.dataset import EvalDocument
from rag_pipeline.evaluation.independent import THRESHOLDS as INDEPENDENT_THRESHOLDS
from rag_pipeline.generation import ExtractiveGenerationProvider
from rag_pipeline.infrastructure.config import Settings, load_settings
from rag_pipeline.infrastructure.wiring import (
    build_evidence_policy,
    build_rag_pipeline,
    build_retriever,
    open_store,
)
from rag_pipeline.ingestion import IngestionLimits, IngestionService, InMemoryDocumentLoader
from rag_pipeline.processing import PlainTextParser
from rag_pipeline.storage import DocumentIndex, VectorStore

_EXIT_FAILURES = 2
MODES = ("lexical", "vector", "hybrid")


async def _index_corpus(
    settings: Settings,
    documents: Sequence[EvalDocument],
    store: VectorStore,
    embedder: EmbeddingProvider,
) -> int:
    """Ingest ``documents`` (as ``memory://<name>``) and return the number of chunks indexed."""
    service = IngestionService(
        loader=InMemoryDocumentLoader({d.name: d.text for d in documents}, max_bytes=100_000),
        parser=PlainTextParser(),
        chunker=ParagraphChunker(max_chars=140, overlap_chars=0),
        embedder=embedder,
        store=store,
        limits=IngestionLimits(max_concurrency=settings.max_concurrency),
        chunker_fingerprint="eval-paragraph-140",
    )
    ingested = await service.ingest([d.name for d in documents])
    failed = [o.location for o in ingested.outcomes if o.error is not None]
    if failed:
        msg = f"evaluation corpus failed to index: {failed}"
        raise PipelineException.of(ErrorCode.INTERNAL, PipelineStage.EVALUATE, msg)
    return ingested.total_chunks


async def _cleanup(store: VectorStore, documents: Sequence[EvalDocument]) -> None:
    if isinstance(store, DocumentIndex):
        for document in documents:
            await store.delete_source(f"memory://{document.name}")


async def run_evaluation(
    settings: Settings,
    *,
    dataset: EvalDataset | None = None,
    store: VectorStore | None = None,
    embedder: EmbeddingProvider | None = None,
    min_score: float = 0.1,
    k_values: Sequence[int] = (1, 3, 5),
    cleanup: bool = True,
) -> EvaluationReport:
    """Index the dataset into ``store`` (in-memory by default) and compare the three modes.

    ``min_score`` is the cosine threshold applied to vector retrieval (and therefore to the
    vector leg of hybrid); lexical retrieval never returns chunks without a shared term.
    When a persistent store is supplied, the evaluation sources are removed afterwards.
    """
    dataset = dataset or default_dataset()
    embedder = embedder or HashingEmbeddingProvider(dimensions=settings.embedding_dimensions)
    owned_store = store is None
    store = store if store is not None else await open_store(settings, embedder)
    try:
        chunks = await _index_corpus(settings, dataset.documents, store, embedder)
        retrievers = {mode: build_retriever(settings, embedder, store, mode=mode) for mode in MODES}
        return await evaluate_modes(
            dataset, retrievers, chunks_indexed=chunks, k_values=k_values, min_score=min_score
        )
    finally:
        if cleanup:
            await _cleanup(store, dataset.documents)
        close = getattr(store, "close", None) if owned_store else None
        if close is not None:
            await close()


async def run_abstention(
    settings: Settings,
    *,
    dataset: AbstentionDataset | None = None,
    store: VectorStore | None = None,
    embedder: EmbeddingProvider | None = None,
    cleanup: bool = True,
) -> AbstentionReport:
    """Evaluate evidence acceptance (answer vs abstain) with the policy built from ``settings``."""
    dataset = dataset or abstention_dataset()
    embedder = embedder or HashingEmbeddingProvider(dimensions=settings.embedding_dimensions)
    owned_store = store is None
    store = store if store is not None else await open_store(settings, embedder)
    try:
        await _index_corpus(settings, dataset.documents, store, embedder)
        retrievers = {mode: build_retriever(settings, embedder, store, mode=mode) for mode in MODES}
        return await evaluate_abstention(
            dataset, retrievers, policy=build_evidence_policy(settings, embedder)
        )
    finally:
        if cleanup:
            await _cleanup(store, dataset.documents)
        close = getattr(store, "close", None) if owned_store else None
        if close is not None:
            await close()


async def run_suite(
    settings: Settings,
    suite: EvalSuite,
    *,
    thresholds: EvalThresholds | None = None,
    store: VectorStore | None = None,
    embedder: EmbeddingProvider | None = None,
    cleanup: bool = True,
) -> SuiteReport:
    """Run ``suite`` end to end with the **simulated** extractive generator."""
    embedder = embedder or HashingEmbeddingProvider(dimensions=settings.embedding_dimensions)
    owned_store = store is None
    store = store if store is not None else await open_store(settings, embedder)
    generator = ExtractiveGenerationProvider()
    try:
        await _index_corpus(settings, suite.documents, store, embedder)
        retrievers = {m: build_retriever(settings, embedder, store, mode=m) for m in MODES}
        pipelines = {
            m: build_rag_pipeline(settings, embedder, store, generator, mode=m) for m in MODES
        }
        return await evaluate_suite(
            suite,
            retrievers=retrievers,
            pipelines=pipelines,
            policy=build_evidence_policy(settings, embedder),
            embedding=f"{embedder.model_id} (lexical hashed, offline)",
            generator="extractive (SIMULATED)",
            thresholds=thresholds,
        )
    finally:
        if cleanup:
            await _cleanup(store, suite.documents)
        close = getattr(store, "close", None) if owned_store else None
        if close is not None:
            await close()


def _suite_main(settings: Settings, args: argparse.Namespace) -> int:
    suite = independent_suite()
    result = asyncio.run(run_suite(settings, suite, thresholds=INDEPENDENT_THRESHOLDS))
    if args.json_out:
        args.json_out.write_text(result.to_json(), encoding="utf-8")
    if args.markdown_out:
        args.markdown_out.write_text(result.to_markdown(), encoding="utf-8")
    print(result.to_json() if args.json else result.to_markdown())
    if result.threshold_failures:
        print("threshold failures: " + "; ".join(result.threshold_failures), file=sys.stderr)
        return 2 if args.enforce else 0
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point."""
    parser = argparse.ArgumentParser(
        prog="rag-pipeline-eval",
        description="Compare lexical, vector and hybrid retrieval on the synthetic dataset.",
    )
    parser.add_argument("--store", choices=["memory", "postgres"], default=None)
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument(
        "--abstention", action="store_true", help="evaluate answer-vs-abstain evidence gating"
    )
    parser.add_argument(
        "--suite",
        choices=["independent"],
        help="run the versioned end-to-end RAG suite (retrieval, grounding, abstention)",
    )
    parser.add_argument("--json-out", type=Path, help="write the suite report as JSON to this file")
    parser.add_argument("--markdown-out", type=Path, help="write the suite report as Markdown")
    parser.add_argument(
        "--enforce", action="store_true", help="exit 2 if the suite's thresholds are violated"
    )
    parser.add_argument("--min-score", type=float, default=0.1, help="cosine threshold (vector)")
    args = parser.parse_args(argv)
    try:
        overrides = {"store_backend": args.store} if args.store else {}
        settings = load_settings(**overrides)
        if args.suite:
            return _suite_main(settings, args)
        report: EvaluationReport | AbstentionReport = (
            asyncio.run(run_abstention(settings))
            if args.abstention
            else asyncio.run(run_evaluation(settings, min_score=args.min_score))
        )
    except PipelineException as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(report.model_dump_json(indent=2) if args.json else report.render())
    return 0
