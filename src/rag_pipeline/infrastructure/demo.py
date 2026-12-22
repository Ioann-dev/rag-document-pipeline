"""Offline demonstration. Everything it prints is simulated: no network, keys or real models."""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from rag_pipeline.domain import (
    ErrorCode,
    GenerationRequest,
    GenerationResponse,
    PipelineException,
    PipelineStage,
    ProcessingRecord,
    ProcessingStatus,
    RetrievalQuery,
    RetrievalResult,
)
from rag_pipeline.evaluation import RetrievalCase, RetrievalEvaluation, evaluate_retrieval
from rag_pipeline.infrastructure.config import Settings, load_settings
from rag_pipeline.infrastructure.limits import with_timeout
from rag_pipeline.infrastructure.offline import build_offline_components, ingest_locations

BANNER = (
    "SIMULATED OFFLINE DEMO - no network calls, API keys, databases or language models are used.\n"
    "Embeddings are hashed word counts and the 'answer' is extracted text, not generated text."
)

SAMPLE_CORPUS: dict[str, str] = {
    "chunking.txt": (
        "Chunking splits a document into smaller passages before indexing. "
        "Each chunk keeps character offsets so a citation can point at the exact source span."
    ),
    "retrieval.txt": (
        "Retrieval ranks stored chunks against a query. "
        "Vector search compares embeddings with cosine similarity to find related passages."
    ),
    "security.txt": (
        "Secure defaults matter in document pipelines. Inputs are size limited, "
        "credentials never live in source code and untrusted text is validated."
    ),
}

SAMPLE_CASES: tuple[RetrievalCase, ...] = (
    RetrievalCase(
        query="How do citations point at the exact source span?",
        relevant_source_uris=frozenset({"memory://chunking.txt"}),
    ),
    RetrievalCase(
        query="Which similarity does vector search use?",
        relevant_source_uris=frozenset({"memory://retrieval.txt"}),
    ),
    RetrievalCase(
        query="Where should credentials live?",
        relevant_source_uris=frozenset({"memory://security.txt"}),
    ),
)

DEFAULT_QUESTION = "How do citations point at the exact source span?"


@dataclass(frozen=True, slots=True)
class DemoReport:
    """Everything the demo produced; ``render`` formats it for the terminal."""

    records: tuple[ProcessingRecord, ...]
    chunk_count: int
    question: str
    results: tuple[RetrievalResult, ...]
    response: GenerationResponse
    evaluation: RetrievalEvaluation

    def render(self) -> str:
        """Human-readable report, always prefixed with the simulation banner."""
        lines = [BANNER, "", "Ingestion:"]
        lines += [f"  {r.status.value:<8} {r.source_uri}" for r in self.records]
        lines += [f"  chunks indexed: {self.chunk_count}", "", f"Question: {self.question}"]
        lines.append("Retrieved (rank, score, source, chars):")
        lines += [
            f"  {r.rank}. {r.score:.3f} {r.chunk.source_uri} "
            f"[{r.chunk.start_char}:{r.chunk.end_char}]"
            for r in self.results
        ]
        lines += ["", f"Answer (simulated={self.response.simulated}):", f"  {self.response.text}"]
        lines.append("Citations:")
        lines += [
            f"  [{c.label}] {c.source_uri} [{c.start_char}:{c.end_char}]"
            for c in self.response.citations
        ]
        lines += [
            "",
            "Retrieval evaluation (simulated corpus, tiny sample - not a benchmark):",
            f"  cases={self.evaluation.cases} hit_rate={self.evaluation.hit_rate:.2f} "
            f"mrr={self.evaluation.mean_reciprocal_rank:.2f}",
        ]
        return "\n".join(lines)


async def run_demo(settings: Settings, question: str = DEFAULT_QUESTION) -> DemoReport:
    """Ingest the sample corpus, retrieve, generate and evaluate, all offline."""
    components = build_offline_components(settings, SAMPLE_CORPUS)

    async def pipeline() -> DemoReport:
        records = await ingest_locations(components, settings, list(SAMPLE_CORPUS))
        failed = [r.source_uri for r in records if r.status is not ProcessingStatus.INDEXED]
        if failed:
            raise PipelineException.of(
                ErrorCode.INTERNAL,
                PipelineStage.PIPELINE,
                f"sample ingestion failed for: {', '.join(failed)}",
            )
        results = await components.retriever.retrieve(
            RetrievalQuery(text=question, top_k=settings.default_top_k)
        )
        response = await components.generator.generate(
            GenerationRequest(
                query=question, contexts=results, max_output_tokens=settings.max_output_tokens
            )
        )
        evaluation = await evaluate_retrieval(
            components.retriever, SAMPLE_CASES, top_k=settings.default_top_k
        )
        return DemoReport(
            records=records,
            chunk_count=await components.store.count(),
            question=question,
            results=results,
            response=response,
            evaluation=evaluation,
        )

    return await with_timeout(
        pipeline(), seconds=settings.operation_timeout_seconds, stage=PipelineStage.PIPELINE
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point; returns a process exit code."""
    parser = argparse.ArgumentParser(description="Run the offline, simulated RAG demonstration.")
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="question to ask the corpus")
    args = parser.parse_args(argv)
    try:
        report = asyncio.run(run_demo(load_settings(), args.question))
    except PipelineException as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(report.render())
    return 0
