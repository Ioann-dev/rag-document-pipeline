"""Deterministic retrieval-quality metrics (hit rate and mean reciprocal rank)."""

from collections.abc import Sequence
from typing import Annotated

from pydantic import Field

from rag_pipeline.domain import ErrorCode, PipelineException, PipelineStage, RetrievalQuery
from rag_pipeline.domain.primitives import DomainModel, NonBlankText
from rag_pipeline.retrieval import Retriever


class RetrievalCase(DomainModel):
    """A query and the source URIs that count as correct answers."""

    query: NonBlankText
    relevant_source_uris: Annotated[frozenset[str], Field(min_length=1)]


class RetrievalEvaluation(DomainModel):
    """Aggregate metrics over a set of cases."""

    cases: Annotated[int, Field(ge=1)]
    hit_rate: Annotated[float, Field(ge=0.0, le=1.0)]
    mean_reciprocal_rank: Annotated[float, Field(ge=0.0, le=1.0)]


async def evaluate_retrieval(
    retriever: Retriever, cases: Sequence[RetrievalCase], *, top_k: int = 5
) -> RetrievalEvaluation:
    """Run ``cases`` through ``retriever`` and score where the first relevant source ranks."""
    if not cases:
        raise PipelineException.of(
            ErrorCode.INVALID_INPUT, PipelineStage.EVALUATE, "at least one case is required"
        )
    hits = 0
    reciprocal_ranks = 0.0
    for case in cases:
        results = await retriever.retrieve(RetrievalQuery(text=case.query, top_k=top_k))
        for result in results:
            if result.chunk.source_uri in case.relevant_source_uris:
                hits += 1
                reciprocal_ranks += 1.0 / result.rank
                break
    return RetrievalEvaluation(
        cases=len(cases),
        hit_rate=hits / len(cases),
        mean_reciprocal_rank=reciprocal_ranks / len(cases),
    )
