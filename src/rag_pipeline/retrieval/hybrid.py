"""Hybrid retrieval by weighted Reciprocal Rank Fusion (RRF)."""

import math
from dataclasses import dataclass

from rag_pipeline.domain import (
    DocumentChunk,
    PipelineException,
    PipelineStage,
    RetrievalQuery,
    RetrievalResult,
    ScoreComponent,
    ScoreKind,
)
from rag_pipeline.execution import gather_bounded
from rag_pipeline.retrieval.interfaces import Retriever

_MAX_POOL = 100  # RetrievalQuery.top_k is bounded at 100


@dataclass(frozen=True, slots=True)
class WeightedRetriever:
    """A named member of a hybrid retriever with a fusion weight."""

    name: str
    retriever: Retriever
    weight: float = 1.0


class HybridRetriever:
    """Fuses the rankings of its members with ``score = sum(weight / (rrf_k + rank))``.

    RRF uses only *ranks*, so members with incomparable score scales (cosine vs BM25) can
    be combined. A chunk missing from a member's candidate pool simply contributes nothing
    from that member. Each member is asked for ``min(100, top_k * candidate_multiplier)``
    candidates; filters are applied inside the members, before ranking. Ties break on
    ``chunk_id``, so output is fully deterministic. Fused scores are small positive numbers
    (at most ``sum(weights) / (rrf_k + 1)``) and mean nothing outside this ranking.
    """

    name = "hybrid"

    def __init__(
        self,
        members: list[WeightedRetriever],
        *,
        rrf_k: int = 60,
        candidate_multiplier: int = 4,
    ) -> None:
        if not members:
            msg = "at least one member retriever is required"
            raise ValueError(msg)
        names = [member.name for member in members]
        if len(set(names)) != len(names):
            msg = "member names must be unique"
            raise ValueError(msg)
        if any(not math.isfinite(m.weight) or m.weight <= 0 for m in members):
            msg = "weights must be finite and positive"
            raise ValueError(msg)
        if rrf_k < 1 or candidate_multiplier < 1:
            msg = "rrf_k and candidate_multiplier must be at least 1"
            raise ValueError(msg)
        for member in members:
            ScoreComponent(retriever=member.name, rank=1, score=0.0, score_kind=ScoreKind.COSINE)
        self._members = list(members)
        self._rrf_k = rrf_k
        self._multiplier = candidate_multiplier

    async def retrieve(self, query: RetrievalQuery) -> tuple[RetrievalResult, ...]:
        """Return up to ``query.top_k`` fused results."""
        pool = min(_MAX_POOL, query.top_k * self._multiplier)
        sub_query = query.model_copy(update={"top_k": max(pool, query.top_k)})
        try:
            rankings = await gather_bounded(
                [lambda m=member: m.retriever.retrieve(sub_query) for member in self._members],
                limit=len(self._members),
            )
        except PipelineException as exc:
            raise PipelineException.of(
                exc.error.code,
                PipelineStage.RETRIEVE,
                f"hybrid member failed: {exc.error.message}",
                retryable=exc.error.retryable,
            ) from exc
        fused: dict[str, float] = {}
        chunks: dict[str, DocumentChunk] = {}
        parts: dict[str, list[ScoreComponent]] = {}
        for member, results in zip(self._members, rankings, strict=True):
            for result in results:
                chunk_id = result.chunk.chunk_id
                fused[chunk_id] = fused.get(chunk_id, 0.0) + member.weight / (
                    self._rrf_k + result.rank
                )
                chunks[chunk_id] = result.chunk
                parts.setdefault(chunk_id, []).append(
                    ScoreComponent(
                        retriever=member.name,
                        rank=result.rank,
                        score=result.score,
                        score_kind=result.score_kind,
                    )
                )
        ordered = sorted(fused, key=lambda cid: (-fused[cid], cid))[: query.top_k]
        return tuple(
            RetrievalResult(
                chunk=chunks[cid],
                score=fused[cid],
                rank=rank,
                retriever=self.name,
                score_kind=ScoreKind.FUSED,
                components=tuple(parts[cid]),
            )
            for rank, cid in enumerate(ordered, start=1)
        )
