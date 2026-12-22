"""Reranking behind a typed protocol, plus a lightweight heuristic implementation."""

import itertools
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from rag_pipeline.domain import (
    RetrievalQuery,
    RetrievalResult,
    ScoreComponent,
    ScoreKind,
)
from rag_pipeline.retrieval.interfaces import Retriever
from rag_pipeline.storage.filters import tokenize

_MAX_POOL = 100


@runtime_checkable
class Reranker(Protocol):
    """Reorders already-retrieved candidates. May be a model-backed implementation later."""

    async def rerank(
        self, query_text: str, results: Sequence[RetrievalResult]
    ) -> list[RetrievalResult]:
        """Return ``results`` reordered (possibly rescored) with ranks starting at 1."""
        ...


class LexicalOverlapReranker:
    """A **heuristic**, non-learned reranker.

    ``score = 0.8 * term_coverage + 0.2 * phrase_bonus`` where ``term_coverage`` is the
    fraction of distinct query terms present in the chunk and ``phrase_bonus`` is 1 if any
    adjacent query word pair occurs adjacently in the chunk. It rewards exact term and
    phrase presence; it knows nothing about meaning. Ties keep the incoming order, then
    ``chunk_id``.
    """

    name = "lexical-overlap-reranker"

    async def rerank(
        self, query_text: str, results: Sequence[RetrievalResult]
    ) -> list[RetrievalResult]:
        """Rescore and reorder ``results``."""
        terms = tokenize(query_text)
        unique = set(terms)
        bigrams = set(itertools.pairwise(terms))
        scored: list[tuple[float, RetrievalResult]] = []
        for result in results:
            tokens = tokenize(result.chunk.text)
            coverage = len(unique & set(tokens)) / len(unique) if unique else 0.0
            phrase = 1.0 if bigrams & set(itertools.pairwise(tokens)) else 0.0
            scored.append((0.8 * coverage + 0.2 * phrase, result))
        order = {id(result): index for index, result in enumerate(results)}
        scored.sort(key=lambda item: (-item[0], order[id(item[1])], item[1].chunk.chunk_id))
        return [
            RetrievalResult(
                chunk=result.chunk,
                score=score,
                rank=rank,
                retriever=self.name,
                score_kind=ScoreKind.RERANKED,
                components=(
                    ScoreComponent(
                        retriever=result.retriever,
                        rank=result.rank,
                        score=result.score,
                        score_kind=result.score_kind,
                    ),
                ),
                also_found_in=result.also_found_in,
            )
            for rank, (score, result) in enumerate(scored, start=1)
        ]


class RerankingRetriever:
    """Retrieves a wider candidate pool from ``base`` and reranks it down to ``top_k``."""

    def __init__(
        self, base: Retriever, reranker: Reranker, *, candidate_multiplier: int = 3
    ) -> None:
        if candidate_multiplier < 1:
            msg = "candidate_multiplier must be at least 1"
            raise ValueError(msg)
        self._base = base
        self._reranker = reranker
        self._multiplier = candidate_multiplier

    async def retrieve(self, query: RetrievalQuery) -> tuple[RetrievalResult, ...]:
        """Return the reranked top ``query.top_k``."""
        pool = max(query.top_k, min(_MAX_POOL, query.top_k * self._multiplier))
        candidates = await self._base.retrieve(query.model_copy(update={"top_k": pool}))
        reranked = await self._reranker.rerank(query.text, candidates)
        return tuple(reranked[: query.top_k])
