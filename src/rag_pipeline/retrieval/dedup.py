"""Duplicate-aware retrieval that collapses identical chunk text but keeps every provenance."""

from rag_pipeline.domain import RetrievalQuery, RetrievalResult, SourceRef
from rag_pipeline.retrieval.interfaces import Retriever

_MAX_POOL = 100
_MAX_ALSO = 100


class DuplicateAwareRetriever:
    """Collapses results whose chunk *text* is byte-identical (same ``text_hash``).

    The best-ranked copy is returned; every other copy is listed in ``also_found_in`` with its
    own source URI, document id and chunk id, so no provenance is lost and a citation can
    name all sources. Exact match only (no near-duplicates). The wrapper over-fetches so
    collapsing does not shrink the result list below ``top_k`` when more candidates exist.
    """

    def __init__(self, base: Retriever, *, over_fetch: int = 3) -> None:
        if over_fetch < 1:
            msg = "over_fetch must be at least 1"
            raise ValueError(msg)
        self._base = base
        self._over_fetch = over_fetch

    async def retrieve(self, query: RetrievalQuery) -> tuple[RetrievalResult, ...]:
        """Return up to ``query.top_k`` distinct-text results."""
        pool = max(query.top_k, min(_MAX_POOL, query.top_k * self._over_fetch))
        candidates = await self._base.retrieve(query.model_copy(update={"top_k": pool}))
        winners: dict[str, RetrievalResult] = {}
        copies: dict[str, list[SourceRef]] = {}
        for result in candidates:
            key = result.chunk.text_hash
            if key not in winners:
                winners[key] = result
                copies[key] = []
            elif result.chunk.chunk_id != winners[key].chunk.chunk_id:
                copies[key].append(
                    SourceRef(
                        source_uri=result.chunk.source_uri,
                        document_id=result.chunk.document_id,
                        chunk_id=result.chunk.chunk_id,
                    )
                )
        collapsed = list(winners.items())[: query.top_k]
        return tuple(
            RetrievalResult(
                chunk=result.chunk,
                score=result.score,
                rank=rank,
                retriever=result.retriever,
                score_kind=result.score_kind,
                components=result.components,
                also_found_in=tuple(copies[key][:_MAX_ALSO]),
            )
            for rank, (key, result) in enumerate(collapsed, start=1)
        )
