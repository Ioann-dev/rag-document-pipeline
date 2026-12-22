"""Query-level limits shared by retrievers that sit directly on a store."""

from rag_pipeline.domain import (
    ErrorCode,
    PipelineException,
    PipelineStage,
    RetrievalQuery,
    RetrievalResult,
)
from rag_pipeline.retrieval.interfaces import Retriever


def enforce_query_limits(query: RetrievalQuery, *, max_query_chars: int, max_top_k: int) -> None:
    """Reject queries beyond configured bounds with ``limit_exceeded``."""
    if len(query.text) > max_query_chars:
        raise PipelineException.of(
            ErrorCode.LIMIT_EXCEEDED,
            PipelineStage.RETRIEVE,
            f"query has {len(query.text)} characters; the limit is {max_query_chars}",
        )
    if query.top_k > max_top_k:
        raise PipelineException.of(
            ErrorCode.LIMIT_EXCEEDED,
            PipelineStage.RETRIEVE,
            f"top_k {query.top_k} exceeds the limit of {max_top_k}",
        )


class BoundedRetriever:
    """Enforces user-facing limits once, at the outermost layer of a retriever stack.

    Inner retrievers (hybrid, reranking, duplicate collapsing) legitimately request larger
    candidate pools than the caller asked for; those internal requests must not be rejected
    by the caller's ``max_top_k``.
    """

    def __init__(self, base: Retriever, *, max_query_chars: int, max_top_k: int) -> None:
        self._base = base
        self._max_query_chars = max_query_chars
        self._max_top_k = max_top_k

    async def retrieve(self, query: RetrievalQuery) -> tuple[RetrievalResult, ...]:
        """Validate ``query`` against the limits, then delegate."""
        enforce_query_limits(
            query, max_query_chars=self._max_query_chars, max_top_k=self._max_top_k
        )
        return await self._base.retrieve(query)
