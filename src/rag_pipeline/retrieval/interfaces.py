"""Retriever contract."""

from typing import Protocol, runtime_checkable

from rag_pipeline.domain import RetrievalQuery, RetrievalResult


@runtime_checkable
class Retriever(Protocol):
    """Answers a :class:`RetrievalQuery` with ranked results."""

    async def retrieve(self, query: RetrievalQuery) -> tuple[RetrievalResult, ...]:
        """Return up to ``query.top_k`` results, ranks starting at 1."""
        ...
