"""Full-text retriever over any store that supports text search."""

from rag_pipeline.domain import RetrievalQuery, RetrievalResult
from rag_pipeline.retrieval.limits import enforce_query_limits
from rag_pipeline.storage import TextSearchStore


class LexicalRetriever:
    """Ranks by lexical relevance (BM25 in memory, ``ts_rank`` in PostgreSQL).

    Scores are store-specific and not comparable across stores or with cosine scores.
    """

    def __init__(self, store: TextSearchStore, *, max_query_chars: int, max_top_k: int) -> None:
        self._store = store
        self._max_query_chars = max_query_chars
        self._max_top_k = max_top_k

    async def retrieve(self, query: RetrievalQuery) -> tuple[RetrievalResult, ...]:
        """Return up to ``query.top_k`` lexically ranked results."""
        enforce_query_limits(
            query, max_query_chars=self._max_query_chars, max_top_k=self._max_top_k
        )
        return await self._store.search_text(query)
