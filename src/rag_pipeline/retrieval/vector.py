"""Dense retriever composing an embedding provider and a vector store."""

from rag_pipeline.domain import (
    ErrorCode,
    PipelineException,
    PipelineStage,
    RetrievalQuery,
    RetrievalResult,
)
from rag_pipeline.embeddings import EmbeddingProvider
from rag_pipeline.storage import VectorStore


class VectorRetriever:
    """Embeds the query and delegates to the store, enforcing configured limits."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        store: VectorStore,
        *,
        max_query_chars: int,
        max_top_k: int,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._max_query_chars = max_query_chars
        self._max_top_k = max_top_k

    async def retrieve(self, query: RetrievalQuery) -> tuple[RetrievalResult, ...]:
        """Return ranked results for ``query``."""
        if len(query.text) > self._max_query_chars:
            raise PipelineException.of(
                ErrorCode.LIMIT_EXCEEDED,
                PipelineStage.RETRIEVE,
                f"query has {len(query.text)} characters; the limit is {self._max_query_chars}",
            )
        if query.top_k > self._max_top_k:
            raise PipelineException.of(
                ErrorCode.LIMIT_EXCEEDED,
                PipelineStage.RETRIEVE,
                f"top_k {query.top_k} exceeds the limit of {self._max_top_k}",
            )
        (vector,) = await self._embedder.embed([query.text])
        return await self._store.search(vector, query)
