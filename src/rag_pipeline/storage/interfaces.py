"""Vector store contract."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from rag_pipeline.domain import DocumentChunk, EmbeddingVector, RetrievalQuery, RetrievalResult


@runtime_checkable
class VectorStore(Protocol):
    """Persists chunk/vector pairs and answers nearest-neighbour searches."""

    async def upsert(
        self, chunks: Sequence[DocumentChunk], vectors: Sequence[EmbeddingVector]
    ) -> None:
        """Insert or replace chunks (matched by ``chunk_id``) with their vectors."""
        ...

    async def search(
        self, vector: EmbeddingVector, query: RetrievalQuery
    ) -> tuple[RetrievalResult, ...]:
        """Return up to ``query.top_k`` results ranked by descending score."""
        ...

    async def delete_document(self, document_id: str) -> int:
        """Remove every chunk of a document and return how many were removed."""
        ...

    async def delete_chunks(self, chunk_ids: Sequence[str]) -> int:
        """Remove the given chunks (unknown ids are ignored); return how many were removed."""
        ...

    async def count(self) -> int:
        """Number of stored chunks."""
        ...
