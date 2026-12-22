"""Brute-force in-memory vector store."""

from collections.abc import Sequence

from rag_pipeline.domain import (
    DocumentChunk,
    EmbeddingVector,
    ErrorCode,
    PipelineException,
    PipelineStage,
    RetrievalQuery,
    RetrievalResult,
)


class InMemoryVectorStore:
    """Exact cosine search over a dict. Fine for tests and demos, O(n) per query.

    The first upsert fixes the model and dimensionality; later mismatches are
    rejected so incomparable vectors can never coexist in one index.
    """

    name = "in-memory-store"

    def __init__(self) -> None:
        self._entries: dict[str, tuple[DocumentChunk, EmbeddingVector]] = {}
        self._signature: tuple[str, int] | None = None

    async def upsert(
        self, chunks: Sequence[DocumentChunk], vectors: Sequence[EmbeddingVector]
    ) -> None:
        """Store chunk/vector pairs atomically: nothing is written if any pair is invalid."""
        if len(chunks) != len(vectors):
            raise PipelineException.of(
                ErrorCode.INVALID_INPUT,
                PipelineStage.STORE,
                f"got {len(chunks)} chunks but {len(vectors)} vectors",
            )
        signature = self._signature
        for vector in vectors:
            candidate = (vector.model_id, vector.dimensions)
            if signature is None:
                signature = candidate
            elif candidate != signature:
                raise PipelineException.of(
                    ErrorCode.INVALID_INPUT,
                    PipelineStage.STORE,
                    "vector model or dimensionality differs from the index",
                )
        self._signature = signature
        for chunk, vector in zip(chunks, vectors, strict=True):
            self._entries[chunk.chunk_id] = (chunk, vector)

    async def search(
        self, vector: EmbeddingVector, query: RetrievalQuery
    ) -> tuple[RetrievalResult, ...]:
        """Rank stored chunks by cosine similarity; ties break on chunk id for determinism."""
        if self._signature is not None and (vector.model_id, vector.dimensions) != self._signature:
            raise PipelineException.of(
                ErrorCode.INVALID_INPUT,
                PipelineStage.RETRIEVE,
                "query vector model or dimensionality differs from the index",
            )
        scored = [
            (vector.cosine_similarity(stored), chunk)
            for chunk, stored in self._entries.values()
            if query.document_ids is None or chunk.document_id in query.document_ids
        ]
        scored = [item for item in scored if item[0] >= query.min_score]
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return tuple(
            RetrievalResult(chunk=chunk, score=score, rank=rank, retriever=self.name)
            for rank, (score, chunk) in enumerate(scored[: query.top_k], start=1)
        )

    async def delete_document(self, document_id: str) -> int:
        """Remove all chunks of ``document_id``."""
        doomed = [
            cid for cid, (chunk, _) in self._entries.items() if chunk.document_id == document_id
        ]
        for chunk_id in doomed:
            del self._entries[chunk_id]
        if not self._entries:
            self._signature = None
        return len(doomed)

    async def delete_chunks(self, chunk_ids: Sequence[str]) -> int:
        """Remove the given chunks; unknown ids are ignored."""
        removed = 0
        for chunk_id in chunk_ids:
            if self._entries.pop(chunk_id, None) is not None:
                removed += 1
        if not self._entries:
            self._signature = None
        return removed

    async def count(self) -> int:
        """Number of stored chunks."""
        return len(self._entries)
