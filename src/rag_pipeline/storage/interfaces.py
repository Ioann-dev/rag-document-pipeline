"""Storage contracts: vector search, optional text search, optional transactional indexing."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from rag_pipeline.domain import (
    Document,
    DocumentChunk,
    EmbeddingVector,
    RetrievalQuery,
    RetrievalResult,
)
from rag_pipeline.domain.primitives import ChunkId, DocumentId, DomainModel, Sha256Hex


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
        """Return up to ``query.top_k`` results ranked by descending cosine similarity.

        ``query.document_ids`` and ``query.filters`` restrict candidates *before* ranking.
        """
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


@runtime_checkable
class TextSearchStore(Protocol):
    """A store that can also rank chunks by lexical (full-text) relevance."""

    async def search_text(self, query: RetrievalQuery) -> tuple[RetrievalResult, ...]:
        """Rank by full-text relevance; only chunks matching at least one query term.

        Filters apply before ranking. ``query.min_score`` is a cosine threshold and is
        ignored here.
        """
        ...


class IndexedSource(DomainModel):
    """The indexed state of one source URI (also the ingestion registry entry)."""

    source_uri: str
    document_id: DocumentId
    content_hash: Sha256Hex
    source_hash: Sha256Hex | None
    chunk_ids: tuple[ChunkId, ...]
    fingerprint: str


@runtime_checkable
class DocumentIndex(Protocol):
    """A store that indexes whole documents atomically and remembers ingestion state."""

    async def index_document(
        self,
        document: Document,
        chunks: Sequence[DocumentChunk],
        vectors: Sequence[EmbeddingVector],
        *,
        fingerprint: str,
    ) -> None:
        """Atomically make ``document`` the current revision of its source.

        Either the new revision is fully indexed and the previous one is gone, or nothing
        changed. Re-indexing the same document id replaces its chunks.
        """
        ...

    async def delete_source(self, source_uri: str) -> int:
        """Delete every revision and chunk of a source; returns the chunks removed."""
        ...

    async def list_sources(self) -> tuple[IndexedSource, ...]:
        """The current revision of every indexed source, sorted by URI."""
        ...
