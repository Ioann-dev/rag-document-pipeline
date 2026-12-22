"""Brute-force in-memory vector store with BM25 text search (offline reference implementation)."""

import math
from collections import Counter
from collections.abc import Sequence

from rag_pipeline.domain import (
    DocumentChunk,
    EmbeddingVector,
    ErrorCode,
    PipelineException,
    PipelineStage,
    RetrievalQuery,
    RetrievalResult,
    ScoreKind,
)
from rag_pipeline.storage.filters import query_matches, tokenize

_BM25_K1 = 1.5
_BM25_B = 0.75


class InMemoryVectorStore:
    """Exact cosine search over a dict, plus BM25 text search. O(n) per query.

    The first upsert fixes the model and dimensionality; later mismatches are
    rejected so incomparable vectors can never coexist in one index.
    """

    name = "in-memory-store"
    text_name = "in-memory-store-text"

    def __init__(self) -> None:
        self._entries: dict[str, tuple[DocumentChunk, EmbeddingVector]] = {}
        self._terms: dict[str, Counter[str]] = {}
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
            self._terms[chunk.chunk_id] = Counter(tokenize(chunk.text))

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
            if query_matches(chunk, query)
        ]
        scored = [item for item in scored if item[0] >= query.min_score]
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return tuple(
            RetrievalResult(chunk=chunk, score=score, rank=rank, retriever=self.name)
            for rank, (score, chunk) in enumerate(scored[: query.top_k], start=1)
        )

    async def search_text(self, query: RetrievalQuery) -> tuple[RetrievalResult, ...]:
        """BM25 over chunk text (k1=1.5, b=0.75); only chunks sharing a term are returned.

        Document statistics come from the whole index; filters then restrict candidates
        before ranking. Ties break on chunk id.
        """
        terms = set(tokenize(query.text))
        total = len(self._terms)
        if not terms or not total:
            return ()
        lengths = {cid: sum(counts.values()) for cid, counts in self._terms.items()}
        average = sum(lengths.values()) / total
        idf = {}
        for term in terms:
            frequency = sum(1 for counts in self._terms.values() if term in counts)
            idf[term] = math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
        scored: list[tuple[float, DocumentChunk]] = []
        for chunk_id, (chunk, _) in self._entries.items():
            if not query_matches(chunk, query):
                continue
            counts = self._terms[chunk_id]
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    norm = tf + _BM25_K1 * (1 - _BM25_B + _BM25_B * lengths[chunk_id] / average)
                    score += idf[term] * tf * (_BM25_K1 + 1) / norm
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return tuple(
            RetrievalResult(
                chunk=chunk,
                score=score,
                rank=rank,
                retriever=self.text_name,
                score_kind=ScoreKind.LEXICAL,
            )
            for rank, (score, chunk) in enumerate(scored[: query.top_k], start=1)
        )

    async def delete_document(self, document_id: str) -> int:
        """Remove all chunks of ``document_id``."""
        doomed = [
            cid for cid, (chunk, _) in self._entries.items() if chunk.document_id == document_id
        ]
        return await self.delete_chunks(doomed)

    async def delete_chunks(self, chunk_ids: Sequence[str]) -> int:
        """Remove the given chunks; unknown ids are ignored."""
        removed = 0
        for chunk_id in chunk_ids:
            if self._entries.pop(chunk_id, None) is not None:
                self._terms.pop(chunk_id, None)
                removed += 1
        if not self._entries:
            self._signature = None
        return removed

    async def count(self) -> int:
        """Number of stored chunks."""
        return len(self._entries)
