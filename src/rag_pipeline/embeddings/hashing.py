"""Deterministic bag-of-words hashing embedder. A fake: it has no semantic understanding."""

import hashlib
import re
from collections import Counter
from collections.abc import Sequence

from rag_pipeline.domain import (
    EmbeddingKind,
    EmbeddingSpace,
    EmbeddingVector,
    ErrorCode,
    PipelineException,
    PipelineStage,
)

_TOKEN = re.compile(r"\w+")


class HashingEmbeddingProvider:
    """Hashes lower-cased word tokens into a fixed number of buckets, then L2-normalises.

    Texts sharing words get higher cosine similarity, which is enough to
    exercise retrieval offline. Scores are lexical overlap, not semantics.
    """

    def __init__(
        self, *, dimensions: int, max_batch_size: int = 64, model_id: str = "fake-hashing-v1"
    ) -> None:
        if dimensions < 1 or max_batch_size < 1:
            msg = "dimensions and max_batch_size must be positive"
            raise ValueError(msg)
        self._dimensions = dimensions
        self._max_batch_size = max_batch_size
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        """Model identifier stamped on vectors."""
        return self._model_id

    @property
    def space(self) -> EmbeddingSpace:
        """A *lexical* offline space: similarity reflects shared words, never meaning."""
        return EmbeddingSpace(
            provider="hashing",
            model=self._model_id,
            dimensions=self._dimensions,
            kind=EmbeddingKind.LEXICAL_OFFLINE,
            vector_model_id=self._model_id,
        )

    @property
    def dimensions(self) -> int:
        """Vector dimensionality."""
        return self._dimensions

    async def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        """Embed each text; rejects oversized batches and texts without word tokens."""
        if len(texts) > self._max_batch_size:
            raise PipelineException.of(
                ErrorCode.LIMIT_EXCEEDED,
                PipelineStage.EMBED,
                f"batch of {len(texts)} exceeds the limit of {self._max_batch_size}",
            )
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> EmbeddingVector:
        tokens = _TOKEN.findall(text.lower())
        if not tokens:
            raise PipelineException.of(
                ErrorCode.INVALID_INPUT,
                PipelineStage.EMBED,
                "text contains no word tokens to embed",
            )
        counts = Counter(
            int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big") % self._dimensions
            for token in tokens
        )
        norm = sum(c * c for c in counts.values()) ** 0.5
        values = [0.0] * self._dimensions
        for bucket, count in counts.items():
            values[bucket] = count / norm
        return EmbeddingVector(model_id=self._model_id, values=tuple(values))
