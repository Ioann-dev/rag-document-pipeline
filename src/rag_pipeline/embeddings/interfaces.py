"""Embedding provider contract."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from rag_pipeline.domain import EmbeddingSpace, EmbeddingVector


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Maps texts to vectors of a fixed model and dimensionality."""

    @property
    def model_id(self) -> str:
        """Identifier stamped on every vector this provider produces."""
        ...

    @property
    def space(self) -> EmbeddingSpace:
        """The embedding space (provider, model, dimensions, kind) of produced vectors."""
        ...

    @property
    def dimensions(self) -> int:
        """Dimensionality of produced vectors."""
        ...

    async def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        """Embed ``texts``, returning one vector per text in the same order."""
        ...
