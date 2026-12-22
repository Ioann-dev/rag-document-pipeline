"""Embedding vector contract."""

import math
from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, field_validator, model_validator

from rag_pipeline.domain.errors import ErrorCode, PipelineException, PipelineStage
from rag_pipeline.domain.primitives import (
    MAX_EMBEDDING_DIMENSIONS,
    ComponentName,
    DomainModel,
    ModelId,
)

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class EmbeddingKind(StrEnum):
    """What an embedding space can and cannot capture."""

    LEXICAL_OFFLINE = "lexical_offline"  # hashed word counts: word overlap only, no semantics
    SEMANTIC = "semantic"  # produced by a learned embedding model


class EmbeddingSpace(DomainModel):
    """Identity of an embedding space. Vectors from different spaces must never be compared.

    ``vector_model_id`` is what is stamped on every :class:`EmbeddingVector`; together with
    the vector length it forms the compatibility key used by the stores.
    """

    provider: ComponentName
    model: ModelId
    dimensions: Annotated[int, Field(ge=1, le=MAX_EMBEDDING_DIMENSIONS)]
    kind: EmbeddingKind
    vector_model_id: ModelId

    @property
    def identifier(self) -> str:
        """Stable human-readable identifier, e.g. ``openai/text-embedding-3-small/256``."""
        return f"{self.provider}/{self.model}/{self.dimensions}"


class EmbeddingVector(DomainModel):
    """A non-zero, finite vector tagged with the model that produced it.

    Vectors from different models, or with different dimensionality, are not
    comparable and :meth:`cosine_similarity` refuses to compare them.
    """

    model_id: ModelId
    values: Annotated[
        tuple[FiniteFloat, ...], Field(min_length=1, max_length=MAX_EMBEDDING_DIMENSIONS)
    ]

    @field_validator("values")
    @classmethod
    def _nonzero(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if not any(value):
            msg = "vector must not be all zeros"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _norm_is_finite(self) -> Self:
        # Individually finite components can still overflow when squared.
        if not math.isfinite(math.sumprod(self.values, self.values)):
            msg = "vector magnitude is too large"
            raise ValueError(msg)
        return self

    @property
    def dimensions(self) -> int:
        """Number of components."""
        return len(self.values)

    @property
    def norm(self) -> float:
        """Euclidean norm."""
        return math.sqrt(math.sumprod(self.values, self.values))

    def cosine_similarity(self, other: "EmbeddingVector") -> float:
        """Cosine similarity in ``[-1, 1]`` with a vector of the same model."""
        if self.model_id != other.model_id or self.dimensions != other.dimensions:
            raise PipelineException.of(
                ErrorCode.INVALID_INPUT,
                PipelineStage.RETRIEVE,
                "cannot compare vectors from different models or dimensionality",
            )
        similarity = math.sumprod(self.values, other.values) / (self.norm * other.norm)
        return max(-1.0, min(1.0, similarity))
