"""Retrieval contracts."""

import math
import unicodedata
from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, StringConstraints, field_validator

from rag_pipeline.domain.documents import DocumentChunk
from rag_pipeline.domain.primitives import (
    MAX_QUERY_CHARS,
    ChunkId,
    ComponentName,
    DocumentId,
    DomainModel,
    NonBlankText,
)

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


MAX_FILTER_VALUE_CHARS = 512


class MetadataFilter(DomainModel):
    """Equality filter applied *before* ranking. Filters in a query are AND-combined.

    Reserved fields: ``media_type``, ``language``, ``source_uri`` (exact match) and ``tag``
    (membership). Any other field names a document metadata attribute.
    """

    field: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
    value: str | int | float | bool

    @field_validator("value")
    @classmethod
    def _finite(cls, value: str | int | float | bool) -> str | int | float | bool:
        if isinstance(value, float) and not math.isfinite(value):
            msg = "float filter values must be finite"
            raise ValueError(msg)
        if isinstance(value, str):
            if len(value) > MAX_FILTER_VALUE_CHARS:
                msg = f"filter values are limited to {MAX_FILTER_VALUE_CHARS} characters"
                raise ValueError(msg)
            if any(unicodedata.category(ch) == "Cc" for ch in value):
                msg = "filter values must not contain control characters"
                raise ValueError(msg)
        return value


class ScoreKind(StrEnum):
    """Meaning of ``RetrievalResult.score``. Scores of different kinds are not comparable."""

    COSINE = "cosine"  # cosine similarity in [-1, 1]
    LEXICAL = "lexical"  # store-specific full-text score (BM25 / ts_rank)
    FUSED = "rrf"  # weighted Reciprocal Rank Fusion: sum of weight / (k + rank)
    RERANKED = "rerank"  # heuristic reranker score in [0, 1]


class ScoreComponent(DomainModel):
    """One contributing ranking inside a fused or reranked result."""

    retriever: ComponentName
    rank: Annotated[int, Field(ge=1)]
    score: FiniteFloat
    score_kind: ScoreKind


class SourceRef(DomainModel):
    """Provenance of another copy of the same chunk text."""

    source_uri: Annotated[str, StringConstraints(min_length=1, max_length=2048)]
    document_id: DocumentId
    chunk_id: ChunkId


class RetrievalQuery(DomainModel):
    """A bounded search request."""

    text: Annotated[NonBlankText, Field(max_length=MAX_QUERY_CHARS)]
    top_k: Annotated[int, Field(ge=1, le=100)] = 5
    min_score: Annotated[float, Field(ge=-1.0, le=1.0)] = 0.0
    document_ids: frozenset[DocumentId] | None = None
    filters: Annotated[tuple[MetadataFilter, ...], Field(max_length=8)] = ()

    @field_validator("document_ids")
    @classmethod
    def _non_empty_filter(cls, value: frozenset[str] | None) -> frozenset[str] | None:
        if value is not None and not value:
            msg = "document_ids filter must not be empty; use None for no filter"
            raise ValueError(msg)
        return value


class RetrievalResult(DomainModel):
    """One ranked chunk with its score and the retriever that produced it."""

    chunk: DocumentChunk
    score: FiniteFloat
    rank: Annotated[int, Field(ge=1)]
    retriever: ComponentName
    score_kind: ScoreKind = ScoreKind.COSINE
    components: Annotated[tuple[ScoreComponent, ...], Field(max_length=8)] = ()
    also_found_in: Annotated[tuple[SourceRef, ...], Field(max_length=100)] = ()

    def with_rank(self, rank: int) -> Self:
        """Return a copy with a different rank."""
        return type(self)(
            chunk=self.chunk,
            score=self.score,
            rank=rank,
            retriever=self.retriever,
            score_kind=self.score_kind,
            components=self.components,
            also_found_in=self.also_found_in,
        )
