"""Retrieval contracts."""

from typing import Annotated, Self

from pydantic import Field, field_validator

from rag_pipeline.domain.documents import DocumentChunk
from rag_pipeline.domain.primitives import (
    MAX_QUERY_CHARS,
    ComponentName,
    DocumentId,
    DomainModel,
    NonBlankText,
)

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class RetrievalQuery(DomainModel):
    """A bounded search request."""

    text: Annotated[NonBlankText, Field(max_length=MAX_QUERY_CHARS)]
    top_k: Annotated[int, Field(ge=1, le=100)] = 5
    min_score: Annotated[float, Field(ge=-1.0, le=1.0)] = 0.0
    document_ids: frozenset[DocumentId] | None = None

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

    def with_rank(self, rank: int) -> Self:
        """Return a copy with a different rank."""
        return type(self)(chunk=self.chunk, score=self.score, rank=rank, retriever=self.retriever)
