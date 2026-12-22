"""Generation contracts: citations, requests and responses."""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, StringConstraints, model_validator

from rag_pipeline.domain.documents import HeadingLabel
from rag_pipeline.domain.primitives import (
    MAX_QUERY_CHARS,
    ChunkId,
    DocumentId,
    DomainModel,
    ModelId,
    NonBlankText,
)
from rag_pipeline.domain.retrieval import RetrievalResult, SourceRef

MAX_CONTEXTS = 50
MAX_CITATIONS = 50


class Citation(DomainModel):
    """Pointer from generated text back to the exact source span it relied on.

    ``excerpt`` is a whitespace-normalised preview of the cited span, so it can
    never be longer than the span itself.
    """

    label: Annotated[int, Field(ge=1)]
    chunk_id: ChunkId
    document_id: DocumentId
    source_uri: Annotated[str, StringConstraints(min_length=1, max_length=2048)]
    title: str | None = None
    start_char: Annotated[int, Field(ge=0)]
    end_char: Annotated[int, Field(ge=1)]
    excerpt: Annotated[NonBlankText, Field(max_length=500)]
    page_start: Annotated[int, Field(ge=1)] | None = None
    page_end: Annotated[int, Field(ge=1)] | None = None
    section: Annotated[tuple[HeadingLabel, ...], Field(max_length=6)] = ()
    also_found_in: Annotated[tuple[SourceRef, ...], Field(max_length=100)] = ()

    @model_validator(mode="after")
    def _span_is_valid(self) -> Self:
        if self.end_char <= self.start_char:
            msg = "end_char must be greater than start_char"
            raise ValueError(msg)
        if len(self.excerpt) > self.end_char - self.start_char:
            msg = "excerpt cannot be longer than the cited span"
            raise ValueError(msg)
        return self

    @classmethod
    def from_result(
        cls, result: RetrievalResult, *, label: int, max_excerpt_chars: int = 200
    ) -> Self:
        """Build a citation for a retrieved chunk."""
        chunk = result.chunk
        excerpt = " ".join(chunk.text.split())[:max_excerpt_chars]
        return cls(
            label=label,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            source_uri=chunk.source_uri,
            title=chunk.title,
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            excerpt=excerpt,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            section=chunk.section,
            also_found_in=result.also_found_in,
        )


class GenerationRequest(DomainModel):
    """Question plus the retrieved evidence the answer must be grounded in."""

    query: Annotated[NonBlankText, Field(max_length=MAX_QUERY_CHARS)]
    contexts: Annotated[tuple[RetrievalResult, ...], Field(max_length=MAX_CONTEXTS)] = ()
    max_output_tokens: Annotated[int, Field(ge=1, le=4096)] = 256
    instructions: Annotated[NonBlankText, Field(max_length=4000)] | None = None

    @model_validator(mode="after")
    def _unique_contexts(self) -> Self:
        ids = [result.chunk.chunk_id for result in self.contexts]
        if len(set(ids)) != len(ids):
            msg = "contexts must not contain the same chunk twice"
            raise ValueError(msg)
        return self


class FinishReason(StrEnum):
    """Why generation ended."""

    STOP = "stop"
    LENGTH = "length"
    NO_CONTEXT = "no_context"


class TokenUsage(DomainModel):
    """Provider-reported token usage for one generation call."""

    input_tokens: Annotated[int, Field(ge=0)]
    output_tokens: Annotated[int, Field(ge=0)]

    @property
    def total_tokens(self) -> int:
        """Input plus output tokens."""
        return self.input_tokens + self.output_tokens


class GenerationResponse(DomainModel):
    """Generated answer with citations.

    ``simulated`` is mandatory (no default) so no adapter can forget to declare
    whether the text came from a real model.
    """

    text: Annotated[NonBlankText, Field(max_length=20_000)]
    citations: Annotated[tuple[Citation, ...], Field(max_length=MAX_CITATIONS)] = ()
    model_id: ModelId
    simulated: bool
    finish_reason: FinishReason
    usage: TokenUsage | None = None

    @model_validator(mode="after")
    def _citations_are_coherent(self) -> Self:
        labels = [citation.label for citation in self.citations]
        if len(set(labels)) != len(labels):
            msg = "citation labels must be unique"
            raise ValueError(msg)
        if self.finish_reason is FinishReason.NO_CONTEXT and self.citations:
            msg = "a no_context response cannot carry citations"
            raise ValueError(msg)
        return self
