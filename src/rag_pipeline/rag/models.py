"""Typed, immutable results of a RAG request."""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from rag_pipeline.domain import (
    Citation,
    PipelineError,
    RetrievalResult,
    ScoreKind,
    SourceRef,
    TokenUsage,
)
from rag_pipeline.domain.primitives import ChunkId, DocumentId, DomainModel

MAX_DECISIONS = 100


class TerminationReason(StrEnum):
    """Why a request ended. Only ``answered`` carries an answer."""

    ANSWERED = "answered"
    NO_RESULTS = "no_results"  # retrieval returned nothing; generation was not called
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"  # results existed but failed the policy
    CONTEXT_BUDGET_EXHAUSTED = "context_budget_exhausted"  # accepted evidence did not fit
    MODEL_DECLINED = "model_declined"  # the model itself said the sources are insufficient
    GENERATION_REJECTED = "generation_rejected"  # output failed citation/structure validation
    PROVIDER_FAILURE = "provider_failure"  # the provider call failed (typed error attached)


class EvidenceDecision(DomainModel):
    """The policy's verdict on one retrieved chunk, with a human-readable reason."""

    chunk_id: ChunkId
    source_uri: Annotated[str, StringConstraints(min_length=1, max_length=2048)]
    rank: Annotated[int, Field(ge=1)]
    score_kind: ScoreKind
    score: float
    accepted: bool
    reason: Annotated[str, StringConstraints(max_length=300)]


class EvidenceItem(DomainModel):
    """A chunk shown to the model, with the provenance needed to cite it."""

    label: Annotated[int, Field(ge=1)]
    chunk_id: ChunkId
    document_id: DocumentId
    source_uri: Annotated[str, StringConstraints(min_length=1, max_length=2048)]
    title: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    section: tuple[str, ...] = ()
    start_char: int
    end_char: int
    score: float
    score_kind: ScoreKind
    also_found_in: tuple[SourceRef, ...] = ()
    text: str

    @classmethod
    def from_result(cls, result: RetrievalResult, label: int) -> Self:
        """Build the item from a retrieval result."""
        chunk = result.chunk
        return cls(
            label=label,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            source_uri=chunk.source_uri,
            title=chunk.title,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            section=chunk.section,
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            score=result.score,
            score_kind=result.score_kind,
            also_found_in=result.also_found_in,
            text=chunk.text,
        )


class RagAnswer(DomainModel):
    """The structured outcome of ``RagPipeline.ask``.

    ``citation_check`` is always ``"structural"``: citations were verified to point at the
    evidence that was actually supplied, with matching identity, spans and provenance.
    ``entailment_verified`` is always ``False``: nothing verifies that the cited text really
    supports the answer.
    """

    question: str
    status: TerminationReason
    answer: str | None = None
    citations: tuple[Citation, ...] = ()
    evidence: tuple[EvidenceItem, ...] = ()
    decisions: Annotated[tuple[EvidenceDecision, ...], Field(max_length=MAX_DECISIONS)] = ()
    generation_invoked: bool = False
    model_id: str | None = None
    simulated: bool | None = None
    truncated: bool = False
    usage: TokenUsage | None = None
    context_tokens_estimate: Annotated[int, Field(ge=0)] = 0
    dropped_for_budget: Annotated[int, Field(ge=0)] = 0
    violations: tuple[str, ...] = ()
    error: PipelineError | None = None
    citation_check: Literal["structural"] = "structural"
    entailment_verified: Literal[False] = False

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        answered = self.status is TerminationReason.ANSWERED
        if answered != (self.answer is not None):
            msg = "an answer is present if and only if the status is 'answered'"
            raise ValueError(msg)
        if answered and not (self.citations and self.generation_invoked):
            msg = "an answered request needs validated citations from a generation call"
            raise ValueError(msg)
        skipped = {
            TerminationReason.NO_RESULTS,
            TerminationReason.INSUFFICIENT_EVIDENCE,
            TerminationReason.CONTEXT_BUDGET_EXHAUSTED,
        }
        if self.status in skipped and self.generation_invoked:
            msg = "generation must not be invoked when evidence is missing or rejected"
            raise ValueError(msg)
        if self.status is TerminationReason.PROVIDER_FAILURE and self.error is None:
            msg = "provider_failure requires an error"
            raise ValueError(msg)
        return self
