"""Processing lifecycle: the status enum, its legal transitions and a per-source record."""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import StringConstraints, model_validator

from rag_pipeline.domain.errors import ErrorCode, PipelineError, PipelineException, PipelineStage
from rag_pipeline.domain.primitives import DomainModel


class ProcessingStatus(StrEnum):
    """Lifecycle of a source moving through the pipeline."""

    PENDING = "pending"
    LOADED = "loaded"
    PARSED = "parsed"
    CHUNKED = "chunked"
    EMBEDDED = "embedded"
    INDEXED = "indexed"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        """Whether no further transition is possible."""
        return self in (ProcessingStatus.INDEXED, ProcessingStatus.FAILED)

    def can_transition_to(self, target: "ProcessingStatus") -> bool:
        """Whether moving from this status to ``target`` is legal.

        The happy path is strictly sequential; any non-terminal status may fail.
        """
        if self.is_terminal:
            return False
        if target is ProcessingStatus.FAILED:
            return True
        order = _HAPPY_PATH
        return order.index(target) == order.index(self) + 1


_HAPPY_PATH = (
    ProcessingStatus.PENDING,
    ProcessingStatus.LOADED,
    ProcessingStatus.PARSED,
    ProcessingStatus.CHUNKED,
    ProcessingStatus.EMBEDDED,
    ProcessingStatus.INDEXED,
)


class ProcessingRecord(DomainModel):
    """Immutable status of one source; transitions return new records."""

    source_uri: Annotated[str, StringConstraints(min_length=1, max_length=2048)]
    status: ProcessingStatus = ProcessingStatus.PENDING
    error: PipelineError | None = None

    @model_validator(mode="after")
    def _error_iff_failed(self) -> Self:
        if (self.status is ProcessingStatus.FAILED) != (self.error is not None):
            msg = "error must be present if and only if status is 'failed'"
            raise ValueError(msg)
        return self

    def advance(self, target: ProcessingStatus) -> Self:
        """Return a record moved to the next happy-path status."""
        if target is ProcessingStatus.FAILED or not self.status.can_transition_to(target):
            raise PipelineException.of(
                ErrorCode.INTERNAL,
                PipelineStage.PIPELINE,
                f"illegal status transition {self.status} -> {target}",
                source_uri=self.source_uri,
            )
        return self.model_copy(update={"status": target})

    def fail(self, error: PipelineError) -> Self:
        """Return a failed record carrying ``error``."""
        if not self.status.can_transition_to(ProcessingStatus.FAILED):
            raise PipelineException.of(
                ErrorCode.INTERNAL,
                PipelineStage.PIPELINE,
                f"cannot fail a record that is already {self.status}",
                source_uri=self.source_uri,
            )
        return self.model_copy(update={"status": ProcessingStatus.FAILED, "error": error})
