"""Explicit error semantics: a serializable error contract plus the exception carrying it."""

from enum import StrEnum
from typing import Annotated

from pydantic import StringConstraints

from rag_pipeline.domain.primitives import DocumentId, DomainModel


class ErrorCode(StrEnum):
    """Machine-readable failure category."""

    INVALID_INPUT = "invalid_input"
    LIMIT_EXCEEDED = "limit_exceeded"
    NOT_FOUND = "not_found"
    UNSUPPORTED = "unsupported"
    PROVIDER_FAILURE = "provider_failure"
    TIMEOUT = "timeout"
    CONFIGURATION = "configuration"
    INTERNAL = "internal"
    ACCESS_DENIED = "access_denied"
    ENCRYPTED = "encrypted"
    CORRUPTED = "corrupted"
    EMPTY = "empty"
    DEPENDENCY_MISSING = "dependency_missing"
    AUTHENTICATION = "authentication"
    RATE_LIMITED = "rate_limited"
    INVALID_OUTPUT = "invalid_output"


class PipelineStage(StrEnum):
    """Pipeline stage in which a failure occurred."""

    CONFIG = "config"
    LOAD = "load"
    PARSE = "parse"
    CHUNK = "chunk"
    EMBED = "embed"
    STORE = "store"
    RETRIEVE = "retrieve"
    GENERATE = "generate"
    EVALUATE = "evaluate"
    PIPELINE = "pipeline"


class PipelineError(DomainModel):
    """Immutable description of a pipeline failure.

    ``retryable`` tells callers whether repeating the identical operation can
    succeed (for example a timeout) as opposed to a deterministic rejection.
    """

    code: ErrorCode
    stage: PipelineStage
    message: Annotated[str, StringConstraints(min_length=1, max_length=500, strip_whitespace=True)]
    retryable: bool = False
    source_uri: Annotated[str, StringConstraints(max_length=2048)] | None = None
    document_id: DocumentId | None = None


class PipelineException(Exception):  # noqa: N818 - public name mirrors the PipelineError contract
    """Raised by pipeline components; always carries a structured :class:`PipelineError`."""

    def __init__(self, error: PipelineError) -> None:
        super().__init__(f"[{error.stage}/{error.code}] {error.message}")
        self.error = error

    @classmethod
    def of(
        cls,
        code: ErrorCode,
        stage: PipelineStage,
        message: str,
        *,
        retryable: bool = False,
        source_uri: str | None = None,
        document_id: str | None = None,
    ) -> "PipelineException":
        """Build an exception and its :class:`PipelineError` in one call."""
        return cls(
            PipelineError(
                code=code,
                stage=stage,
                message=message,
                retryable=retryable,
                source_uri=source_uri,
                document_id=document_id,
            )
        )
