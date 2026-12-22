"""Validated, environment-based settings. All values have safe offline defaults."""

from pathlib import Path
from typing import Annotated, Any, Literal, Self, cast

from pydantic import Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_pipeline.domain import ErrorCode, PipelineException, PipelineStage


class Settings(BaseSettings):
    """Runtime configuration read from ``RAG_*`` environment variables or ``.env``.

    Every numeric limit is bounded so a misconfiguration cannot disable a
    safeguard. Phase 1 contains no network-capable adapter, so the only
    accepted provider is ``offline``. No credentials are defined or logged.
    """

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
        frozen=True,
    )

    provider: Literal["offline"] = "offline"
    max_document_bytes: Annotated[int, Field(ge=1_024, le=10_485_760)] = 1_048_576
    chunk_size: Annotated[int, Field(ge=64, le=8_192)] = 800
    chunk_overlap: Annotated[int, Field(ge=0, le=4_096)] = 100
    embedding_dimensions: Annotated[int, Field(ge=8, le=4_096)] = 256
    embedding_batch_size: Annotated[int, Field(ge=1, le=256)] = 32
    default_top_k: Annotated[int, Field(ge=1, le=100)] = 3
    max_top_k: Annotated[int, Field(ge=1, le=100)] = 20
    max_query_chars: Annotated[int, Field(ge=1, le=2_000)] = 1_000
    max_output_tokens: Annotated[int, Field(ge=1, le=4_096)] = 256
    operation_timeout_seconds: Annotated[float, Field(gt=0, le=300)] = 30.0
    max_concurrency: Annotated[int, Field(ge=1, le=32)] = 4

    # Phase 2: chunking, parsing safeguards and batch limits
    chunk_strategy: Literal["fixed", "paragraph", "sentence", "heading"] = "fixed"
    max_chunks_per_document: Annotated[int, Field(ge=1, le=100_000)] = 5_000
    max_extracted_chars: Annotated[int, Field(ge=1_000, le=10_000_000)] = 2_000_000
    max_pdf_pages: Annotated[int, Field(ge=1, le=5_000)] = 500
    max_docx_entries: Annotated[int, Field(ge=10, le=10_000)] = 1_000
    max_docx_uncompressed_bytes: Annotated[int, Field(ge=1_024, le=500 * 1024 * 1024)] = (
        50 * 1024 * 1024
    )
    max_compression_ratio: Annotated[int, Field(ge=2, le=1_000)] = 100
    max_batch_files: Annotated[int, Field(ge=1, le=100_000)] = 1_000
    max_directory_depth: Annotated[int, Field(ge=0, le=32)] = 8
    document_timeout_seconds: Annotated[float, Field(gt=0, le=600)] = 60.0

    @model_validator(mode="after")
    def _cross_field_rules(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            msg = "chunk_overlap must be smaller than chunk_size"
            raise ValueError(msg)
        if self.default_top_k > self.max_top_k:
            msg = "default_top_k must not exceed max_top_k"
            raise ValueError(msg)
        return self


def load_settings(*, env_file: Path | None = None, **overrides: str | int | float) -> Settings:
    """Load settings, converting validation failures into a ``PipelineException``.

    ``env_file`` overrides the default ``.env`` lookup; ``overrides`` (for example CLI
    flags) take precedence over the environment and are validated identically. The error
    message names the offending fields but never echoes their values.
    """
    try:
        if env_file is None:
            return Settings(**cast("dict[str, Any]", overrides))
        return Settings(_env_file=env_file, **cast("dict[str, Any]", overrides))
    except ValidationError as exc:
        fields = sorted({".".join(str(p) for p in e["loc"]) or "settings" for e in exc.errors()})
        raise PipelineException.of(
            ErrorCode.CONFIGURATION,
            PipelineStage.CONFIG,
            f"invalid configuration for: {', '.join(fields)}",
        ) from exc
