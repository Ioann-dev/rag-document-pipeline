"""Validated, environment-based settings. All values have safe offline defaults."""

from pathlib import Path
from typing import Annotated, Any, Literal, Self, cast

from pydantic import Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_pipeline.domain import ErrorCode, PipelineException, PipelineStage

_HTTP_URL = r"^https?://[^\s]+$"


class Settings(BaseSettings):
    """Runtime configuration read from ``RAG_*`` environment variables or ``.env``.

    Every numeric limit is bounded so a misconfiguration cannot disable a
    safeguard. Network-capable providers (OpenAI, Anthropic) are opt-in: they need
    ``allow_network`` and a key. Secrets are ``SecretStr`` and are never logged.
    """

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
        frozen=True,
        env_ignore_empty=True,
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

    # chunking, parsing safeguards and batch limits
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

    # embeddings. The offline hashing provider is *lexical*; "openai" is semantic,
    # needs the optional SDK, an API key and an explicit allow_network opt-in.
    embedding_provider: Literal["hashing", "openai"] = "hashing"
    allow_network: bool = False
    openai_api_key: SecretStr | None = None
    openai_model: Annotated[str, Field(min_length=1, max_length=100)] = "text-embedding-3-small"
    openai_base_url: Annotated[str, Field(max_length=500, pattern=r"^https?://[^\s]+$")] | None = (
        None
    )
    embedding_request_timeout_seconds: Annotated[float, Field(gt=0, le=120)] = 30.0
    embedding_max_retries: Annotated[int, Field(ge=0, le=10)] = 3
    embedding_max_concurrency: Annotated[int, Field(ge=1, le=8)] = 2

    # generation providers. The offline extractive provider is the default and is
    # *simulated*; "openai" (Responses API) and "anthropic" (Messages API) are optional, need
    # allow_network=true and a key, and are never contacted by tests or demos.
    generation_provider: Literal["extractive", "openai", "anthropic"] = "extractive"
    openai_generation_model: Annotated[str, Field(min_length=1, max_length=100)] = "gpt-4o-mini"
    anthropic_api_key: SecretStr | None = None
    anthropic_model: Annotated[str, Field(min_length=1, max_length=100)] = "claude-haiku-4-5"
    anthropic_base_url: Annotated[str, Field(max_length=500, pattern=_HTTP_URL)] | None = None
    generation_request_timeout_seconds: Annotated[float, Field(gt=0, le=300)] = 60.0
    generation_max_retries: Annotated[int, Field(ge=0, le=10)] = 3
    generation_max_concurrency: Annotated[int, Field(ge=1, le=16)] = 2
    rag_deadline_seconds: Annotated[float, Field(gt=0, le=600)] = 90.0

    # RAG context budget and evidence acceptance (see docs/retrieval.md)
    rag_max_contexts: Annotated[int, Field(ge=1, le=50)] = 6
    rag_max_context_tokens: Annotated[int, Field(ge=16, le=200_000)] = 3000
    rag_candidate_pool: Annotated[int, Field(ge=1, le=100)] = 10
    evidence_min_cosine: Annotated[float, Field(ge=-1.0, le=1.0)] | None = None
    evidence_min_term_coverage: Annotated[float, Field(ge=0.0, le=1.0)] = 0.5
    evidence_min_lexical_relative: Annotated[float, Field(ge=0.0, le=1.0)] = 0.3
    evidence_min_rerank: Annotated[float, Field(ge=0.0, le=1.0)] = 0.4
    evidence_min_signals: Annotated[int, Field(ge=1, le=8)] = 1
    evidence_min_chunks: Annotated[int, Field(ge=1, le=50)] = 1
    evidence_min_stopword_ratio: Annotated[float, Field(ge=0.0, le=0.5)] = 0.05  # 0 disables

    # HTTP API (single-tenant reference application)
    api_auth_token: SecretStr | None = None
    api_host: Annotated[str, Field(min_length=1, max_length=255)] = "127.0.0.1"
    api_port: Annotated[int, Field(ge=1, le=65535)] = 8000
    api_allow_non_loopback: bool = False
    api_enable_docs: bool = False
    api_max_request_bytes: Annotated[int, Field(ge=1_024, le=10_485_760)] = 65_536
    api_max_upload_bytes: Annotated[int, Field(ge=1_024, le=10_485_760)] = 1_048_576
    api_ingest_queue_size: Annotated[int, Field(ge=1, le=1000)] = 32
    api_ingest_workers: Annotated[int, Field(ge=1, le=16)] = 2
    api_ingest_timeout_seconds: Annotated[float, Field(gt=0, le=3600)] = 300.0
    api_task_retention: Annotated[int, Field(ge=1, le=10_000)] = 500
    api_max_concurrent_queries: Annotated[int, Field(ge=1, le=256)] = 16
    api_max_page_size: Annotated[int, Field(ge=1, le=500)] = 100
    api_shutdown_grace_seconds: Annotated[float, Field(gt=0, le=120)] = 10.0

    # API admission control, observability
    api_rate_limit_per_minute: Annotated[int, Field(ge=0, le=100_000)] = 120  # 0 disables
    api_rate_limit_burst: Annotated[int, Field(ge=1, le=10_000)] = 30
    api_rate_limit_max_peers: Annotated[int, Field(ge=16, le=100_000)] = 4096
    api_auth_max_failures: Annotated[int, Field(ge=1, le=1000)] = 5
    api_auth_failure_window_seconds: Annotated[float, Field(gt=0, le=86_400)] = 300.0
    api_auth_lockout_seconds: Annotated[float, Field(gt=0, le=86_400)] = 300.0
    api_max_in_flight: Annotated[int, Field(ge=1, le=4096)] = 64
    api_max_response_bytes: Annotated[int, Field(ge=1_024, le=67_108_864)] = 2_097_152
    api_trusted_proxy_hops: Annotated[int, Field(ge=0, le=5)] = 0
    api_metrics_enabled: bool = True
    api_log_json: bool = True

    # storage backend
    store_backend: Literal["memory", "postgres"] = "memory"
    postgres_dsn: SecretStr | None = None
    postgres_min_pool_size: Annotated[int, Field(ge=1, le=32)] = 1
    postgres_max_pool_size: Annotated[int, Field(ge=1, le=64)] = 4
    postgres_acquire_timeout_seconds: Annotated[float, Field(gt=0, le=120)] = 10.0
    postgres_statement_timeout_seconds: Annotated[float, Field(gt=0, le=600)] = 30.0

    # retrieval
    retrieval_mode: Literal["vector", "lexical", "hybrid"] = "vector"
    hybrid_vector_weight: Annotated[float, Field(gt=0, le=100)] = 1.0
    hybrid_lexical_weight: Annotated[float, Field(gt=0, le=100)] = 1.0
    rrf_k: Annotated[int, Field(ge=1, le=1000)] = 60
    rerank: bool = False
    collapse_duplicates: bool = False

    @model_validator(mode="after")
    def _cross_field_rules(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            msg = "chunk_overlap must be smaller than chunk_size"
            raise ValueError(msg)
        if self.default_top_k > self.max_top_k:
            msg = "default_top_k must not exceed max_top_k"
            raise ValueError(msg)
        if self.postgres_min_pool_size > self.postgres_max_pool_size:
            msg = "postgres_min_pool_size must not exceed postgres_max_pool_size"
            raise ValueError(msg)
        if self.embedding_provider == "openai" and not self.allow_network:
            msg = (
                "embedding_provider=openai requires allow_network=true (network is off by default)"
            )
            raise ValueError(msg)
        if self.embedding_provider == "openai" and self.openai_api_key is None:
            msg = "embedding_provider=openai requires openai_api_key"
            raise ValueError(msg)
        if self.generation_provider != "extractive" and not self.allow_network:
            msg = "a live generation provider requires allow_network=true (off by default)"
            raise ValueError(msg)
        if self.generation_provider == "openai" and self.openai_api_key is None:
            msg = "generation_provider=openai requires openai_api_key"
            raise ValueError(msg)
        if self.generation_provider == "anthropic" and self.anthropic_api_key is None:
            msg = "generation_provider=anthropic requires anthropic_api_key"
            raise ValueError(msg)
        if self.api_auth_token is not None and len(self.api_auth_token.get_secret_value()) < 16:  # noqa: PLR2004
            msg = "api_auth_token must be at least 16 characters"
            raise ValueError(msg)
        if self.store_backend == "postgres" and self.postgres_dsn is None:
            msg = "store_backend=postgres requires postgres_dsn"
            raise ValueError(msg)
        return self


def required[T](value: T | None, name: str) -> T:
    """``value`` if present, else a typed configuration error (never an ``assert``).

    ``Settings`` validators already guarantee these values when the corresponding provider is
    selected; this makes the guarantee survive ``python -O`` and fail with a clear message.
    """
    if value is None:
        raise PipelineException.of(
            ErrorCode.CONFIGURATION, PipelineStage.CONFIG, f"{name} is required but not set"
        )
    return value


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
        # Field-level errors name only the field. Cross-field rules (no field in ``loc``) use
        # this module's own fixed validator messages, which never contain configuration values.
        problems = sorted(
            {
                ".".join(str(p) for p in e["loc"]) or str(e["msg"]).removeprefix("Value error, ")
                for e in exc.errors()
            }
        )
        raise PipelineException.of(
            ErrorCode.CONFIGURATION,
            PipelineStage.CONFIG,
            f"invalid configuration for: {'; '.join(problems)}",
        ) from exc
