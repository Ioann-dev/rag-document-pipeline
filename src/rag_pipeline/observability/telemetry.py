"""The metric catalogue and the observer adapters that feed it.

Every label vocabulary below is closed. Token usage is reported with an explicit ``source``:
``provider_reported`` (what the provider's own counters said) versus ``estimated`` (our
``ceil(chars / 4)`` heuristic for the context sent). The two are never added together.
"""

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING

from rag_pipeline.domain import (
    EmbeddingSpace,
    EmbeddingVector,
    ErrorCode,
    GenerationRequest,
    GenerationResponse,
    PipelineError,
    PipelineException,
)
from rag_pipeline.observability.metrics import COUNT_BUCKETS, MetricsRegistry
from rag_pipeline.rag.models import TerminationReason

if TYPE_CHECKING:
    from rag_pipeline.embeddings import EmbeddingProvider
    from rag_pipeline.generation import GenerationProvider
    from rag_pipeline.ingestion.report import DocumentOutcome

METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS")
STATUS_CLASSES = ("1xx", "2xx", "3xx", "4xx", "5xx")
PROVIDERS = ("hashing", "openai", "anthropic", "extractive", "other")
MODES = ("vector", "lexical", "hybrid")
REJECTIONS = ("rate_limited", "auth_lockout", "busy", "overloaded", "too_large", "queue_full")
DISPOSITIONS = ("indexed", "updated", "unchanged", "failed")
MEDIA_TYPES = (
    "text/plain",
    "text/markdown",
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "unknown",
)
ERROR_CODES = tuple(code.value for code in ErrorCode)
OUTCOMES = tuple(reason.value for reason in TerminationReason)
DB_KINDS = ("unavailable", "timeout", "conflict", "rejected_data", "other")
_FAIL_OK = ("ok", "error")


def status_class(status: int) -> str:
    """``200 -> '2xx'``; anything outside 100..599 is ``other``."""
    return f"{status // 100}xx" if 100 <= status < 600 else "other"  # noqa: PLR2004


class Telemetry:
    """All application metrics on one registry, plus the recording helpers."""

    def __init__(
        self, registry: MetricsRegistry | None = None, *, routes: Sequence[str] = ()
    ) -> None:
        self.registry = registry or MetricsRegistry()
        r = self.registry
        route_values = (*routes, "unmatched")
        self.http_requests = r.counter(
            "rag_http_requests_total",
            "HTTP requests by method, route template and status class",
            {"method": METHODS, "route": route_values, "status_class": STATUS_CLASSES},
        )
        self.http_duration = r.histogram(
            "rag_http_request_duration_seconds",
            "HTTP request duration by route template",
            {"route": route_values},
        )
        self.http_in_flight = r.gauge(
            "rag_http_requests_in_flight", "Requests currently being handled"
        )
        self.rejections = r.counter(
            "rag_http_rejected_total",
            "Requests refused by an admission control",
            {"reason": REJECTIONS},
        )
        self.ingestion_docs = r.counter(
            "rag_ingestion_documents_total",
            "Documents processed by ingestion",
            {"disposition": DISPOSITIONS},
        )
        self.ingestion_duration = r.histogram(
            "rag_ingestion_duration_seconds",
            "Per-document ingestion duration",
            {"disposition": DISPOSITIONS},
        )
        self.parse_failures = r.counter(
            "rag_parse_failures_total",
            "Documents that failed before indexing, by media type and error code",
            {"media_type": MEDIA_TYPES, "error_code": ERROR_CODES},
        )
        self.embedding_requests = r.counter(
            "rag_embedding_requests_total",
            "Embedding calls",
            {"provider": PROVIDERS, "outcome": _FAIL_OK},
        )
        self.embedding_texts = r.counter(
            "rag_embedding_texts_total", "Texts embedded", {"provider": PROVIDERS}
        )
        self.embedding_duration = r.histogram(
            "rag_embedding_duration_seconds", "Embedding call duration", {"provider": PROVIDERS}
        )
        self.embedding_retries = r.counter(
            "rag_embedding_retries_total",
            "Retries performed by embedding providers",
            {"provider": PROVIDERS},
        )
        self.retrieval_duration = r.histogram(
            "rag_retrieval_duration_seconds", "Retrieval duration by mode", {"mode": MODES}
        )
        self.retrieved = r.histogram(
            "rag_retrieved_chunks",
            "Chunks returned by retrieval per request",
            {"mode": MODES},
            buckets=COUNT_BUCKETS,
        )
        self.accepted = r.histogram(
            "rag_accepted_chunks",
            "Chunks accepted by the evidence policy per request",
            {"mode": MODES},
            buckets=COUNT_BUCKETS,
        )
        self.generation_requests = r.counter(
            "rag_generation_requests_total",
            "Generation provider calls",
            {"provider": PROVIDERS, "outcome": ("ok", *ERROR_CODES)},
        )
        self.generation_duration = r.histogram(
            "rag_generation_duration_seconds", "Generation call duration", {"provider": PROVIDERS}
        )
        self.generation_retries = r.counter(
            "rag_generation_retries_total",
            "Retries performed by generation providers",
            {"provider": PROVIDERS},
        )
        self.tokens = r.counter(
            "rag_tokens_total",
            "Tokens. source=provider_reported is the provider's own count; "
            "source=estimated is our chars/4 heuristic for the context sent (never mixed)",
            {
                "provider": PROVIDERS,
                "direction": ("input", "output"),
                "source": ("provider_reported", "estimated"),
            },
        )
        self.answers = r.counter("rag_answers_total", "RAG request outcomes", {"outcome": OUTCOMES})
        self.queue_depth = r.gauge("rag_ingest_queue_depth", "Ingestion tasks waiting in the queue")
        self.tasks_active = r.gauge("rag_ingest_tasks_active", "Ingestion tasks currently running")
        self.db_failures = r.counter(
            "rag_db_operation_failures_total",
            "Database connection and operation failures",
            {"kind": DB_KINDS},
        )

    # -- recording helpers -------------------------------------------------------------------

    def db_failure(self, error: "PipelineError") -> None:
        """Count a storage-stage failure by coarse kind (never by message)."""
        if error.stage.value != "store":
            return
        message = error.message  # fixed strings written by the store, never user data
        if error.code is ErrorCode.TIMEOUT:
            kind = "timeout"
        elif "unavailable" in message:
            kind = "unavailable"
        elif "conflict" in message:
            kind = "conflict"
        elif "rejected" in message:
            kind = "rejected_data"
        else:
            kind = "other"
        self.db_failures.inc(kind=kind)

    def record_request(self, method: str, route: str, status: int, seconds: float) -> None:
        """Count one finished HTTP request and observe its duration."""
        self.http_requests.inc(method=method, route=route, status_class=status_class(status))
        self.http_duration.observe(seconds, route=route)

    def ingestion_finished(self, outcome: "DocumentOutcome", seconds: float) -> None:
        """Record one ingested document (outcome fields only; no content, URI or name)."""
        disposition = outcome.disposition.value
        self.ingestion_docs.inc(disposition=disposition)
        self.ingestion_duration.observe(seconds, disposition=disposition)
        error = outcome.error
        if error is not None and error.stage.value in ("load", "parse", "chunk"):
            self.parse_failures.inc(
                media_type=outcome.media_type or "unknown", error_code=error.code.value
            )

    # -- observer interfaces used by RagPipeline / IngestionService -------------------------

    def document_finished(self, outcome: "DocumentOutcome", seconds: float) -> None:
        """``IngestionObserver`` hook."""
        self.ingestion_finished(outcome, seconds)

    def for_mode(self, mode: str) -> "ModeObserver":
        """A ``RagObserver`` bound to one retrieval mode."""
        return ModeObserver(self, mode)

    def bind_tasks(self, depth: "object", active: "object") -> None:
        """Sample queue depth and active tasks at scrape time from two zero-arg callables."""
        self.registry.add_collector(lambda: self._sample(depth, active))

    def _sample(self, depth: "object", active: "object") -> None:
        self.queue_depth.set(float(depth()))  # type: ignore[operator]
        self.tasks_active.set(float(active()))  # type: ignore[operator]


class ModeObserver:
    """Feeds ``RagPipeline`` events into :class:`Telemetry` for one retrieval mode."""

    def __init__(self, telemetry: Telemetry, mode: str) -> None:
        self._t = telemetry
        self._mode = mode

    def retrieval(self, seconds: float, retrieved: int, accepted: int) -> None:
        """Retrieval finished: duration and how many chunks survived the evidence policy."""
        self._t.retrieval_duration.observe(seconds, mode=self._mode)
        self._t.retrieved.observe(retrieved, mode=self._mode)
        self._t.accepted.observe(accepted, mode=self._mode)

    def outcome(self, status: str, estimated_context_tokens: int, provider: str) -> None:
        """A request ended; ``estimated_context_tokens`` is the heuristic, never provider usage."""
        self._t.answers.inc(outcome=status)
        if estimated_context_tokens:
            self._t.tokens.inc(
                estimated_context_tokens, provider=provider, direction="input", source="estimated"
            )


class InstrumentedEmbeddingProvider:
    """Wraps an ``EmbeddingProvider`` and records calls, texts, duration and failures."""

    def __init__(self, inner: "EmbeddingProvider", telemetry: Telemetry, label: str) -> None:
        self._inner = inner
        self._t = telemetry
        self._label = label if label in PROVIDERS else "other"

    @property
    def model_id(self) -> str:
        """Delegated."""
        return self._inner.model_id

    @property
    def dimensions(self) -> int:
        """Delegated."""
        return self._inner.dimensions

    @property
    def space(self) -> EmbeddingSpace:
        """Delegated."""
        return self._inner.space

    async def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        """Embed via the wrapped provider, recording the call."""
        began = time.perf_counter()
        outcome = "ok"
        try:
            return await self._inner.embed(texts)
        except BaseException:
            outcome = "error"
            raise
        finally:
            self._t.embedding_requests.inc(provider=self._label, outcome=outcome)
            self._t.embedding_texts.inc(len(texts), provider=self._label)
            self._t.embedding_duration.observe(time.perf_counter() - began, provider=self._label)

    async def aclose(self) -> None:
        """Close the wrapped provider if it can be closed."""
        closer = getattr(self._inner, "aclose", None)
        if closer is not None:
            await closer()


class InstrumentedGenerationProvider:
    """Wraps a ``GenerationProvider``: calls, outcomes, duration and provider-reported tokens."""

    def __init__(self, inner: "GenerationProvider", telemetry: Telemetry, label: str) -> None:
        self._inner = inner
        self._t = telemetry
        self._label = label if label in PROVIDERS else "other"

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Generate via the wrapped provider, recording the call."""
        began = time.perf_counter()
        outcome = "ok"
        try:
            response = await self._inner.generate(request)
        except PipelineException as exc:
            outcome = exc.error.code.value
            raise
        except Exception:
            outcome = ErrorCode.INTERNAL.value
            raise
        else:
            if response.usage is not None:
                for direction, count in (
                    ("input", response.usage.input_tokens),
                    ("output", response.usage.output_tokens),
                ):
                    self._t.tokens.inc(
                        count, provider=self._label, direction=direction, source="provider_reported"
                    )
            return response
        finally:
            self._t.generation_requests.inc(provider=self._label, outcome=outcome)
            self._t.generation_duration.observe(time.perf_counter() - began, provider=self._label)

    async def aclose(self) -> None:
        """Close the wrapped provider if it can be closed."""
        closer = getattr(self._inner, "aclose", None)
        if closer is not None:
            await closer()
