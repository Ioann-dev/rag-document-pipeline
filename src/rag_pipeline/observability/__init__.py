"""Observability: bounded metrics, Prometheus exposition, structured redacted logging."""

from rag_pipeline.observability.logs import (
    JsonFormatter,
    RedactingFilter,
    configure_logging,
    redact,
)
from rag_pipeline.observability.metrics import MetricsRegistry
from rag_pipeline.observability.telemetry import (
    InstrumentedEmbeddingProvider,
    InstrumentedGenerationProvider,
    ModeObserver,
    Telemetry,
)

__all__ = [
    "InstrumentedEmbeddingProvider",
    "InstrumentedGenerationProvider",
    "JsonFormatter",
    "MetricsRegistry",
    "ModeObserver",
    "RedactingFilter",
    "Telemetry",
    "configure_logging",
    "redact",
]
