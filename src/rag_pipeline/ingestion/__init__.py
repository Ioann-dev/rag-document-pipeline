"""ingestion package: loaders, discovery, lifecycle service, registry and reports."""

from rag_pipeline.ingestion.interfaces import DocumentLoader
from rag_pipeline.ingestion.local import DiscoveryResult, LocalFileLoader, SkippedEntry
from rag_pipeline.ingestion.memory import InMemoryDocumentLoader
from rag_pipeline.ingestion.registry import IngestionRegistry, RegistryEntry
from rag_pipeline.ingestion.report import (
    ChunkSummary,
    Disposition,
    DocumentOutcome,
    DuplicateMatch,
    IngestionReport,
)
from rag_pipeline.ingestion.service import IngestionLimits, IngestionService

__all__ = [
    "ChunkSummary",
    "DiscoveryResult",
    "Disposition",
    "DocumentLoader",
    "DocumentOutcome",
    "DuplicateMatch",
    "InMemoryDocumentLoader",
    "IngestionLimits",
    "IngestionRegistry",
    "IngestionReport",
    "IngestionService",
    "LocalFileLoader",
    "RegistryEntry",
    "SkippedEntry",
]
