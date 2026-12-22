"""ingestion package: contract and offline adapter."""

from rag_pipeline.ingestion.interfaces import DocumentLoader
from rag_pipeline.ingestion.memory import InMemoryDocumentLoader

__all__ = ["DocumentLoader", "InMemoryDocumentLoader"]
