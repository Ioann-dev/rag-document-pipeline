"""storage package: contract and offline adapter."""

from rag_pipeline.storage.interfaces import VectorStore
from rag_pipeline.storage.memory import InMemoryVectorStore

__all__ = ["InMemoryVectorStore", "VectorStore"]
