"""storage package: contracts and the offline in-memory store."""

from rag_pipeline.storage.interfaces import (
    DocumentIndex,
    IndexedSource,
    TextSearchStore,
    VectorStore,
)
from rag_pipeline.storage.memory import InMemoryVectorStore

__all__ = [
    "DocumentIndex",
    "InMemoryVectorStore",
    "IndexedSource",
    "TextSearchStore",
    "VectorStore",
]
