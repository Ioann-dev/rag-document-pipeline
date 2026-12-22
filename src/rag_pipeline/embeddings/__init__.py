"""embeddings package: contract and offline adapter."""

from rag_pipeline.embeddings.hashing import HashingEmbeddingProvider
from rag_pipeline.embeddings.interfaces import EmbeddingProvider

__all__ = ["EmbeddingProvider", "HashingEmbeddingProvider"]
