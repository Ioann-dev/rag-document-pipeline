"""embeddings package: contract and providers (offline lexical default, optional OpenAI)."""

from rag_pipeline.embeddings.hashing import HashingEmbeddingProvider
from rag_pipeline.embeddings.interfaces import EmbeddingProvider
from rag_pipeline.embeddings.openai import OpenAIEmbeddingProvider, openai_support_available

__all__ = [
    "EmbeddingProvider",
    "HashingEmbeddingProvider",
    "OpenAIEmbeddingProvider",
    "openai_support_available",
]
