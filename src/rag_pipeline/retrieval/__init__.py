"""retrieval package: contract and offline adapter."""

from rag_pipeline.retrieval.interfaces import Retriever
from rag_pipeline.retrieval.vector import VectorRetriever

__all__ = ["Retriever", "VectorRetriever"]
