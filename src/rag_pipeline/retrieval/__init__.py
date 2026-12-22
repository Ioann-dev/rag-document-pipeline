"""retrieval package: contract and retrievers (vector, lexical, hybrid, rerank, dedup)."""

from rag_pipeline.retrieval.dedup import DuplicateAwareRetriever
from rag_pipeline.retrieval.hybrid import HybridRetriever, WeightedRetriever
from rag_pipeline.retrieval.interfaces import Retriever
from rag_pipeline.retrieval.lexical import LexicalRetriever
from rag_pipeline.retrieval.limits import BoundedRetriever
from rag_pipeline.retrieval.rerank import LexicalOverlapReranker, Reranker, RerankingRetriever
from rag_pipeline.retrieval.vector import VectorRetriever

__all__ = [
    "BoundedRetriever",
    "DuplicateAwareRetriever",
    "HybridRetriever",
    "LexicalOverlapReranker",
    "LexicalRetriever",
    "Reranker",
    "RerankingRetriever",
    "Retriever",
    "VectorRetriever",
    "WeightedRetriever",
]
