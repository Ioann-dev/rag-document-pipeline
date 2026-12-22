"""chunking package: contract and offline adapter."""

from rag_pipeline.chunking.fixed import FixedSizeChunker
from rag_pipeline.chunking.interfaces import TextChunker

__all__ = ["FixedSizeChunker", "TextChunker"]
