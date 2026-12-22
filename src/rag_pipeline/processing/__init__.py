"""processing package: contract and offline adapter."""

from rag_pipeline.processing.interfaces import DocumentParser
from rag_pipeline.processing.plain_text import PlainTextParser

__all__ = ["DocumentParser", "PlainTextParser"]
