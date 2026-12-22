"""Chunker contract."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from rag_pipeline.domain import Document, DocumentChunk


@runtime_checkable
class TextChunker(Protocol):
    """Splits a document into ordered chunks that are exact slices of its content."""

    def chunk(self, document: Document) -> Sequence[DocumentChunk]:
        """Return chunks with contiguous indexes starting at zero."""
        ...
