"""Fixed-window character chunker (compatibility baseline)."""

from collections.abc import Iterator

from rag_pipeline.chunking.build import build_chunks
from rag_pipeline.chunking.segments import Span
from rag_pipeline.domain import Document, DocumentChunk


class FixedSizeChunker:
    """Slides a window of ``chunk_size`` characters with ``overlap`` characters of overlap.

    Windows that contain only whitespace are skipped; indexes stay contiguous. Windows
    may cut words and sentences; use a structure-aware strategy to avoid that.
    """

    def __init__(self, *, chunk_size: int, overlap: int, max_chunks: int | None = None) -> None:
        if chunk_size < 1:
            msg = "chunk_size must be positive"
            raise ValueError(msg)
        if not 0 <= overlap < chunk_size:
            msg = "overlap must satisfy 0 <= overlap < chunk_size"
            raise ValueError(msg)
        if max_chunks is not None and max_chunks < 1:
            msg = "max_chunks must be positive"
            raise ValueError(msg)
        self._size = chunk_size
        self._step = chunk_size - overlap
        self._max_chunks = max_chunks

    def _windows(self, length: int) -> Iterator[Span]:
        start = 0
        while True:  # content is non-blank, so the final window always reaches the end
            end = min(start + self._size, length)
            yield (start, end)
            if end == length:
                return
            start += self._step

    def chunk(self, document: Document) -> list[DocumentChunk]:
        """Split ``document`` into chunks that exactly slice its content."""
        return build_chunks(
            document, self._windows(len(document.content)), max_chunks=self._max_chunks
        )
