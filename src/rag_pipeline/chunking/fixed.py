"""Fixed-window character chunker (simple baseline; smarter strategies arrive in Phase 2)."""

from rag_pipeline.domain import Document, DocumentChunk


class FixedSizeChunker:
    """Slides a window of ``chunk_size`` characters with ``overlap`` characters of overlap.

    Windows that contain only whitespace are skipped; indexes stay contiguous.
    """

    def __init__(self, *, chunk_size: int, overlap: int) -> None:
        if chunk_size < 1:
            msg = "chunk_size must be positive"
            raise ValueError(msg)
        if not 0 <= overlap < chunk_size:
            msg = "overlap must satisfy 0 <= overlap < chunk_size"
            raise ValueError(msg)
        self._size = chunk_size
        self._step = chunk_size - overlap

    def chunk(self, document: Document) -> list[DocumentChunk]:
        """Split ``document`` into chunks that exactly slice its content."""
        content = document.content
        chunks: list[DocumentChunk] = []
        start = 0
        while True:  # content is non-blank, so the final window always reaches the end
            end = min(start + self._size, len(content))
            if content[start:end].strip():
                chunks.append(
                    DocumentChunk.from_document(document, index=len(chunks), start=start, end=end)
                )
            if end == len(content):
                break
            start += self._step
        return chunks
