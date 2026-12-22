"""Shared chunk construction with the maximum-chunks guard."""

from collections.abc import Iterable

from rag_pipeline.chunking.segments import Span
from rag_pipeline.domain import (
    Document,
    DocumentChunk,
    ErrorCode,
    PipelineException,
    PipelineStage,
)


def build_chunks(
    document: Document, spans: Iterable[Span], *, max_chunks: int | None
) -> list[DocumentChunk]:
    """Create chunks (exact canonical slices) from spans, skipping whitespace-only ones.

    Exceeding ``max_chunks`` is an error, never a silent truncation. Spans are
    consumed lazily so a runaway span generator stops at the limit.
    """
    chunks: list[DocumentChunk] = []
    for start, end in spans:
        if not document.content[start:end].strip():
            continue
        if max_chunks is not None and len(chunks) >= max_chunks:
            raise PipelineException.of(
                ErrorCode.LIMIT_EXCEEDED,
                PipelineStage.CHUNK,
                f"document would produce more than {max_chunks} chunks",
                source_uri=document.source.uri,
                document_id=document.document_id,
            )
        chunks.append(
            DocumentChunk.from_document(document, index=len(chunks), start=start, end=end)
        )
    return chunks
