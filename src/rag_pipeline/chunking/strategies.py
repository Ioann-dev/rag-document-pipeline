"""Structure-aware chunking strategies built on span packing."""

from abc import ABC, abstractmethod

from rag_pipeline.chunking.build import build_chunks
from rag_pipeline.chunking.segments import (
    Span,
    pack,
    paragraph_spans,
    refine,
    sentence_spans,
)
from rag_pipeline.domain import BlockKind, Document, DocumentChunk
from rag_pipeline.domain.primitives import MAX_CHUNK_CHARS


class _PackingChunker(ABC):
    """Common validation; subclasses provide the document's packed spans."""

    def __init__(
        self, *, max_chars: int, overlap_chars: int = 0, max_chunks: int | None = None
    ) -> None:
        if not 1 <= max_chars <= MAX_CHUNK_CHARS:
            msg = f"max_chars must be between 1 and {MAX_CHUNK_CHARS}"
            raise ValueError(msg)
        if not 0 <= overlap_chars < max_chars:
            msg = "overlap_chars must satisfy 0 <= overlap_chars < max_chars"
            raise ValueError(msg)
        if max_chunks is not None and max_chunks < 1:
            msg = "max_chunks must be positive"
            raise ValueError(msg)
        self._max = max_chars
        self._overlap = overlap_chars
        self._max_chunks = max_chunks

    @abstractmethod
    def _spans(self, document: Document) -> list[Span]:
        """Packed ``(start, end)`` spans for ``document``."""

    def _pack_range(self, content: str, units: list[Span]) -> list[Span]:
        refined = list(refine(content, units, max_chars=self._max, overlap=self._overlap))
        return pack(refined, max_chars=self._max, overlap_chars=self._overlap)

    def chunk(self, document: Document) -> list[DocumentChunk]:
        """Chunk ``document``; every chunk is an exact slice of its canonical content."""
        return build_chunks(document, self._spans(document), max_chunks=self._max_chunks)


class ParagraphChunker(_PackingChunker):
    """Packs whole paragraphs. Oversize paragraphs fall back to sentences, then to windows."""

    def _spans(self, document: Document) -> list[Span]:
        content = document.content
        return self._pack_range(content, paragraph_spans(content, 0, len(content)))


class SentenceChunker(_PackingChunker):
    """Packs whole sentences. A sentence longer than ``max_chars`` is split into windows."""

    def _spans(self, document: Document) -> list[Span]:
        content = document.content
        return self._pack_range(content, sentence_spans(content, 0, len(content)))


def _section_bounds(document: Document) -> list[Span]:
    """Section ranges split at headings.

    A heading that directly follows another heading does not start a new section, so
    heading-only sections merge forward with the content that follows them.
    """
    structure = document.structure
    starts = [0]
    for index, span in enumerate(structure):
        if span.kind is not BlockKind.HEADING:
            continue
        if index > 0 and structure[index - 1].kind is BlockKind.HEADING:
            continue
        if span.start_char > starts[-1]:
            starts.append(span.start_char)
    ends = [*starts[1:], len(document.content)]
    return list(zip(starts, ends, strict=True))


class HeadingAwareChunker(_PackingChunker):
    """Never crosses a heading boundary; packs paragraphs within each section.

    Uses ``Document.structure`` headings (Markdown ``#`` headings, DOCX heading styles).
    A document without headings behaves exactly like :class:`ParagraphChunker`. Small
    sections yield small chunks by design.
    """

    def _spans(self, document: Document) -> list[Span]:
        content = document.content
        spans: list[Span] = []
        for lo, hi in _section_bounds(document):
            spans.extend(self._pack_range(content, paragraph_spans(content, lo, hi)))
        return spans
