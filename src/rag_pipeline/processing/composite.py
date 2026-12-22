"""Parser selection by media type."""

from collections.abc import Sequence

from rag_pipeline.domain import Document, ErrorCode, PipelineException, PipelineStage, RawDocument
from rag_pipeline.processing.docx import DocxParser
from rag_pipeline.processing.interfaces import DocumentParser
from rag_pipeline.processing.limits import ParserLimits
from rag_pipeline.processing.pdf import PdfParser
from rag_pipeline.processing.plain_text import MarkdownParser, PlainTextParser


class CompositeParser:
    """Delegates to the first registered parser that supports the payload's media type."""

    def __init__(self, parsers: Sequence[DocumentParser]) -> None:
        self._parsers = tuple(parsers)

    def supports(self, media_type: str | None) -> bool:
        """Whether any registered parser supports ``media_type``."""
        return any(parser.supports(media_type) for parser in self._parsers)

    def parse(self, raw: RawDocument) -> Document:
        """Parse with the matching parser or raise ``UNSUPPORTED``."""
        for parser in self._parsers:
            if parser.supports(raw.source.media_type):
                return parser.parse(raw)
        raise PipelineException.of(
            ErrorCode.UNSUPPORTED,
            PipelineStage.PARSE,
            f"no parser registered for media type {raw.source.media_type!r}",
            source_uri=raw.source.uri,
        )


def build_default_parser(limits: ParserLimits | None = None) -> CompositeParser:
    """Markdown, PDF, DOCX and plain text; PDF/DOCX raise a typed error if their extra is absent."""
    limits = limits or ParserLimits()
    return CompositeParser(
        [MarkdownParser(limits), PdfParser(limits), DocxParser(limits), PlainTextParser(limits)]
    )
