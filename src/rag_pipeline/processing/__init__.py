"""processing package: parser contract, normalisation and format parsers."""

from rag_pipeline.processing.composite import CompositeParser, build_default_parser
from rag_pipeline.processing.docx import DocxParser, docx_support_available
from rag_pipeline.processing.interfaces import DocumentParser
from rag_pipeline.processing.limits import ParserLimits
from rag_pipeline.processing.normalize import NORMALIZATION_VERSION, NormalizedText, normalize_text
from rag_pipeline.processing.pdf import PdfParser, pdf_support_available
from rag_pipeline.processing.plain_text import MarkdownParser, PlainTextParser

__all__ = [
    "NORMALIZATION_VERSION",
    "CompositeParser",
    "DocumentParser",
    "DocxParser",
    "MarkdownParser",
    "NormalizedText",
    "ParserLimits",
    "PdfParser",
    "PlainTextParser",
    "build_default_parser",
    "docx_support_available",
    "normalize_text",
    "pdf_support_available",
]
