"""PDF parser (optional dependency: ``pypdf``).

Only the text layer is read. OCR is never attempted; pages that carry images but no
text are reported. Scripts, launch actions and embedded files are never executed.
"""

from io import BytesIO

from rag_pipeline.domain import (
    BlockKind,
    Document,
    ErrorCode,
    PipelineException,
    PipelineStage,
    RawDocument,
)
from rag_pipeline.domain.primitives import sha256_bytes_hex
from rag_pipeline.processing.blocks import Block, assemble_blocks, merge_metadata
from rag_pipeline.processing.formats import PDF, check_signature
from rag_pipeline.processing.limits import ParserLimits

try:
    import pypdf
except ImportError:  # pragma: no cover - exercised by monkeypatching in tests
    pypdf = None  # type: ignore[assignment]

_MAX_PAGE_WARNINGS = 20


def pdf_support_available() -> bool:
    """Whether the optional ``pypdf`` dependency is installed."""
    return pypdf is not None


def _fail(code: ErrorCode, message: str, uri: str) -> PipelineException:
    return PipelineException.of(code, PipelineStage.PARSE, message, source_uri=uri)


def _page_has_images(page: "pypdf.PageObject") -> bool:
    try:
        resources = page.get("/Resources")
        xobjects = resources.get_object().get("/XObject") if resources is not None else None
        if xobjects is None:
            return False
        return any(
            obj.get_object().get("/Subtype") == "/Image" for obj in xobjects.get_object().values()
        )
    except Exception:
        return False


def _open_reader(raw: RawDocument, limits: ParserLimits) -> "pypdf.PdfReader":
    """Open the PDF and enforce encryption and page-count rules."""
    uri = raw.source.uri
    if pypdf is None:
        raise _fail(
            ErrorCode.DEPENDENCY_MISSING,
            "PDF support requires the optional dependency: "
            "pip install 'rag-document-pipeline[pdf]'",
            uri,
        )
    try:
        reader = pypdf.PdfReader(BytesIO(raw.data), strict=False)
        encrypted = reader.is_encrypted
        page_count = 0 if encrypted else len(reader.pages)
    except Exception:
        raise _fail(ErrorCode.CORRUPTED, "PDF is malformed or corrupted", uri) from None
    if encrypted:
        raise _fail(ErrorCode.ENCRYPTED, "PDF is encrypted; decryption is not attempted", uri)
    if page_count == 0:
        raise _fail(ErrorCode.EMPTY, "PDF has no pages", uri)
    if page_count > limits.max_pdf_pages:
        raise _fail(
            ErrorCode.LIMIT_EXCEEDED,
            f"PDF has {page_count} pages; the limit is {limits.max_pdf_pages}",
            uri,
        )
    return reader


def _extract_blocks(
    reader: "pypdf.PdfReader", limits: ParserLimits, uri: str
) -> tuple[list[Block], list[str], int]:
    """Extract one block per text-bearing page; returns blocks, warnings, image-only page count."""
    blocks: list[Block] = []
    warnings: list[str] = []
    image_pages = 0
    total_chars = 0
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            raise _fail(
                ErrorCode.CORRUPTED, f"cannot extract text from page {number}", uri
            ) from None
        total_chars += len(text)
        if total_chars > limits.max_extracted_chars:
            raise _fail(
                ErrorCode.LIMIT_EXCEEDED,
                f"extracted text exceeds the limit of {limits.max_extracted_chars} characters",
                uri,
            )
        if text.strip():
            blocks.append(Block(BlockKind.PARAGRAPH, text, page=number))
            continue
        has_images = _page_has_images(page)
        image_pages += has_images
        if len(warnings) < _MAX_PAGE_WARNINGS:
            detail = "contains images; OCR is not performed" if has_images else "is blank"
            warnings.append(f"page {number} has no extractable text and {detail}")
    return blocks, warnings, image_pages


class PdfParser:
    """Extracts per-page text with page numbers; encrypted or image-only files are errors."""

    def __init__(self, limits: ParserLimits | None = None) -> None:
        self._limits = limits or ParserLimits()

    def supports(self, media_type: str | None) -> bool:
        """Only ``application/pdf``."""
        return media_type == PDF

    def parse(self, raw: RawDocument) -> Document:
        """Parse ``raw`` or raise a typed ``PipelineException`` (stage ``parse``)."""
        uri = raw.source.uri
        if raw.source.media_type != PDF:
            raise _fail(
                ErrorCode.UNSUPPORTED, f"unsupported media type {raw.source.media_type!r}", uri
            )
        problem = check_signature(PDF, raw.data)
        if problem is not None:
            raise _fail(problem.code, problem.message, uri)
        reader = _open_reader(raw, self._limits)
        blocks, warnings, image_pages = _extract_blocks(reader, self._limits, uri)
        assembled = assemble_blocks(
            blocks, max_chars=self._limits.max_extracted_chars, source_uri=uri
        )
        if not assembled.content:
            if image_pages:
                raise _fail(
                    ErrorCode.UNSUPPORTED,
                    f"no extractable text; {image_pages} page(s) are image-only "
                    "and OCR is not performed",
                    uri,
                )
            raise _fail(ErrorCode.EMPTY, "PDF contains no extractable text", uri)
        if assembled.controls_removed:
            warnings.append(f"{assembled.controls_removed} invalid control character(s) removed")
        if b"/JavaScript" in raw.data or b"/Launch" in raw.data:
            warnings.append("document declares JavaScript/launch actions; never executed")
        info = reader.metadata
        metadata = merge_metadata(
            raw.metadata,
            title=info.title if info else None,
            author=info.author if info else None,
            attributes={"page_count": len(reader.pages)},
        )
        return Document.create(
            source=raw.source,
            content=assembled.content,
            metadata=metadata,
            source_hash=sha256_bytes_hex(raw.data),
            structure=assembled.structure,
            warnings=tuple(warnings),
        )
