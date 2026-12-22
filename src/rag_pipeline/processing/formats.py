"""Supported formats, extension mapping and file-signature verification."""

from dataclasses import dataclass

from rag_pipeline.domain import ErrorCode, PipelineException, PipelineStage

TEXT = "text/plain"
MARKDOWN = "text/markdown"
PDF = "application/pdf"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

EXTENSION_MEDIA_TYPES: dict[str, str] = {
    ".txt": TEXT,
    ".md": MARKDOWN,
    ".markdown": MARKDOWN,
    ".pdf": PDF,
    ".docx": DOCX,
}
SUPPORTED_EXTENSIONS = frozenset(EXTENSION_MEDIA_TYPES)

_PDF_MAGIC = b"%PDF-"
_ZIP_MAGIC = b"PK\x03\x04"
_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_BINARY_MAGICS = (
    _PDF_MAGIC,
    _ZIP_MAGIC,
    _OLE_MAGIC,
    b"\x7fELF",
    b"MZ",
    b"\x89PNG",
    b"GIF8",
    b"\xff\xd8\xff",
    b"\x1f\x8b",
)
_SNIFF_BYTES = 8192


@dataclass(frozen=True, slots=True)
class FormatError:
    """Why a payload does not match its claimed media type."""

    code: ErrorCode
    message: str


def _check_pdf(data: bytes, head: bytes) -> FormatError | None:
    if _PDF_MAGIC in data[:1024]:
        return None
    return FormatError(ErrorCode.INVALID_INPUT, "content is not a PDF (signature mismatch)")


def _check_docx(data: bytes, head: bytes) -> FormatError | None:
    if head.startswith(_OLE_MAGIC):
        return FormatError(
            ErrorCode.ENCRYPTED, "OLE container: an encrypted OOXML file or a legacy Office format"
        )
    if head.startswith(_ZIP_MAGIC):
        return None
    return FormatError(ErrorCode.INVALID_INPUT, "content is not a DOCX (signature mismatch)")


def _check_text(data: bytes, head: bytes) -> FormatError | None:
    if head.startswith(_BINARY_MAGICS) or b"\x00" in head:
        return FormatError(
            ErrorCode.INVALID_INPUT, "content looks binary, not text (signature mismatch)"
        )
    return None


_CHECKS = {PDF: _check_pdf, DOCX: _check_docx, TEXT: _check_text, MARKDOWN: _check_text}


def check_signature(media_type: str, data: bytes) -> FormatError | None:
    """Return ``None`` if ``data`` is plausible for ``media_type``, else the reason it is not."""
    check = _CHECKS.get(media_type)
    if check is None:
        return FormatError(ErrorCode.UNSUPPORTED, f"unsupported media type {media_type!r}")
    return check(data, data[:_SNIFF_BYTES])


def detect_media_type(file_name: str, data: bytes, *, source_uri: str) -> str:
    """Map a file name to a media type and verify the content signature agrees.

    Raises ``PipelineException`` (stage ``load``) for unknown extensions and for
    extension/signature mismatches.
    """
    extension = "." + file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
    media_type = EXTENSION_MEDIA_TYPES.get(extension)
    if media_type is None:
        raise PipelineException.of(
            ErrorCode.UNSUPPORTED,
            PipelineStage.LOAD,
            f"unsupported file extension {extension or '(none)'!r}",
            source_uri=source_uri,
        )
    problem = check_signature(media_type, data)
    if problem is not None:
        raise PipelineException.of(
            problem.code, PipelineStage.LOAD, problem.message, source_uri=source_uri
        )
    return media_type
