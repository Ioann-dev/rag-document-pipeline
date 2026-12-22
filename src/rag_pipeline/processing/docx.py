"""DOCX parser (optional dependency: ``python-docx``).

The archive is inspected *before* any XML is parsed: entry count, declared expanded
size and per-entry compression ratio are bounded. Macros, external relationships and
embedded objects are never loaded or followed; they are reported as warnings.
"""

import zipfile
from io import BytesIO
from typing import TYPE_CHECKING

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
from rag_pipeline.processing.formats import DOCX, check_signature
from rag_pipeline.processing.limits import ParserLimits

try:
    import docx as python_docx
    from docx.text.paragraph import Paragraph
except ImportError:  # pragma: no cover - exercised by monkeypatching in tests
    python_docx = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from docx.table import Table

_RATIO_CHECK_MIN_BYTES = 100_000
_MAX_RELS_BYTES = 1_000_000


def docx_support_available() -> bool:
    """Whether the optional ``python-docx`` dependency is installed."""
    return python_docx is not None


def _fail(code: ErrorCode, message: str, uri: str) -> PipelineException:
    return PipelineException.of(code, PipelineStage.PARSE, message, source_uri=uri)


def _inspect_archive(data: bytes, limits: ParserLimits, uri: str) -> list[str]:
    """Validate archive limits and return advisory warnings. Reads no entry content except rels."""
    try:
        archive = zipfile.ZipFile(BytesIO(data))
        entries = archive.infolist()
    except (zipfile.BadZipFile, ValueError, OSError):
        raise _fail(ErrorCode.CORRUPTED, "DOCX archive is malformed or corrupted", uri) from None
    if len(entries) > limits.max_docx_entries:
        raise _fail(
            ErrorCode.LIMIT_EXCEEDED,
            f"archive has {len(entries)} entries; the limit is {limits.max_docx_entries}",
            uri,
        )
    total = 0
    for entry in entries:
        if entry.flag_bits & 0x1:
            raise _fail(ErrorCode.ENCRYPTED, "DOCX archive contains encrypted entries", uri)
        total += entry.file_size
        if total > limits.max_docx_uncompressed_bytes:
            raise _fail(
                ErrorCode.LIMIT_EXCEEDED,
                f"archive expands beyond {limits.max_docx_uncompressed_bytes} bytes",
                uri,
            )
        if (
            entry.file_size >= _RATIO_CHECK_MIN_BYTES
            and entry.file_size > entry.compress_size * limits.max_compression_ratio
        ):
            raise _fail(
                ErrorCode.LIMIT_EXCEEDED,
                f"suspicious compression ratio (limit {limits.max_compression_ratio}:1)",
                uri,
            )
    names = {entry.filename for entry in entries}
    if "word/document.xml" not in names:
        raise _fail(ErrorCode.CORRUPTED, "archive is not a DOCX (word/document.xml missing)", uri)

    warnings: list[str] = []
    if any(name.lower().endswith("vbaproject.bin") for name in names):
        warnings.append("document contains macros; they are never executed")
    images = sum(1 for name in names if name.startswith("word/media/"))
    if images:
        warnings.append(f"{images} embedded image(s) not processed (OCR is not performed)")
    if any(name.startswith("word/embeddings/") for name in names):
        warnings.append("embedded objects are ignored")
    rels = "word/_rels/document.xml.rels"
    if rels in names and archive.getinfo(rels).file_size <= _MAX_RELS_BYTES:
        external = archive.read(rels).count(b'TargetMode="External"')
        if external:
            warnings.append(f"{external} external reference(s) ignored; nothing is fetched")
    return warnings


def _paragraph_block(paragraph: "Paragraph") -> Block | None:
    text = paragraph.text
    if not text.strip():
        return None
    style = (paragraph.style.name if paragraph.style is not None else "") or ""
    lowered = style.lower()
    if lowered == "title":
        return Block(BlockKind.HEADING, text, level=1)
    if lowered.startswith("heading"):
        digits = "".join(ch for ch in lowered if ch.isdigit())
        level = min(max(int(digits), 1), 6) if digits else 1
        return Block(BlockKind.HEADING, text, level=level)
    p_pr = paragraph._p.pPr
    if lowered.startswith("list") or (p_pr is not None and p_pr.numPr is not None):
        return Block(BlockKind.LIST, f"- {text.strip()}")
    return Block(BlockKind.PARAGRAPH, text)


def _table_block(table: "Table") -> Block | None:
    rows: list[str] = []
    for row in table.rows:
        cells: list[str] = []
        previous = None
        for cell in row.cells:
            if cell._tc is previous:
                continue
            previous = cell._tc
            cells.append(" ".join(cell.text.split()))
        line = " | ".join(cells)
        if line.strip(" |"):
            rows.append(line)
    return Block(BlockKind.TABLE, "\n".join(rows)) if rows else None


class DocxParser:
    """Extracts headings, paragraphs, list items and tables in document order."""

    def __init__(self, limits: ParserLimits | None = None) -> None:
        self._limits = limits or ParserLimits()

    def supports(self, media_type: str | None) -> bool:
        """Only the OOXML wordprocessing media type."""
        return media_type == DOCX

    def parse(self, raw: RawDocument) -> Document:
        """Parse ``raw`` or raise a typed ``PipelineException`` (stage ``parse``)."""
        uri = raw.source.uri
        if raw.source.media_type != DOCX:
            raise _fail(
                ErrorCode.UNSUPPORTED, f"unsupported media type {raw.source.media_type!r}", uri
            )
        problem = check_signature(DOCX, raw.data)
        if problem is not None:
            raise _fail(problem.code, problem.message, uri)
        if python_docx is None:
            raise _fail(
                ErrorCode.DEPENDENCY_MISSING,
                "DOCX support requires the optional dependency: "
                "pip install 'rag-document-pipeline[docx]'",
                uri,
            )
        warnings = _inspect_archive(raw.data, self._limits, uri)
        try:
            document = python_docx.Document(BytesIO(raw.data))
            blocks: list[Block] = []
            for item in document.iter_inner_content():
                block = (
                    _paragraph_block(item) if isinstance(item, Paragraph) else _table_block(item)
                )
                if block is not None:
                    blocks.append(block)
            props = document.core_properties
            title, author, language = props.title, props.author, props.language
            created, modified = props.created, props.modified
        except Exception:
            raise _fail(
                ErrorCode.CORRUPTED, "DOCX content is malformed or corrupted", uri
            ) from None

        assembled = assemble_blocks(
            blocks, max_chars=self._limits.max_extracted_chars, source_uri=uri
        )
        if not assembled.content:
            has_images = any("embedded image" in warning for warning in warnings)
            raise _fail(
                ErrorCode.UNSUPPORTED if has_images else ErrorCode.EMPTY,
                "no extractable text; the document only contains images and OCR is not performed"
                if has_images
                else "DOCX contains no extractable text",
                uri,
            )
        if assembled.controls_removed:
            warnings.append(f"{assembled.controls_removed} invalid control character(s) removed")
        attributes: dict[str, str | int | float | bool] = {}
        if created is not None:
            attributes["created_at"] = created.isoformat()
        if modified is not None:
            attributes["modified_at"] = modified.isoformat()
        metadata = merge_metadata(
            raw.metadata, title=title, author=author, language=language, attributes=attributes
        )
        return Document.create(
            source=raw.source,
            content=assembled.content,
            metadata=metadata,
            source_hash=sha256_bytes_hex(raw.data),
            structure=assembled.structure,
            warnings=tuple(warnings),
        )
