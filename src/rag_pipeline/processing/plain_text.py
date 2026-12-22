"""UTF-8 plain-text and Markdown parsers sharing one normalising pipeline."""

from rag_pipeline.domain import (
    BlockKind,
    Document,
    ErrorCode,
    PipelineException,
    PipelineStage,
    RawDocument,
)
from rag_pipeline.domain.primitives import sha256_bytes_hex
from rag_pipeline.processing.blocks import merge_metadata, structure_from_text
from rag_pipeline.processing.formats import MARKDOWN, TEXT, check_signature
from rag_pipeline.processing.limits import ParserLimits
from rag_pipeline.processing.normalize import normalize_text


def _fail(code: ErrorCode, message: str, uri: str) -> PipelineException:
    return PipelineException.of(code, PipelineStage.PARSE, message, source_uri=uri)


def parse_text_document(raw: RawDocument, *, markdown: bool, limits: ParserLimits) -> Document:
    """Decode strictly as UTF-8, normalise, and derive structure from canonical text."""
    uri = raw.source.uri
    media_type = raw.source.media_type
    if media_type not in (TEXT, MARKDOWN):
        raise _fail(ErrorCode.UNSUPPORTED, f"unsupported media type {media_type!r}", uri)
    problem = check_signature(TEXT, raw.data)
    if problem is not None:
        raise _fail(problem.code, problem.message, uri)
    try:
        decoded = raw.data.decode("utf-8")
    except UnicodeDecodeError:
        raise _fail(ErrorCode.INVALID_INPUT, "content is not valid UTF-8", uri) from None
    if "\x00" in decoded:
        raise _fail(ErrorCode.INVALID_INPUT, "content is blank or contains NUL characters", uri)
    normalized = normalize_text(decoded)
    if not normalized.text:
        raise _fail(ErrorCode.INVALID_INPUT, "content is blank or contains NUL characters", uri)
    if len(normalized.text) > limits.max_extracted_chars:
        raise _fail(
            ErrorCode.LIMIT_EXCEEDED,
            f"text exceeds the limit of {limits.max_extracted_chars} characters",
            uri,
        )
    structure = structure_from_text(normalized.text, markdown=markdown)
    metadata = raw.metadata
    if markdown:
        first_h1 = next(
            (
                normalized.text[s.start_char : s.end_char].lstrip("# ").strip()
                for s in structure
                if s.kind is BlockKind.HEADING and s.level == 1
            ),
            None,
        )
        metadata = merge_metadata(metadata, title=first_h1 if metadata.title is None else None)
    warnings = (
        (f"{normalized.controls_removed} invalid control character(s) removed",)
        if normalized.controls_removed
        else ()
    )
    return Document.create(
        source=raw.source,
        content=normalized.text,
        metadata=metadata,
        source_hash=sha256_bytes_hex(raw.data),
        structure=structure,
        warnings=warnings,
    )


class PlainTextParser:
    """Parses UTF-8 text. Also accepts Markdown as plain text (no structure beyond paragraphs)."""

    def __init__(self, limits: ParserLimits | None = None) -> None:
        self._limits = limits or ParserLimits()

    def supports(self, media_type: str | None) -> bool:
        """Plain text and Markdown are accepted; unknown media types are not."""
        return media_type in (TEXT, MARKDOWN)

    def parse(self, raw: RawDocument) -> Document:
        """Decode and normalise ``raw`` into a canonical :class:`Document`."""
        return parse_text_document(raw, markdown=False, limits=self._limits)


class MarkdownParser:
    """Parses Markdown, recognising headings, lists, tables and fenced code blocks."""

    def __init__(self, limits: ParserLimits | None = None) -> None:
        self._limits = limits or ParserLimits()

    def supports(self, media_type: str | None) -> bool:
        """Only ``text/markdown``."""
        return media_type == MARKDOWN

    def parse(self, raw: RawDocument) -> Document:
        """Decode, normalise and extract Markdown structure; the first H1 becomes the title."""
        if raw.source.media_type != MARKDOWN:
            raise _fail(
                ErrorCode.UNSUPPORTED,
                f"unsupported media type {raw.source.media_type!r}",
                raw.source.uri,
            )
        return parse_text_document(raw, markdown=True, limits=self._limits)
