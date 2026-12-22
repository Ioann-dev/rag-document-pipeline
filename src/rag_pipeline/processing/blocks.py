"""Turns blocks or canonical text into canonical content plus exact structure spans."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rag_pipeline.domain import (
    BlockKind,
    DocumentMetadata,
    ErrorCode,
    MetadataAttribute,
    PipelineException,
    PipelineStage,
    StructureSpan,
)
from rag_pipeline.processing.normalize import clean_label, normalize_text

_SEPARATOR = "\n\n"
_MAX_PATH_LABEL = 200
_MAX_PATH_DEPTH = 6


@dataclass(frozen=True, slots=True)
class Block:
    """A structural unit extracted by a format-specific parser (pre-normalisation)."""

    kind: BlockKind
    text: str
    page: int | None = None
    level: int | None = None


@dataclass(frozen=True, slots=True)
class Assembled:
    """Canonical content, structure spans and normalisation diagnostics."""

    content: str
    structure: tuple[StructureSpan, ...]
    controls_removed: int


class _HeadingTracker:
    """Maintains the heading path as headings of various levels are encountered."""

    def __init__(self) -> None:
        self._stack: list[tuple[int, str]] = []

    def enter(self, level: int, text: str) -> tuple[str, ...]:
        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        label = " ".join(text.split())[:_MAX_PATH_LABEL] or "(untitled)"
        self._stack.append((level, label))
        return self.path

    @property
    def path(self) -> tuple[str, ...]:
        return tuple(label for _, label in self._stack[-_MAX_PATH_DEPTH:])


def assemble_blocks(blocks: Sequence[Block], *, max_chars: int, source_uri: str) -> Assembled:
    """Normalise each block, join with a blank line and record exact spans.

    Blocks that are empty after normalisation are dropped. Spans are computed from
    the *assembled* string, so they are exact canonical offsets by construction.
    """
    parts: list[str] = []
    spans: list[StructureSpan] = []
    tracker = _HeadingTracker()
    cursor = 0
    removed = 0
    for block in blocks:
        normalized = normalize_text(block.text)
        removed += normalized.controls_removed
        if not normalized.text:
            continue
        if block.kind is BlockKind.HEADING:
            path = tracker.enter(block.level or 1, normalized.text)
        else:
            path = tracker.path
        start = cursor + (len(_SEPARATOR) if parts else 0)
        end = start + len(normalized.text)
        if end > max_chars:
            raise PipelineException.of(
                ErrorCode.LIMIT_EXCEEDED,
                PipelineStage.PARSE,
                f"extracted text exceeds the limit of {max_chars} characters",
                source_uri=source_uri,
            )
        parts.append(normalized.text)
        spans.append(
            StructureSpan(
                kind=block.kind,
                start_char=start,
                end_char=end,
                page=block.page,
                heading_path=path,
                level=block.level if block.kind is BlockKind.HEADING else None,
            )
        )
        cursor = end
    return Assembled("\n\n".join(parts), tuple(spans), removed)


_ATX = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^(```|~~~)")
_LIST_ITEM = re.compile(r"^\s{0,3}(?:[-*+]|\d{1,9}[.)])\s+\S")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)*\|?\s*$")


def structure_from_text(content: str, *, markdown: bool) -> tuple[StructureSpan, ...]:
    """Derive structure spans from already-canonical text.

    Plain text yields paragraphs (blank-line separated). Markdown additionally
    recognises ATX headings, list blocks, pipe tables and fenced code blocks. Offsets
    index ``content`` exactly.
    """
    lines: list[tuple[int, str]] = []
    position = 0
    for line in content.split("\n"):
        lines.append((position, line))
        position += len(line) + 1

    spans: list[StructureSpan] = []
    tracker = _HeadingTracker()
    index = 0
    while index < len(lines):
        start, line = lines[index]
        if not line.strip():
            index += 1
            continue
        kind = BlockKind.PARAGRAPH
        level: int | None = None
        last = index
        if markdown and (match := _ATX.match(line)):
            kind, level = BlockKind.HEADING, len(match.group(1))
        elif markdown and _FENCE.match(line):
            kind = BlockKind.CODE
            fence = line[:3]
            last = len(lines) - 1  # an unclosed fence runs to the end of the document
            for probe in range(index + 1, len(lines)):
                if lines[probe][1].startswith(fence):
                    last = probe
                    break
        else:
            last = _paragraph_end(lines, index, markdown=markdown)
            if markdown:
                kind = _classify_block(lines, index, last)
        end = lines[last][0] + len(lines[last][1])
        if kind is BlockKind.HEADING and level is not None:
            heading_match = _ATX.match(line)
            path = tracker.enter(level, heading_match.group(2) if heading_match else line)
        else:
            path = tracker.path
        spans.append(
            StructureSpan(kind=kind, start_char=start, end_char=end, heading_path=path, level=level)
        )
        index = last + 1
    return tuple(spans)


def _paragraph_end(lines: list[tuple[int, str]], index: int, *, markdown: bool) -> int:
    last = index
    while last + 1 < len(lines) and lines[last + 1][1].strip():
        nxt = lines[last + 1][1]
        if markdown and (_ATX.match(nxt) or _FENCE.match(nxt)):
            break
        last += 1
    return last


def _classify_block(lines: list[tuple[int, str]], first: int, last: int) -> BlockKind:
    if _LIST_ITEM.match(lines[first][1]):
        return BlockKind.LIST
    if last > first and "|" in lines[first][1] and _TABLE_RULE.match(lines[first + 1][1]):
        return BlockKind.TABLE
    return BlockKind.PARAGRAPH


def merge_metadata(
    base: DocumentMetadata,
    *,
    title: object = None,
    author: object = None,
    language: object = None,
    attributes: dict[str, str | int | float | bool] | None = None,
) -> DocumentMetadata:
    """Combine loader-supplied metadata with values extracted from a document.

    Extracted strings are sanitised (normalised, whitespace-collapsed, bounded) so
    hostile metadata cannot smuggle control characters or oversized values.
    """
    merged = {a.key: a.value for a in base.attributes} | (attributes or {})
    lang = clean_label(language, 35)
    if lang is not None and not re.fullmatch(r"[a-z]{2,3}(-[A-Za-z0-9]{2,8})*", lang):
        lang = None
    return DocumentMetadata(
        title=clean_label(title, 256) or base.title,
        author=clean_label(author, 256) or base.author,
        language=lang or base.language,
        tags=base.tags,
        attributes=tuple(MetadataAttribute(key=k, value=v) for k, v in merged.items()),
    )
