"""Span primitives over canonical text. All spans are ``(start, end)`` offsets into ``content``."""

import re
from collections.abc import Iterator, Sequence

Span = tuple[int, int]

_PARAGRAPH_BREAK = re.compile(r"\n[ \t\r]*\n\s*")
# A sentence ends after . ! ? \u2026 (optionally followed by closing quotes/brackets) plus
# whitespace; a "." is not a boundary when the next word starts lower-case (e.g. "e.g. the").
# CJK terminators end a sentence without needing whitespace. Blank lines always end one.
_SENTENCE_BREAK = re.compile(
    r"""(?:
        \.+["'\u201d\u2019)\]]*\s++(?![a-z])
      | [!?\u2026]+["'\u201d\u2019)\]]*\s++
      | [\u3002\uff01\uff1f]+["'\u201d\u2019)\]]*\s*
      | \n[ \t\r]*\n\s*
    )""",
    re.VERBOSE,
)


def trim(content: str, start: int, end: int) -> Span | None:
    """Shrink ``[start, end)`` to exclude surrounding whitespace; ``None`` if nothing remains."""
    while start < end and content[start].isspace():
        start += 1
    while end > start and content[end - 1].isspace():
        end -= 1
    return (start, end) if end > start else None


def _split(content: str, pattern: re.Pattern[str], lo: int, hi: int) -> list[Span]:
    spans: list[Span] = []
    cursor = lo
    for match in pattern.finditer(content, lo, hi):
        if span := trim(content, cursor, match.end()):
            spans.append(span)
        cursor = match.end()
    if span := trim(content, cursor, hi):
        spans.append(span)
    return spans


def paragraph_spans(content: str, lo: int, hi: int) -> list[Span]:
    """Blank-line separated paragraphs inside ``[lo, hi)``, whitespace-trimmed."""
    spans: list[Span] = []
    cursor = lo
    for match in _PARAGRAPH_BREAK.finditer(content, lo, hi):
        if span := trim(content, cursor, match.start()):
            spans.append(span)
        cursor = match.end()
    if span := trim(content, cursor, hi):
        spans.append(span)
    return spans


def sentence_spans(content: str, lo: int, hi: int) -> list[Span]:
    """Heuristic sentences inside ``[lo, hi)``, whitespace-trimmed. Abbreviations may over-split."""
    return _split(content, _SENTENCE_BREAK, lo, hi)


def window_spans(content: str, lo: int, hi: int, *, size: int, overlap: int) -> list[Span]:
    """Fixed windows of at most ``size`` characters with ``overlap`` characters of overlap.

    Cuts prefer whitespace in the last quarter of a window so words are not split
    unless a single token is longer than the window. Nothing is dropped.
    """
    spans: list[Span] = []
    start = lo
    if lo >= hi:
        return spans
    while True:  # every iteration either returns via break or leaves start < hi
        while start < hi and content[start].isspace():
            start += 1
        if start >= hi:
            break
        end = min(start + size, hi)
        if end < hi:
            floor = start + (size * 3) // 4
            cut = max(content.rfind(" ", floor, end), content.rfind("\n", floor, end))
            if cut > start:
                end = cut
        stop = end  # content[start] is not whitespace, so this loop always stops at > start
        while content[stop - 1].isspace():
            stop -= 1
        spans.append((start, stop))
        if end >= hi:
            break
        next_start = max(end - overlap, start + 1)
        if next_start < end and not content[next_start - 1].isspace():
            probe = next_start
            while probe < end and not content[probe].isspace():
                probe += 1
            while probe < end and content[probe].isspace():
                probe += 1
            if probe < end:
                next_start = probe
        start = next_start
    return spans


def refine(content: str, units: Sequence[Span], *, max_chars: int, overlap: int) -> Iterator[Span]:
    """Guarantee every unit fits ``max_chars`` by splitting oversize ones hierarchically.

    A too-long unit is split into sentences; a sentence that is still too long is
    split into overlapping windows. Content is never truncated.
    """
    for start, end in units:
        if end - start <= max_chars:
            yield (start, end)
            continue
        for s_start, s_end in sentence_spans(content, start, end):
            if s_end - s_start <= max_chars:
                yield (s_start, s_end)
            else:
                yield from window_spans(content, s_start, s_end, size=max_chars, overlap=overlap)


def pack(units: Sequence[Span], *, max_chars: int, overlap_chars: int) -> list[Span]:
    """Greedily merge consecutive units into spans of at most ``max_chars``.

    Each following span re-includes trailing units of the previous one whose total
    extent is at most ``overlap_chars`` (overlap is whole-unit, never mid-unit) and
    always advances by at least one new unit.
    """
    packed: list[Span] = []
    i = 0
    count = len(units)
    while i < count:
        j = i
        while j + 1 < count and units[j + 1][1] - units[i][0] <= max_chars:
            j += 1
        packed.append((units[i][0], units[j][1]))
        if j == count - 1:
            break
        k = i + 1
        while k <= j and (
            units[j][1] - units[k][0] > overlap_chars or units[j + 1][1] - units[k][0] > max_chars
        ):
            k += 1
        i = k
    return packed
