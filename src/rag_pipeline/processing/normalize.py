"""Deterministic text normalisation producing canonical document content.

``NORMALIZATION_VERSION`` identifies these rules. Changing the rules changes
canonical text, therefore ``content_hash`` and every derived identifier. That is
an intentional, documented identity change (see docs/ingestion.md).
"""

import re
import unicodedata
from dataclasses import dataclass

NORMALIZATION_VERSION = "1"

_LINE_BREAKS = {"\r\n": "\n", "\r": "\n", "\x0b": "\n", "\x85": "\n", "\u2028": "\n"}
_PARAGRAPH_BREAKS = ("\x0c", "\u2029")
_TRAILING_BLANKS = re.compile(r"[ \t]+(?=\n)|[ \t]+\Z")
_BLANK_RUNS = re.compile(r"\n{3,}")
_REMOVABLE = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x84\x86-\x9f﻿]")


@dataclass(frozen=True, slots=True)
class NormalizedText:
    """Canonical text plus how many invalid control characters were removed."""

    text: str
    controls_removed: int


def normalize_text(text: str) -> NormalizedText:
    """Normalise ``text`` to canonical form.

    Steps, in order: line-break unification (CRLF, CR, VT, NEL, U+2028 -> ``\\n``;
    form feed and U+2029 -> blank line), removal of C0/C1 control characters other
    than tab/newline and of U+FEFF, Unicode NFC, trailing-blank removal per line,
    collapsing three or more newlines to one blank line, and trimming the ends.
    Meaningful content is preserved: internal spacing and indentation, tabs,
    zero-width joiners (needed by several scripts), bidi marks and NBSP are kept.
    The function is idempotent.
    """
    for source, target in _LINE_BREAKS.items():
        text = text.replace(source, target)
    for source in _PARAGRAPH_BREAKS:
        text = text.replace(source, "\n\n")
    removed = len(_REMOVABLE.findall(text))
    text = _REMOVABLE.sub("", text)
    text = unicodedata.normalize("NFC", text)
    text = _TRAILING_BLANKS.sub("", text)
    text = _BLANK_RUNS.sub("\n\n", text)
    return NormalizedText(text=text.strip(), controls_removed=removed)


def clean_label(value: object, max_chars: int) -> str | None:
    """Sanitise a metadata string: normalise, collapse whitespace, bound the length.

    Returns ``None`` for non-strings and values that end up empty.
    """
    if not isinstance(value, str):
        return None
    collapsed = " ".join(normalize_text(value).text.split())
    if not collapsed:
        return None
    return collapsed[:max_chars]
