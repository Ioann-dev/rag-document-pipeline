import unicodedata

import pytest

from rag_pipeline.processing import normalize_text
from rag_pipeline.processing.normalize import clean_label


class TestNormalizeText:
    def test_nfc_composes_combining_sequences(self) -> None:
        decomposed = "café"
        result = normalize_text(decomposed).text
        assert result == "café"
        assert unicodedata.is_normalized("NFC", result)

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("a\r\nb", "a\nb"),
            ("a\rb", "a\nb"),
            ("a\x0bb", "a\nb"),
            ("a\x85b", "a\nb"),
            ("a b", "a\nb"),
            ("a b", "a\n\nb"),
            ("a\x0cb", "a\n\nb"),
        ],
    )
    def test_line_and_paragraph_breaks_are_unified(self, raw: str, expected: str) -> None:
        assert normalize_text(raw).text == expected

    def test_invalid_controls_are_removed_and_counted_but_tab_and_newline_kept(self) -> None:
        result = normalize_text("a\x00b\x1bc\x7fd﻿e\tf\ng")
        assert result.text == "abcde\tf\ng"
        assert result.controls_removed == 4

    def test_bom_is_removed(self) -> None:
        assert normalize_text("﻿hello").text == "hello"

    def test_whitespace_is_controlled_but_formatting_is_preserved(self) -> None:
        text = "title   \n\n\n\n\n    indented code\n\tTabbed  \n\n\nend  "
        assert normalize_text(text).text == "title\n\n    indented code\n\tTabbed\n\nend"

    def test_inner_spacing_and_nbsp_are_preserved(self) -> None:
        assert normalize_text("a  b c").text == "a  b c"

    @pytest.mark.parametrize(
        "text",
        [
            "Привет, мир",
            "你好，世界。再见！",
            "مرحبا بالعالم",
            "नमस्ते दुनिया",
            "می‌خواهم",  # Persian ZWNJ is meaningful
            "👨‍👩‍👧 family",  # ZWJ emoji sequence
            "Ελληνικά και ñandú",
        ],
    )
    def test_multilingual_content_is_unchanged(self, text: str) -> None:
        result = normalize_text(text)
        assert result.text == text
        assert result.controls_removed == 0

    @pytest.mark.parametrize(
        "text",
        ["a\r\n\r\n\r\nb  \n", "﻿x\x00y", "café z", "  \n\n a \n\n\n\n b", "\x0c"],
    )
    def test_is_idempotent(self, text: str) -> None:
        once = normalize_text(text).text
        assert normalize_text(once).text == once

    def test_blank_input_normalises_to_empty(self) -> None:
        assert normalize_text(" \n\t \r\n").text == ""


class TestCleanLabel:
    def test_collapses_whitespace_and_bounds_length(self) -> None:
        assert clean_label("  A \n  title\x00 ", 50) == "A title"
        assert clean_label("x" * 500, 10) == "x" * 10

    @pytest.mark.parametrize("value", [None, 3, "", "  \x00 "])
    def test_rejects_non_strings_and_empty(self, value: object) -> None:
        assert clean_label(value, 10) is None
