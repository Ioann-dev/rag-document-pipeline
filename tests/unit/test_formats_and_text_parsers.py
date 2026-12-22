import pytest

from rag_pipeline.domain import (
    BlockKind,
    DocumentMetadata,
    DocumentSource,
    ErrorCode,
    PipelineException,
    RawDocument,
    SourceKind,
    sha256_hex,
)
from rag_pipeline.domain.primitives import sha256_bytes_hex
from rag_pipeline.processing import MarkdownParser, ParserLimits, PlainTextParser
from rag_pipeline.processing.formats import (
    DOCX,
    MARKDOWN,
    PDF,
    TEXT,
    check_signature,
    detect_media_type,
)


def raw(data: bytes, media_type: str | None = TEXT, uri: str = "file:///a.txt") -> RawDocument:
    source = DocumentSource(uri=uri, kind=SourceKind.FILE, loader="t", media_type=media_type)
    return RawDocument(source=source, data=data)


def code_of(info: pytest.ExceptionInfo[PipelineException]) -> ErrorCode:
    return info.value.error.code


class TestFormats:
    @pytest.mark.parametrize(
        ("name", "data", "expected"),
        [
            ("a.txt", b"hello", TEXT),
            ("A.TXT", b"hello", TEXT),
            ("a.md", b"# hi", MARKDOWN),
            ("a.markdown", b"# hi", MARKDOWN),
            ("a.pdf", b"%PDF-1.7\n...", PDF),
            ("a.pdf", b"\n\n  junk before %PDF-1.4", PDF),
            ("a.docx", b"PK\x03\x04rest", DOCX),
        ],
    )
    def test_detects_supported_formats(self, name: str, data: bytes, expected: str) -> None:
        assert detect_media_type(name, data, source_uri="file:///x") == expected

    @pytest.mark.parametrize(
        ("name", "data", "code"),
        [
            ("a.exe", b"MZ", ErrorCode.UNSUPPORTED),
            ("noextension", b"x", ErrorCode.UNSUPPORTED),
            ("a.doc", b"x", ErrorCode.UNSUPPORTED),
            ("a.txt", b"%PDF-1.4 hidden pdf", ErrorCode.INVALID_INPUT),
            ("a.md", b"PK\x03\x04zip", ErrorCode.INVALID_INPUT),
            ("a.txt", b"hello\x00world", ErrorCode.INVALID_INPUT),
            ("a.txt", b"\x89PNG\r\n", ErrorCode.INVALID_INPUT),
            ("a.pdf", b"just text", ErrorCode.INVALID_INPUT),
            ("a.docx", b"just text", ErrorCode.INVALID_INPUT),
            ("a.docx", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", ErrorCode.ENCRYPTED),
        ],
    )
    def test_rejects_unsupported_and_mismatched(
        self, name: str, data: bytes, code: ErrorCode
    ) -> None:
        with pytest.raises(PipelineException) as info:
            detect_media_type(name, data, source_uri="file:///x")
        assert code_of(info) is code
        assert info.value.error.source_uri == "file:///x"

    def test_unknown_media_type_in_check_signature(self) -> None:
        problem = check_signature("image/png", b"x")
        assert problem is not None
        assert problem.code is ErrorCode.UNSUPPORTED


class TestTextParsing:
    def test_crlf_file_hash_differs_from_canonical_hash(self) -> None:
        data = b"line one\r\nline two\r\n"
        doc = PlainTextParser().parse(raw(data))
        assert doc.content == "line one\nline two"
        assert doc.source_hash == sha256_bytes_hex(data)
        assert doc.content_hash == sha256_hex(doc.content)
        assert doc.source_hash != doc.content_hash

    def test_line_ending_variants_share_canonical_identity(self) -> None:
        parser = PlainTextParser()
        lf = parser.parse(raw(b"a\nb\n"))
        crlf = parser.parse(raw(b"a\r\nb\r\n"))
        assert lf.content_hash == crlf.content_hash
        assert lf.document_id == crlf.document_id
        assert lf.source_hash != crlf.source_hash

    def test_unicode_forms_share_canonical_identity(self) -> None:
        parser = PlainTextParser()
        composed = parser.parse(raw("café".encode()))
        decomposed = parser.parse(raw("café".encode()))
        assert composed.content == decomposed.content
        assert composed.document_id == decomposed.document_id

    def test_multilingual_text_is_preserved(self) -> None:
        text = "Привет мир\n\n你好，世界\n\nمرحبا بالعالم"
        doc = PlainTextParser().parse(raw(text.encode()))
        assert doc.content == text
        assert [doc.content[s.start_char : s.end_char] for s in doc.structure] == text.split("\n\n")

    def test_bom_and_controls_are_normalised_with_a_warning(self) -> None:
        doc = PlainTextParser().parse(raw(b"\xef\xbb\xbfhello\x1b world"))
        assert doc.content == "hello world"
        assert doc.warnings == ("2 invalid control character(s) removed",)

    def test_same_source_same_hash_and_deterministic(self) -> None:
        a = PlainTextParser().parse(raw(b"stable"))
        b = PlainTextParser().parse(raw(b"stable"))
        assert a == b

    def test_structure_offsets_slice_canonical_content(self) -> None:
        doc = PlainTextParser().parse(raw(b"first para\r\nsame para\r\n\r\n\r\n\r\nsecond"))
        assert [doc.content[s.start_char : s.end_char] for s in doc.structure] == [
            "first para\nsame para",
            "second",
        ]

    def test_plain_parser_accepts_markdown_media_type_but_not_others(self) -> None:
        parser = PlainTextParser()
        assert parser.supports(MARKDOWN)
        assert not parser.supports(PDF)
        with pytest.raises(PipelineException) as info:
            parser.parse(raw(b"x", PDF))
        assert code_of(info) is ErrorCode.UNSUPPORTED

    @pytest.mark.parametrize(
        "data", [b"\xff\xfe\xfd", b"   \r\n\t ", b"a\x00b", b"%PDF-1.4 binary", b"\x1b\x1b"]
    )
    def test_invalid_input_is_rejected(self, data: bytes) -> None:
        with pytest.raises(PipelineException) as info:
            PlainTextParser().parse(raw(data))
        assert code_of(info) is ErrorCode.INVALID_INPUT
        assert info.value.error.source_uri == "file:///a.txt"

    def test_extracted_text_limit_is_enforced_at_the_boundary(self) -> None:
        parser = PlainTextParser(ParserLimits(max_extracted_chars=10))
        assert parser.parse(raw(b"x" * 10)).content == "x" * 10
        with pytest.raises(PipelineException) as info:
            parser.parse(raw(b"x" * 11))
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED


class TestMarkdownParsing:
    DATA = b"# Handbook\r\n\r\nIntro.\r\n\r\n## Setup\r\n\r\n- one\r\n- two\r\n"

    def test_structure_title_and_paths(self) -> None:
        doc = MarkdownParser().parse(raw(self.DATA, MARKDOWN, "file:///h.md"))
        assert doc.metadata.title == "Handbook"
        kinds = [s.kind for s in doc.structure]
        assert kinds == [BlockKind.HEADING, BlockKind.PARAGRAPH, BlockKind.HEADING, BlockKind.LIST]
        assert doc.structure[3].heading_path == ("Handbook", "Setup")

    def test_title_from_loader_metadata_wins(self) -> None:
        source = DocumentSource(
            uri="file:///h.md", kind=SourceKind.FILE, loader="t", media_type=MARKDOWN
        )
        loaded = RawDocument(
            source=source, data=self.DATA, metadata=DocumentMetadata(title="Given")
        )
        assert MarkdownParser().parse(loaded).metadata.title == "Given"

    def test_no_h1_means_no_title(self) -> None:
        doc = MarkdownParser().parse(raw(b"## Only h2\n\nbody", MARKDOWN))
        assert doc.metadata.title is None

    def test_supports_only_markdown(self) -> None:
        parser = MarkdownParser()
        assert parser.supports(MARKDOWN)
        assert not parser.supports(TEXT)
        with pytest.raises(PipelineException) as info:
            parser.parse(raw(b"x", TEXT))
        assert code_of(info) is ErrorCode.UNSUPPORTED

    def test_parser_limits_validate(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            ParserLimits(max_pdf_pages=0)
