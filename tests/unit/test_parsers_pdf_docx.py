"""Real parser behaviour on synthetic PDF and DOCX files built in tests/builders.py."""

import pytest
from docx.document import Document as DocxDocument
from docx.enum.text import WD_BREAK
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Inches

from rag_pipeline.chunking import ParagraphChunker
from rag_pipeline.domain import (
    BlockKind,
    DocumentSource,
    ErrorCode,
    PipelineException,
    RawDocument,
    SourceKind,
)
from rag_pipeline.domain.primitives import sha256_bytes_hex
from rag_pipeline.processing import (
    DocxParser,
    ParserLimits,
    PdfParser,
    build_default_parser,
    docx_support_available,
    pdf_support_available,
)
from rag_pipeline.processing import docx as docx_module
from rag_pipeline.processing import pdf as pdf_module
from rag_pipeline.processing.formats import DOCX, PDF, TEXT
from tests.builders import (
    add_zip_entries,
    encrypt_pdf,
    make_docx,
    make_pdf,
    make_zip,
    mark_entries_encrypted,
    tiny_png,
)


def raw(data: bytes, media_type: str = PDF, name: str = "a.pdf") -> RawDocument:
    source = DocumentSource(
        uri=f"file:///{name}", kind=SourceKind.FILE, loader="t", media_type=media_type
    )
    return RawDocument(source=source, data=data)


def code_of(info: pytest.ExceptionInfo[PipelineException]) -> ErrorCode:
    return info.value.error.code


class TestPdf:
    def test_dependency_flags(self) -> None:
        assert pdf_support_available()
        assert docx_support_available()

    def test_extracts_pages_with_exact_page_provenance(self) -> None:
        data = make_pdf(
            [["Alpha first page", "continues here"], ["Bravo second page"], ["Charlie third"]],
            title="  Synthetic   Report ",
            author="Test Author",
        )
        doc = PdfParser().parse(raw(data))
        assert doc.content == (
            "Alpha first page\ncontinues here\n\nBravo second page\n\nCharlie third"
        )
        assert [(s.page, doc.content[s.start_char : s.end_char]) for s in doc.structure] == [
            (1, "Alpha first page\ncontinues here"),
            (2, "Bravo second page"),
            (3, "Charlie third"),
        ]
        assert doc.metadata.title == "Synthetic Report"
        assert doc.metadata.author == "Test Author"
        assert doc.metadata.attribute("page_count") == 3
        assert doc.source_hash == sha256_bytes_hex(data)
        assert doc.content_hash != doc.source_hash

    def test_latin1_text_and_special_characters(self) -> None:
        doc = PdfParser().parse(raw(make_pdf([["Café été (nested) back\\slash"]])))
        assert doc.content == "Café été (nested) back\\slash"

    def test_chunks_from_pdf_carry_page_numbers(self) -> None:
        doc = PdfParser().parse(raw(make_pdf([["Page one body"], ["Page two body"]])))
        chunks = ParagraphChunker(max_chars=20).chunk(doc)
        assert [(c.page_start, c.page_end) for c in chunks] == [(1, 1), (2, 2)]
        assert all(c.matches(doc) for c in chunks)

    def test_blank_pages_are_reported_not_hidden(self) -> None:
        doc = PdfParser().parse(raw(make_pdf([["Real text"], [], ["More text"]])))
        assert doc.warnings == ("page 2 has no extractable text and is blank",)
        assert [s.page for s in doc.structure] == [1, 3]

    def test_image_page_in_mixed_document_is_reported_without_ocr(self) -> None:
        data = make_pdf([["Real text"], []], image_pages=frozenset({1}))
        doc = PdfParser().parse(raw(data))
        assert doc.warnings == (
            "page 2 has no extractable text and contains images; OCR is not performed",
        )

    def test_image_only_pdf_is_an_explicit_unsupported_error(self) -> None:
        with pytest.raises(PipelineException) as info:
            PdfParser().parse(raw(make_pdf([[], []], image_pages=frozenset({0, 1}))))
        assert code_of(info) is ErrorCode.UNSUPPORTED
        assert "OCR is not performed" in info.value.error.message

    def test_pdf_without_any_text_or_images_is_empty(self) -> None:
        with pytest.raises(PipelineException) as info:
            PdfParser().parse(raw(make_pdf([[], []])))
        assert code_of(info) is ErrorCode.EMPTY

    def test_encrypted_pdf_is_rejected_without_decryption(self) -> None:
        with pytest.raises(PipelineException) as info:
            PdfParser().parse(raw(encrypt_pdf(make_pdf([["secret text"]]))))
        assert code_of(info) is ErrorCode.ENCRYPTED

    @pytest.mark.parametrize(
        "data",
        [
            b"%PDF-1.4\nthis is not a real pdf body",
            b"%PDF-1.4\n" + b"\x00\x01\x02garbage" * 50,
            make_pdf([["x"]])[:60],
        ],
    )
    def test_malformed_pdfs_raise_corrupted(self, data: bytes) -> None:
        with pytest.raises(PipelineException) as info:
            PdfParser().parse(raw(data))
        assert code_of(info) in (ErrorCode.CORRUPTED, ErrorCode.EMPTY)

    def test_wrong_signature_and_media_type(self) -> None:
        with pytest.raises(PipelineException) as info:
            PdfParser().parse(raw(b"plain text, not a pdf"))
        assert code_of(info) is ErrorCode.INVALID_INPUT
        with pytest.raises(PipelineException) as info:
            PdfParser().parse(raw(make_pdf([["x"]]), TEXT))
        assert code_of(info) is ErrorCode.UNSUPPORTED

    def test_page_limit_boundary(self) -> None:
        data = make_pdf([["p"]] * 3)
        assert len(PdfParser(ParserLimits(max_pdf_pages=3)).parse(raw(data)).structure) == 3
        with pytest.raises(PipelineException) as info:
            PdfParser(ParserLimits(max_pdf_pages=2)).parse(raw(data))
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED

    def test_extracted_text_limit(self) -> None:
        data = make_pdf([["x" * 60], ["y" * 60]])
        with pytest.raises(PipelineException) as info:
            PdfParser(ParserLimits(max_extracted_chars=100)).parse(raw(data))
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED

    def test_javascript_is_flagged_and_never_executed(self) -> None:
        doc = PdfParser().parse(raw(make_pdf([["body"]], javascript=True)))
        assert "document declares JavaScript/launch actions; never executed" in doc.warnings

    def test_missing_optional_dependency_is_a_typed_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(pdf_module, "pypdf", None)
        assert not pdf_support_available()
        with pytest.raises(PipelineException) as info:
            PdfParser().parse(raw(make_pdf([["x"]])))
        assert code_of(info) is ErrorCode.DEPENDENCY_MISSING
        assert "rag-document-pipeline[pdf]" in info.value.error.message


def build_rich(document: DocxDocument) -> None:
    document.core_properties.title = "Synthetic Spec"
    document.core_properties.author = "Test Author"
    document.core_properties.language = "en-US"
    document.add_heading("Overview", level=1)
    document.add_paragraph("Opening paragraph with some text.")
    document.add_heading("Details", level=2)
    document.add_paragraph("first item", style="List Bullet")
    document.add_paragraph("second item", style="List Bullet")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "alpha"
    table.cell(1, 1).text = "1"
    document.add_paragraph("Closing paragraph.")


class TestDocx:
    def test_structure_headings_lists_tables_and_metadata(self) -> None:
        data = make_docx(build_rich)
        doc = DocxParser().parse(raw(data, DOCX, "spec.docx"))
        assert doc.content == (
            "Overview\n\nOpening paragraph with some text.\n\nDetails\n\n"
            "- first item\n\n- second item\n\nName | Value\nalpha | 1\n\nClosing paragraph."
        )
        assert [(s.kind, doc.content[s.start_char : s.end_char]) for s in doc.structure] == [
            (BlockKind.HEADING, "Overview"),
            (BlockKind.PARAGRAPH, "Opening paragraph with some text."),
            (BlockKind.HEADING, "Details"),
            (BlockKind.LIST, "- first item"),
            (BlockKind.LIST, "- second item"),
            (BlockKind.TABLE, "Name | Value\nalpha | 1"),
            (BlockKind.PARAGRAPH, "Closing paragraph."),
        ]
        assert doc.structure[3].heading_path == ("Overview", "Details")
        assert doc.structure[0].level == 1
        assert doc.metadata.title == "Synthetic Spec"
        assert doc.metadata.author == "Test Author"
        assert doc.metadata.language == "en-US"
        assert doc.metadata.attribute("created_at") is not None
        assert doc.source_hash == sha256_bytes_hex(data)

    def test_title_style_is_a_level_one_heading(self) -> None:
        def build(document: DocxDocument) -> None:
            document.add_paragraph("The Title", style="Title")
            document.add_paragraph("body")

        doc = DocxParser().parse(raw(make_docx(build), DOCX))
        assert doc.structure[0].kind is BlockKind.HEADING
        assert doc.structure[1].heading_path == ("The Title",)

    def test_multilingual_text_survives(self) -> None:
        def build(document: DocxDocument) -> None:
            document.add_paragraph("Привет мир")
            document.add_paragraph("你好，世界")
            document.add_paragraph("café")

        doc = DocxParser().parse(raw(make_docx(build), DOCX))
        assert doc.content == "Привет мир\n\n你好，世界\n\ncafé"

    def test_merged_cells_are_not_repeated(self) -> None:
        def build(document: DocxDocument) -> None:
            table = document.add_table(rows=1, cols=3)
            merged = table.cell(0, 0).merge(table.cell(0, 1))
            merged.text = "wide"
            table.cell(0, 2).text = "end"

        doc = DocxParser().parse(raw(make_docx(build), DOCX))
        assert doc.content == "wide | end"

    def test_empty_table_rows_and_blank_paragraphs_are_dropped(self) -> None:
        def build(document: DocxDocument) -> None:
            document.add_paragraph("   ")
            document.add_table(rows=2, cols=2)
            document.add_paragraph("kept")
            document.paragraphs[-1].add_run().add_break(WD_BREAK.LINE)

        assert DocxParser().parse(raw(make_docx(build), DOCX)).content == "kept"

    def test_empty_document_is_an_explicit_error(self) -> None:
        with pytest.raises(PipelineException) as info:
            DocxParser().parse(raw(make_docx(), DOCX))
        assert code_of(info) is ErrorCode.EMPTY

    def test_image_only_document_is_unsupported_not_ocrd(
        self, tmp_path: pytest.TempPathFactory
    ) -> None:
        image = tmp_path / "pixel.png"  # type: ignore[operator]
        image.write_bytes(tiny_png())

        def build(document: DocxDocument) -> None:
            document.add_picture(str(image), width=Inches(1))

        with pytest.raises(PipelineException) as info:
            DocxParser().parse(raw(make_docx(build), DOCX))
        assert code_of(info) is ErrorCode.UNSUPPORTED
        assert "OCR is not performed" in info.value.error.message

    def test_images_macros_embeddings_and_external_references_are_reported(
        self, tmp_path: pytest.TempPathFactory
    ) -> None:
        image = tmp_path / "pixel.png"  # type: ignore[operator]
        image.write_bytes(tiny_png())

        def build(document: DocxDocument) -> None:
            document.add_paragraph("body text")
            document.add_picture(str(image))
            document.part.relate_to("https://example.invalid/x", RT.HYPERLINK, is_external=True)

        data = add_zip_entries(
            make_docx(build), {"word/vbaProject.bin": b"macro", "word/embeddings/o.bin": b"obj"}
        )
        doc = DocxParser().parse(raw(data, DOCX))
        assert doc.warnings == (
            "document contains macros; they are never executed",
            "1 embedded image(s) not processed (OCR is not performed)",
            "embedded objects are ignored",
            "1 external reference(s) ignored; nothing is fetched",
        )

    def test_corrupted_archives(self) -> None:
        good = make_docx(build_rich)
        for data in (good[: len(good) // 2], b"PK\x03\x04 not really a zip", b"PK\x03\x04" * 3):
            with pytest.raises(PipelineException) as info:
                DocxParser().parse(raw(data, DOCX))
            assert code_of(info) is ErrorCode.CORRUPTED

    def test_zip_that_is_not_a_docx_is_corrupted(self) -> None:
        with pytest.raises(PipelineException) as info:
            DocxParser().parse(raw(make_zip({"hello.txt": b"hi"}), DOCX))
        assert code_of(info) is ErrorCode.CORRUPTED
        assert "word/document.xml" in info.value.error.message

    def test_invalid_document_xml_is_corrupted(self) -> None:
        data = make_zip({"word/document.xml": b"<not-closed", "[Content_Types].xml": b"<x/>"})
        with pytest.raises(PipelineException) as info:
            DocxParser().parse(raw(data, DOCX))
        assert code_of(info) is ErrorCode.CORRUPTED

    def test_ole_container_is_reported_as_encrypted_or_legacy(self) -> None:
        with pytest.raises(PipelineException) as info:
            DocxParser().parse(raw(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64, DOCX))
        assert code_of(info) is ErrorCode.ENCRYPTED

    def test_encrypted_archive_entries(self) -> None:
        data = mark_entries_encrypted(make_docx(build_rich))
        with pytest.raises(PipelineException) as info:
            DocxParser().parse(raw(data, DOCX))
        assert code_of(info) is ErrorCode.ENCRYPTED

    def test_entry_count_limit(self) -> None:
        entries = {f"word/f{i}.xml": b"<x/>" for i in range(12)} | {"word/document.xml": b"<x/>"}
        data = make_zip(entries)
        with pytest.raises(PipelineException) as info:
            DocxParser(ParserLimits(max_docx_entries=10)).parse(raw(data, DOCX))
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED
        assert "entries" in info.value.error.message

    def test_expanded_size_limit(self) -> None:
        data = make_zip({"word/document.xml": b"<x/>", "word/big.bin": b"A" * 50_000})
        with pytest.raises(PipelineException) as info:
            DocxParser(ParserLimits(max_docx_uncompressed_bytes=10_000)).parse(raw(data, DOCX))
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED
        assert "expands beyond" in info.value.error.message

    def test_compression_bomb_ratio_is_rejected_before_any_xml_is_parsed(self) -> None:
        bomb = make_zip({"word/document.xml": b"A" * 5_000_000})
        assert len(bomb) < 20_000  # tiny on disk, 5 MB expanded
        with pytest.raises(PipelineException) as info:
            DocxParser().parse(raw(bomb, DOCX))
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED
        assert "compression ratio" in info.value.error.message

    def test_small_highly_compressible_entries_are_not_flagged_as_bombs(self) -> None:
        data = make_zip({"hello.txt": b"A" * 50_000})  # below the ratio-check size floor
        with pytest.raises(PipelineException) as info:
            DocxParser(ParserLimits(max_compression_ratio=2)).parse(raw(data, DOCX))
        assert "compression ratio" not in info.value.error.message  # got further: not a DOCX

    def test_extracted_text_limit(self) -> None:
        def build(document: DocxDocument) -> None:
            document.add_paragraph("x" * 200)

        with pytest.raises(PipelineException) as info:
            DocxParser(ParserLimits(max_extracted_chars=100)).parse(raw(make_docx(build), DOCX))
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED

    def test_wrong_signature_and_media_type(self) -> None:
        with pytest.raises(PipelineException) as info:
            DocxParser().parse(raw(b"plain", DOCX))
        assert code_of(info) is ErrorCode.INVALID_INPUT
        with pytest.raises(PipelineException) as info:
            DocxParser().parse(raw(make_docx(build_rich), TEXT))
        assert code_of(info) is ErrorCode.UNSUPPORTED

    def test_missing_optional_dependency_is_a_typed_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(docx_module, "python_docx", None)
        assert not docx_support_available()
        with pytest.raises(PipelineException) as info:
            DocxParser().parse(raw(make_docx(build_rich), DOCX))
        assert code_of(info) is ErrorCode.DEPENDENCY_MISSING
        assert "rag-document-pipeline[docx]" in info.value.error.message


class TestCompositeParser:
    def test_routes_by_media_type(self) -> None:
        parser = build_default_parser()
        assert parser.supports(PDF) and parser.supports(DOCX) and parser.supports(TEXT)
        assert not parser.supports("image/png")
        assert parser.parse(raw(make_pdf([["via composite"]]))).content == "via composite"
        assert parser.parse(raw(b"# md", "text/markdown", "a.md")).metadata.title == "md"
        assert parser.parse(raw(b"plain", TEXT, "a.txt")).content == "plain"

    def test_unknown_media_type_is_unsupported(self) -> None:
        with pytest.raises(PipelineException) as info:
            build_default_parser().parse(raw(b"x", "image/png", "a.png"))
        assert code_of(info) is ErrorCode.UNSUPPORTED
