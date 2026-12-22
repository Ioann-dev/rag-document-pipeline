"""Failure paths that need simulated OS races, library failures or malformed internals."""

import asyncio
import errno
import os
import sys
from pathlib import Path

import pypdf
import pytest
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn

from rag_pipeline.chunking import ParagraphChunker
from rag_pipeline.chunking.segments import paragraph_spans, window_spans
from rag_pipeline.domain import (
    DocumentSource,
    ErrorCode,
    PipelineException,
    ProcessingStatus,
    RawDocument,
    SourceKind,
)
from rag_pipeline.embeddings import HashingEmbeddingProvider
from rag_pipeline.infrastructure.ingest_cli import render_outcome
from rag_pipeline.ingestion import DocumentOutcome, IngestionService, LocalFileLoader
from rag_pipeline.ingestion.report import Disposition
from rag_pipeline.processing import DocxParser, PdfParser, PlainTextParser, build_default_parser
from rag_pipeline.processing import pdf as pdf_module
from rag_pipeline.processing.formats import DOCX, PDF, TEXT
from rag_pipeline.storage import InMemoryVectorStore
from tests.builders import make_docx, make_pdf
from tests.factories import make_chunk, make_document


def raw(data: bytes, media_type: str, name: str = "a.bin") -> RawDocument:
    source = DocumentSource(
        uri=f"file:///{name}", kind=SourceKind.FILE, loader="t", media_type=media_type
    )
    return RawDocument(source=source, data=data)


class TestLoaderRaces:
    """Simulates files changing between the policy check and the open/read."""

    @pytest.fixture
    def loader(self, tmp_path: Path) -> LocalFileLoader:
        (tmp_path / "a.txt").write_text("hello")
        return LocalFileLoader(tmp_path, max_bytes=100)

    @pytest.mark.parametrize(
        ("error", "code"),
        [
            (FileNotFoundError(), ErrorCode.NOT_FOUND),
            (PermissionError(), ErrorCode.ACCESS_DENIED),
            (OSError(errno.ELOOP, "too many links"), ErrorCode.ACCESS_DENIED),
        ],
    )
    async def test_open_failures_map_to_typed_errors(
        self,
        loader: LocalFileLoader,
        monkeypatch: pytest.MonkeyPatch,
        error: OSError,
        code: ErrorCode,
    ) -> None:
        def failing_open(*_args: object, **_kwargs: object) -> int:
            raise error

        monkeypatch.setattr(os, "open", failing_open)
        with pytest.raises(PipelineException) as info:
            await loader.load("a.txt")
        assert info.value.error.code is code
        assert str(loader) not in info.value.error.message

    async def test_read_failure_is_typed_and_descriptor_is_closed(
        self, loader: LocalFileLoader, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        closed: list[int] = []
        real_close = os.close

        def tracking_close(fd: int) -> None:
            closed.append(fd)
            real_close(fd)

        def failing_read(*_args: object) -> bytes:
            raise OSError(errno.EIO, "disk error")

        monkeypatch.setattr(os, "read", failing_read)
        monkeypatch.setattr(os, "close", tracking_close)
        with pytest.raises(PipelineException) as info:
            await loader.load("a.txt")
        assert info.value.error.code is ErrorCode.INVALID_INPUT
        assert len(closed) == 1

    async def test_component_that_cannot_be_inspected(
        self, loader: LocalFileLoader, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing_lstat(*_args: object, **_kwargs: object) -> os.stat_result:
            raise OSError(errno.EIO, "io")

        monkeypatch.setattr(os, "lstat", failing_lstat)
        with pytest.raises(PipelineException) as info:
            await loader.load("a.txt")
        assert info.value.error.code is ErrorCode.ACCESS_DENIED

    async def test_file_used_as_a_directory_component(self, tmp_path: Path) -> None:
        (tmp_path / "f.txt").write_text("x")
        with pytest.raises(PipelineException) as info:
            await LocalFileLoader(tmp_path, max_bytes=10).load("f.txt/inner.txt")
        assert info.value.error.code is ErrorCode.NOT_FOUND

    @pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX perms")
    async def test_file_inside_unsearchable_directory(self, tmp_path: Path) -> None:
        locked = tmp_path / "locked"
        locked.mkdir()
        (locked / "a.txt").write_text("x")
        locked.chmod(0)
        try:
            with pytest.raises(PipelineException) as info:
                await LocalFileLoader(tmp_path, max_bytes=10).load("locked/a.txt")
            assert info.value.error.code is ErrorCode.ACCESS_DENIED
        finally:
            locked.chmod(0o700)


class TestTextEdgeCases:
    def test_nul_beyond_the_signature_sniff_window_is_still_rejected(self) -> None:
        data = b"a" * 9000 + b"\x00" + b"b" * 10
        with pytest.raises(PipelineException) as info:
            PlainTextParser().parse(raw(data, TEXT, "a.txt"))
        assert info.value.error.code is ErrorCode.INVALID_INPUT


class TestPdfEdgeCases:
    def test_pdf_with_no_pages(self) -> None:
        with pytest.raises(PipelineException) as info:
            PdfParser().parse(raw(make_pdf([]), PDF))
        assert info.value.error.code is ErrorCode.EMPTY
        assert "no pages" in info.value.error.message

    def test_blank_page_warnings_are_capped(self) -> None:
        doc = PdfParser().parse(raw(make_pdf([["real text"], *([[]] * 30)]), PDF))
        assert len(doc.warnings) == 20
        assert doc.structure[0].page == 1

    def test_extraction_failure_is_corrupted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def boom(*_args: object, **_kwargs: object) -> str:
            msg = "internal pypdf failure with /secret/path"
            raise ValueError(msg)

        monkeypatch.setattr(pypdf.PageObject, "extract_text", boom)
        with pytest.raises(PipelineException) as info:
            PdfParser().parse(raw(make_pdf([["x"]]), PDF))
        assert info.value.error.code is ErrorCode.CORRUPTED
        assert "secret" not in info.value.error.message  # library messages are never forwarded

    def test_invalid_control_characters_are_removed_with_a_warning(self) -> None:
        doc = PdfParser().parse(raw(make_pdf([["a\x01b"]]), PDF))
        assert doc.content == "ab"
        assert "1 invalid control character(s) removed" in doc.warnings

    def test_image_detection_survives_malformed_resources(self) -> None:
        class Broken:
            def get(self, _key: str) -> object:
                msg = "malformed"
                raise TypeError(msg)

        assert pdf_module._page_has_images(Broken()) is False  # type: ignore[arg-type]

    def test_page_without_xobjects_has_no_images(self) -> None:
        reader = pypdf.PdfReader(__import__("io").BytesIO(make_pdf([["text"]])))
        assert pdf_module._page_has_images(reader.pages[0]) is False


class TestDocxEdgeCases:
    def test_zero_width_no_break_space_is_removed_with_a_warning(self) -> None:
        def build(document: DocxDocument) -> None:
            document.add_paragraph("a﻿b")

        doc = DocxParser().parse(raw(make_docx(build), DOCX, "a.docx"))
        assert doc.content == "ab"
        assert "1 invalid control character(s) removed" in doc.warnings

    def test_missing_core_dates_are_simply_omitted(self) -> None:
        def build(document: DocxDocument) -> None:
            document.add_paragraph("body")
            element = document.core_properties._element
            for tag in ("dcterms:created", "dcterms:modified"):
                found = element.find(qn(tag))
                if found is not None:
                    element.remove(found)

        doc = DocxParser().parse(raw(make_docx(build), DOCX, "a.docx"))
        assert doc.metadata.attribute("created_at") is None
        assert doc.metadata.attribute("modified_at") is None


class TestSegmentsEdges:
    def test_trailing_blank_lines_do_not_create_empty_paragraphs(self) -> None:
        assert paragraph_spans("a\n\n  ", 0, 5) == [(0, 1)]

    def test_whitespace_only_tail_after_a_window_is_ignored(self) -> None:
        assert window_spans("abc   ", 0, 6, size=3, overlap=0) == [(0, 3)]

    def test_empty_range(self) -> None:
        assert window_spans("abc", 2, 2, size=3, overlap=0) == []


class TestStoreAndRender:
    async def test_delete_chunks_ignores_unknown_ids_and_counts_removed(self) -> None:
        store = InMemoryVectorStore()
        chunk = make_chunk(make_document(content="alpha beta gamma delta"), end=10)
        vectors = await HashingEmbeddingProvider(dimensions=16).embed([chunk.text])
        await store.upsert([chunk], vectors)
        assert await store.delete_chunks(["chk_" + "0" * 32, chunk.chunk_id]) == 1
        assert await store.count() == 0
        assert await store.delete_chunks([chunk.chunk_id]) == 0

    def test_render_shows_replaced_version_and_failure_details(self) -> None:
        outcome = DocumentOutcome(
            location="a.txt",
            source_uri="file:///a.txt",
            status=ProcessingStatus.INDEXED,
            disposition=Disposition.UPDATED,
            document_id="doc_" + "1" * 32,
            previous_document_id="doc_" + "2" * 32,
            chunk_count=2,
        )
        text = "\n".join(render_outcome(outcome))
        assert "replaced version:  doc_" + "2" * 32 in text
        assert "[updated] file:///a.txt" in text


async def test_internal_bugs_propagate_unwrapped_and_cancel_siblings(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("alpha text")
    (tmp_path / "b.txt").write_text("bravo text")
    service = IngestionService(
        loader=LocalFileLoader(tmp_path, max_bytes=1000),
        parser=build_default_parser(),
        chunker=ParagraphChunker(max_chars=100),
        embedder=HashingEmbeddingProvider(dimensions=16),
        store=InMemoryVectorStore(),
    )

    async def buggy(_prepared: object) -> object:
        msg = "bug in commit"
        raise RuntimeError(msg)

    service._commit = buggy  # type: ignore[method-assign,assignment]
    with pytest.raises(RuntimeError, match="bug in commit"):
        await service.ingest(["a.txt", "b.txt"])
    await asyncio.sleep(0)
    assert not [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
