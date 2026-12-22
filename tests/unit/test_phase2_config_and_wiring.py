import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_pipeline.chunking import (
    FixedSizeChunker,
    HeadingAwareChunker,
    ParagraphChunker,
    SentenceChunker,
)
from rag_pipeline.infrastructure import Settings
from rag_pipeline.infrastructure.local import build_chunker, build_local_pipeline, parser_limits
from rag_pipeline.ingestion import DocumentLoader
from rag_pipeline.retrieval import Retriever


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in [k for k in os.environ if k.startswith("RAG_")]:
        monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)


def test_phase2_defaults_are_safe_and_bounded() -> None:
    s = Settings()
    assert s.chunk_strategy == "fixed"  # Phase 1 behaviour stays the default
    assert (s.max_pdf_pages, s.max_docx_entries, s.max_compression_ratio) == (500, 1000, 100)
    assert s.max_docx_uncompressed_bytes == 50 * 1024 * 1024
    assert s.document_timeout_seconds == 60.0


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("chunk_strategy", "semantic"),
        ("max_chunks_per_document", 0),
        ("max_chunks_per_document", 100_001),
        ("max_extracted_chars", 999),
        ("max_extracted_chars", 10_000_001),
        ("max_pdf_pages", 0),
        ("max_pdf_pages", 5_001),
        ("max_docx_entries", 9),
        ("max_docx_uncompressed_bytes", 1_023),
        ("max_compression_ratio", 1),
        ("max_compression_ratio", 1_001),
        ("max_batch_files", 0),
        ("max_directory_depth", 33),
        ("document_timeout_seconds", 0),
        ("document_timeout_seconds", 601),
    ],
)
def test_phase2_limits_reject_out_of_bounds_values(name: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({name: value})


def test_settings_never_reveal_secrets_in_any_representation() -> None:
    secret_key = "sk-test-value-that-must-not-leak"
    secret_dsn = "postgresql://user:hunter2-password@127.0.0.1:5432/db"
    s = Settings.model_validate(
        {
            "embedding_provider": "openai",
            "allow_network": True,
            "openai_api_key": secret_key,
            "store_backend": "postgres",
            "postgres_dsn": secret_dsn,
        }
    )
    for rendering in (repr(s), str(s), s.model_dump_json(), str(s.model_dump())):
        assert secret_key not in rendering
        assert "hunter2" not in rendering
    assert s.openai_api_key is not None
    assert s.openai_api_key.get_secret_value() == secret_key  # still usable by the wiring
    assert str(Path.cwd()) not in repr(Settings())


@pytest.mark.parametrize(
    ("strategy", "kind"),
    [
        ("fixed", FixedSizeChunker),
        ("paragraph", ParagraphChunker),
        ("sentence", SentenceChunker),
        ("heading", HeadingAwareChunker),
    ],
)
def test_build_chunker_honours_strategy(strategy: str, kind: type) -> None:
    assert isinstance(build_chunker(Settings.model_validate({"chunk_strategy": strategy})), kind)


def test_parser_limits_follow_settings() -> None:
    limits = parser_limits(Settings(max_pdf_pages=7, max_compression_ratio=9, max_docx_entries=20))
    assert (limits.max_pdf_pages, limits.max_compression_ratio, limits.max_docx_entries) == (
        7,
        9,
        20,
    )


async def test_local_pipeline_is_wired_by_contract(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("wiring check text")
    pipeline = build_local_pipeline(Settings(), tmp_path)
    assert isinstance(pipeline.loader, DocumentLoader)
    assert isinstance(pipeline.retriever, Retriever)
    report = await pipeline.service.ingest(["a.txt"])
    assert report.summary()["indexed"] == 1
    assert await pipeline.store.count() == 1
