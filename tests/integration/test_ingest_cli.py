"""The offline ingestion CLI: in-process behaviour and real subprocess execution."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from docx.document import Document as DocxDocument

from rag_pipeline.infrastructure import Settings, ingest_cli, load_settings
from rag_pipeline.infrastructure.ingest_cli import main
from rag_pipeline.processing import pdf as pdf_module
from tests.builders import encrypt_pdf, make_docx, make_pdf


def build_spec(document: DocxDocument) -> None:
    document.add_heading("Spec", 1)
    document.add_paragraph("Docx paragraph.")


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in [k for k in os.environ if k.startswith("RAG_")]:
        monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    (root / "nested").mkdir(parents=True)
    (root / "intro.md").write_text("# Intro\n\nThis guide explains chunking and citations.\n")
    (root / "notes.txt").write_text("Plain notes about vector search.\r\nSecond line.\r\n")
    (root / "nested" / "paper.pdf").write_bytes(
        make_pdf([["Embeddings are lists of numbers."], ["Citations point at pages."]])
    )
    (root / "nested" / "spec.docx").write_bytes(make_docx(build_spec))
    (root / ".env").write_text("TOKEN=should-never-be-read")
    (root / "data.csv").write_text("a,b")
    return root


def run(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_directory_report_separates_provenance_normalisation_chunks_and_simulation(
    corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run([str(corpus), "--recursive", "--query", "what are embeddings"], capsys)
    assert (code, err) == (0, "")
    assert out.startswith("LOCAL DOCUMENT INGESTION (offline)")
    assert "SIMULATED" in out
    for heading in (
        "== Source provenance, parsing and normalisation ==",
        "== Chunks (bounded preview, whitespace-normalised) ==",
        "== Summary ==",
        "== Simulated downstream (hashing embedder + extractive answer) ==",
    ):
        assert heading in out
    for uri in ("file:///intro.md", "file:///notes.txt", "file:///nested/paper.pdf",
                "file:///nested/spec.docx"):  # fmt: skip
        assert uri in out
    assert "raw-bytes sha256" in out and "text sha256" in out
    assert "offsets refer to this text" in out
    assert " p1-2 " in out  # PDF page range provenance in the chunk preview
    assert "§ Intro" in out
    assert "documents=4 indexed=4" in out
    assert "skipped=2" in out and ".env: hidden" in out and "data.csv: unsupported_extension" in out
    assert "should-never-be-read" not in out
    assert str(corpus) not in out
    assert "Answer (simulated=True)" in out


def test_duplicates_are_reported_but_both_sources_kept(
    corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (corpus / "intro_copy.md").write_bytes((corpus / "intro.md").read_bytes())
    _, out, _ = run([str(corpus)], capsys)
    assert "duplicate of:      file:///intro.md (identical_bytes) - both sources kept" in out
    assert "duplicates=1" in out


def test_non_recursive_by_default(corpus: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run([str(corpus)], capsys)
    assert code == 0
    assert "nested/paper.pdf" not in out
    assert "subdirectory (not recursive)" in out


def test_single_file_with_strategy_and_chunk_options(
    corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(
        [str(corpus / "intro.md"), "--strategy", "heading", "--chunk-size", "64",
         "--chunk-overlap", "8", "--show-chunks", "5"],
        capsys,
    )  # fmt: skip
    assert code == 0
    assert "chunking heading (size=64, overlap=8" in out
    assert "documents=1" in out
    assert "#0 [0:" in out


def test_show_chunks_zero_omits_chunk_section(
    corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = run([str(corpus / "notes.txt"), "--show-chunks", "0"], capsys)
    assert "== Chunks" not in out


def test_failures_give_partial_exit_code_and_typed_messages(
    corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (corpus / "locked.pdf").write_bytes(encrypt_pdf(make_pdf([["x"]])))
    (corpus / "bad.docx").write_bytes(b"PK\x03\x04 broken")
    code, out, _ = run([str(corpus)], capsys)
    assert code == 2
    assert "[parse/encrypted]" in out
    assert "[parse/corrupted]" in out
    assert "failed=2" in out


def test_json_report_is_bounded_never_overwrites_and_has_no_paths(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "report.json"
    code, _, _ = run([str(corpus), "--report-json", str(target), "--show-chunks", "0"], capsys)
    assert code == 0
    payload = json.loads(target.read_text())
    assert payload["normalization_version"] == "1"
    assert len(payload["outcomes"]) == 2
    first = payload["outcomes"][0]
    assert {"source_hash", "content_hash", "document_id", "source_uri"} <= first.keys()
    assert first["chunk_previews"] == []
    assert str(corpus) not in target.read_text()
    with pytest.raises(SystemExit, match="already exists"):
        main([str(corpus), "--report-json", str(target)])
    capsys.readouterr()
    code, _, _ = run([str(corpus), "--report-json", str(target), "--overwrite"], capsys)
    assert code == 0


def test_missing_path_and_invalid_settings_are_fatal_with_clean_messages(
    corpus: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run([str(corpus / "absent.txt")], capsys)
    assert (code, out) == (1, "")
    assert err == "error: path not found: absent.txt\n"
    code, _, err = run([str(corpus), "--chunk-size", "10"], capsys)
    assert code == 1 and "chunk_size" in err
    monkeypatch.setenv("RAG_MAX_BATCH_FILES", "1")
    code, _, err = run([str(corpus), "--recursive"], capsys)
    assert code == 1 and "more than 1 supported files" in err


def test_unsupported_single_file_is_a_fatal_typed_error(
    corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run([str(corpus / "data.csv")], capsys)
    assert code == 1 and "unsupported file extension" in err


def test_hidden_file_named_explicitly_is_still_refused(
    corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run([str(corpus / ".env")], capsys)
    assert code == 1 and "hidden" in err


def test_missing_optional_dependency_degrades_per_document(
    corpus: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(pdf_module, "pypdf", None)
    code, out, _ = run([str(corpus), "--recursive"], capsys)
    assert code == 2
    assert "[parse/dependency_missing]" in out
    assert "rag-document-pipeline[pdf]" in out
    assert "documents=4 indexed=3" in out  # everything else still works


def test_query_is_skipped_when_nothing_was_indexed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "empty.txt").write_bytes(b"")
    code, out, _ = run([str(tmp_path / "empty.txt"), "--query", "anything"], capsys)
    assert code == 2
    assert "Simulated downstream" not in out


def test_render_helpers_cover_unknown_digest() -> None:
    assert ingest_cli._short(None) == "-"


@pytest.mark.parametrize("script", ["rag-pipeline-ingest", "rag-pipeline-demo"])
def test_console_scripts_run_as_real_processes(script: str, corpus: Path, tmp_path: Path) -> None:
    executable = Path(sys.executable).parent / script
    if not executable.exists():
        pytest.skip("console script not installed")
    args = [str(executable)] + ([str(corpus), "--recursive"] if script.endswith("ingest") else [])
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAG_")}
    done = subprocess.run(args, capture_output=True, text=True, timeout=60, check=False,
                          cwd=tmp_path, env=env)  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "SIMULATED" in done.stdout
    assert done.stderr == ""


REPO = Path(__file__).resolve().parents[2]


def test_env_example_is_a_valid_complete_configuration() -> None:
    settings = load_settings(env_file=REPO / ".env.example")
    assert settings.chunk_strategy == "fixed"
    assert settings.max_pdf_pages == 500
    keys = {
        line.split("=", 1)[0].removeprefix("RAG_").lower()
        for line in (REPO / ".env.example").read_text().splitlines()
        if line.startswith("RAG_")
    }
    assert keys == set(Settings.model_fields)  # every setting is documented, none is stale


def test_committed_example_documents_ingest_cleanly(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = run([str(REPO / "examples" / "sample_docs"), "--recursive"], capsys)
    assert (code, err) == (0, "")
    assert "documents=5 indexed=5 updated=0 unchanged=0 failed=0 duplicates=1" in out
    assert "file:///old/notes_backup.txt" in out
    assert "duplicate of:      file:///notes.txt (identical_bytes)" in out
