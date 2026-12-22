"""Retrieval modes in the ingestion CLI, truthful banners, and settings-driven wiring."""

import os
from pathlib import Path

import pytest

from rag_pipeline.domain import ErrorCode, PipelineException
from rag_pipeline.embeddings import HashingEmbeddingProvider, OpenAIEmbeddingProvider
from rag_pipeline.infrastructure import Settings
from rag_pipeline.infrastructure.db_cli import main as db_main
from rag_pipeline.infrastructure.ingest_cli import banner_for, main
from rag_pipeline.infrastructure.wiring import build_embedder, open_store
from rag_pipeline.storage import InMemoryVectorStore
from tests.builders import make_pdf


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in [k for k in os.environ if k.startswith("RAG_")]:
        monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.md").write_text("# A\n\nChunking keeps character offsets for citations.\n")
    (root / "b.md").write_bytes((root / "a.md").read_bytes())
    (root / "r.pdf").write_bytes(make_pdf([["Page one."], ["Page two explains citations."]]))
    return root


def run(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


class TestRetrievalModesInTheCli:
    @pytest.mark.parametrize(
        ("mode", "needle"),
        [("vector", "cosine="), ("lexical", "lexical="), ("hybrid", "rrf=")],
    )
    def test_each_mode_reports_its_own_score_kind(
        self, corpus: Path, capsys: pytest.CaptureFixture[str], mode: str, needle: str
    ) -> None:
        code, out, _ = run(
            [str(corpus), "--mode", mode, "--query", "citations offsets", "--show-chunks", "0"],
            capsys,
        )
        assert code == 0
        assert needle in out
        if mode == "vector":
            assert "== Simulated downstream (hashing embedder + extractive answer) ==" in out
        else:
            assert f"== Retrieval ({mode}; hashing embeddings, memory store)" in out

    def test_hybrid_shows_the_contribution_of_each_member(
        self, corpus: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _, out, _ = run([str(corpus), "--mode", "hybrid", "--query", "citations"], capsys)
        assert "from vector: rank" in out
        assert "from lexical: rank" in out

    def test_rerank_and_duplicate_collapsing_are_visible(
        self, corpus: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _, out, _ = run(
            [str(corpus), "--mode", "hybrid", "--rerank", "--collapse-duplicates",
             "--query", "character offsets for citations"],
            capsys,
        )  # fmt: skip
        assert "== Retrieval (hybrid, rerank, dedup; hashing embeddings, memory store)" in out
        assert "rerank=" in out
        assert "via lexical-overlap-reranker" in out
        assert "also found in file:///" in out

    def test_default_banner_and_section_names_are_unchanged_for_offline_runs(
        self, corpus: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _, out, _ = run([str(corpus), "--query", "citations"], capsys)
        assert out.startswith("LOCAL DOCUMENT INGESTION (offline).")
        assert "== Simulated downstream (hashing embedder + extractive answer) ==" in out

    def test_postgres_without_a_dsn_is_a_clean_configuration_error(
        self, corpus: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code, out, err = run([str(corpus), "--store", "postgres"], capsys)
        assert (code, out) == (1, "")
        assert "store_backend=postgres requires postgres_dsn" in err


class TestBanners:
    def test_offline_banner_says_embeddings_are_lexical_and_simulated(self) -> None:
        text = banner_for(Settings())
        assert "(offline)" in text
        assert "SIMULATED" in text
        assert "not semantic" in text
        assert "stored in memory" in text

    def test_openai_and_postgres_banner_does_not_claim_to_be_offline_or_simulated(self) -> None:
        settings = Settings.model_validate(
            {
                "embedding_provider": "openai",
                "allow_network": True,
                "openai_api_key": "sk-x",
                "store_backend": "postgres",
                "postgres_dsn": "postgresql://u:p@127.0.0.1/db",
            }
        )
        text = banner_for(settings)
        assert "network enabled" in text
        assert "(offline)" not in text
        assert "REAL semantic vectors" in text
        assert "PostgreSQL/pgvector" in text
        assert "sk-x" not in text


class TestWiring:
    def test_default_embedder_is_the_offline_lexical_one(self) -> None:
        embedder = build_embedder(Settings())
        assert isinstance(embedder, HashingEmbeddingProvider)
        assert embedder.space.kind.value == "lexical_offline"

    async def test_openai_embedder_is_built_from_settings_without_any_request(self) -> None:
        settings = Settings.model_validate(
            {
                "embedding_provider": "openai",
                "allow_network": True,
                "openai_api_key": "sk-test",
                "openai_model": "text-embedding-3-large",
                "embedding_dimensions": 256,
                "embedding_batch_size": 16,
            }
        )
        embedder = build_embedder(settings)
        assert isinstance(embedder, OpenAIEmbeddingProvider)
        assert embedder.space.identifier == "openai/text-embedding-3-large/256"
        assert embedder.space.kind.value == "semantic"
        assert "sk-test" not in repr(embedder)
        await embedder.aclose()  # nothing was sent: only construction happened

    async def test_memory_store_is_the_default_backend(self) -> None:
        store = await open_store(Settings(), HashingEmbeddingProvider(dimensions=8))
        assert isinstance(store, InMemoryVectorStore)

    def test_db_cli_requires_a_dsn_and_the_driver(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert db_main(["status"]) == 1
        assert "postgres_dsn" in capsys.readouterr().err
        from rag_pipeline.infrastructure import db_cli  # noqa: PLC0415

        monkeypatch.setattr(db_cli, "postgres_support_available", lambda: False)
        assert db_main(["status"]) == 1
        assert "rag-document-pipeline[postgres]" in capsys.readouterr().err

    async def test_a_missing_driver_surfaces_from_open_store(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from rag_pipeline.storage.postgres import store as store_module  # noqa: PLC0415

        monkeypatch.setattr(store_module, "psycopg", None)
        settings = Settings.model_validate(
            {"store_backend": "postgres", "postgres_dsn": "postgresql://u:p@127.0.0.1/db"}
        )
        with pytest.raises(PipelineException) as info:
            await open_store(settings, HashingEmbeddingProvider(dimensions=8))
        assert info.value.error.code is ErrorCode.DEPENDENCY_MISSING
