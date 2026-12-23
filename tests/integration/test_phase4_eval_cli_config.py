"""Abstention evaluation, Phase 4 settings and wiring, and the new command lines."""

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from rag_pipeline.domain import EmbeddingKind, ErrorCode, PipelineException
from rag_pipeline.embeddings import HashingEmbeddingProvider
from rag_pipeline.evaluation import abstention_dataset
from rag_pipeline.generation import (
    AnthropicMessagesProvider,
    ExtractiveGenerationProvider,
    OpenAIResponsesProvider,
)
from rag_pipeline.infrastructure import Settings, load_settings
from rag_pipeline.infrastructure.api_cli import check_bind, is_loopback
from rag_pipeline.infrastructure.api_cli import main as api_main
from rag_pipeline.infrastructure.ask_cli import main as ask_main
from rag_pipeline.infrastructure.eval_cli import main as eval_main
from rag_pipeline.infrastructure.eval_cli import run_abstention
from rag_pipeline.infrastructure.wiring import build_evidence_policy, build_generator
from rag_pipeline.rag import EvidencePolicy

REPO = Path(__file__).resolve().parents[2]
TOKEN = "t0ken-" + "x" * 26


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in [k for k in os.environ if k.startswith("RAG_") and k != "RAG_TEST_POSTGRES_DSN"]:
        monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)


class TestAbstentionEvaluation:
    async def test_report_is_deterministic_and_complete(self) -> None:
        first = await run_abstention(Settings())
        second = await run_abstention(Settings())
        assert first.model_dump_json() == second.model_dump_json()
        assert [m.mode for m in first.modes] == ["hybrid", "lexical", "vector"]
        assert first.cases == len(abstention_dataset().cases) == 45
        assert "NOT" in first.disclaimer or "Not evidence" in first.disclaimer
        assert [p.value for p in first.sweep] == [0.25, 0.5, 0.75, 1.0]

    async def test_the_policy_defaults_were_not_tuned_to_the_original_negative_controls(
        self,
    ) -> None:
        report = await run_abstention(Settings())
        assert report.policy == EvidencePolicy.for_embedding_kind(EmbeddingKind.LEXICAL_OFFLINE)
        # Defaults carry the a-priori rationale (documented), not values fitted to the cases:
        assert (report.policy.min_cosine, report.policy.min_term_coverage) == (0.20, 0.5)

    async def test_unrelated_and_original_negative_questions_are_refused_in_every_mode(
        self,
    ) -> None:
        report = await run_abstention(Settings())
        for mode in report.modes:
            by_category = {c.category: c for c in mode.categories}
            assert by_category["unrelated"].correct == by_category["unrelated"].cases == 6
            assert by_category["original_negative"].correct == 4
            assert not any(f.startswith(("u", "n")) for f in mode.failures)

    async def test_a_system_without_the_policy_would_answer_every_unanswerable_question(
        self,
    ) -> None:
        report = await run_abstention(Settings())
        assert report.unfiltered_false_answer_rate == 1.0
        assert all(m.abstain_correct_rate > 0.7 for m in report.modes)

    async def test_known_blind_spots_are_reported_as_failures_not_hidden(self) -> None:
        """Acceptance gating cannot see through keyword stuffing or on-topic non-answers."""
        report = await run_abstention(Settings())
        for mode in report.modes:
            by_category = {c.category: c for c in mode.categories}
            decoy = by_category["keyword_stuffed_decoy"]
            # Phase 5 keyword-list guard: the stop-word-free decoy chunk of >= 12 words is now
            # rejected, but the shorter fragment left by the 140-character chunker is still
            # accepted (too short to judge). The remaining failure is reported, not hidden.
            assert decoy.correct < decoy.cases
            assert decoy.contaminated >= 1
            assert "a04" in mode.failures  # "tidal range ... in meters": on topic, no answer
            assert {"p01", "p02", "p03", "p04"} <= set(mode.failures)  # paraphrases: lexical only

    async def test_the_sweep_exposes_the_tradeoff_instead_of_one_operating_point(self) -> None:
        report = await run_abstention(Settings())
        answerable = [p.answerable_correct_rate for p in report.sweep]
        abstain = [p.abstain_correct_rate for p in report.sweep]
        assert answerable == sorted(answerable, reverse=True)
        assert abstain == sorted(abstain)
        assert answerable[0] > answerable[-1]
        assert abstain[0] < abstain[-1]

    async def test_a_semantic_policy_does_not_require_word_overlap(self) -> None:
        semantic = EvidencePolicy.for_embedding_kind(EmbeddingKind.SEMANTIC)
        assert semantic.cosine_requires_term_overlap is False

    def test_cli_text_and_json(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert eval_main(["--abstention"]) == 0
        text = capsys.readouterr().out
        assert text.startswith("EVIDENCE ABSTENTION EVALUATION")
        assert "threshold sweep" in text
        assert "failures:" in text
        assert eval_main(["--abstention", "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["cases"] == 45


class TestPhase4Settings:
    def test_defaults_are_offline_simulated_and_closed(self) -> None:
        s = Settings()
        assert (s.generation_provider, s.api_host, s.api_allow_non_loopback) == (
            "extractive",
            "127.0.0.1",
            False,
        )
        assert (s.api_enable_docs, s.api_auth_token, s.anthropic_api_key) == (False, None, None)

    @pytest.mark.parametrize("provider", ["openai", "anthropic"])
    def test_live_generation_needs_network_permission_and_a_key(self, provider: str) -> None:
        with pytest.raises(ValidationError, match="allow_network"):
            Settings.model_validate({"generation_provider": provider})
        with pytest.raises(ValidationError, match="requires"):
            Settings.model_validate({"generation_provider": provider, "allow_network": True})
        ok = Settings.model_validate(
            {
                "generation_provider": provider,
                "allow_network": True,
                "openai_api_key": "sk-o",
                "anthropic_api_key": "sk-a",
            }
        )
        assert isinstance(build_generator(ok), OpenAIResponsesProvider | AnthropicMessagesProvider)

    def test_the_default_generator_is_the_simulated_extractive_provider(self) -> None:
        assert isinstance(build_generator(Settings()), ExtractiveGenerationProvider)

    def test_secrets_never_appear_in_any_representation(self) -> None:
        s = Settings.model_validate(
            {
                "generation_provider": "anthropic",
                "allow_network": True,
                "anthropic_api_key": "sk-ant-never-print-me",
                "api_auth_token": TOKEN,
            }
        )
        for rendering in (repr(s), str(s), s.model_dump_json(), str(s.model_dump())):
            assert "never-print-me" not in rendering
            assert TOKEN not in rendering

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("api_auth_token", "short"),
            ("api_port", 0),
            ("api_port", 70000),
            ("api_max_request_bytes", 10),
            ("api_max_upload_bytes", 20_000_000),
            ("api_ingest_queue_size", 0),
            ("api_ingest_workers", 99),
            ("api_max_concurrent_queries", 0),
            ("rag_max_contexts", 0),
            ("rag_max_context_tokens", 5),
            ("evidence_min_cosine", 2.0),
            ("generation_max_retries", 11),
            ("generation_provider", "gemini"),
        ],
    )
    def test_bounds(self, name: str, value: object) -> None:
        with pytest.raises(ValidationError):
            Settings.model_validate({name: value})

    def test_empty_env_values_do_not_become_empty_secrets(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("RAG_API_AUTH_TOKEN", "")
        monkeypatch.setenv("RAG_EVIDENCE_MIN_COSINE", "")
        s = load_settings()
        assert (s.api_auth_token, s.evidence_min_cosine) == (None, None)

    def test_evidence_policy_is_built_from_the_embedder_kind_and_overridden_by_settings(
        self,
    ) -> None:
        embedder = HashingEmbeddingProvider(dimensions=64)
        assert build_evidence_policy(Settings(), embedder).min_cosine == 0.20
        tuned = Settings.model_validate({"evidence_min_cosine": 0.4, "evidence_min_chunks": 2})
        policy = build_evidence_policy(tuned, embedder)
        assert (policy.min_cosine, policy.min_evidence_chunks) == (0.4, 2)


class TestBindingRules:
    @pytest.mark.parametrize(
        ("host", "loopback"),
        [
            ("127.0.0.1", True),
            ("localhost", True),
            ("::1", True),
            ("[::1]", True),
            ("127.1.2.3", True),
            ("0.0.0.0", False),  # noqa: S104
            ("192.168.1.5", False),
            ("example.org", False),
            ("::", False),
        ],
    )
    def test_loopback_detection(self, host: str, loopback: bool) -> None:
        assert is_loopback(host) is loopback

    def test_non_loopback_requires_explicit_opt_in(self) -> None:
        with pytest.raises(PipelineException) as info:
            check_bind(Settings.model_validate({"api_host": "0.0.0.0"}))  # noqa: S104
        assert info.value.error.code is ErrorCode.CONFIGURATION
        assert "refusing to bind" in info.value.error.message
        check_bind(Settings.model_validate({"api_host": "0.0.0.0", "api_allow_non_loopback": True}))  # noqa: S104
        check_bind(Settings())

    def test_the_cli_refuses_to_start_without_a_token_or_on_a_public_interface(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert api_main([]) == 1
        assert "RAG_API_AUTH_TOKEN" in capsys.readouterr().err
        monkeypatch.setenv("RAG_API_AUTH_TOKEN", TOKEN)
        assert api_main(["--host", "0.0.0.0"]) == 1  # noqa: S104
        err = capsys.readouterr().err
        assert "refusing to bind" in err
        assert TOKEN not in err


class TestAskCommand:
    def corpus(self, tmp_path: Path) -> Path:
        root = tmp_path / "docs"
        root.mkdir()
        (root / "tides.md").write_text(
            "# Tides\n\nSpring tides occur when the sun and moon line up.\n"
        )
        return root

    def test_answered_with_citations_and_a_simulation_label(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = ask_main(
            [str(self.corpus(tmp_path)), "when do spring tides occur", "--show-decisions"]
        )
        out = capsys.readouterr().out
        assert code == 0
        assert "The ANSWER is SIMULATED" in out
        assert "Outcome:  answered from validated evidence" in out
        assert "[1] file:///tides.md" in out
        assert "§ Tides" in out
        assert "do NOT prove the cited text supports the answer" in out
        assert "ACCEPT file:///tides.md" in out

    def test_refusal_is_a_distinct_exit_code_and_never_calls_generation(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = ask_main([str(self.corpus(tmp_path)), "what is the capital of australia"])
        out = capsys.readouterr().out
        assert code == 3
        assert "INSUFFICIENT EVIDENCE" in out
        assert "Generation called: False" in out
        assert "Answer (" not in out

    def test_errors_are_clean(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        assert ask_main([str(tmp_path / "missing"), "q"]) == 1
        assert capsys.readouterr().err == "error: path not found: missing\n"
        assert ask_main([str(self.corpus(tmp_path)), "   "]) == 1
        assert "the question is empty" in capsys.readouterr().err

    def test_a_pdf_with_page_numbers_and_duplicate_sources(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from tests.builders import make_pdf  # noqa: PLC0415

        root = tmp_path / "docs"
        root.mkdir()
        pdf = make_pdf([["Page one covers indexing."], ["Page two covers citations and offsets."]])
        (root / "a.pdf").write_bytes(pdf)
        (root / "b.pdf").write_bytes(pdf)
        code = ask_main([str(root), "which page covers citations", "--collapse-duplicates"])
        out = capsys.readouterr().out
        assert code == 0
        assert "p1-2" in out
        assert "also found in file:///" in out


def leftovers() -> set[str]:
    return {p for p in os.listdir(tempfile.gettempdir()) if p.startswith("rag-api-")}


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_the_real_server_process_serves_authenticated_requests_and_shuts_down_gracefully() -> None:
    """A genuine uvicorn process on loopback: auth, upload, query, then SIGTERM."""
    script = Path(sys.executable).parent / "rag-pipeline-api"
    if not script.exists():
        pytest.skip("console script not installed")
    before = leftovers()
    port = free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAG_")}
    env |= {
        "RAG_API_AUTH_TOKEN": TOKEN,
        "RAG_API_PORT": str(port),
        "RAG_API_SHUTDOWN_GRACE_SECONDS": "2",
    }
    process = subprocess.Popen(
        [str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    base = f"http://127.0.0.1:{port}"
    auth = {"Authorization": f"Bearer {TOKEN}"}
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                if httpx.get(f"{base}/ready", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            assert process.poll() is None, process.stderr.read() if process.stderr else b""
            assert time.monotonic() < deadline, "server did not become ready"
            time.sleep(0.1)
        assert len(leftovers() - before) == 1  # the server's private staging directory
        assert httpx.get(f"{base}/api/v1/documents", timeout=5).status_code == 401
        body = b"Spring tides occur when the sun and moon line up."
        sent = httpx.post(
            f"{base}/api/v1/documents",
            headers=auth,
            timeout=10,
            files={"file": ("tides.txt", body)},
        )
        assert sent.status_code == 202
        task_url = base + sent.json()["status_url"]
        for _ in range(100):
            task = httpx.get(task_url, headers=auth, timeout=5).json()
            if task["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.05)
        assert task["status"] == "succeeded"
        answer = httpx.post(f"{base}/api/v1/query", headers=auth, timeout=10,
                            json={"question": "when do spring tides occur"}).json()  # fmt: skip
        assert (answer["status"], answer["generation"]["simulated"]) == ("answered", True)
    finally:
        process.send_signal(signal.SIGTERM)
        try:
            code = process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            code = -1
    # uvicorn re-raises the captured SIGTERM once shutdown has completed, hence -15, not 0.
    assert code in (0, -signal.SIGTERM)
    assert leftovers() == before  # graceful shutdown ran: the staging directory is gone
    assert TOKEN not in (process.stderr.read().decode() if process.stderr else "")
