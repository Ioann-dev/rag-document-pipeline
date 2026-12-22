import asyncio
import os
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_pipeline.domain import ErrorCode, PipelineException, PipelineStage
from rag_pipeline.infrastructure import Settings, gather_bounded, load_settings, with_timeout


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No ambient RAG_* variables and no stray .env in the working directory."""
    for key in [k for k in os.environ if k.startswith("RAG_")]:
        monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)


class TestSettings:
    def test_secure_offline_defaults(self) -> None:
        s = Settings()
        assert s.provider == "offline"
        assert s.max_document_bytes == 1_048_576
        assert s.chunk_overlap < s.chunk_size
        assert s.default_top_k <= s.max_top_k
        assert s.operation_timeout_seconds == 30.0

    def test_reads_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RAG_CHUNK_SIZE", "128")
        monkeypatch.setenv("RAG_CHUNK_OVERLAP", "16")
        s = load_settings()
        assert (s.chunk_size, s.chunk_overlap) == (128, 16)

    def test_reads_dotenv_file(self, tmp_path: Path) -> None:
        env = tmp_path / "custom.env"
        env.write_text("RAG_MAX_CONCURRENCY=2\n")
        assert load_settings(env_file=env).max_concurrency == 2

    def test_default_lookup_reads_dotenv_in_cwd(self, tmp_path: Path) -> None:
        (tmp_path / ".env").write_text("RAG_MAX_CONCURRENCY=3\n")
        assert load_settings().max_concurrency == 3

    def test_is_immutable(self) -> None:
        with pytest.raises(ValidationError):
            Settings().chunk_size = 1  # type: ignore[misc]

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("max_document_bytes", 1_023),
            ("max_document_bytes", 10_485_761),
            ("chunk_size", 63),
            ("chunk_size", 8_193),
            ("chunk_overlap", -1),
            ("embedding_dimensions", 7),
            ("embedding_batch_size", 0),
            ("default_top_k", 0),
            ("max_top_k", 101),
            ("max_query_chars", 0),
            ("max_query_chars", 2_001),
            ("max_output_tokens", 4_097),
            ("operation_timeout_seconds", 0),
            ("operation_timeout_seconds", 301),
            ("max_concurrency", 0),
            ("max_concurrency", 33),
            ("provider", "openai"),
        ],
    )
    def test_out_of_bounds_values_are_rejected(self, name: str, value: object) -> None:
        with pytest.raises(ValidationError):
            Settings.model_validate({name: value})

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"chunk_size": 100, "chunk_overlap": 100},
            {"default_top_k": 10, "max_top_k": 5},
        ],
    )
    def test_cross_field_rules(self, kwargs: dict[str, int]) -> None:
        with pytest.raises(ValidationError):
            Settings.model_validate(kwargs)

    def test_boundary_values_are_accepted(self) -> None:
        s = Settings(chunk_size=64, chunk_overlap=63, max_document_bytes=1_024, max_concurrency=32)
        assert s.chunk_size == 64

    def test_load_settings_wraps_errors_without_leaking_values(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("RAG_CHUNK_SIZE", "99999")
        with pytest.raises(PipelineException) as info:
            load_settings()
        assert info.value.error.code is ErrorCode.CONFIGURATION
        assert info.value.error.stage is PipelineStage.CONFIG
        assert "chunk_size" in info.value.error.message
        assert "99999" not in str(info.value)

    def test_unknown_prefixed_dotenv_key_is_rejected(self, tmp_path: Path) -> None:
        env = tmp_path / "typo.env"
        env.write_text("RAG_CHNK_SIZE=10\n")
        with pytest.raises(PipelineException) as info:
            load_settings(env_file=env)
        assert info.value.error.code is ErrorCode.CONFIGURATION

    def test_unrelated_dotenv_keys_are_rejected_fail_fast(self, tmp_path: Path) -> None:
        env = tmp_path / "other.env"
        env.write_text("SOMETHING_ELSE=1\nRAG_MAX_CONCURRENCY=5\n")
        with pytest.raises(PipelineException) as info:
            load_settings(env_file=env)
        assert info.value.error.code is ErrorCode.CONFIGURATION


class TestLimits:
    async def test_gather_bounded_preserves_order_and_respects_limit(self) -> None:
        in_flight = 0
        peak = 0

        def make(i: int) -> Callable[[], Awaitable[int]]:
            async def work() -> int:
                nonlocal in_flight, peak
                in_flight += 1
                peak = max(peak, in_flight)
                await asyncio.sleep(0.005)
                in_flight -= 1
                return i

            return work

        assert await gather_bounded([make(i) for i in range(8)], limit=3) == list(range(8))
        assert peak == 3

    async def test_gather_bounded_empty(self) -> None:
        assert await gather_bounded([], limit=1) == []

    async def test_gather_bounded_unwraps_first_failure_and_cancels_rest(self) -> None:
        finished: list[str] = []

        async def boom() -> None:
            raise PipelineException.of(ErrorCode.INTERNAL, PipelineStage.PIPELINE, "boom")

        async def slow() -> None:
            await asyncio.sleep(5)
            finished.append("slow")

        with pytest.raises(PipelineException, match="boom"):
            await gather_bounded([boom, slow], limit=2)
        assert finished == []

    async def test_gather_bounded_rejects_bad_limit(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            await gather_bounded([], limit=0)

    async def test_with_timeout_returns_value(self) -> None:
        async def quick() -> int:
            return 7

        assert await with_timeout(quick(), seconds=1, stage=PipelineStage.PIPELINE) == 7

    async def test_with_timeout_raises_retryable_timeout(self) -> None:
        with pytest.raises(PipelineException) as info:
            await with_timeout(asyncio.sleep(5), seconds=0.01, stage=PipelineStage.EMBED)
        assert info.value.error.code is ErrorCode.TIMEOUT
        assert info.value.error.stage is PipelineStage.EMBED
        assert info.value.error.retryable is True
