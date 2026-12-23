"""Metrics registry, structured logging and admission control (all deterministic)."""

import io
import json
import logging
from collections.abc import Sequence

import pytest

from rag_pipeline.api.admission import AuthLockout, RateLimiter, peer_of
from rag_pipeline.domain import (
    ErrorCode,
    FinishReason,
    GenerationRequest,
    GenerationResponse,
    PipelineError,
    PipelineException,
    PipelineStage,
    TokenUsage,
)
from rag_pipeline.domain.status import ProcessingStatus
from rag_pipeline.ingestion.report import Disposition, DocumentOutcome
from rag_pipeline.observability import (
    InstrumentedEmbeddingProvider,
    InstrumentedGenerationProvider,
    JsonFormatter,
    MetricsRegistry,
    RedactingFilter,
    Telemetry,
    configure_logging,
    redact,
)


class TestMetricsRegistry:
    def test_counters_gauges_and_histograms_render_in_prometheus_format(self) -> None:
        r = MetricsRegistry()
        c = r.counter("rag_x_total", "x", {"kind": ("a", "b")})
        g = r.gauge("rag_depth", "d")
        h = r.histogram("rag_t_seconds", "t", {"kind": ("a",)}, buckets=(0.1, 1.0))
        c.inc(kind="a")
        c.inc(2, kind="a")
        g.set(3)
        g.inc(-1)
        h.observe(0.05, kind="a")
        h.observe(5, kind="a")
        text = r.render()
        assert 'rag_x_total{kind="a"} 3' in text
        assert "rag_depth 2" in text
        assert 'rag_t_seconds_bucket{kind="a",le="0.1"} 1' in text
        assert 'rag_t_seconds_bucket{kind="a",le="+Inf"} 2' in text
        assert 'rag_t_seconds_count{kind="a"} 2' in text
        assert "# TYPE rag_x_total counter" in text
        assert text.endswith("\n")

    def test_unknown_label_values_collapse_to_other_so_identifiers_cannot_leak(self) -> None:
        r = MetricsRegistry()
        c = r.counter("rag_route_total", "r", {"route": ("/a",)})
        for i in range(500):
            c.inc(route=f"/documents/doc_{i}")
        text = r.render()
        assert 'rag_route_total{route="other"} 500' in text
        assert "doc_" not in text

    def test_series_are_capped_and_overflow_is_counted(self) -> None:
        r = MetricsRegistry(max_series=3)
        c = r.counter("rag_pair_total", "p", {"a": ("1", "2", "3"), "b": ("1", "2", "3")})
        for a in "123":
            for b in "123":
                c.inc(a=a, b=b)
        assert sum(1 for line in r.render().splitlines() if line.startswith("rag_pair_total")) == 3
        assert r.dropped == 6
        assert "rag_metrics_dropped_series_total 6" in r.render()

    @pytest.mark.parametrize(
        "action",
        [
            lambda r: r.counter("bad name", "x"),
            lambda r: r.counter("other_total", "x"),
            lambda r: r.counter("rag_ok_total", "x", {"le": ("a",)}),
            lambda r: r.histogram("rag_h", "x", buckets=()),
        ],
    )
    def test_invalid_definitions_are_rejected(self, action: object) -> None:
        with pytest.raises(ValueError, match=r"metric names|invalid label|buckets"):
            action(MetricsRegistry())  # type: ignore[operator]

    def test_duplicates_wrong_labels_and_negative_increments_are_rejected(self) -> None:
        r = MetricsRegistry()
        c = r.counter("rag_a_total", "a", {"k": ("x",)})
        with pytest.raises(ValueError, match="already registered"):
            r.counter("rag_a_total", "a")
        with pytest.raises(ValueError, match="labels must be exactly"):
            c.inc(wrong="x")
        with pytest.raises(ValueError, match="cannot decrease"):
            c.inc(-1, k="x")
        with pytest.raises(ValueError, match="max_series"):
            MetricsRegistry(max_series=0)

    def test_histogram_ignores_non_finite_and_negative_values(self) -> None:
        r = MetricsRegistry()
        h = r.histogram("rag_h_seconds", "h")
        for bad in (float("nan"), float("inf"), -1.0):
            h.observe(bad)
        assert r.snapshot() == {}

    def test_collectors_run_at_scrape_time(self) -> None:
        r = MetricsRegistry()
        g = r.gauge("rag_live", "l")
        depth = [4]
        r.add_collector(lambda: g.set(depth[0]))
        assert "rag_live 4" in r.render()
        depth[0] = 9
        assert "rag_live 9" in r.render()

    def test_label_values_are_escaped(self) -> None:
        r = MetricsRegistry()
        c = r.counter("rag_e_total", "e", {"k": ('a"b\\c',)})
        c.inc(k='a"b\\c')
        assert 'k="a\\"b\\\\c"' in r.render()


class TestTelemetry:
    def test_token_sources_are_never_mixed(self) -> None:
        t = Telemetry()
        t.tokens.inc(10, provider="openai", direction="input", source="provider_reported")
        t.tokens.inc(40, provider="openai", direction="input", source="estimated")
        text = t.registry.render()
        assert 'source="provider_reported"} 10' in text
        assert 'source="estimated"} 40' in text

    def test_http_metrics_use_route_templates_and_status_classes(self) -> None:
        t = Telemetry(routes=("/api/v1/documents/{document_id}",))
        t.record_request("GET", "/api/v1/documents/{document_id}", 404, 0.01)
        t.record_request("GET", "/api/v1/documents/doc_abcdef0123", 200, 0.01)
        text = t.registry.render()
        assert 'route="/api/v1/documents/{document_id}",status_class="4xx"' in text
        assert "doc_abcdef" not in text
        assert 'route="other"' in text

    def test_database_failures_are_classified_without_messages(self) -> None:
        t = Telemetry()
        for message in ("database is unavailable", "database transaction conflict", "weird"):
            t.db_failure(
                PipelineError(
                    code=ErrorCode.PROVIDER_FAILURE, stage=PipelineStage.STORE, message=message
                )
            )
        t.db_failure(  # not a storage failure: ignored
            PipelineError(code=ErrorCode.TIMEOUT, stage=PipelineStage.EMBED, message="x")
        )
        text = t.registry.render()
        assert 'kind="unavailable"} 1' in text
        assert 'kind="conflict"} 1' in text
        assert 'kind="other"} 1' in text


class TestLogging:
    def test_redact_masks_credentials_connection_strings_and_paths(self) -> None:
        raw = (
            "Authorization: Bearer abcdefgh12345678 key sk-ABCDEFGH12345678 "
            "dsn postgresql://rag:hunter2@db:5432/x file /Users/someone/a.txt "
            "api_key=topsecret token: abc123"
        )
        out = redact(raw)
        for secret in (
            "abcdefgh12345678",
            "ABCDEFGH12345678",
            "hunter2",
            "/Users/someone",
            "topsecret",
        ):
            assert secret not in out

    def test_json_formatter_emits_allow_listed_fields_and_exception_types_only(self) -> None:
        stream = io.StringIO()
        handler = configure_logging("INFO", stream=stream)
        log = logging.getLogger("rag_pipeline.testing")
        try:
            raise RuntimeError("SECRET-DETAIL in /Users/x/y")
        except RuntimeError:
            log.exception("failed with token=abc", extra={"request_id": "r1", "route": "/x"})
        line = json.loads(stream.getvalue().splitlines()[0])
        assert line["exception_type"] == "RuntimeError"
        assert line["request_id"] == "r1"
        assert "SECRET-DETAIL" not in stream.getvalue()
        assert "abc" not in line["message"]
        logging.getLogger("rag_pipeline").removeHandler(handler)

    def test_filter_masks_string_extras(self) -> None:
        record = logging.LogRecord(
            "n", logging.INFO, "f", 1, "m %s", ("Bearer abcdefgh1234",), None
        )
        record.route = "/Users/me/secret"
        RedactingFilter().filter(record)
        assert "abcdefgh" not in record.msg
        assert record.route == "[PATH]"  # type: ignore[attr-defined]
        assert JsonFormatter().format(record).count("Users") == 0


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class TestRateLimiter:
    def test_burst_then_refill(self) -> None:
        clock = FakeClock()
        rl = RateLimiter(rate_per_minute=60, burst=3, max_peers=10, clock=clock)
        assert [rl.check("a") for _ in range(3)] == [None, None, None]
        wait = rl.check("a")
        assert wait is not None and 0 < wait <= 1.0
        assert rl.check("b") is None  # peers are independent
        clock.now += 1.0
        assert rl.check("a") is None

    def test_zero_rate_disables_and_table_is_bounded(self) -> None:
        assert RateLimiter(rate_per_minute=0, burst=1, max_peers=1).check("x") is None
        rl = RateLimiter(rate_per_minute=60, burst=1, max_peers=5, clock=FakeClock())
        for i in range(100):
            rl.check(f"10.0.0.{i}")
        assert len(rl) == 5

    def test_invalid_configuration(self) -> None:
        with pytest.raises(ValueError, match="burst"):
            RateLimiter(rate_per_minute=-1, burst=1, max_peers=1)


class TestAuthLockout:
    def make(self, clock: FakeClock) -> AuthLockout:
        return AuthLockout(
            max_failures=3, window_seconds=60, lockout_seconds=120, max_peers=4, clock=clock
        )

    def test_locks_after_the_limit_and_unlocks_later(self) -> None:
        clock = FakeClock()
        lock = self.make(clock)
        for _ in range(3):
            assert lock.retry_after("p") is None
            lock.failure("p")
        assert lock.retry_after("p") == pytest.approx(120)
        assert lock.retry_after("q") is None
        clock.now += 121
        assert lock.retry_after("p") is None

    def test_old_failures_expire_and_success_clears(self) -> None:
        clock = FakeClock()
        lock = self.make(clock)
        lock.failure("p")
        lock.failure("p")
        clock.now += 61
        lock.failure("p")  # window slid: only one recent failure
        assert lock.retry_after("p") is None
        lock.success("p")
        assert len(lock) == 0

    def test_table_is_bounded_and_arguments_validated(self) -> None:
        lock = self.make(FakeClock())
        for i in range(50):
            lock.failure(f"p{i}")
        assert len(lock) == 4
        with pytest.raises(ValueError, match="must be positive"):
            AuthLockout(max_failures=0, window_seconds=1, lockout_seconds=1, max_peers=1)


class TestPeerIdentity:
    def test_socket_peer_is_used_and_forwarded_headers_ignored_by_default(self) -> None:
        assert peer_of(("203.0.113.9", 1), {"x-forwarded-for": "198.51.100.1"}, 0) == "203.0.113.9"

    def test_trusted_proxy_hops_take_the_entry_the_proxy_appended(self) -> None:
        headers = {"x-forwarded-for": "6.6.6.6, 198.51.100.7"}  # first entry is client-forged
        assert peer_of(("10.0.0.1", 1), headers, 1) == "198.51.100.7"
        assert peer_of(("10.0.0.1", 1), headers, 2) == "6.6.6.6"

    def test_garbage_or_missing_forwarded_values_fall_back_safely(self) -> None:
        assert peer_of(("10.0.0.1", 1), {"x-forwarded-for": "not-an-ip"}, 1) == "10.0.0.1"
        assert peer_of(("10.0.0.1", 1), {}, 1) == "10.0.0.1"
        assert peer_of(None, {}, 0) == "unknown"
        assert peer_of(("2001:DB8::1", 1), {}, 0) == "2001:db8::1"


class _Closable:
    closed = False

    async def aclose(self) -> None:
        self.closed = True


class TestInstrumentedProviders:
    def request(self) -> GenerationRequest:
        return GenerationRequest(query="what", contexts=())

    async def test_generation_outcomes_usage_and_closing_are_recorded(self) -> None:
        class Good(_Closable):
            async def generate(self, request: GenerationRequest) -> GenerationResponse:
                return GenerationResponse(
                    text="ok",
                    model_id="m",
                    simulated=False,
                    finish_reason=FinishReason.STOP,
                    usage=TokenUsage(input_tokens=11, output_tokens=7),
                )

        class Bad(_Closable):
            async def generate(self, request: GenerationRequest) -> GenerationResponse:
                raise PipelineException.of(ErrorCode.TIMEOUT, PipelineStage.GENERATE, "slow")

        class Broken(_Closable):
            async def generate(self, request: GenerationRequest) -> GenerationResponse:
                raise RuntimeError("secret detail")

        t = Telemetry()
        good = InstrumentedGenerationProvider(Good(), t, "openai")
        await good.generate(self.request())
        for inner in (Bad(), Broken()):
            wrapped = InstrumentedGenerationProvider(inner, t, "not-a-provider")
            with pytest.raises((PipelineException, RuntimeError)):
                await wrapped.generate(self.request())
            await wrapped.aclose()
            assert inner.closed
        text = t.registry.render()
        assert 'rag_generation_requests_total{provider="openai",outcome="ok"} 1' in text
        assert 'provider="other",outcome="timeout"} 1' in text
        assert 'provider="other",outcome="internal"} 1' in text
        assert 'direction="input",source="provider_reported"} 11' in text
        assert 'direction="output",source="provider_reported"} 7' in text
        assert "secret detail" not in text

    async def test_embedding_failures_are_counted_and_the_error_propagates(self) -> None:
        class Failing(_Closable):
            model_id = "m"
            dimensions = 4
            space = "space-sentinel"

            async def embed(self, texts: Sequence[str]) -> list[object]:
                raise RuntimeError("boom")

        t = Telemetry()
        wrapped = InstrumentedEmbeddingProvider(Failing(), t, "hashing")  # type: ignore[arg-type]
        with pytest.raises(RuntimeError):
            await wrapped.embed(["a", "b"])
        assert (wrapped.model_id, wrapped.dimensions) == ("m", 4)
        assert str(wrapped.space) == "space-sentinel"
        await wrapped.aclose()
        text = t.registry.render()
        assert 'rag_embedding_requests_total{provider="hashing",outcome="error"} 1' in text
        assert 'rag_embedding_texts_total{provider="hashing"} 2' in text

    def test_the_mode_observer_records_retrieval_and_outcomes(self) -> None:
        t = Telemetry()
        observer = t.for_mode("hybrid")
        observer.retrieval(0.02, 5, 2)
        observer.outcome("answered", 120, "extractive")
        observer.outcome("no_results", 0, "extractive")
        text = t.registry.render()
        assert 'rag_accepted_chunks_count{mode="hybrid"} 1' in text
        assert 'rag_answers_total{outcome="answered"} 1' in text
        assert 'source="estimated"} 120' in text

    def test_parse_failures_and_ingestion_are_counted_by_closed_labels(self) -> None:
        t = Telemetry()
        outcome = DocumentOutcome(
            location="x.pdf",
            status=ProcessingStatus.FAILED,
            disposition=Disposition.FAILED,
            media_type="application/pdf",
            error=PipelineError(
                code=ErrorCode.CORRUPTED, stage=PipelineStage.PARSE, message="bad file"
            ),
        )
        t.document_finished(outcome, 0.5)
        text = t.registry.render()
        assert 'rag_ingestion_documents_total{disposition="failed"} 1' in text
        assert (
            'rag_parse_failures_total{media_type="application/pdf",error_code="corrupted"} 1'
            in text
        )
        assert "x.pdf" not in text

    @pytest.mark.parametrize(
        "spelling",
        [
            "1.2.3.4",
            "::ffff:1.2.3.4",
            "::FFFF:1.2.3.4",
            "::ffff:102:304",  # the form some CPython releases print for the mapped address
            "0:0:0:0:0:ffff:0102:0304",
        ],
    )
    def test_every_spelling_of_one_host_is_one_identity(self, spelling: str) -> None:
        assert peer_of((spelling, 1), {}, 0) == "1.2.3.4"

    def test_different_hosts_stay_distinct_and_scope_ids_are_dropped(self) -> None:
        assert peer_of(("::ffff:1.2.3.5", 1), {}, 0) == "1.2.3.5"
        assert peer_of(("fe80::1%eth0", 1), {}, 0) == peer_of(("fe80::1", 1), {}, 0) == "fe80::1"
        assert peer_of(("::1", 1), {}, 0) == "::1"

    def test_trusted_proxy_entries_are_normalised_the_same_way(self) -> None:
        headers = {"x-forwarded-for": "6.6.6.6, ::ffff:198.51.100.7"}
        assert peer_of(("10.0.0.1", 1), headers, 1) == "198.51.100.7"

    def test_equivalent_spellings_cannot_escape_the_rate_limit_or_the_lockout(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(rate_per_minute=60, burst=1, max_peers=10, clock=clock)
        first, second = (peer_of((a, 1), {}, 0) for a in ("1.2.3.4", "::ffff:102:304"))
        assert limiter.check(first) is None
        assert limiter.check(second) is not None  # same bucket: the second spelling is limited
        lock = AuthLockout(
            max_failures=1, window_seconds=60, lockout_seconds=60, max_peers=4, clock=clock
        )
        lock.failure(first)
        assert lock.retry_after(second) is not None
