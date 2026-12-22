"""The OpenAI provider against the real SDK with a mocked HTTP transport (no network)."""

import asyncio
from typing import Any

import pytest
from pydantic import SecretStr

from rag_pipeline.domain import EmbeddingKind, ErrorCode, PipelineException
from rag_pipeline.embeddings import (
    EmbeddingProvider,
    OpenAIEmbeddingProvider,
    openai_support_available,
)
from rag_pipeline.embeddings import openai as openai_module
from tests.openai_mock import (
    AnyValue,
    Handler,
    HttpRequest,
    HttpResponse,
    connect_error,
    embedding_body,
    error_body,
    make_client,
    request_json,
    response,
    timeout_error,
)

DIMS = 4


class Sleeps:
    """A recording replacement for ``asyncio.sleep`` so retry tests run instantly."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def vec(seed: int) -> list[float]:
    return [float(seed + 1), 0.5, 0.25, 0.125]


def provider(
    handler: Handler, sleeps: Sleeps | None = None, **kwargs: AnyValue
) -> OpenAIEmbeddingProvider:
    options: dict[str, Any] = {
        "api_key": "sk-test-key",
        "model": "text-embedding-3-small",
        "dimensions": DIMS,
        "client": make_client(handler),
        "sleep": sleeps or Sleeps(),
        "backoff_seconds": 0.5,
        "max_retries": 3,
    }
    return OpenAIEmbeddingProvider(**(options | kwargs))


def echo_handler(calls: list[dict[str, Any]]) -> Handler:
    def handler(request: HttpRequest) -> HttpResponse:
        body = request_json(request)
        calls.append({"body": body, "auth": request.headers.get("authorization")})
        return response(200, embedding_body([vec(i) for i in range(len(body["input"]))]))

    return handler


class TestSuccess:
    async def test_space_protocol_and_request_shape(self) -> None:
        calls: list[dict[str, Any]] = []
        p = provider(echo_handler(calls))
        assert isinstance(p, EmbeddingProvider)
        assert p.space.kind is EmbeddingKind.SEMANTIC
        assert p.space.identifier == f"openai/text-embedding-3-small/{DIMS}"
        assert (p.model_id, p.dimensions) == ("openai:text-embedding-3-small", DIMS)

        vectors = await p.embed(["alpha", "beta"])
        assert [v.values for v in vectors] == [tuple(vec(0)), tuple(vec(1))]
        assert all(v.model_id == "openai:text-embedding-3-small" for v in vectors)
        (call,) = calls
        assert call["body"] == {
            "model": "text-embedding-3-small",
            "input": ["alpha", "beta"],
            "encoding_format": "float",
            "dimensions": DIMS,
        }
        assert call["auth"] == "Bearer sk-test-key"  # sent to the provider, nowhere else

    async def test_dimensions_are_only_sent_for_models_that_support_them(self) -> None:
        calls: list[dict[str, Any]] = []
        p = provider(echo_handler(calls), model="text-embedding-ada-002")
        await p.embed(["x"])
        assert "dimensions" not in calls[0]["body"]

    async def test_empty_input_makes_no_request(self) -> None:
        calls: list[dict[str, Any]] = []
        assert await provider(echo_handler(calls)).embed([]) == []
        assert calls == []

    async def test_out_of_order_response_items_are_reordered_by_index(self) -> None:
        def handler(_request: HttpRequest) -> HttpResponse:
            return response(200, embedding_body([vec(2), vec(0), vec(1)], indexes=[2, 0, 1]))

        vectors = await provider(handler).embed(["a", "b", "c"])
        assert [v.values for v in vectors] == [tuple(vec(0)), tuple(vec(1)), tuple(vec(2))]

    async def test_large_inputs_are_batched_in_order_with_bounded_concurrency(self) -> None:
        in_flight = {"now": 0, "peak": 0}
        seen: list[list[str]] = []

        async def handler(request: HttpRequest) -> HttpResponse:
            body = request_json(request)
            seen.append(body["input"])
            in_flight["now"] += 1
            in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
            await asyncio.sleep(0.02)
            in_flight["now"] -= 1
            return response(
                200, embedding_body([[float(int(t[1:]) + 1), 1.0, 1.0, 1.0] for t in body["input"]])
            )

        p = provider(handler, max_batch_size=3, max_concurrency=2)
        texts = [f"t{i}" for i in range(10)]
        vectors = await p.embed(texts)
        assert [v.values[0] for v in vectors] == [float(i + 1) for i in range(10)]  # order kept
        assert sorted(len(batch) for batch in seen) == [1, 3, 3, 3]
        assert in_flight["peak"] == 2


class TestRetriesAndErrors:
    async def test_rate_limit_honours_retry_after_then_succeeds(self) -> None:
        attempts = {"n": 0}

        def handler(request: HttpRequest) -> HttpResponse:
            attempts["n"] += 1
            if attempts["n"] < 3:
                return response(429, error_body("slow down"), {"retry-after": "2"})
            return response(200, embedding_body([vec(0)]))

        sleeps = Sleeps()
        vectors = await provider(handler, sleeps).embed(["x"])
        assert len(vectors) == 1
        assert attempts["n"] == 3
        assert sleeps.delays == [2.0, 2.0]

    async def test_exponential_backoff_without_retry_after_and_cap(self) -> None:
        def handler(_request: HttpRequest) -> HttpResponse:
            return response(503, error_body())

        sleeps = Sleeps()
        with pytest.raises(PipelineException) as info:
            await provider(handler, sleeps, max_retries=4, max_backoff_seconds=1.5).embed(["x"])
        assert sleeps.delays == [0.5, 1.0, 1.5, 1.5]  # 0.5 * 2**n, capped
        assert info.value.error.code is ErrorCode.PROVIDER_FAILURE
        assert info.value.error.retryable is True

    async def test_rate_limit_exhaustion_is_typed_and_retryable(self) -> None:
        def handler(_request: HttpRequest) -> HttpResponse:
            return response(429, error_body("quota secret-detail"))

        with pytest.raises(PipelineException) as info:
            await provider(handler, max_retries=1).embed(["x"])
        assert (info.value.error.code, info.value.error.retryable) == (ErrorCode.RATE_LIMITED, True)
        assert "secret-detail" not in str(info.value)

    @pytest.mark.parametrize("status", [401, 403])
    async def test_authentication_failures_are_not_retried(self, status: int) -> None:
        attempts = {"n": 0}

        def handler(_request: HttpRequest) -> HttpResponse:
            attempts["n"] += 1
            return response(status, error_body("Incorrect API key provided: sk-test-key"))

        sleeps = Sleeps()
        with pytest.raises(PipelineException) as info:
            await provider(handler, sleeps).embed(["x"])
        assert info.value.error.code is ErrorCode.AUTHENTICATION
        assert info.value.error.retryable is False
        assert attempts["n"] == 1
        assert sleeps.delays == []
        assert "sk-test-key" not in str(info.value)
        assert "sk-test-key" not in info.value.error.model_dump_json()

    @pytest.mark.parametrize("status", [400, 404, 422])
    async def test_client_errors_are_not_retried_and_bodies_are_not_surfaced(
        self, status: int
    ) -> None:
        attempts = {"n": 0}

        def handler(_request: HttpRequest) -> HttpResponse:
            attempts["n"] += 1
            return response(status, error_body("echoed input: PRIVATE-TEXT"))

        with pytest.raises(PipelineException) as info:
            await provider(handler).embed(["PRIVATE-TEXT"])
        assert info.value.error.code is ErrorCode.PROVIDER_FAILURE
        assert (attempts["n"], info.value.error.retryable) == (1, False)
        assert "PRIVATE-TEXT" not in str(info.value)

    async def test_transport_timeout_is_retried_then_typed(self) -> None:
        attempts = {"n": 0}

        def handler(request: HttpRequest) -> HttpResponse:
            attempts["n"] += 1
            raise timeout_error(request)

        with pytest.raises(PipelineException) as info:
            await provider(handler, max_retries=2).embed(["x"])
        assert attempts["n"] == 3
        assert (info.value.error.code, info.value.error.retryable) == (ErrorCode.TIMEOUT, True)

    async def test_connection_failure_is_retryable(self) -> None:
        def handler(request: HttpRequest) -> HttpResponse:
            raise connect_error(request)

        with pytest.raises(PipelineException) as info:
            await provider(handler, max_retries=0).embed(["x"])
        assert info.value.error.code is ErrorCode.PROVIDER_FAILURE
        assert info.value.error.retryable is True

    async def test_hung_request_hits_the_overall_deadline(self) -> None:
        async def handler(_request: HttpRequest) -> HttpResponse:
            await asyncio.sleep(5)

        p = provider(handler, request_timeout=0.05, max_retries=0)
        with pytest.raises(PipelineException) as info:
            await p.embed(["x"])
        assert info.value.error.code is ErrorCode.TIMEOUT

    async def test_one_failing_batch_fails_the_call(self) -> None:
        def handler(request: HttpRequest) -> HttpResponse:
            body = request_json(request)
            if "bad" in body["input"]:
                return response(400, error_body())
            return response(200, embedding_body([vec(i) for i in range(len(body["input"]))]))

        with pytest.raises(PipelineException):
            await provider(handler, max_batch_size=1).embed(["ok", "bad", "ok2"])


class TestInvalidResponses:
    @pytest.mark.parametrize(
        ("body", "needle"),
        [
            (embedding_body([vec(0)]), "expected 2 vectors"),
            (embedding_body([vec(0), vec(1)], indexes=[0, 0]), "permutation"),
            (embedding_body([vec(0), vec(1)], indexes=[1, 2]), "permutation"),
            (embedding_body([[1.0, 2.0], [1.0, 2.0]]), "expected 4 dimensions"),
            (embedding_body([[0.0] * 4, vec(1)]), "non-finite or all-zero"),
            (embedding_body([[1e200] * 4, vec(1)]), "non-finite or all-zero"),
        ],
    )
    async def test_malformed_embeddings_are_rejected(
        self, body: dict[str, Any], needle: str
    ) -> None:
        def handler(_request: HttpRequest) -> HttpResponse:
            return response(200, body)

        with pytest.raises(PipelineException) as info:
            await provider(handler).embed(["a", "b"])
        assert info.value.error.code is ErrorCode.PROVIDER_FAILURE
        assert info.value.error.retryable is False
        assert needle in info.value.error.message

    async def test_non_json_success_body_is_an_invalid_response(self) -> None:
        def handler(_request: HttpRequest) -> HttpResponse:
            return response(200, "not an embeddings payload")

        with pytest.raises(PipelineException) as info:
            await provider(handler).embed(["a"])
        assert info.value.error.code is ErrorCode.PROVIDER_FAILURE

    async def test_blank_text_is_rejected_before_any_request(self) -> None:
        calls: list[dict[str, Any]] = []
        with pytest.raises(PipelineException) as info:
            await provider(echo_handler(calls)).embed(["fine", "  "])
        assert info.value.error.code is ErrorCode.INVALID_INPUT
        assert calls == []


class TestConstructionAndSecrets:
    def test_repr_never_contains_the_key(self) -> None:
        p = provider(echo_handler([]), api_key=SecretStr("sk-super-secret"))
        assert "sk-super-secret" not in repr(p)
        assert "redacted" in repr(p)

    async def test_owned_client_is_created_and_closed(self) -> None:
        p = OpenAIEmbeddingProvider(api_key=SecretStr("sk-x"), dimensions=8)
        assert p.space.provider == "openai"
        await p.aclose()

    async def test_injected_client_is_not_closed_by_the_provider(self) -> None:
        client = make_client(echo_handler([]))
        p = OpenAIEmbeddingProvider(api_key="sk-x", dimensions=DIMS, client=client)
        await p.aclose()
        assert not client.is_closed()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dimensions": 0},
            {"max_batch_size": 0},
            {"max_concurrency": 0},
            {"max_retries": -1},
            {"request_timeout": 0},
            {"backoff_seconds": -1},
        ],
    )
    def test_invalid_configuration(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="must be"):
            OpenAIEmbeddingProvider(api_key="sk-x", **kwargs)

    def test_missing_sdk_is_a_typed_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(openai_module, "openai", None)
        assert not openai_support_available()
        with pytest.raises(PipelineException) as info:
            OpenAIEmbeddingProvider(api_key="sk-x")
        assert info.value.error.code is ErrorCode.DEPENDENCY_MISSING
        assert "rag-document-pipeline[openai]" in info.value.error.message

    def test_retry_after_header_parsing(self) -> None:
        class Err:
            def __init__(self, value: str | None) -> None:
                self.response = type(
                    "R", (), {"headers": {"retry-after": value} if value else {}}
                )()

        parse = OpenAIEmbeddingProvider._retry_after
        assert parse(Err("1.5")) == 1.5  # type: ignore[arg-type]
        assert parse(Err("abc")) is None  # type: ignore[arg-type]
        assert parse(Err("-3")) is None  # type: ignore[arg-type]
        assert parse(Err("nan")) is None  # type: ignore[arg-type]
        assert parse(Err(None)) is None  # type: ignore[arg-type]
        assert parse(ValueError("no response attribute")) is None
