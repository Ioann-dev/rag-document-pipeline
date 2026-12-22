"""A mocked HTTP transport for the *real* OpenAI SDK. No request ever leaves the process."""

import importlib
import importlib.util
import json
from collections.abc import Callable
from typing import Any

import openai

# The SDK depends on whichever httpx distribution it was built against; follow it.
http_module: Any = importlib.import_module(
    "httpx2" if importlib.util.find_spec("httpx2") else "httpx"
)

HttpRequest = Any
HttpResponse = Any
AnyValue = Any
Handler = Callable[[HttpRequest], HttpResponse]


def response(status: int, body: object, headers: dict[str, str] | None = None) -> HttpResponse:
    """An HTTP response with a JSON body."""
    return http_module.Response(status, json=body, headers=headers or {})


def embedding_body(
    vectors: list[list[float]], *, indexes: list[int] | None = None, model: str = "test-model"
) -> dict[str, Any]:
    """A well-formed /embeddings response body."""
    order = indexes if indexes is not None else list(range(len(vectors)))
    return {
        "object": "list",
        "model": model,
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
        "data": [
            {"object": "embedding", "index": index, "embedding": vector}
            for index, vector in zip(order, vectors, strict=True)
        ],
    }


def error_body(message: str = "boom") -> dict[str, Any]:
    """A provider error body (which tests assert is never surfaced)."""
    return {"error": {"message": message, "type": "invalid_request_error", "code": None}}


def make_client(handler: Handler, *, api_key: str = "sk-test-key") -> openai.AsyncOpenAI:
    """A real ``AsyncOpenAI`` whose transport is ``handler`` and whose own retries are off."""
    transport = http_module.MockTransport(handler)
    return openai.AsyncOpenAI(
        api_key=api_key,
        base_url="https://api.invalid/v1",
        http_client=http_module.AsyncClient(transport=transport),
        max_retries=0,
    )


def request_json(request: HttpRequest) -> dict[str, Any]:
    """The decoded JSON body of a captured request."""
    return json.loads(request.content)  # type: ignore[no-any-return]


def timeout_error(request: HttpRequest) -> Exception:
    """The transport-level timeout exception the SDK translates to ``APITimeoutError``."""
    return http_module.ReadTimeout("timed out", request=request)  # type: ignore[no-any-return]


def connect_error(request: HttpRequest) -> Exception:
    """The transport-level connection failure."""
    return http_module.ConnectError("refused", request=request)  # type: ignore[no-any-return]
