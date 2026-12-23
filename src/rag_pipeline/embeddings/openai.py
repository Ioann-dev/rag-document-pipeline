"""Optional OpenAI embedding provider (extra ``openai``) built on the official SDK.

This provider is **semantic** (a learned model) and requires network access and an API key.
It is never constructed by default; the offline hashing provider remains the default.
The SDK's own retries are disabled so that retry policy, timeouts and error mapping are
explicit and testable. Errors never contain the API key, request text or response bodies.
"""

import asyncio
import math
from collections.abc import Awaitable, Callable, Sequence

from pydantic import SecretStr, ValidationError

from rag_pipeline.domain import (
    EmbeddingKind,
    EmbeddingSpace,
    EmbeddingVector,
    ErrorCode,
    PipelineException,
    PipelineStage,
)
from rag_pipeline.execution import gather_bounded

try:
    import openai
except ImportError:  # pragma: no cover - exercised by monkeypatching in tests
    openai = None  # type: ignore[assignment]

_MAX_RETRY_AFTER_SECONDS = 30.0
_SERVER_ERROR = 500


def openai_support_available() -> bool:
    """Whether the optional ``openai`` SDK is installed."""
    return openai is not None


def _fail(code: ErrorCode, message: str, *, retryable: bool = False) -> PipelineException:
    return PipelineException.of(code, PipelineStage.EMBED, message, retryable=retryable)


class OpenAIEmbeddingProvider:
    """Batched, bounded-concurrency embeddings with controlled retries and strict validation.

    ``dimensions`` is mandatory because the embedding space (and every stored vector) must be
    known up front. For ``text-embedding-3-*`` models it is sent to the API (server-side
    shortening); for other models it must equal the model's native size.
    """

    def __init__(
        self,
        *,
        api_key: SecretStr | str,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        base_url: str | None = None,
        request_timeout: float = 30.0,
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
        max_backoff_seconds: float = 8.0,
        max_batch_size: int = 64,
        max_concurrency: int = 2,
        client: "openai.AsyncOpenAI | None" = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if openai is None:
            raise _fail(
                ErrorCode.DEPENDENCY_MISSING,
                "OpenAI support requires the optional dependency: "
                "pip install 'rag-document-pipeline[openai]'",
            )
        if min(dimensions, max_batch_size, max_concurrency) < 1 or max_retries < 0:
            msg = "dimensions, max_batch_size and max_concurrency must be positive; retries >= 0"
            raise ValueError(msg)
        if request_timeout <= 0 or backoff_seconds < 0 or max_backoff_seconds < 0:
            msg = "request_timeout must be positive and backoff values non-negative"
            raise ValueError(msg)
        self._space = EmbeddingSpace(
            provider="openai",
            model=model,
            dimensions=dimensions,
            kind=EmbeddingKind.SEMANTIC,
            vector_model_id=f"openai:{model}",
        )
        self._send_dimensions = model.startswith("text-embedding-3")
        self._max_retries = max_retries
        self.on_retry: Callable[[], None] | None = None  # optional metrics hook
        self._backoff = backoff_seconds
        self._max_backoff = max_backoff_seconds
        self._max_batch = max_batch_size
        self._max_concurrency = max_concurrency
        self._timeout = request_timeout
        self._sleep = sleep
        secret = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        self._owns_client = client is None
        self._client = client or openai.AsyncOpenAI(
            api_key=secret, base_url=base_url, timeout=request_timeout, max_retries=0
        )

    def __repr__(self) -> str:
        return f"OpenAIEmbeddingProvider(model={self._space.model!r}, api_key=<redacted>)"

    @property
    def model_id(self) -> str:
        """Identifier stamped on vectors (``openai:<model>``)."""
        return self._space.vector_model_id

    @property
    def dimensions(self) -> int:
        """Vector dimensionality."""
        return self._space.dimensions

    @property
    def space(self) -> EmbeddingSpace:
        """A semantic embedding space."""
        return self._space

    async def aclose(self) -> None:
        """Close the HTTP client if this provider created it."""
        if self._owns_client:
            await self._client.close()

    async def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        """Embed ``texts`` in order; batches run concurrently up to ``max_concurrency``."""
        if any(not text.strip() for text in texts):
            raise _fail(ErrorCode.INVALID_INPUT, "cannot embed empty or blank text")
        batches = [texts[i : i + self._max_batch] for i in range(0, len(texts), self._max_batch)]
        results = await gather_bounded(
            [lambda batch=batch: self._embed_batch(batch) for batch in batches],
            limit=self._max_concurrency,
        )
        return [vector for batch in results for vector in batch]

    # -- one request with controlled retries ------------------------------------------------

    async def _embed_batch(self, batch: Sequence[str]) -> list[EmbeddingVector]:
        attempt = 0
        while True:
            try:
                response = await asyncio.wait_for(self._request(batch), self._timeout + 1.0)
            except TimeoutError:
                error = _fail(ErrorCode.TIMEOUT, "embedding request timed out", retryable=True)
                retry_after = None
            except PipelineException:
                raise
            except Exception as exc:
                error, retry_after = self._map_error(exc)
            else:
                return self._validate(response, len(batch))
            if not error.error.retryable or attempt >= self._max_retries:
                raise error
            delay = retry_after if retry_after is not None else self._backoff * (2**attempt)
            if self.on_retry is not None:
                self.on_retry()
            await self._sleep(min(delay, self._max_backoff))
            attempt += 1

    async def _request(self, batch: Sequence[str]) -> "openai.types.CreateEmbeddingResponse":
        kwargs: dict[str, object] = {}
        if self._send_dimensions:
            kwargs["dimensions"] = self._space.dimensions
        return await self._client.embeddings.create(
            model=self._space.model,
            input=list(batch),
            encoding_format="float",
            **kwargs,  # type: ignore[arg-type]
        )

    def _map_error(self, exc: Exception) -> tuple[PipelineException, float | None]:
        """Map an SDK exception to ``(typed error, server-suggested retry delay)``."""
        if openai is None:
            raise _fail(ErrorCode.DEPENDENCY_MISSING, "the openai SDK is not installed")
        retry_after: float | None = None
        retryable = False
        if isinstance(exc, openai.AuthenticationError | openai.PermissionDeniedError):
            code, message = ErrorCode.AUTHENTICATION, "authentication failed; check the API key"
        elif isinstance(exc, openai.RateLimitError):
            code, message, retryable = ErrorCode.RATE_LIMITED, "rate limited by the provider", True
            retry_after = self._retry_after(exc)
        elif isinstance(exc, openai.APITimeoutError):
            code, message, retryable = ErrorCode.TIMEOUT, "embedding request timed out", True
        elif isinstance(exc, openai.APIConnectionError):
            code, message, retryable = ErrorCode.PROVIDER_FAILURE, "cannot reach the provider", True
        elif isinstance(exc, openai.APIStatusError) and exc.status_code >= _SERVER_ERROR:
            code, retryable = ErrorCode.PROVIDER_FAILURE, True
            message = f"provider error (status {exc.status_code})"
            retry_after = self._retry_after(exc)
        elif isinstance(exc, openai.APIStatusError):
            code = ErrorCode.PROVIDER_FAILURE
            message = f"request rejected by the provider (status {exc.status_code})"
        else:
            code = ErrorCode.PROVIDER_FAILURE
            message = f"invalid provider response ({type(exc).__name__})"
        return _fail(code, message, retryable=retryable), retry_after

    @staticmethod
    def _retry_after(exc: Exception) -> float | None:
        response = getattr(exc, "response", None)
        header = response.headers.get("retry-after") if response is not None else None
        try:
            value = float(header) if header is not None else None
        except ValueError:
            return None
        return value if value is not None and math.isfinite(value) and value >= 0 else None

    # -- response validation ----------------------------------------------------------------

    def _validate(
        self, response: "openai.types.CreateEmbeddingResponse", expected: int
    ) -> list[EmbeddingVector]:
        """Strictly validate count, index permutation, dimensions, finiteness and norm."""

        def invalid(reason: str) -> PipelineException:
            return _fail(ErrorCode.PROVIDER_FAILURE, f"invalid embedding response: {reason}")

        try:
            items = [(int(item.index), list(item.embedding)) for item in response.data]
        except (AttributeError, TypeError, ValueError):
            raise invalid("unexpected response shape") from None
        if len(items) != expected:
            raise invalid(f"expected {expected} vectors, got {len(items)}")
        if sorted(index for index, _ in items) != list(range(expected)):
            raise invalid("indexes are not a permutation of the input positions")
        vectors: list[EmbeddingVector] = []
        for _, values in sorted(items, key=lambda entry: entry[0]):
            if len(values) != self._space.dimensions:
                raise invalid(f"expected {self._space.dimensions} dimensions, got {len(values)}")
            try:
                vectors.append(
                    EmbeddingVector(model_id=self._space.vector_model_id, values=tuple(values))
                )
            except ValidationError:
                raise invalid("non-finite or all-zero vector") from None
        return vectors
