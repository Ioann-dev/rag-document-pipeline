"""Shared retry/timeout/error-classification logic for SDK-based LLM providers."""

import asyncio
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from types import ModuleType

from rag_pipeline.domain import ErrorCode, PipelineException, PipelineStage

_MAX_RETRY_AFTER_SECONDS = 30.0
_SERVER_ERROR = 500


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Attempt limits and delays. Backoff is deterministic (no jitter) so tests are exact."""

    max_retries: int = 3
    backoff_seconds: float = 0.5
    max_backoff_seconds: float = 8.0
    request_timeout: float = 60.0
    on_retry: Callable[[], None] | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_retries < 0 or self.backoff_seconds < 0 or self.max_backoff_seconds < 0:
            msg = "retries and backoff values must be non-negative"
            raise ValueError(msg)
        if self.request_timeout <= 0:
            msg = "request_timeout must be positive"
            raise ValueError(msg)


def _fail(code: ErrorCode, message: str, *, retryable: bool = False) -> PipelineException:
    return PipelineException.of(code, PipelineStage.GENERATE, message, retryable=retryable)


def retry_after_seconds(exc: Exception) -> float | None:
    """The server's ``Retry-After`` hint in seconds, if present, finite and non-negative."""
    response = getattr(exc, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    try:
        value = float(header) if header is not None else None
    except ValueError:
        return None
    return value if value is not None and math.isfinite(value) and value >= 0 else None


def classify_sdk_error(sdk: ModuleType, exc: Exception) -> tuple[PipelineException, float | None]:
    """Map an exception from the ``openai`` or ``anthropic`` SDK to a typed error.

    Messages are fixed strings: they never contain the API key, request text, provider response
    bodies or the SDK's own exception text. Returns ``(error, retry_after_hint)``.
    """
    retry_after: float | None = None
    retryable = False
    status = getattr(exc, "status_code", None)
    if isinstance(exc, sdk.AuthenticationError | sdk.PermissionDeniedError):
        code, message = ErrorCode.AUTHENTICATION, "authentication failed; check the API key"
    elif isinstance(exc, sdk.RateLimitError):
        code, message, retryable = ErrorCode.RATE_LIMITED, "rate limited by the provider", True
        retry_after = retry_after_seconds(exc)
    elif isinstance(exc, sdk.APITimeoutError):
        code, message, retryable = ErrorCode.TIMEOUT, "the provider request timed out", True
    elif isinstance(exc, sdk.APIConnectionError):
        code, message, retryable = ErrorCode.PROVIDER_FAILURE, "cannot reach the provider", True
    elif isinstance(exc, sdk.APIStatusError) and status is not None and status >= _SERVER_ERROR:
        code, retryable = ErrorCode.PROVIDER_FAILURE, True
        message = f"provider error (status {status})"
        retry_after = retry_after_seconds(exc)
    elif isinstance(exc, sdk.APIStatusError):
        code = ErrorCode.PROVIDER_FAILURE
        message = f"request rejected by the provider (status {status})"
    else:
        code = ErrorCode.INVALID_OUTPUT
        message = f"invalid provider response ({type(exc).__name__})"
    return _fail(code, message, retryable=retryable), retry_after


async def call_with_retries[T](
    operation: Callable[[], Awaitable[T]],
    *,
    sdk: ModuleType,
    policy: RetryPolicy,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Run ``operation`` with a per-attempt deadline and bounded, classified retries.

    Retryable failures (rate limit, timeout, connection, 5xx) wait for ``Retry-After`` when the
    server gave one, otherwise ``backoff * 2**attempt``, never more than ``max_backoff_seconds``.
    Authentication and 4xx errors fail immediately. ``PipelineException`` raised by the operation
    itself (for example invalid output) passes through untouched and is never retried.
    """
    attempt = 0
    while True:
        try:
            return await asyncio.wait_for(operation(), policy.request_timeout + 1.0)
        except PipelineException:
            raise
        except TimeoutError:
            error = _fail(ErrorCode.TIMEOUT, "the provider request timed out", retryable=True)
            hint = None
        except Exception as exc:
            error, hint = classify_sdk_error(sdk, exc)
        if not error.error.retryable or attempt >= policy.max_retries:
            raise error
        delay = hint if hint is not None else policy.backoff_seconds * (2**attempt)
        if policy.on_retry is not None:
            policy.on_retry()
        await sleep(min(delay, policy.max_backoff_seconds))
        attempt += 1
