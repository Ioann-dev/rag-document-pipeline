"""One error shape for every failure, and the mapping from domain errors to HTTP statuses."""

import json
import logging
from collections.abc import Mapping

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_pipeline.api.models import ErrorBody, ErrorResponse
from rag_pipeline.domain import ErrorCode, PipelineException

logger = logging.getLogger("rag_pipeline.api")

_STATUS: dict[ErrorCode, int] = {
    ErrorCode.INVALID_INPUT: 422,
    ErrorCode.LIMIT_EXCEEDED: 422,
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.UNSUPPORTED: 415,
    ErrorCode.ACCESS_DENIED: 403,
    ErrorCode.ENCRYPTED: 422,
    ErrorCode.CORRUPTED: 422,
    ErrorCode.EMPTY: 422,
    ErrorCode.TIMEOUT: 504,
    ErrorCode.RATE_LIMITED: 503,
    ErrorCode.AUTHENTICATION: 502,  # our credentials to an upstream failed; never a client 401
    ErrorCode.INVALID_OUTPUT: 502,
    ErrorCode.DEPENDENCY_MISSING: 501,
    ErrorCode.CONFIGURATION: 500,
    ErrorCode.INTERNAL: 500,
}
_MAX_DETAILS = 10


class ApiError(Exception):
    """An error the API raises on purpose, already in its public form."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retryable = retryable
        self.headers = dict(headers or {})


def request_id_of(request: Request) -> str:
    """The request id assigned by the middleware."""
    return str(getattr(request.state, "request_id", "unknown"))


def error_response(
    status: int,
    request_id: str,
    code: str,
    message: str,
    *,
    retryable: bool = False,
    details: list[dict[str, str]] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """A JSON error response in the standard envelope."""
    body = ErrorResponse(
        error=ErrorBody(
            code=code,
            message=message,
            request_id=request_id,
            retryable=retryable,
            details=details,
        )
    )
    return JSONResponse(
        body.model_dump(mode="json"), status_code=status, headers=dict(headers or {})
    )


def status_for(error: PipelineException) -> int:
    """HTTP status for a domain error. Retryable provider failures are 503, others 502."""
    code = error.error.code
    if code is ErrorCode.PROVIDER_FAILURE:
        return 503 if error.error.retryable else 502
    return _STATUS.get(code, 500)


def install_error_handlers(app: FastAPI) -> None:
    """Register handlers so that *every* failure uses the standard envelope."""

    async def on_api_error(request: Request, exc: ApiError) -> JSONResponse:
        return error_response(
            exc.status,
            request_id_of(request),
            exc.code,
            exc.message,
            retryable=exc.retryable,
            headers=exc.headers,
        )

    async def on_pipeline_error(request: Request, exc: PipelineException) -> JSONResponse:
        status = status_for(exc)
        telemetry = getattr(request.app.state, "telemetry", None)
        if telemetry is not None:
            telemetry.db_failure(exc.error)
        # Domain messages are fixed strings. 5xx errors that could describe internals are generic.
        message = "internal error" if status == 500 else exc.error.message  # noqa: PLR2004
        return error_response(
            status,
            request_id_of(request),
            exc.error.code.value,
            message,
            retryable=exc.error.retryable,
        )

    async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # pydantic's default body echoes the offending *input*; we report only where and why.
        details = [
            {"loc": ".".join(str(p) for p in e["loc"]), "msg": str(e["msg"])[:200]}
            for e in exc.errors()[:_MAX_DETAILS]
        ]
        return error_response(
            422,
            request_id_of(request),
            "invalid_request",
            "the request is invalid",
            details=details,
        )

    async def on_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        codes = {401: "unauthorized", 404: "not_found", 405: "method_not_allowed", 413: "too_large"}
        return error_response(
            exc.status_code,
            request_id_of(request),
            codes.get(exc.status_code, "http_error"),
            "not found" if exc.status_code == 404 else "request rejected",  # noqa: PLR2004
            headers=getattr(exc, "headers", None),
        )

    async def on_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled %s", type(exc).__name__)  # type only: never the message
        return error_response(500, request_id_of(request), "internal_error", "internal error")

    app.add_exception_handler(ApiError, on_api_error)  # type: ignore[arg-type]
    app.add_exception_handler(PipelineException, on_pipeline_error)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, on_validation_error)  # type: ignore[arg-type]
    app.add_exception_handler(StarletteHTTPException, on_http_error)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, on_unexpected)


def envelope_body(request_id: str, code: str, message: str, *, retryable: bool = False) -> bytes:
    """A raw error envelope for responses produced by the ASGI middleware."""
    envelope = ErrorResponse(
        error=ErrorBody(code=code, message=message, request_id=request_id, retryable=retryable)
    )
    return json.dumps(envelope.model_dump(mode="json")).encode()


def too_large_body(request_id: str, limit: int) -> bytes:
    """The raw 413 body used by the ASGI middleware (it runs outside FastAPI's handlers)."""
    envelope = ErrorResponse(
        error=ErrorBody(
            code="request_too_large",
            message=f"the request body exceeds the limit of {limit} bytes",
            request_id=request_id,
        )
    )
    return json.dumps(envelope.model_dump(mode="json")).encode()
