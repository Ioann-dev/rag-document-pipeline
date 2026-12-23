"""Pure-ASGI middleware: request ids, hard body-size limits, response hardening, access log."""

import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from typing import Any

from rag_pipeline.api.admission import RateLimiter, peer_of
from rag_pipeline.api.errors import envelope_body, too_large_body
from rag_pipeline.observability import Telemetry

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

logger = logging.getLogger("rag_pipeline.api")
_VALID_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")
_BODY_METHODS = frozenset({"POST", "PUT", "PATCH"})
_RATE_EXEMPT = frozenset({"/health", "/ready"})  # cheap probes; still bounded by in-flight cap


class _BodyTooLargeError(Exception):
    pass


def _hardening(request_id: str) -> list[tuple[bytes, bytes]]:
    return [
        (b"x-request-id", request_id.encode()),
        (b"cache-control", b"no-store"),
        (b"x-content-type-options", b"nosniff"),
    ]


class _Exchange:
    """The state of one request/response exchange."""

    def __init__(
        self, request_id: str, limit: int, send: Send, receive: Receive, max_response: int
    ) -> None:
        self.request_id = request_id
        self.limit = limit
        self.max_response = max_response
        self._send = send
        self._receive = receive
        self.status = 0
        self.started = False
        self.exceeded = False
        self._suppress = False
        self._received = 0
        self.oversize = False

    async def respond_too_large(self) -> None:
        """Send the standard 413 envelope (once)."""
        body = too_large_body(self.request_id, self.limit)
        await self._send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    *_hardening(self.request_id),
                    (b"connection", b"close"),
                ],
            }
        )
        await self._send({"type": "http.response.body", "body": body})
        self.status, self.started = 413, True

    async def respond(
        self,
        status: int,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        headers: list[tuple[bytes, bytes]] | None = None,
    ) -> None:
        """Send a standard error envelope generated outside the application."""
        body = envelope_body(self.request_id, code, message, retryable=retryable)
        await self._send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    *_hardening(self.request_id),
                    *(headers or []),
                ],
            }
        )
        await self._send({"type": "http.response.body", "body": body})
        self.status, self.started = status, True

    async def send(self, message: Message) -> None:
        """Forward the app's response, adding hardening headers, unless a 413 replaces it."""
        if self._suppress:
            return
        if message["type"] == "http.response.start" and not self.exceeded:
            declared = dict(message.get("headers", [])).get(b"content-length", b"")
            if declared.isdigit() and int(declared) > self.max_response:
                self._suppress = True  # an oversize response is replaced, never truncated
                await self.respond(500, "response_too_large", "the response exceeded its limit")
                self.oversize = True
                return
        if self.exceeded and not self.started:
            self._suppress = True  # whatever the app tried to say, the client sees the 413
            await self.respond_too_large()
            return
        if message["type"] == "http.response.start":
            self.status, self.started = message["status"], True
            message = dict(message)
            message["headers"] = [*message.get("headers", []), *_hardening(self.request_id)]
        await self._send(message)

    async def receive(self) -> Message:
        """Forward body chunks, aborting once more than ``limit`` bytes have arrived."""
        message = await self._receive()
        if message["type"] == "http.request":
            self._received += len(message.get("body", b""))
            if self._received > self.limit:
                self.exceeded = True
                raise _BodyTooLargeError
        return message


class RequestContextMiddleware:
    """Assigns ``X-Request-ID``, enforces body limits and hardens every response.

    The limit is enforced twice: against ``Content-Length`` before reading anything, and while
    streaming (for chunked bodies with no length). In both cases the client gets one standard
    413 envelope regardless of what the application would have answered. Only the *route
    template* is logged: never bodies, queries, header values, filenames or client paths.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        default_limit: int,
        path_limits: Mapping[str, int] | None = None,
        max_response_bytes: int = 2_097_152,
        max_in_flight: int = 1_000_000,
        limiter: RateLimiter | None = None,
        trusted_proxy_hops: int = 0,
        telemetry: Telemetry | None = None,
    ) -> None:
        self._app = app
        self._default = default_limit
        self._limits = dict(path_limits or {})
        self._max_response = max_response_bytes
        self._max_in_flight = max_in_flight
        self._in_flight = 0
        self._limiter = limiter
        self._hops = trusted_proxy_hops
        self._telemetry = telemetry

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        supplied = headers.get("x-request-id", "")
        request_id = supplied if _VALID_ID.match(supplied) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        exchange = _Exchange(
            request_id,
            self._limits.get(scope["path"], self._default),
            send,
            receive,
            self._max_response,
        )
        peer = peer_of(scope.get("client"), headers, self._hops)
        scope["state"]["peer"] = peer
        declared = headers.get("content-length", "")
        began = time.monotonic()
        counted = False
        try:
            if await self._reject(exchange, scope["path"], peer):
                return
            self._in_flight += 1
            counted = True
            if self._telemetry is not None:
                self._telemetry.http_in_flight.set(self._in_flight)
            too_big = (
                scope["method"] in _BODY_METHODS
                and declared.isdigit()
                and int(declared) > exchange.limit
            )
            if too_big:
                await exchange.respond_too_large()
            else:
                await self._app(scope, exchange.receive, exchange.send)
        except _BodyTooLargeError:
            if not exchange.started:
                await exchange.respond_too_large()
        except Exception:
            if exchange.exceeded and not exchange.started:
                await exchange.respond_too_large()
            else:
                raise
        finally:
            if counted:
                self._in_flight -= 1
            self._record(scope, exchange, request_id, time.monotonic() - began)

    def _record(self, scope: Scope, exchange: _Exchange, request_id: str, elapsed: float) -> None:
        route = getattr(scope.get("route"), "path", "unmatched")
        if self._telemetry is not None:
            self._telemetry.http_in_flight.set(self._in_flight)
            if exchange.exceeded:
                self._telemetry.rejections.inc(reason="too_large")
            self._telemetry.record_request(scope["method"], route, exchange.status or 500, elapsed)
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "route": route,
                "status": exchange.status,
                "duration_ms": round(elapsed * 1000),
            },
        )

    async def _reject(self, exchange: _Exchange, path: str, peer: str) -> bool:
        rejection = self._admit(path, peer)
        if rejection is None:
            return False
        reason, status, code, message, retry_after = rejection
        if self._telemetry is not None:
            self._telemetry.rejections.inc(reason=reason)
        seconds = str(max(1, int(retry_after + 0.999))).encode()
        await exchange.respond(
            status, code, message, retryable=True, headers=[(b"retry-after", seconds)]
        )
        return True

    def _admit(self, path: str, peer: str) -> tuple[str, int, str, str, float] | None:
        """``None`` to proceed, or ``(metric reason, status, code, message, retry_after)``."""
        if self._in_flight >= self._max_in_flight:
            return ("overloaded", 503, "overloaded", "too many requests in flight", 1.0)
        if self._limiter is not None and path not in _RATE_EXEMPT:
            wait = self._limiter.check(peer)
            if wait is not None:
                return ("rate_limited", 429, "rate_limited", "too many requests", wait)
        return None
