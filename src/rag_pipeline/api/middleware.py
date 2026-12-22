"""Pure-ASGI middleware: request ids, hard body-size limits, response hardening, access log."""

import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from typing import Any

from rag_pipeline.api.errors import too_large_body

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

logger = logging.getLogger("rag_pipeline.api")
_VALID_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")
_BODY_METHODS = frozenset({"POST", "PUT", "PATCH"})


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

    def __init__(self, request_id: str, limit: int, send: Send, receive: Receive) -> None:
        self.request_id = request_id
        self.limit = limit
        self._send = send
        self._receive = receive
        self.status = 0
        self.started = False
        self.exceeded = False
        self._suppress = False
        self._received = 0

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

    async def send(self, message: Message) -> None:
        """Forward the app's response, adding hardening headers, unless a 413 replaces it."""
        if self._suppress:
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
    ) -> None:
        self._app = app
        self._default = default_limit
        self._limits = dict(path_limits or {})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        supplied = headers.get("x-request-id", "")
        request_id = supplied if _VALID_ID.match(supplied) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        exchange = _Exchange(
            request_id, self._limits.get(scope["path"], self._default), send, receive
        )
        declared = headers.get("content-length", "")
        began = time.monotonic()
        try:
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
            route = scope.get("route")
            logger.info(
                "request id=%s method=%s route=%s status=%s ms=%d",
                request_id,
                scope["method"],
                getattr(route, "path", "unmatched"),
                exchange.status,
                (time.monotonic() - began) * 1000,
            )
