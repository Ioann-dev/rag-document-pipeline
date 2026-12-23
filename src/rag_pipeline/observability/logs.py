"""Structured JSON logging with a defensive redaction filter.

The code base never logs document text, questions, prompts, credentials or provider payloads.
:class:`RedactingFilter` is a *second* line of defence: if something sensitive-looking ever
reaches a log record it is masked before it is written.
"""

import json
import logging
import re
import sys
from datetime import UTC, datetime

_REDACTIONS = (
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer [REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), "[REDACTED-KEY]"),
    (re.compile(r"(?i)(api[_-]?key|token|password|secret)(\s*[=:]\s*)\S+"), r"\1\2[REDACTED]"),
    (re.compile(r"(?i)(postgres(?:ql)?://[^:/\s@]+):[^@\s]+@"), r"\1:[REDACTED]@"),
    (re.compile(r"(?<![\w/])/(?:Users|home|private|var|tmp|srv|etc|opt)/[^\s'\",)]+"), "[PATH]"),
)
_FIELDS = ("request_id", "route", "status", "duration_ms")


def redact(text: str) -> str:
    """Mask credentials, connection strings and absolute filesystem paths in ``text``."""
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


class RedactingFilter(logging.Filter):
    """Redacts the formatted message and any string ``extra`` fields in place."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Always keeps the record, after masking it."""
        record.msg = redact(record.getMessage())
        record.args = None
        for name in _FIELDS:
            value = getattr(record, name, None)
            if isinstance(value, str):
                setattr(record, name, redact(value))
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line with a fixed, allow-listed set of fields."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialise ``record``; exception *types* are logged, never messages or stacks."""
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": redact(record.getMessage()),
        }
        for name in _FIELDS:
            if hasattr(record, name):
                payload[name] = getattr(record, name)
        if record.exc_info and record.exc_info[0] is not None:
            payload["exception_type"] = record.exc_info[0].__name__
        return json.dumps(payload, separators=(",", ":"), default=str)


def configure_logging(level: str = "INFO", *, stream: object = None) -> logging.Handler:
    """Install a JSON, redacting handler on the ``rag_pipeline`` logger tree and return it."""
    handler = logging.StreamHandler(stream or sys.stderr)  # type: ignore[arg-type]
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RedactingFilter())
    logger = logging.getLogger("rag_pipeline")
    logger.handlers = [h for h in logger.handlers if not isinstance(h.formatter, JsonFormatter)]
    logger.addHandler(handler)
    logger.setLevel(level.upper())
    logger.propagate = False
    return handler
