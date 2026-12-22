"""Safe handling of uploaded files: name sanitising and bounded, private temporary storage."""

import asyncio
import os
import re
import unicodedata
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Protocol

from rag_pipeline.domain import ErrorCode, PipelineException, PipelineStage
from rag_pipeline.processing.formats import SUPPORTED_EXTENSIONS

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_NAME = 100
_CHUNK = 64 * 1024


class SupportsRead(Protocol):
    """The slice of ``UploadFile`` this module needs."""

    async def read(self, size: int = -1, /) -> bytes:
        """Read up to ``size`` bytes."""
        ...


def safe_upload_name(raw: str | None) -> str:
    """A storage-safe file name derived from the client's, or a typed error.

    Directory parts are discarded, characters outside ``[A-Za-z0-9._-]`` become ``_``, hidden
    names are refused, the extension must be a supported one, and the length is bounded. The
    result never contains a separator, so it cannot escape the staging directory.
    """
    if not raw or "\x00" in raw:
        raise PipelineException.of(
            ErrorCode.INVALID_INPUT, PipelineStage.LOAD, "the upload needs a file name"
        )
    base = re.split(r"[\\/]", unicodedata.normalize("NFC", raw))[-1].strip()
    name = _UNSAFE.sub("_", base).strip("_")
    if not name or name.startswith("."):
        raise PipelineException.of(
            ErrorCode.INVALID_INPUT, PipelineStage.LOAD, "the file name is not acceptable"
        )
    stem, dot, extension = name.rpartition(".")
    if not dot or f".{extension.lower()}" not in SUPPORTED_EXTENSIONS:
        raise PipelineException.of(
            ErrorCode.UNSUPPORTED,
            PipelineStage.LOAD,
            "unsupported file type; use " + ", ".join(sorted(SUPPORTED_EXTENSIONS)),
        )
    return f"{stem[: _MAX_NAME - len(extension) - 1]}.{extension.lower()}"


def remove_quietly(path: Path) -> None:
    """Delete ``path`` if it exists; never raises."""
    with suppress(OSError):
        path.unlink(missing_ok=True)


async def spool_upload(upload: SupportsRead, directory: Path, max_bytes: int) -> Path:
    """Stream ``upload`` to a new private file in ``directory`` without exceeding ``max_bytes``.

    The file is created exclusively with mode 0600 and a random name. On *any* failure (too
    large, empty, I/O error, cancellation) the partial file is removed before the error
    propagates, so no temporary file is ever left behind by this function.
    """
    path = directory / f"{uuid.uuid4().hex}.part"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    total = 0
    try:
        with os.fdopen(fd, "wb") as handle:
            while chunk := await upload.read(_CHUNK):
                total += len(chunk)
                if total > max_bytes:
                    raise PipelineException.of(
                        ErrorCode.LIMIT_EXCEEDED,
                        PipelineStage.LOAD,
                        f"the upload exceeds the limit of {max_bytes} bytes",
                    )
                await asyncio.to_thread(handle.write, chunk)
        if total == 0:
            raise PipelineException.of(ErrorCode.EMPTY, PipelineStage.LOAD, "the upload is empty")
    except BaseException:
        remove_quietly(path)
        raise
    return path
