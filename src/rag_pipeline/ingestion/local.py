"""Bounded, root-confined local filesystem loader and deterministic discovery.

Threat model: file names and directory layouts are attacker-controlled. The loader
refuses traversal outside its root, never follows symlinks, skips hidden and
obviously sensitive files, only reads regular files, bounds every read, and never
puts absolute paths in URIs, errors or metadata. File *contents* are not trusted
either; see the parsers for content-level controls.
"""

import asyncio
import os
import stat
from pathlib import PurePosixPath
from typing import Annotated
from urllib.parse import quote

from pydantic import Field, ValidationError

from rag_pipeline.domain import (
    DocumentMetadata,
    DocumentSource,
    ErrorCode,
    MetadataAttribute,
    PipelineException,
    PipelineStage,
    RawDocument,
    SourceKind,
)
from rag_pipeline.domain.primitives import DomainModel
from rag_pipeline.processing.formats import SUPPORTED_EXTENSIONS, detect_media_type

_MAX_LOCATION_CHARS = 1024
_MAX_SKIPPED_REPORTED = 1000
_MAX_SCANNED_ENTRIES = 100_000
_READ_CHUNK = 64 * 1024

_SENSITIVE_NAMES = frozenset(
    {
        "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "authorized_keys", "known_hosts",
        "credentials", "secrets", "secret", "passwd", "shadow", "htpasswd", "netrc",
    }
)  # fmt: skip
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".kdbx", ".gpg", ".asc")
_SENSITIVE_FRAGMENTS = (
    "secret", "credential", "password", "passwd", "private_key", "private-key", "api_key",
    "api-key", "apikey",
)  # fmt: skip


def sensitive_reason(name: str) -> str | None:
    """Why ``name`` must not be ingested (``hidden`` / ``sensitive``), or ``None``."""
    lowered = name.lower()
    if lowered.startswith("."):
        return "hidden"
    stem = lowered.rsplit(".", 1)[0]
    if (
        lowered in _SENSITIVE_NAMES
        or stem in _SENSITIVE_NAMES
        or lowered.endswith(_SENSITIVE_SUFFIXES)
        or any(fragment in lowered for fragment in _SENSITIVE_FRAGMENTS)
    ):
        return "sensitive"
    return None


class SkippedEntry(DomainModel):
    """A path discovery deliberately did not select, with the reason."""

    path: Annotated[str, Field(max_length=2048)]
    reason: str


class DiscoveryResult(DomainModel):
    """Selected locations in deterministic (sorted) order plus what was skipped and why."""

    locations: tuple[str, ...]
    skipped: tuple[SkippedEntry, ...]
    skipped_total: int


def _deny(code: ErrorCode, message: str, uri: str | None = None) -> PipelineException:
    return PipelineException.of(code, PipelineStage.LOAD, message, source_uri=uri)


def _file_uri(parts: tuple[str, ...]) -> str:
    """Root-relative URI: ``file:///dir/name``. The root's absolute path is never included."""
    return "file:///" + "/".join(quote(part, safe="") for part in parts)


class LocalFileLoader:
    """Loads supported files beneath a single root directory."""

    name = "local-file-loader"

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        max_bytes: int,
        max_files: int = 1000,
        max_depth: int = 8,
    ) -> None:
        if max_bytes < 1 or max_files < 1 or max_depth < 0:
            msg = "max_bytes and max_files must be positive and max_depth non-negative"
            raise ValueError(msg)
        resolved = os.path.realpath(root)
        if not os.path.isdir(resolved):
            msg = "root must be an existing directory"
            raise ValueError(msg)
        self._root = resolved
        self._max_bytes = max_bytes
        self._max_files = max_files
        self._max_depth = max_depth

    def __repr__(self) -> str:
        return f"LocalFileLoader(root=<redacted>, max_bytes={self._max_bytes})"

    # -- path confinement ---------------------------------------------------------------

    def _parts(self, location: str) -> tuple[str, ...]:
        """Resolve ``location`` lexically to root-relative parts or raise ``ACCESS_DENIED``."""
        if not location or "\x00" in location or len(location) > _MAX_LOCATION_CHARS:
            raise _deny(ErrorCode.INVALID_INPUT, "location is empty, too long or contains NUL")
        joined = location if os.path.isabs(location) else os.path.join(self._root, location)
        normalized = os.path.normpath(joined)
        if os.path.commonpath([self._root, normalized]) != self._root:
            raise _deny(ErrorCode.ACCESS_DENIED, "location is outside the configured root")
        relative = os.path.relpath(normalized, self._root)
        return () if relative == "." else tuple(PurePosixPath(relative.replace(os.sep, "/")).parts)

    def _walk(self, parts: tuple[str, ...]) -> str:
        """Check every component (policy + lstat) and return the absolute path."""
        uri = _file_uri(parts)
        current = self._root
        for index, part in enumerate(parts):
            if (reason := sensitive_reason(part)) is not None:
                raise _deny(ErrorCode.ACCESS_DENIED, f"path component is {reason}", uri)
            current = os.path.join(current, part)
            try:
                mode = os.lstat(current).st_mode
            except FileNotFoundError:
                raise _deny(ErrorCode.NOT_FOUND, "no such file or directory", uri) from None
            except OSError:
                raise _deny(ErrorCode.ACCESS_DENIED, "path is not accessible", uri) from None
            if stat.S_ISLNK(mode):
                raise _deny(ErrorCode.ACCESS_DENIED, "symbolic links are not followed", uri)
            if index < len(parts) - 1 and not stat.S_ISDIR(mode):
                raise _deny(ErrorCode.NOT_FOUND, "no such file or directory", uri)
        return current

    # -- loading --------------------------------------------------------------------------

    async def load(self, location: str) -> RawDocument:
        """Read one file (relative to the root, or absolute inside it)."""
        return await asyncio.to_thread(self._read, location)

    def _read(self, location: str) -> RawDocument:
        parts = self._parts(location)
        if not parts:
            raise _deny(ErrorCode.INVALID_INPUT, "location is a directory, not a file")
        uri = _file_uri(parts)
        path = self._walk(parts)
        data = self._read_bytes(path, uri)
        media_type = detect_media_type(parts[-1], data, source_uri=uri)
        try:
            source = DocumentSource(
                uri=uri, kind=SourceKind.FILE, loader=self.name, media_type=media_type
            )
            metadata = DocumentMetadata(
                attributes=(
                    MetadataAttribute(key="file_name", value=parts[-1][:1024]),
                    MetadataAttribute(key="file_size", value=len(data)),
                )
            )
        except ValidationError:
            raise _deny(ErrorCode.INVALID_INPUT, "path cannot be represented as a URI") from None
        return RawDocument(source=source, data=data, metadata=metadata)

    def _read_bytes(self, path: str, uri: str) -> bytes:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(path, flags | getattr(os, "O_CLOEXEC", 0))
        except PermissionError:
            raise _deny(ErrorCode.ACCESS_DENIED, "file is not readable", uri) from None
        except FileNotFoundError:
            raise _deny(ErrorCode.NOT_FOUND, "no such file", uri) from None
        except OSError:
            raise _deny(ErrorCode.ACCESS_DENIED, "file cannot be opened safely", uri) from None
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise _deny(ErrorCode.ACCESS_DENIED, "not a regular file", uri)
            if info.st_size == 0:
                raise _deny(ErrorCode.EMPTY, "file is empty", uri)
            if info.st_size > self._max_bytes:
                raise _deny(
                    ErrorCode.LIMIT_EXCEEDED,
                    f"file is {info.st_size} bytes; the limit is {self._max_bytes}",
                    uri,
                )
            buffer = bytearray()
            while len(buffer) <= self._max_bytes:  # reads at most max_bytes + 1
                piece = os.read(fd, min(_READ_CHUNK, self._max_bytes + 1 - len(buffer)))
                if not piece:
                    break
                buffer += piece
            if len(buffer) > self._max_bytes:
                raise _deny(
                    ErrorCode.LIMIT_EXCEEDED,
                    f"file exceeds the limit of {self._max_bytes} bytes",
                    uri,
                )
            return bytes(buffer)
        except OSError:
            raise _deny(ErrorCode.INVALID_INPUT, "file could not be read", uri) from None
        finally:
            os.close(fd)

    # -- discovery ------------------------------------------------------------------------

    async def discover(self, path: str = ".", *, recursive: bool = False) -> DiscoveryResult:
        """List supported files under ``path`` in sorted order.

        Recursion is explicit and depth-bounded; symlinks, hidden and sensitive entries
        and unsupported extensions are skipped *and reported*. More than ``max_files``
        selected files is an error, never a silent truncation.
        """
        return await asyncio.to_thread(self._discover, path, recursive)

    def _discover(self, path: str, recursive: bool) -> DiscoveryResult:
        parts = self._parts(path)
        start = self._walk(parts)
        if not os.path.isdir(start):
            extension = "." + parts[-1].rsplit(".", 1)[-1].lower() if "." in parts[-1] else ""
            if extension not in SUPPORTED_EXTENSIONS:
                raise _deny(ErrorCode.UNSUPPORTED, "unsupported file extension", _file_uri(parts))
            return DiscoveryResult(locations=("/".join(parts),), skipped=(), skipped_total=0)

        found: list[str] = []
        skipped: list[SkippedEntry] = []
        skipped_total = 0
        scanned = 0
        stack: list[tuple[str, tuple[str, ...], int]] = [(start, parts, 0)]
        while stack:
            directory, prefix, depth = stack.pop()
            try:
                with os.scandir(directory) as iterator:
                    entries = sorted(iterator, key=lambda entry: entry.name)
            except OSError:
                raise _deny(ErrorCode.ACCESS_DENIED, "directory is not readable") from None
            for entry in entries:
                scanned += 1
                if scanned > _MAX_SCANNED_ENTRIES:
                    raise _deny(ErrorCode.LIMIT_EXCEEDED, "directory tree is too large to scan")
                entry_parts = (*prefix, entry.name)
                reason = self._classify(entry, recursive=recursive, depth=depth)
                if reason == "descend":
                    stack.append((entry.path, entry_parts, depth + 1))
                elif reason == "select":
                    found.append("/".join(entry_parts))
                    if len(found) > self._max_files:
                        raise _deny(
                            ErrorCode.LIMIT_EXCEEDED,
                            f"more than {self._max_files} supported files were found",
                        )
                else:
                    skipped_total += 1
                    if len(skipped) < _MAX_SKIPPED_REPORTED:
                        skipped.append(
                            SkippedEntry(path="/".join(entry_parts)[:2048], reason=reason)
                        )
        return DiscoveryResult(
            locations=tuple(sorted(found)),
            skipped=tuple(sorted(skipped, key=lambda item: item.path)),
            skipped_total=skipped_total,
        )

    def _classify(self, entry: os.DirEntry[str], *, recursive: bool, depth: int) -> str:
        if entry.is_symlink():
            return "symlink"
        if (reason := sensitive_reason(entry.name)) is not None:
            return reason
        if entry.is_dir(follow_symlinks=False):
            if not recursive:
                return "subdirectory (not recursive)"
            return "descend" if depth < self._max_depth else "max_depth"
        if not entry.is_file(follow_symlinks=False):
            return "not_regular_file"
        extension = "." + entry.name.rsplit(".", 1)[-1].lower() if "." in entry.name else ""
        return "select" if extension in SUPPORTED_EXTENSIONS else "unsupported_extension"
