"""Shared building blocks for domain models: base class, identifiers, hashing, text rules."""

import hashlib
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, StringConstraints

MAX_DOCUMENT_CHARS = 10_000_000
"""Hard ceiling on document size at the model level; runtime settings are stricter."""

MAX_CHUNK_CHARS = 100_000
MAX_QUERY_CHARS = 2_000
MAX_EMBEDDING_DIMENSIONS = 4_096
MAX_STRUCTURE_SPANS = 200_000
MAX_WARNINGS = 100


class DomainModel(BaseModel):
    """Base for all domain contracts: immutable and closed to unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
DocumentId = Annotated[str, StringConstraints(pattern=r"^doc_[0-9a-f]{32}$")]
ChunkId = Annotated[str, StringConstraints(pattern=r"^chk_[0-9a-f]{32}$")]
ComponentName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_.-]{0,63}$")]
ModelId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")]


def sha256_hex(text: str) -> str:
    """Return the SHA-256 hex digest of ``text`` encoded as UTF-8."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes_hex(data: bytes) -> str:
    """Return the SHA-256 hex digest of raw bytes.

    Used for *source* hashes. It is deliberately a different function from
    :func:`sha256_hex`, which hashes canonical text, so the two can never be confused.
    """
    return hashlib.sha256(data).hexdigest()


def derive_document_id(source_uri: str, content_hash: str) -> str:
    """Derive a stable document id from provenance and content.

    The same source with the same content always yields the same id; changed
    content yields a new id, so index entries are never silently overwritten
    by a different version.
    """
    return "doc_" + sha256_hex(f"{source_uri}\x00{content_hash}")[:32]


def derive_chunk_id(document_id: str, index: int, text_hash: str) -> str:
    """Derive a stable chunk id from its document, position index and text."""
    return "chk_" + sha256_hex(f"{document_id}\x00{index}\x00{text_hash}")[:32]


def _check_text(value: str) -> str:
    if "\x00" in value:
        msg = "must not contain NUL characters"
        raise ValueError(msg)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        msg = "must be encodable as UTF-8 (no lone surrogates)"
        raise ValueError(msg) from exc
    if not value.strip():
        msg = "must not be blank"
        raise ValueError(msg)
    return value


NonBlankText = Annotated[str, AfterValidator(_check_text)]
"""Text that is non-blank, NUL-free and UTF-8 encodable."""
