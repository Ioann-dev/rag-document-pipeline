"""Document-side contracts: provenance, metadata, documents, raw payloads and chunks."""

import math
import re
from bisect import bisect_right
from enum import StrEnum
from functools import cached_property
from typing import Annotated, Self
from urllib.parse import urlsplit

from pydantic import Field, StringConstraints, TypeAdapter, field_validator, model_validator

from rag_pipeline.domain.primitives import (
    MAX_CHUNK_CHARS,
    MAX_DOCUMENT_CHARS,
    MAX_STRUCTURE_SPANS,
    MAX_WARNINGS,
    ChunkId,
    ComponentName,
    DocumentId,
    DomainModel,
    NonBlankText,
    Sha256Hex,
    derive_chunk_id,
    derive_document_id,
    sha256_hex,
)

_TEXT_ADAPTER: TypeAdapter[str] = TypeAdapter(NonBlankText)
_CONTROL_OR_SPACE = re.compile(r"[\s\x00-\x1f\x7f]")
_MEDIA_TYPE = r"^[a-z0-9][a-z0-9!#$&^_.+-]{0,126}/[a-z0-9][a-z0-9!#$&^_.+-]{0,126}$"
_MAX_TAGS = 32
_MAX_ATTRIBUTES = 32
_MAX_ATTRIBUTE_VALUE_CHARS = 1024


class SourceKind(StrEnum):
    """Where a document originated; constrains the URI scheme."""

    MEMORY = "memory"
    FILE = "file"
    WEB = "web"


_SCHEMES: dict[SourceKind, frozenset[str]] = {
    SourceKind.MEMORY: frozenset({"memory"}),
    SourceKind.FILE: frozenset({"file"}),
    SourceKind.WEB: frozenset({"http", "https"}),
}


class DocumentSource(DomainModel):
    """Provenance of a document: where it came from and which loader produced it."""

    uri: Annotated[str, StringConstraints(min_length=1, max_length=2048)]
    kind: SourceKind
    loader: ComponentName
    media_type: Annotated[str, StringConstraints(pattern=_MEDIA_TYPE)] | None = None

    @field_validator("uri")
    @classmethod
    def _validate_uri(cls, value: str) -> str:
        if _CONTROL_OR_SPACE.search(value):
            msg = "must not contain whitespace or control characters"
            raise ValueError(msg)
        parts = urlsplit(value)
        if not parts.scheme:
            msg = "must include a scheme such as memory://, file:// or https://"
            raise ValueError(msg)
        if "@" in parts.netloc:
            msg = "must not embed credentials (user info)"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _scheme_matches_kind(self) -> Self:
        scheme = urlsplit(self.uri).scheme.lower()
        if scheme not in _SCHEMES[self.kind]:
            msg = f"scheme {scheme!r} is not valid for source kind {self.kind.value!r}"
            raise ValueError(msg)
        return self


Tag = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")]
AttributeKey = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]


class MetadataAttribute(DomainModel):
    """One scalar key/value pair of document metadata."""

    key: AttributeKey
    value: str | int | float | bool

    @field_validator("value")
    @classmethod
    def _validate_value(cls, value: str | int | float | bool) -> str | int | float | bool:
        if isinstance(value, str):
            if len(value) > _MAX_ATTRIBUTE_VALUE_CHARS or "\x00" in value:
                msg = "string values must be at most 1024 characters and NUL-free"
                raise ValueError(msg)
        elif isinstance(value, float) and not math.isfinite(value):
            msg = "float values must be finite"
            raise ValueError(msg)
        return value


class DocumentMetadata(DomainModel):
    """Validated, bounded descriptive metadata.

    Attributes are stored as a tuple sorted by key, which keeps the model
    immutable and hashable and gives a canonical representation.
    """

    title: Annotated[NonBlankText, Field(max_length=256)] | None = None
    author: Annotated[NonBlankText, Field(max_length=256)] | None = None
    language: (
        Annotated[str, StringConstraints(pattern=r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$")] | None
    ) = None
    tags: Annotated[tuple[Tag, ...], Field(max_length=_MAX_TAGS)] = ()
    attributes: Annotated[tuple[MetadataAttribute, ...], Field(max_length=_MAX_ATTRIBUTES)] = ()

    @field_validator("tags")
    @classmethod
    def _unique_tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            msg = "tags must be unique"
            raise ValueError(msg)
        return value

    @field_validator("attributes")
    @classmethod
    def _unique_sorted_attributes(
        cls, value: tuple[MetadataAttribute, ...]
    ) -> tuple[MetadataAttribute, ...]:
        keys = [attribute.key for attribute in value]
        if len(set(keys)) != len(keys):
            msg = "attribute keys must be unique"
            raise ValueError(msg)
        return tuple(sorted(value, key=lambda attribute: attribute.key))

    def attribute(self, key: str) -> str | int | float | bool | None:
        """Return the value stored under ``key`` or ``None``."""
        for attribute in self.attributes:
            if attribute.key == key:
                return attribute.value
        return None


class BlockKind(StrEnum):
    """Kind of structural block recognised in canonical text."""

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    CODE = "code"


HeadingLabel = Annotated[str, StringConstraints(min_length=1, max_length=200)]


class StructureSpan(DomainModel):
    """A structural block located by character offsets in *canonical* ``Document.content``.

    Offsets never refer to raw file bytes. ``page`` is a 1-based page number for
    paginated formats (PDF) and ``None`` otherwise. ``heading_path`` is the chain of
    enclosing headings (a heading's own path ends with itself).
    """

    kind: BlockKind
    start_char: Annotated[int, Field(ge=0)]
    end_char: Annotated[int, Field(ge=1)]
    page: Annotated[int, Field(ge=1)] | None = None
    heading_path: Annotated[tuple[HeadingLabel, ...], Field(max_length=6)] = ()
    level: Annotated[int, Field(ge=1, le=6)] | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end_char <= self.start_char:
            msg = "end_char must be greater than start_char"
            raise ValueError(msg)
        return self


Warning_ = Annotated[str, StringConstraints(min_length=1, max_length=300)]


class RawDocument(DomainModel):
    """Undecoded payload returned by a loader, before parsing."""

    source: DocumentSource
    data: bytes
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)


class Document(DomainModel):
    """A parsed document with a content-derived, verifiable identity.

    ``content_hash`` is the SHA-256 of ``content`` and ``document_id`` is derived
    from the source URI and that hash. Both are checked on construction, so an
    inconsistent document cannot exist. Use :meth:`create` to build one.
    """

    document_id: DocumentId
    source: DocumentSource
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)
    content: Annotated[NonBlankText, Field(max_length=MAX_DOCUMENT_CHARS)]
    content_hash: Sha256Hex
    source_hash: Sha256Hex | None = None
    structure: Annotated[tuple[StructureSpan, ...], Field(max_length=MAX_STRUCTURE_SPANS)] = ()
    warnings: Annotated[tuple[Warning_, ...], Field(max_length=MAX_WARNINGS)] = ()

    @model_validator(mode="after")
    def _identity_is_consistent(self) -> Self:
        if self.content_hash != sha256_hex(self.content):
            msg = "content_hash does not match content"
            raise ValueError(msg)
        if self.document_id != derive_document_id(self.source.uri, self.content_hash):
            msg = "document_id does not match source URI and content hash"
            raise ValueError(msg)
        previous_end = 0
        for span in self.structure:
            if span.start_char < previous_end:
                msg = "structure spans must be sorted and non-overlapping"
                raise ValueError(msg)
            previous_end = span.end_char
        if previous_end > len(self.content):
            msg = "structure spans must lie within content"
            raise ValueError(msg)
        return self

    @cached_property
    def _span_starts(self) -> tuple[int, ...]:
        return tuple(span.start_char for span in self.structure)

    def locate(self, start: int, end: int) -> tuple[int | None, int | None, tuple[str, ...]]:
        """Structural provenance of the canonical range ``[start, end)``.

        Returns ``(page_start, page_end, section)``: the page range of every
        overlapping span that has a page, and the heading path of the span that
        contains (or first follows) ``start``.
        """
        spans = self.structure
        if not spans:
            return None, None, ()
        first = max(bisect_right(self._span_starts, start) - 1, 0)
        if spans[first].end_char <= start and first + 1 < len(spans):
            first += 1
        pages: list[int] = []
        index = first
        while index < len(spans) and spans[index].start_char < end:
            if spans[index].end_char > start and spans[index].page is not None:
                pages.append(spans[index].page)  # type: ignore[arg-type]
            index += 1
        page_range = (min(pages), max(pages)) if pages else (None, None)
        return page_range[0], page_range[1], spans[first].heading_path

    @classmethod
    def create(
        cls,
        *,
        source: DocumentSource,
        content: str,
        metadata: DocumentMetadata | None = None,
        source_hash: str | None = None,
        structure: tuple[StructureSpan, ...] = (),
        warnings: tuple[str, ...] = (),
    ) -> Self:
        """Build a document, deriving its hash and stable identifier.

        ``content`` must already be canonical (normalised). ``source_hash`` is the
        SHA-256 of the original source bytes and is *not* part of the identity.
        """
        content = _TEXT_ADAPTER.validate_python(content)  # must precede hashing (surrogates)
        content_hash = sha256_hex(content)
        return cls(
            document_id=derive_document_id(source.uri, content_hash),
            source=source,
            metadata=metadata or DocumentMetadata(),
            content=content,
            content_hash=content_hash,
            source_hash=source_hash,
            structure=structure,
            warnings=warnings,
        )


class DocumentChunk(DomainModel):
    """A verbatim slice ``content[start_char:end_char]`` of a document.

    Positions are character offsets into the parent document content and the
    chunk text must equal that slice in length, which keeps citations exact.
    """

    chunk_id: ChunkId
    document_id: DocumentId
    index: Annotated[int, Field(ge=0)]
    text: Annotated[NonBlankText, Field(max_length=MAX_CHUNK_CHARS)]
    text_hash: Sha256Hex
    start_char: Annotated[int, Field(ge=0)]
    end_char: Annotated[int, Field(ge=1)]
    source_uri: Annotated[str, StringConstraints(min_length=1, max_length=2048)]
    title: str | None = None
    page_start: Annotated[int, Field(ge=1)] | None = None
    page_end: Annotated[int, Field(ge=1)] | None = None
    section: Annotated[tuple[HeadingLabel, ...], Field(max_length=6)] = ()
    media_type: str | None = None
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)

    @model_validator(mode="after")
    def _positions_and_identity_are_consistent(self) -> Self:
        if (self.page_start is None) != (self.page_end is None):
            msg = "page_start and page_end must be set together"
            raise ValueError(msg)
        if (
            self.page_start is not None
            and self.page_end is not None
            and (self.page_end < self.page_start)
        ):
            msg = "page_end must not precede page_start"
            raise ValueError(msg)
        if self.end_char <= self.start_char:
            msg = "end_char must be greater than start_char"
            raise ValueError(msg)
        if self.end_char - self.start_char != len(self.text):
            msg = "position span must equal the length of text"
            raise ValueError(msg)
        if self.text_hash != sha256_hex(self.text):
            msg = "text_hash does not match text"
            raise ValueError(msg)
        if self.chunk_id != derive_chunk_id(self.document_id, self.index, self.text_hash):
            msg = "chunk_id does not match document_id, index and text_hash"
            raise ValueError(msg)
        return self

    @classmethod
    def from_document(cls, document: Document, *, index: int, start: int, end: int) -> Self:
        """Slice ``document`` and build a chunk with derived hash and identifier.

        Out-of-range offsets surface as a validation error because the
        resulting text would be empty or shorter than the declared span.
        """
        text = document.content[start:end]
        text_hash = sha256_hex(text)
        page_start, page_end, section = document.locate(start, end)
        return cls(
            chunk_id=derive_chunk_id(document.document_id, index, text_hash),
            document_id=document.document_id,
            index=index,
            text=text,
            text_hash=text_hash,
            start_char=start,
            end_char=end,
            source_uri=document.source.uri,
            title=document.metadata.title,
            page_start=page_start,
            page_end=page_end,
            section=section,
            media_type=document.source.media_type,
            metadata=document.metadata,
        )

    def matches(self, document: Document) -> bool:
        """Whether this chunk is an exact slice of ``document``."""
        return (
            self.document_id == document.document_id
            and document.content[self.start_char : self.end_char] == self.text
        )
