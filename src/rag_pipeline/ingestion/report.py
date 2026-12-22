"""Typed per-document outcomes and the batch ingestion report."""

from enum import StrEnum
from typing import Annotated

from pydantic import Field, StringConstraints

from rag_pipeline.domain import PipelineError, ProcessingStatus
from rag_pipeline.domain.primitives import ChunkId, DocumentId, DomainModel, Sha256Hex


class Disposition(StrEnum):
    """What ingestion did with a source."""

    INDEXED = "indexed"  # first time this source URI was indexed
    UPDATED = "updated"  # source URI re-indexed because content or pipeline config changed
    UNCHANGED = "unchanged"  # identical content and configuration: nothing was written
    FAILED = "failed"  # nothing new was written; a previous version, if any, is intact


class DuplicateMatch(StrEnum):
    """How a duplicate was recognised. Both are exact; neither is approximate."""

    IDENTICAL_BYTES = "identical_bytes"  # same SHA-256 of the original source bytes
    IDENTICAL_TEXT = "identical_text"  # same canonical text, different source bytes


class ChunkSummary(DomainModel):
    """Bounded description of one chunk, with a short whitespace-normalised preview."""

    index: Annotated[int, Field(ge=0)]
    chunk_id: ChunkId
    start_char: int
    end_char: int
    page_start: int | None = None
    page_end: int | None = None
    section: tuple[str, ...] = ()
    preview: Annotated[str, StringConstraints(max_length=120)]


class DocumentOutcome(DomainModel):
    """Result for one requested location. Hashes distinguish raw bytes from canonical text."""

    location: Annotated[str, StringConstraints(max_length=2048)]
    source_uri: str | None = None
    status: ProcessingStatus
    disposition: Disposition
    media_type: str | None = None
    document_id: DocumentId | None = None
    previous_document_id: DocumentId | None = None
    source_hash: Sha256Hex | None = None  # SHA-256 of the original file bytes
    content_hash: Sha256Hex | None = None  # SHA-256 of the canonical (normalised) text
    source_bytes: int | None = None
    content_chars: int | None = None
    chunk_count: int = 0
    chunks_not_indexed: int = 0  # chunks without any word characters; reported, not hidden
    duplicate_of: str | None = None
    duplicate_match: DuplicateMatch | None = None
    warnings: tuple[str, ...] = ()
    error: PipelineError | None = None
    chunk_previews: tuple[ChunkSummary, ...] = ()


class IngestionReport(DomainModel):
    """Ordered outcomes for a batch. Contains no document text unless previews were requested."""

    normalization_version: str
    outcomes: tuple[DocumentOutcome, ...]

    def count(self, disposition: Disposition) -> int:
        """Number of outcomes with ``disposition``."""
        return sum(1 for outcome in self.outcomes if outcome.disposition is disposition)

    @property
    def duplicates(self) -> int:
        """Number of outcomes flagged as duplicates of another source."""
        return sum(1 for outcome in self.outcomes if outcome.duplicate_of is not None)

    @property
    def total_chunks(self) -> int:
        """Chunks indexed or retained across successful outcomes."""
        return sum(o.chunk_count for o in self.outcomes if o.disposition is not Disposition.FAILED)

    def summary(self) -> dict[str, int]:
        """Compact counters suitable for logs and exit decisions."""
        return {
            "documents": len(self.outcomes),
            "indexed": self.count(Disposition.INDEXED),
            "updated": self.count(Disposition.UPDATED),
            "unchanged": self.count(Disposition.UNCHANGED),
            "failed": self.count(Disposition.FAILED),
            "duplicates": self.duplicates,
            "chunks": self.total_chunks,
        }
