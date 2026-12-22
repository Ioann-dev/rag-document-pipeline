"""In-memory record of what has been indexed per source URI (idempotence, revisions, duplicates)."""

from rag_pipeline.domain.primitives import ChunkId, DocumentId, DomainModel, Sha256Hex
from rag_pipeline.ingestion.report import DuplicateMatch


class RegistryEntry(DomainModel):
    """The indexed state of one source URI."""

    source_uri: str
    document_id: DocumentId
    content_hash: Sha256Hex
    source_hash: Sha256Hex | None
    chunk_ids: tuple[ChunkId, ...]
    fingerprint: str


class IngestionRegistry:
    """Tracks indexed sources. Not persistent: it lives and dies with the process."""

    def __init__(self) -> None:
        self._entries: dict[str, RegistryEntry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, source_uri: str) -> RegistryEntry | None:
        """The entry for ``source_uri`` if indexed."""
        return self._entries.get(source_uri)

    def is_current(self, source_uri: str, document_id: str, fingerprint: str) -> bool:
        """Whether ``source_uri`` is indexed with this exact document and pipeline configuration."""
        entry = self._entries.get(source_uri)
        return (
            entry is not None
            and entry.document_id == document_id
            and entry.fingerprint == fingerprint
        )

    def put(self, entry: RegistryEntry) -> None:
        """Insert or replace the entry for its source URI."""
        self._entries.pop(entry.source_uri, None)
        self._entries[entry.source_uri] = entry

    def remove(self, source_uri: str) -> RegistryEntry | None:
        """Forget ``source_uri``; returns the removed entry."""
        return self._entries.pop(source_uri, None)

    def find_duplicate(
        self, source_uri: str, *, source_hash: str | None, content_hash: str
    ) -> tuple[str, DuplicateMatch] | None:
        """The earliest-registered *other* source with identical bytes, else identical text."""
        text_match: str | None = None
        for uri, entry in self._entries.items():
            if uri == source_uri:
                continue
            if source_hash is not None and entry.source_hash == source_hash:
                return uri, DuplicateMatch.IDENTICAL_BYTES
            if text_match is None and entry.content_hash == content_hash:
                text_match = uri
        return (text_match, DuplicateMatch.IDENTICAL_TEXT) if text_match else None
