"""Ingestion lifecycle: load -> parse -> chunk -> embed -> index, with dedup and revisions.

Work is split in two phases. *Prepare* (load, parse, chunk, embed) runs concurrently
under a semaphore and per-document deadline and never touches the index. *Commit*
runs sequentially in input order, so duplicate attribution and index mutation are
deterministic and a failed document can never leave partial entries behind.
"""

import asyncio
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from rag_pipeline.chunking import TextChunker
from rag_pipeline.domain import (
    Document,
    DocumentChunk,
    EmbeddingVector,
    ErrorCode,
    PipelineError,
    PipelineException,
    PipelineStage,
    ProcessingRecord,
    ProcessingStatus,
)
from rag_pipeline.embeddings import EmbeddingProvider
from rag_pipeline.execution import with_timeout
from rag_pipeline.ingestion.interfaces import DocumentLoader
from rag_pipeline.ingestion.registry import IngestionRegistry, RegistryEntry
from rag_pipeline.ingestion.report import (
    ChunkSummary,
    Disposition,
    DocumentOutcome,
    IngestionReport,
)
from rag_pipeline.processing import NORMALIZATION_VERSION, DocumentParser
from rag_pipeline.storage import DocumentIndex, VectorStore

logger = logging.getLogger("rag_pipeline.ingestion")
_WORD = re.compile(r"\w")
_MAX_LOCATION_CHARS = 2048


@dataclass(frozen=True, slots=True)
class IngestionLimits:
    """Execution limits for a batch."""

    max_batch_size: int = 1000
    max_concurrency: int = 4
    document_timeout_seconds: float = 60.0
    embedding_batch_size: int = 32
    preview_chunks: int = 0  # chunk previews to include per document (0 = none)

    def __post_init__(self) -> None:
        if (
            min(self.max_batch_size, self.max_concurrency, self.embedding_batch_size) < 1
            or self.document_timeout_seconds <= 0
            or self.preview_chunks < 0
        ):
            msg = "limits must be positive (preview_chunks may be zero)"
            raise ValueError(msg)


@dataclass(slots=True)
class _Prepared:
    location: str
    record: ProcessingRecord
    source_bytes: int | None = None
    document: Document | None = None
    chunks: list[DocumentChunk] = field(default_factory=list)
    vectors: list[EmbeddingVector] = field(default_factory=list)
    not_indexed: int = 0
    peeked_unchanged: bool = False
    error: PipelineError | None = None


def _unexpected(exc: Exception, document: Document | None) -> PipelineError:
    """Typed error for a non-pipeline exception; only the exception *type* is exposed."""
    return PipelineError(
        code=ErrorCode.INTERNAL,
        stage=PipelineStage.PIPELINE,
        message=f"unexpected {type(exc).__name__} during ingestion",
        source_uri=document.source.uri if document else None,
        document_id=document.document_id if document else None,
    )


class IngestionService:
    """Orchestrates ingestion with explicitly injected collaborators."""

    def __init__(
        self,
        *,
        loader: DocumentLoader,
        parser: DocumentParser,
        chunker: TextChunker,
        embedder: EmbeddingProvider,
        store: VectorStore,
        limits: IngestionLimits | None = None,
        chunker_fingerprint: str = "",
        registry: IngestionRegistry | None = None,
    ) -> None:
        self._loader = loader
        self._parser = parser
        self._chunker = chunker
        self._embedder = embedder
        self._store = store
        self._limits = limits if limits is not None else IngestionLimits()
        self._registry = registry if registry is not None else IngestionRegistry()
        self._fingerprint = (
            f"norm={NORMALIZATION_VERSION};chunker={chunker_fingerprint};"
            f"embedder={embedder.model_id}/{embedder.dimensions}"
        )

    @property
    def registry(self) -> IngestionRegistry:
        """The registry of indexed sources."""
        return self._registry

    async def ingest(self, locations: Sequence[str]) -> IngestionReport:
        """Ingest ``locations`` in the given order (duplicates in the request are collapsed).

        A batch larger than ``max_batch_size`` is rejected up front. Individual document
        failures are recorded in the report and never abort the batch.
        """
        if len(locations) > self._limits.max_batch_size:
            raise PipelineException.of(
                ErrorCode.LIMIT_EXCEEDED,
                PipelineStage.PIPELINE,
                f"batch of {len(locations)} exceeds the limit of {self._limits.max_batch_size}",
            )
        unique = list(dict.fromkeys(locations))
        semaphore = asyncio.Semaphore(self._limits.max_concurrency)
        outcomes: list[DocumentOutcome] = []
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(self._prepare_bounded(loc, semaphore)) for loc in unique]
                for task in tasks:
                    # commits are sequential on purpose: deterministic duplicate attribution
                    outcomes.append(await self._commit(await task))  # noqa: PERF401
        except ExceptionGroup as failure:
            raise failure.exceptions[0] from None
        return IngestionReport(
            normalization_version=NORMALIZATION_VERSION, outcomes=tuple(outcomes)
        )

    async def remove(self, source_uri: str) -> bool:
        """Remove a source's chunks from the index and registry. ``False`` if unknown."""
        entry = self._registry.get(source_uri)
        if isinstance(self._store, DocumentIndex):
            removed = await self._store.delete_source(source_uri)
            self._registry.remove(source_uri)
            return entry is not None or removed > 0
        if entry is None:
            return False
        await self._store.delete_chunks(entry.chunk_ids)
        self._registry.remove(source_uri)
        return True

    async def restore(self) -> int:
        """Load ingestion state from a persistent store so repeat runs stay idempotent.

        Returns the number of sources restored; 0 for stores that do not persist state.
        """
        if not isinstance(self._store, DocumentIndex):
            return 0
        sources = await self._store.list_sources()
        for source in sources:
            self._registry.put(source)
        return len(sources)

    # -- prepare (concurrent, read-only with respect to the index) ---------------------------

    async def _prepare_bounded(self, location: str, semaphore: asyncio.Semaphore) -> _Prepared:
        async with semaphore:
            if not location or len(location) > _MAX_LOCATION_CHARS or "\x00" in location:
                shown = location[:80].replace("\x00", "?") or "(empty)"
                prepared = _Prepared(location=shown, record=ProcessingRecord(source_uri=shown))
                prepared.error = PipelineError(
                    code=ErrorCode.INVALID_INPUT,
                    stage=PipelineStage.LOAD,
                    message="location is empty, too long or contains NUL",
                )
                prepared.record = prepared.record.fail(prepared.error)
                return prepared
            prepared = _Prepared(location=location, record=ProcessingRecord(source_uri=location))
            try:
                await with_timeout(
                    self._prepare(prepared),
                    seconds=self._limits.document_timeout_seconds,
                    stage=PipelineStage.PIPELINE,
                )
            except PipelineException as exc:
                prepared.error = exc.error
            except Exception as exc:
                prepared.error = _unexpected(exc, prepared.document)
            if prepared.error is not None and prepared.record.status is not ProcessingStatus.FAILED:
                prepared.record = prepared.record.fail(prepared.error)
            return prepared

    async def _prepare(self, prepared: _Prepared) -> None:
        raw = await self._loader.load(prepared.location)
        uri = raw.source.uri
        prepared.source_bytes = len(raw.data)
        prepared.record = ProcessingRecord(source_uri=uri).advance(ProcessingStatus.LOADED)
        # Parsing is CPU-bound: run it off the event loop so deadlines and cancellation stay
        # responsive. A timed-out worker thread cannot be interrupted and runs to completion.
        document = await asyncio.to_thread(self._parser.parse, raw)
        prepared.document = document
        prepared.record = prepared.record.advance(ProcessingStatus.PARSED)
        if self._registry.is_current(uri, document.document_id, self._fingerprint):
            prepared.peeked_unchanged = True
            return
        await self._index_stage(prepared, document)

    async def _index_stage(self, prepared: _Prepared, document: Document) -> None:
        chunks = await asyncio.to_thread(self._chunker.chunk, document)
        indexable = [chunk for chunk in chunks if _WORD.search(chunk.text)]
        if not indexable:
            raise PipelineException.of(
                ErrorCode.EMPTY,
                PipelineStage.CHUNK,
                "document has no indexable text (no letters or digits)",
                source_uri=document.source.uri,
                document_id=document.document_id,
            )
        prepared.chunks = indexable
        prepared.not_indexed = len(chunks) - len(indexable)
        prepared.record = prepared.record.advance(ProcessingStatus.CHUNKED)
        size = self._limits.embedding_batch_size
        vectors: list[EmbeddingVector] = []
        for start in range(0, len(indexable), size):
            vectors.extend(
                await self._embedder.embed([c.text for c in indexable[start : start + size]])
            )
        if len(vectors) != len(indexable):
            raise PipelineException.of(
                ErrorCode.PROVIDER_FAILURE,
                PipelineStage.EMBED,
                "embedding provider returned the wrong number of vectors",
                source_uri=document.source.uri,
            )
        prepared.vectors = vectors
        prepared.record = prepared.record.advance(ProcessingStatus.EMBEDDED)

    # -- commit (sequential, in input order) --------------------------------------------------

    async def _commit(self, prepared: _Prepared) -> DocumentOutcome:
        document = prepared.document
        if prepared.error is not None or document is None:
            return self._failed(prepared)
        uri = document.source.uri
        previous = self._registry.get(uri)
        if previous is not None and self._registry.is_current(
            uri, document.document_id, self._fingerprint
        ):
            return self._outcome(
                prepared,
                Disposition.UNCHANGED,
                previous=previous,
                chunk_count=len(previous.chunk_ids),
            )
        try:
            if prepared.peeked_unchanged:  # the index changed since the peek: do the full work now
                await self._index_stage(prepared, document)
            await self._write(prepared, document, previous)
        except PipelineException as exc:
            prepared.error = exc.error
            prepared.record = prepared.record.fail(exc.error)
            return self._failed(prepared)
        return self._outcome(
            prepared,
            Disposition.INDEXED if previous is None else Disposition.UPDATED,
            previous=previous,
            chunk_count=len(prepared.chunks),
        )

    async def _write(
        self, prepared: _Prepared, document: Document, previous: RegistryEntry | None
    ) -> None:
        """Index ``document``. Transactional stores are atomic; others use write-then-delete."""
        new_ids = tuple(chunk.chunk_id for chunk in prepared.chunks)
        if isinstance(self._store, DocumentIndex):
            await self._write_transactional(self._store, prepared, document)
        else:
            await self._write_compensating(prepared, document, new_ids, previous)
        self._record_indexed(prepared, document)

    async def _write_transactional(
        self, store: DocumentIndex, prepared: _Prepared, document: Document
    ) -> None:
        """One atomic call: on any failure the store keeps (or restores) the previous state."""
        try:
            await store.index_document(
                document, prepared.chunks, prepared.vectors, fingerprint=self._fingerprint
            )
        except (PipelineException, asyncio.CancelledError):
            raise
        except Exception as exc:
            raise PipelineException.of(
                ErrorCode.PROVIDER_FAILURE,
                PipelineStage.STORE,
                f"index write failed ({type(exc).__name__})",
                retryable=True,
                source_uri=document.source.uri,
                document_id=document.document_id,
            ) from None

    async def _write_compensating(
        self,
        prepared: _Prepared,
        document: Document,
        new_ids: tuple[str, ...],
        previous: RegistryEntry | None,
    ) -> None:
        """Upsert new chunks, then drop stale ones; roll back newly added chunks on failure."""
        old_ids = previous.chunk_ids if previous is not None else ()
        added_only = [cid for cid in new_ids if cid not in set(old_ids)]
        try:
            await self._store.upsert(prepared.chunks, prepared.vectors)
            stale = [cid for cid in old_ids if cid not in set(new_ids)]
            if stale:
                await self._store.delete_chunks(stale)
        except PipelineException:
            await asyncio.shield(self._store.delete_chunks(added_only))
            raise
        except asyncio.CancelledError:
            await asyncio.shield(self._store.delete_chunks(added_only))
            raise
        except Exception as exc:
            await asyncio.shield(self._store.delete_chunks(added_only))
            raise PipelineException.of(
                ErrorCode.PROVIDER_FAILURE,
                PipelineStage.STORE,
                f"index write failed ({type(exc).__name__})",
                retryable=True,
                source_uri=document.source.uri,
                document_id=document.document_id,
            ) from None

    def _record_indexed(self, prepared: _Prepared, document: Document) -> None:
        new_ids = tuple(chunk.chunk_id for chunk in prepared.chunks)
        self._registry.put(
            RegistryEntry(
                source_uri=document.source.uri,
                document_id=document.document_id,
                content_hash=document.content_hash,
                source_hash=document.source_hash,
                chunk_ids=new_ids,
                fingerprint=self._fingerprint,
            )
        )
        prepared.record = prepared.record.advance(ProcessingStatus.INDEXED)

    # -- outcomes --------------------------------------------------------------------------------

    def _failed(self, prepared: _Prepared) -> DocumentOutcome:
        document = prepared.document
        uri = (document.source.uri if document else None) or (
            prepared.error.source_uri if prepared.error else None
        )
        previous = self._registry.get(uri) if uri else None
        logger.warning(
            "ingestion failed stage=%s code=%s",
            prepared.error.stage if prepared.error else "?",
            prepared.error.code if prepared.error else "?",
        )
        return DocumentOutcome(
            location=prepared.location,
            source_uri=uri,
            status=ProcessingStatus.FAILED,
            disposition=Disposition.FAILED,
            media_type=document.source.media_type if document else None,
            document_id=document.document_id if document else None,
            previous_document_id=previous.document_id if previous else None,
            source_hash=document.source_hash if document else None,
            content_hash=document.content_hash if document else None,
            source_bytes=prepared.source_bytes,
            content_chars=len(document.content) if document else None,
            warnings=document.warnings if document else (),
            error=prepared.error,
        )

    def _outcome(
        self,
        prepared: _Prepared,
        disposition: Disposition,
        *,
        previous: RegistryEntry | None,
        chunk_count: int,
    ) -> DocumentOutcome:
        document = prepared.document
        if document is None:
            raise PipelineException.of(
                ErrorCode.INTERNAL, PipelineStage.PIPELINE, "internal error: no parsed document"
            )
        uri = document.source.uri
        duplicate = self._registry.find_duplicate(
            uri, source_hash=document.source_hash, content_hash=document.content_hash
        )
        previews = tuple(
            ChunkSummary(
                index=c.index,
                chunk_id=c.chunk_id,
                start_char=c.start_char,
                end_char=c.end_char,
                page_start=c.page_start,
                page_end=c.page_end,
                section=c.section,
                preview=" ".join(c.text.split())[:120],
            )
            for c in prepared.chunks[: self._limits.preview_chunks]
        )
        logger.info("ingested disposition=%s chunks=%d", disposition.value, chunk_count)
        return DocumentOutcome(
            location=prepared.location,
            source_uri=uri,
            status=ProcessingStatus.INDEXED,
            disposition=disposition,
            media_type=document.source.media_type,
            document_id=document.document_id,
            previous_document_id=(
                previous.document_id
                if previous and previous.document_id != document.document_id
                else None
            ),
            source_hash=document.source_hash,
            content_hash=document.content_hash,
            source_bytes=prepared.source_bytes,
            content_chars=len(document.content),
            chunk_count=chunk_count,
            chunks_not_indexed=prepared.not_indexed,
            duplicate_of=duplicate[0] if duplicate else None,
            duplicate_match=duplicate[1] if duplicate else None,
            warnings=document.warnings,
            chunk_previews=previews,
        )
