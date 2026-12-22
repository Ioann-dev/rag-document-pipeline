"""Asynchronous PostgreSQL + pgvector store (optional extra ``postgres``).

The store implements ``VectorStore``, ``TextSearchStore`` and ``DocumentIndex``. Documents are
indexed through :meth:`PostgresVectorStore.index_document`, one transaction per document:
the new revision, its chunks and embeddings become visible together, the previous revision's
chunks disappear in the same commit, and any failure (including task cancellation) rolls
everything back. Concurrent writers to the same source are serialised by an advisory lock.

Driver exceptions are mapped to ``PipelineException`` with fixed messages; DSNs, SQL text and
driver messages (which may contain data) never reach errors or logs.
"""

import contextlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any, Self

from pydantic import SecretStr, ValidationError

from rag_pipeline.domain import (
    Document,
    DocumentChunk,
    DocumentMetadata,
    EmbeddingSpace,
    EmbeddingVector,
    ErrorCode,
    MetadataAttribute,
    PipelineException,
    PipelineStage,
    RetrievalQuery,
    RetrievalResult,
    ScoreKind,
)
from rag_pipeline.storage.interfaces import IndexedSource
from rag_pipeline.storage.postgres.migrate import applied_versions, latest_version
from rag_pipeline.storage.postgres.sql import (
    text_query,
    text_search_sql,
    vector_literal,
    vector_search_sql,
)

try:
    import psycopg
    from psycopg import errors as pg_errors
    from psycopg.rows import tuple_row
    from psycopg_pool import AsyncConnectionPool
except ImportError:  # pragma: no cover - exercised by monkeypatching in tests
    psycopg = None  # type: ignore[assignment]

_RETRYABLE = ("OperationalError", "InterfaceError", "PoolTimeout", "PoolClosed")


def postgres_support_available() -> bool:
    """Whether the optional ``psycopg`` driver and pool are installed."""
    return psycopg is not None


def _fail(
    code: ErrorCode, message: str, *, stage: PipelineStage, retryable: bool = False
) -> PipelineException:
    return PipelineException.of(code, stage, message, retryable=retryable)


def map_database_error(exc: Exception, stage: PipelineStage) -> PipelineException:
    """Translate a driver/pool exception into a typed error with a fixed message."""
    name = type(exc).__name__
    if psycopg is not None and isinstance(exc, pg_errors.QueryCanceled):
        return _fail(ErrorCode.TIMEOUT, "database statement timed out", stage=stage, retryable=True)
    if psycopg is not None and isinstance(
        exc, pg_errors.SerializationFailure | pg_errors.DeadlockDetected
    ):
        return _fail(
            ErrorCode.PROVIDER_FAILURE, "database transaction conflict", stage=stage, retryable=True
        )
    if name in _RETRYABLE or (
        psycopg is not None and isinstance(exc, psycopg.OperationalError | psycopg.InterfaceError)
    ):
        return _fail(
            ErrorCode.PROVIDER_FAILURE, "database is unavailable", stage=stage, retryable=True
        )
    if psycopg is not None and isinstance(exc, psycopg.DataError | psycopg.IntegrityError):
        return _fail(ErrorCode.PROVIDER_FAILURE, "database rejected the data", stage=stage)
    return _fail(ErrorCode.PROVIDER_FAILURE, f"database error ({name})", stage=stage)


class PostgresVectorStore:
    """pgvector-backed store bound to exactly one embedding space."""

    name = "postgres-store"
    text_name = "postgres-store-text"

    def __init__(
        self,
        dsn: SecretStr | str,
        space: EmbeddingSpace,
        *,
        min_pool_size: int = 1,
        max_pool_size: int = 4,
        acquire_timeout_seconds: float = 10.0,
        statement_timeout_seconds: float = 30.0,
    ) -> None:
        if psycopg is None:
            raise _fail(
                ErrorCode.DEPENDENCY_MISSING,
                "PostgreSQL support requires the optional dependency: "
                "pip install 'rag-document-pipeline[postgres]'",
                stage=PipelineStage.STORE,
            )
        if not 1 <= min_pool_size <= max_pool_size:
            msg = "pool sizes must satisfy 1 <= min_pool_size <= max_pool_size"
            raise ValueError(msg)
        if acquire_timeout_seconds <= 0 or statement_timeout_seconds <= 0:
            msg = "timeouts must be positive"
            raise ValueError(msg)
        self._space = space
        self._dsn = dsn.get_secret_value() if isinstance(dsn, SecretStr) else dsn
        self._pool = AsyncConnectionPool(
            self._dsn,
            min_size=min_pool_size,
            max_size=max_pool_size,
            timeout=acquire_timeout_seconds,
            open=False,
            check=AsyncConnectionPool.check_connection,
            kwargs={
                "options": f"-c statement_timeout={int(statement_timeout_seconds * 1000)}",
                "application_name": "rag-document-pipeline",
            },
        )
        self._opened = False

    def __repr__(self) -> str:
        return f"PostgresVectorStore(space={self._space.identifier!r}, dsn=<redacted>)"

    # -- lifecycle --------------------------------------------------------------------------

    async def open(self) -> Self:
        """Open the pool, verify the schema version and bind/verify the embedding space."""
        if self._opened:
            return self
        try:
            await self._pool.open(wait=True, timeout=self._pool.timeout)
        except Exception as exc:
            raise map_database_error(exc, PipelineStage.STORE) from None
        self._opened = True
        try:
            await self._bind_space()
        except BaseException:
            await self.close()
            raise
        return self

    async def close(self) -> None:
        """Close the pool and release every connection. Safe to call repeatedly."""
        self._opened = False
        with contextlib.suppress(Exception):
            await self._pool.close()

    async def __aenter__(self) -> Self:
        return await self.open()

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    @contextlib.asynccontextmanager
    async def _connection(
        self, stage: PipelineStage
    ) -> AsyncIterator["psycopg.AsyncConnection[Any]"]:
        """A pooled connection; driver errors become typed errors. Cancellation propagates."""
        if not self._opened:
            raise _fail(ErrorCode.INTERNAL, "the store is not open", stage=stage)
        try:
            async with self._pool.connection() as conn:
                yield conn
        except PipelineException:
            raise
        except psycopg.Error as exc:
            raise map_database_error(exc, stage) from None
        except Exception as exc:
            if type(exc).__name__ in _RETRYABLE:
                raise map_database_error(exc, stage) from None
            raise

    async def _bind_space(self) -> None:
        stage = PipelineStage.STORE
        async with self._connection(stage) as conn:
            versions = await applied_versions(conn)
            if not versions or max(versions) < latest_version():
                raise _fail(
                    ErrorCode.CONFIGURATION,
                    "database schema is missing or outdated; run the migrations first",
                    stage=stage,
                )
            async with conn.transaction():
                await conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended('rag_pipeline.index_config', 0))"
                )
                await conn.execute(
                    "INSERT INTO index_config "
                    "(provider, model, dimensions, kind, vector_model_id) "
                    "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (singleton) DO NOTHING",
                    (
                        self._space.provider,
                        self._space.model,
                        self._space.dimensions,
                        self._space.kind.value,
                        self._space.vector_model_id,
                    ),
                )
                row = await (
                    await conn.execute(
                        "SELECT provider, model, dimensions, kind, vector_model_id "
                        "FROM index_config"
                    )
                ).fetchone()
                if row is None or tuple(row) != (
                    self._space.provider,
                    self._space.model,
                    self._space.dimensions,
                    self._space.kind.value,
                    self._space.vector_model_id,
                ):
                    raise _fail(
                        ErrorCode.INVALID_INPUT,
                        "database is bound to a different embedding space; "
                        "refusing to mix incompatible vectors",
                        stage=stage,
                    )
                present = await (
                    await conn.execute(
                        "SELECT 1 FROM pg_constraint WHERE conname = 'chunks_embedding_dims'"
                    )
                ).fetchone()
                if present is None:
                    # The dimension is a validated int from the bound space, never user text.
                    constraint = (
                        "ALTER TABLE chunks ADD CONSTRAINT chunks_embedding_dims "
                        f"CHECK (vector_dims(embedding) = {int(self._space.dimensions)})"
                    )
                    await conn.execute(constraint.encode())

    # -- VectorStore ------------------------------------------------------------------------

    async def upsert(
        self, chunks: Sequence[DocumentChunk], vectors: Sequence[EmbeddingVector]
    ) -> None:
        """Not supported: chunks must be indexed together with their document."""
        raise _fail(
            ErrorCode.UNSUPPORTED,
            "use index_document(): chunks cannot be stored without their document revision",
            stage=PipelineStage.STORE,
        )

    async def search(
        self, vector: EmbeddingVector, query: RetrievalQuery
    ) -> tuple[RetrievalResult, ...]:
        """Exact cosine search (no ANN index): ``score = 1 - cosine_distance`` in [-1, 1]."""
        self._check_vector(vector, PipelineStage.RETRIEVE)
        sql, params = vector_search_sql(query, vector.values)
        return await self._fetch_results(sql, params, self.name, ScoreKind.COSINE)

    async def search_text(self, query: RetrievalQuery) -> tuple[RetrievalResult, ...]:
        """PostgreSQL full-text search (``simple`` configuration) ranked by ``ts_rank``."""
        tsquery = text_query(query.text)
        if tsquery is None:
            return ()
        sql, params = text_search_sql(query, tsquery)
        return await self._fetch_results(sql, params, self.text_name, ScoreKind.LEXICAL)

    def _check_vector(self, vector: EmbeddingVector, stage: PipelineStage) -> None:
        if (vector.model_id, vector.dimensions) != (
            self._space.vector_model_id,
            self._space.dimensions,
        ):
            raise _fail(
                ErrorCode.INVALID_INPUT,
                "vector model or dimensionality differs from the database's embedding space",
                stage=stage,
            )

    async def _fetch_results(
        self, sql: str, params: dict[str, Any], retriever: str, kind: ScoreKind
    ) -> tuple[RetrievalResult, ...]:
        stage = PipelineStage.RETRIEVE
        async with self._connection(stage) as conn, conn.cursor(row_factory=tuple_row) as cursor:
            await cursor.execute(sql.encode(), params)
            rows = await cursor.fetchall()
        results: list[RetrievalResult] = []
        for rank, row in enumerate(rows, start=1):
            results.append(
                RetrievalResult(
                    chunk=self._row_to_chunk(row),
                    score=float(row[-1]),
                    rank=rank,
                    retriever=retriever,
                    score_kind=kind,
                )
            )
        return tuple(results)

    @staticmethod
    def _row_to_chunk(row: Sequence[Any]) -> DocumentChunk:
        (chunk_id, document_id, index, text, text_hash, start, end, page_start, page_end, section,
         source_uri, title, author, language, media_type, tags, attributes) = row[:17]  # fmt: skip
        try:
            metadata = DocumentMetadata(
                title=title,
                author=author,
                language=language,
                tags=tuple(tags),
                attributes=tuple(
                    MetadataAttribute(key=key, value=value) for key, value in attributes.items()
                ),
            )
            return DocumentChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                index=index,
                text=text,
                text_hash=text_hash,
                start_char=start,
                end_char=end,
                source_uri=source_uri,
                title=title,
                page_start=page_start,
                page_end=page_end,
                section=tuple(section),
                media_type=media_type,
                metadata=metadata,
            )
        except (ValidationError, TypeError, AttributeError):
            raise _fail(
                ErrorCode.CORRUPTED,
                "a stored row failed integrity validation",
                stage=PipelineStage.RETRIEVE,
            ) from None

    # -- DocumentIndex ----------------------------------------------------------------------

    async def index_document(
        self,
        document: Document,
        chunks: Sequence[DocumentChunk],
        vectors: Sequence[EmbeddingVector],
        *,
        fingerprint: str,
    ) -> None:
        """Atomically make ``document`` the current revision of its source (see module docs)."""
        stage = PipelineStage.STORE
        if len(chunks) != len(vectors):
            raise _fail(
                ErrorCode.INVALID_INPUT,
                f"got {len(chunks)} chunks but {len(vectors)} vectors",
                stage=stage,
            )
        for vector in vectors:
            self._check_vector(vector, stage)
        if any(chunk.document_id != document.document_id for chunk in chunks):
            raise _fail(
                ErrorCode.INVALID_INPUT, "every chunk must belong to the document", stage=stage
            )
        uri = document.source.uri
        meta = document.metadata
        rows = [
            {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "chunk_index": chunk.index,
                "text": chunk.text,
                "text_hash": chunk.text_hash,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "section": list(chunk.section),
                "embedding": vector_literal(vector.values),
            }
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        async with self._connection(stage) as conn, conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (uri,))
            previous = await (
                await conn.execute(
                    "SELECT document_id FROM documents WHERE source_uri = %s AND is_current "
                    "FOR UPDATE",
                    (uri,),
                )
            ).fetchone()
            newest = await (
                await conn.execute(
                    "SELECT coalesce(max(revision), 0) FROM documents WHERE source_uri = %s", (uri,)
                )
            ).fetchone()
            if previous is not None and previous[0] != document.document_id:
                await conn.execute(
                    "UPDATE documents SET is_current = false, superseded_at = now() "
                    "WHERE document_id = %s",
                    (previous[0],),
                )
                await conn.execute("DELETE FROM chunks WHERE document_id = %s", (previous[0],))
            await conn.execute("DELETE FROM chunks WHERE document_id = %s", (document.document_id,))
            revision = (newest[0] if newest else 0) + 1
            await conn.execute(
                """
                INSERT INTO documents (document_id, source_uri, revision, is_current, content_hash,
                    source_hash, media_type, language, title, author, tags, attributes, warnings,
                    content_chars, fingerprint)
                VALUES (%(document_id)s, %(source_uri)s, %(revision)s, true, %(content_hash)s,
                    %(source_hash)s, %(media_type)s, %(language)s, %(title)s, %(author)s, %(tags)s,
                    %(attributes)s::jsonb, %(warnings)s, %(content_chars)s, %(fingerprint)s)
                ON CONFLICT (document_id) DO UPDATE SET
                    revision = EXCLUDED.revision, is_current = true, superseded_at = NULL,
                    fingerprint = EXCLUDED.fingerprint, indexed_at = now(),
                    source_hash = EXCLUDED.source_hash, warnings = EXCLUDED.warnings
                """,
                {
                    "document_id": document.document_id,
                    "source_uri": uri,
                    "revision": revision,
                    "content_hash": document.content_hash,
                    "source_hash": document.source_hash,
                    "media_type": document.source.media_type,
                    "language": meta.language,
                    "title": meta.title,
                    "author": meta.author,
                    "tags": list(meta.tags),
                    "attributes": _attributes_json(meta),
                    "warnings": list(document.warnings),
                    "content_chars": len(document.content),
                    "fingerprint": fingerprint,
                },
            )
            if rows:
                async with conn.cursor() as cursor:
                    await cursor.executemany(
                        """
                        INSERT INTO chunks (chunk_id, document_id, chunk_index, text, text_hash,
                            start_char, end_char, page_start, page_end, section, embedding)
                        VALUES (%(chunk_id)s, %(document_id)s, %(chunk_index)s, %(text)s,
                            %(text_hash)s, %(start_char)s, %(end_char)s, %(page_start)s,
                            %(page_end)s, %(section)s, %(embedding)s::vector)
                        """,
                        rows,
                    )

    async def delete_source(self, source_uri: str) -> int:
        """Delete every revision and chunk of ``source_uri``; returns chunks removed."""
        async with self._connection(PipelineStage.STORE) as conn, conn.transaction():
            await conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (source_uri,)
            )
            row = await (
                await conn.execute(
                    "SELECT count(*) FROM chunks WHERE document_id IN "
                    "(SELECT document_id FROM documents WHERE source_uri = %s)",
                    (source_uri,),
                )
            ).fetchone()
            await conn.execute("DELETE FROM documents WHERE source_uri = %s", (source_uri,))
        return int(row[0]) if row else 0

    async def delete_document(self, document_id: str) -> int:
        """Delete one document revision (and its chunks) by id."""
        async with self._connection(PipelineStage.STORE) as conn, conn.transaction():
            row = await (
                await conn.execute(
                    "SELECT count(*) FROM chunks WHERE document_id = %s", (document_id,)
                )
            ).fetchone()
            await conn.execute("DELETE FROM documents WHERE document_id = %s", (document_id,))
        return int(row[0]) if row else 0

    async def delete_chunks(self, chunk_ids: Sequence[str]) -> int:
        """Delete individual chunks; unknown ids are ignored."""
        async with self._connection(PipelineStage.STORE) as conn, conn.transaction():
            cursor = await conn.execute(
                "DELETE FROM chunks WHERE chunk_id = ANY(%s)", (list(chunk_ids),)
            )
            return int(cursor.rowcount)

    async def count(self) -> int:
        """Number of stored chunks (only current revisions have chunks)."""
        async with self._connection(PipelineStage.STORE) as conn:
            row = await (await conn.execute("SELECT count(*) FROM chunks")).fetchone()
        return int(row[0]) if row else 0

    async def list_sources(self) -> tuple[IndexedSource, ...]:
        """Current revision of every source, with chunk ids in chunk order."""
        async with self._connection(PipelineStage.STORE) as conn:
            rows = await (
                await conn.execute(
                    """
                    SELECT d.source_uri, d.document_id, d.content_hash, d.source_hash,
                           d.fingerprint,
                           coalesce(array_agg(c.chunk_id ORDER BY c.chunk_index)
                                    FILTER (WHERE c.chunk_id IS NOT NULL), '{}')
                    FROM documents d LEFT JOIN chunks c ON c.document_id = d.document_id
                    WHERE d.is_current GROUP BY d.document_id ORDER BY d.source_uri
                    """
                )
            ).fetchall()
        return tuple(
            IndexedSource(
                source_uri=uri,
                document_id=doc_id,
                content_hash=content_hash,
                source_hash=source_hash,
                chunk_ids=tuple(chunk_ids),
                fingerprint=fingerprint,
            )
            for uri, doc_id, content_hash, source_hash, fingerprint, chunk_ids in rows
        )


def _attributes_json(meta: DocumentMetadata) -> str:
    return json.dumps({a.key: a.value for a in meta.attributes}, sort_keys=True)


async def run_guarded[T](stage: PipelineStage, call: Callable[[], Awaitable[T]]) -> T:
    """Run ``call`` and map driver errors to typed errors (used by admin helpers)."""
    try:
        return await call()
    except PipelineException:
        raise
    except Exception as exc:
        raise map_database_error(exc, stage) from None
