# PostgreSQL and pgvector

An asynchronous PostgreSQL + pgvector store with a versioned schema, atomic document revisions
and persistent ingestion state. It is optional (`postgres` extra); the in-memory store remains the
default and is used by every offline demo and test.

## Local database (isolated)

```bash
export RAG_PG_PASSWORD="$(openssl rand -hex 16)"          # required, never committed
docker compose -f docker/compose.pgvector.yaml up -d --wait
export RAG_POSTGRES_DSN="postgresql://rag:${RAG_PG_PASSWORD}@127.0.0.1:55432/rag"
uv sync --extra postgres
uv run rag-pipeline-db migrate
uv run rag-pipeline-ingest examples/sample_docs --recursive --store postgres --mode hybrid \
    --query "which page covers citations"
docker compose -f docker/compose.pgvector.yaml down -v    # removes the container AND its volume
```

`docker/compose.pgvector.yaml` is self-contained: the project, container, network and volume are
all namespaced (`rag-pipeline-pgvector`, `rag_pgvector_*`); the published port is
`127.0.0.1:55432` only; the password must come from the environment (compose refuses to start
without it); `no-new-privileges` is set; nothing outside this project is referenced or modified.
The image is pinned by digest: `pgvector/pgvector:pg16@sha256:e6d8e5e3...` (the multi-arch index
digest of PostgreSQL 16 with pgvector, verified for `linux/amd64` and `linux/arm64`).
Override with `RAG_PGVECTOR_IMAGE` to test another version. This is development data: there are
no backups and `down -v` deletes it.

The full application stack (API + this database + an explicit migration job) is in the root
`compose.yaml`; see [docker.md](docker.md). The file above remains the database-only development
setup used by the test suite.

## Schema

```mermaid
erDiagram
    index_config ||--o| documents : "binds one embedding space"
    documents ||--o{ chunks : "current revision only"
    documents {
        text document_id PK "doc_ + hash of (uri, content_hash)"
        text source_uri
        int revision
        bool is_current "unique per source_uri"
        text content_hash "SHA-256 of canonical text"
        text source_hash "SHA-256 of original bytes"
        text media_type
        text language
        text_array tags
        jsonb attributes
        text fingerprint "pipeline configuration"
        timestamptz superseded_at
    }
    chunks {
        text chunk_id PK
        text document_id FK
        int chunk_index
        text text
        int start_char "canonical offsets"
        int end_char
        int page_start
        int page_end
        text_array section
        vector embedding "CHECK vector_dims = N"
        tsvector tsv "generated, GIN indexed"
    }
    index_config {
        text provider
        text model
        int dimensions
        text kind
    }
```

- **Provenance and offsets** are first-class columns; a `CHECK` enforces
  `end_char - start_char = char_length(text)`. A retrieved chunk is rebuilt through the same
  validated domain model, so a corrupted row is detected (`corrupted`) rather than returned.
- **Revisions**: each document revision keeps its `documents` row (a log); only the current
  revision has chunks. A partial unique index allows exactly one current revision per source.
- **Embedding space**: `index_config` holds one row; the dimension `CHECK` constraint is added the
  first time the store binds. Opening a store with a different space fails.
- **Full-text**: `tsv` is a generated column (`to_tsvector('simple', text)`) with a GIN index.
- No ANN index is created: vector search is exact.

### Migrations

Forward-only SQL files in `rag_pipeline/storage/postgres/migrations/` (`0001_initial.sql`, ...),
applied by `rag-pipeline-db migrate` or `apply_migrations(conn)`:

- all pending migrations run in **one transaction** under an advisory lock, so concurrent
  migrators apply each version exactly once;
- every applied migration's SHA-256 is recorded; an edited, already-applied migration is
  **refused**;
- the store refuses to open a database that is not fully migrated.

`rag-pipeline-db status` lists applied/pending versions. The DSN is read from `RAG_POSTGRES_DSN`
(never from arguments) and is never printed.

## Atomic indexing

```mermaid
sequenceDiagram
    participant S as IngestionService
    participant P as PostgresVectorStore
    participant DB as PostgreSQL
    S->>P: index_document(document, chunks, vectors, fingerprint)
    P->>DB: BEGIN
    P->>DB: pg_advisory_xact_lock(hash(source_uri))
    P->>DB: SELECT current revision FOR UPDATE
    alt different document id
        P->>DB: mark old revision superseded, DELETE its chunks
    end
    P->>DB: DELETE chunks of this document id (re-index case)
    P->>DB: INSERT document (revision = max + 1, is_current)
    P->>DB: INSERT chunks + embeddings
    P->>DB: COMMIT
    Note over P,DB: any error or task cancellation -> ROLLBACK:<br/>the previous revision is exactly as before
```

Consequences, each covered by a real-database test:

- a failed indexing never leaves partial or stale data, and the previous revision stays searchable;
- concurrent revisions of one source serialise on the advisory lock: the result is one current
  revision, a complete revision log, no orphaned chunks;
- readers never observe a mixture of old and new chunks (MVCC);
- repeat ingestion is idempotent; `IngestionService.restore()` rebuilds the registry from
  `list_sources()`, so a new process reports `unchanged` instead of re-embedding;
- changing chunking/normalisation/embedder settings changes the fingerprint and re-indexes;
- `delete_source` removes every revision and chunk; `delete_document` and `delete_chunks` are
  finer-grained.

`PostgresVectorStore.upsert()` (the generic `VectorStore` method) deliberately raises
`unsupported`: a chunk cannot be stored without its document revision.

## Operational behaviour

| Concern | Behaviour |
| --- | --- |
| Pooling | `psycopg_pool.AsyncConnectionPool` (`postgres_min/max_pool_size`), connections health-checked on checkout |
| Timeouts | pool acquire timeout and a server-side `statement_timeout`; a cancelled statement is a retryable `timeout` |
| Failures | driver exceptions become typed `PipelineException`s with fixed messages (never DSN, SQL or row data); connection loss is `provider_failure`, retryable; the pool recovers after the server drops connections |
| Cleanup | `close()` is idempotent; the store is an async context manager |
| SQL safety | every value is a bound parameter; the only interpolated text is module constants; the one DDL statement formats a validated integer |
| Secrets | DSN is a `SecretStr`; `repr` and errors redact it |

## Testing: mocked vs real

| Suite | Needs a server? | Covers |
| --- | --- | --- |
| `tests/unit/test_postgres_unit.py` | no (**mocked/pure**) | SQL construction, filter semantics, migration packaging, error mapping, constructor validation |
| `tests/unit/test_phase3_service_and_config.py` | no (**fake `DocumentIndex`**) | the service's transactional path, restore, cancellation |
| `tests/integration/postgres/` (marker `postgres`) | **yes, real PostgreSQL + pgvector** | migrations, persistence across connections, parity with the in-memory reference, filters, atomic revisions, rollback, cancellation under a table lock, concurrent writers and readers, deletion, embedding-space guards, timeouts, connection loss and recovery, CLIs, evaluation |

```bash
RAG_TEST_POSTGRES_DSN="postgresql://rag:${RAG_PG_PASSWORD}@127.0.0.1:55432/rag" uv run pytest
```

Real tests create and drop their own database per test (`rag_test_<random>`) from the admin
connection; without the variable they are skipped with an explicit reason, and the coverage
gate (90%) still passes.

## Limitations

- No ANN index (exact scan); no partitioning; no read replicas; no multi-tenant isolation.
- One embedding space per database; changing embedder means a new database or re-indexing into an
  empty one.
- Forward-only migrations: there is no `down`. Reset a development database with `down -v`.
- pgvector stores float32; near-tied scores can order differently from the Python reference.
- Full-text uses the `simple` configuration (no stemming or language awareness).
- The superseded-revision log keeps metadata only, not content or chunks.
- Credentials are passed in a DSN you supply; there is no TLS configuration helper (use
  `sslmode` in the DSN) and no secret manager integration.
