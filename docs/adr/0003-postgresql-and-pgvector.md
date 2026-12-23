# 0003. PostgreSQL and pgvector

**Status:** Accepted

## Context
Persistence must survive restarts, support filtered vector and full-text search, and give
transactions for document revisions, without adding a second datastore.

## Decision
Use **PostgreSQL 16 with the pgvector extension** through `psycopg` 3 and a bounded async pool.
One database holds documents, chunks (vector and `tsvector` columns) and a one-row `index_config`
that binds the database to a single embedding space. Search is **exact** (no ANN index). Migrations
are forward-only SQL files applied in one transaction under an advisory lock, run explicitly
(`rag-pipeline-db migrate`, or the Compose `migrate` service). All values are bound parameters;
interpolated SQL fragments are constants. The image is pinned by digest.

## Consequences
+ One system for relational data, vectors and lexical search; filters apply before ranking.
+ Real integration tests run against the same image used by Compose and CI.
− One embedding space per database; changing model or dimensions needs a new database.
− Exact scans are O(n); an ANN index (HNSW/IVFFlat) is future work and changes recall guarantees.
− Postgres stores float32, so near-tied scores can order differently from the Python reference.

## Alternatives considered
A dedicated vector database (second system, no transactional link to documents); SQLite (no
pgvector); only the in-memory store (kept as the default for offline use and tests).
