# 0005. Transactional document revisions

**Status:** Accepted

## Context
Re-ingesting a changed document must never leave a half-updated index, concurrent writers must not
interleave, and the API must restart with the same documents it had.

## Decision
- A document revision replaces the previous one **atomically**: in one transaction under an
  advisory lock keyed by `source_uri`, the old revision is marked superseded and its chunks deleted,
  and the new revision and chunks are inserted. A failure rolls everything back, so the previous
  revision stays searchable. Old `documents` rows remain as a revision log; exactly one revision per
  source is current (partial unique index).
- Stores that are not transactional use write-new-then-delete-old with compensating rollback.
- The in-memory ingestion registry is a cache: `restore()` rebuilds it from PostgreSQL at start-up.
- "Unchanged" means same content hash and same ingest fingerprint, otherwise the document is
  re-indexed.

## Consequences
+ A failed or cancelled ingest leaves the previous revision intact (tested, including cancellation
  and concurrent uploads against real PostgreSQL).
− The registry and task state are per process: run one API process per database.
− Deleting a source removes all its revisions' chunks; the revision log rows remain.

## Alternatives considered
Soft-delete flags on chunks (every query must filter them, easy to get wrong); versioned chunks
retained forever (unbounded growth, ambiguous citations).
