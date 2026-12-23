# Architecture

The system is layered: pure domain contracts, protocols for every collaborator, adapters behind
them, and thin application layers (CLI, API) that wire everything. This page covers the layers
and design decisions; [ingestion.md](ingestion.md), [retrieval.md](retrieval.md),
[database.md](database.md), [generation.md](generation.md), [api.md](api.md) and
[docker.md](docker.md) hold the detail, and the decisions are recorded in [adr/](adr/README.md).

## Layering

```
infrastructure  ──►  retrieval, generation, evaluation  ──►  ingestion, processing, chunking,
 (config, DI,         (compose protocols)                     embeddings, storage
  limits, demo)                       │
                                      ▼
                                    domain   (models, errors, identifiers; depends on nothing)
```

- `domain` imports nothing from the other packages. Every other package depends on it.
- Each stage package exposes a `Protocol` in `interfaces.py` and ships one offline adapter.
  Stages never import each other's adapters; `retrieval` depends on the `embeddings` and
  `storage` *protocols* only.
- `infrastructure` is the composition root. `build_offline_components` constructs adapters and
  hands them to consumers through constructors, typed by protocol (`Components`).

## Data flow

```
location ─► DocumentLoader ─► RawDocument ─► DocumentParser ─► Document
   ─► TextChunker ─► DocumentChunk[] ─► EmbeddingProvider ─► EmbeddingVector[] ─► VectorStore

query ─► Retriever (embed + search) ─► RetrievalResult[] ─► GenerationProvider ─► GenerationResponse + Citation[]
```

Ingestion progress per source is a `ProcessingRecord`:
`PENDING → LOADED → PARSED → CHUNKED → EMBEDDED → INDEXED`, with `FAILED` reachable from any
non-terminal state and required to carry a `PipelineError`. A failing source is recorded and
does not abort its siblings.

## Domain rules

| Concern | Rule |
| --- | --- |
| Immutability | all models are frozen and reject unknown fields |
| Content identity | `content_hash` is SHA-256 of the text; `document_id` is derived from source URI and hash |
| Chunk identity | `chunk_id` derives from document id, index and text hash |
| Positions | chunk text equals `content[start_char:end_char]`; the span length must match the text length |
| Provenance | source URIs must carry a scheme matching `SourceKind`, no whitespace/control characters, no embedded credentials |
| Metadata | bounded tags and attributes, unique keys, canonical (sorted) order, finite numbers |
| Text safety | no NUL characters, no lone surrogates, no blank content |
| Vectors | finite, non-zero, tagged with a model id; cross-model comparison is refused |
| Citations | carry chunk id, document id, URI and exact span; excerpt cannot exceed the span |
| Simulation | `GenerationResponse.simulated` has no default, so adapters must declare it |

## Error semantics

`PipelineError(code, stage, message, retryable, source_uri, document_id)` is the serialisable
contract; `PipelineException` carries it. Construction problems in domain models raise
Pydantic `ValidationError`; failures during an operation (load, parse, limit, timeout) raise
`PipelineException`. Configuration errors name the offending fields and never echo values.

## Execution limits

`Settings` bounds document bytes, chunk size and overlap, embedding dimensions and batch size,
top-k, query length, output tokens, timeout and concurrency. Enforcement points: loader
(bytes), embedder (batch), retriever (query length, top-k), `gather_bounded` (concurrency) and
`with_timeout` (deadline, reported as a retryable `TIMEOUT`).

## Key decisions and trade-offs

- **Protocols over base classes**: adapters need no inheritance; conformance is checked with
  mypy and `isinstance` against runtime-checkable protocols (which verify method presence only).
- **Tuple-of-pairs metadata attributes** instead of a dict: keeps models genuinely immutable and
  hashable at the cost of a lookup helper.
- **Identity includes the source URI**: the same text under two URIs is two documents, which
  preserves provenance but means deduplication is a later concern.
- **Character offsets, not tokens**: simple and exact for citations; token-aware chunking
  would need a real tokeniser and is future work.
- **Brute-force store**: correct and deterministic (ties break on chunk id), deliberately not
  scalable; PostgreSQL/pgvector replaces it behind the same protocol.
- **Fail-fast settings**: unknown `.env` keys are rejected so typos cannot silently leave a
  safeguard at its default.

## Ingestion

```mermaid
flowchart TB
    subgraph infrastructure
        CFG[Settings] --> WIRE[local.py: build_local_pipeline]
        CLI[ingest_cli] --> WIRE
    end
    subgraph ingestion
        LOADER[LocalFileLoader + discover]
        SVC[IngestionService]
        REG[IngestionRegistry]
        REP[IngestionReport]
    end
    subgraph processing
        NORM[normalize_text]
        PARSERS[Text / Markdown / PDF / DOCX parsers]
        FMT[formats: signatures]
    end
    subgraph chunking
        STRAT[fixed / paragraph / sentence / heading]
        SEG[segments: spans + packing]
    end
    subgraph domain
        DOC[Document + StructureSpan + hashes]
        CH[DocumentChunk + page/section]
    end
    WIRE --> SVC
    SVC --> LOADER --> FMT
    SVC --> PARSERS --> NORM
    SVC --> STRAT --> SEG
    PARSERS --> DOC
    STRAT --> CH
    SVC --> REG
    SVC --> REP
    SVC -. protocols .-> EMB[EmbeddingProvider]
    SVC -. protocols .-> STORE[VectorStore]
```

### What changed in the domain

- `Document` gained `source_hash` (raw bytes), `structure` (`StructureSpan`s) and `warnings`.
  `content_hash` is still exactly the SHA-256 of `Document.content`, so every
  invariant and identifier is unchanged; the newer fields all default to empty.
- `DocumentChunk` and `Citation` gained optional `page_start`, `page_end` and `section`.
- `ErrorCode` gained `access_denied`, `encrypted`, `corrupted`, `empty`, `dependency_missing`.
- `VectorStore` gained `delete_chunks`, which makes write-new-then-delete-old revisions possible
  without a window where a document is missing from the index.

### New decisions and trade-offs

- **Normalise before identity.** Canonical text is normalised before the `Document` exists, so
  `content_hash` and offsets refer to the same string. The cost: byte-different files can share a
  `content_hash`, which is why the raw `source_hash` is kept separately.
- **Provenance is part of identity.** Duplicates are flagged and kept rather than merged.
- **Prepare/commit split.** Concurrency without nondeterminism, at the price of buffering
  vectors until their turn to commit.
- **Optional dependencies behind guarded imports.** The parser modules always import; a missing
  library surfaces as a typed per-document error instead of an `ImportError` at startup.
- **Structure from canonical text.** Plain-text and Markdown structure is derived from the final
  string (so offsets are exact by construction); PDF/DOCX structure is recorded while
  assembling blocks.
- **Fingerprinted idempotence.** "Unchanged" means same document *and* same normalisation,
  chunker and embedder settings; changing any of them re-indexes.
- `infrastructure/offline.py` (`ingest_locations`) is kept for the offline demo;
  `IngestionService` supersedes it for local files.

## Embeddings, storage and retrieval

Details: [retrieval.md](retrieval.md) (embedding spaces, scores, fusion, evaluation) and
[database.md](database.md) (schema, migrations, atomic indexing).

```mermaid
flowchart TB
    subgraph indexing
        SVC[IngestionService] -->|prepare: concurrent| EMB[EmbeddingProvider]
        SVC -->|commit: in order| ST{{VectorStore capabilities}}
    end
    subgraph embeddings
        EMB --> HASH[hashing: lexical_offline]
        EMB --> OAI[openai: semantic, optional]
    end
    subgraph storage
        ST --> MEM[InMemoryVectorStore<br/>cosine, BM25, filters]
        ST --> PG[PostgresVectorStore<br/>DocumentIndex + TextSearchStore]
        PG --> DB[(PostgreSQL + pgvector)]
    end
    subgraph retrieval
        RT[BoundedRetriever] --> DD[DuplicateAware] --> RR[Reranking] --> HY[Hybrid RRF]
        HY --> VR[VectorRetriever] --> ST
        HY --> LR[LexicalRetriever] --> ST
    end
```

### Capabilities, not subclasses

Stores are described by three structural protocols so each backend implements only what it can:

| Protocol | Methods | In-memory | PostgreSQL |
| --- | --- | --- | --- |
| `VectorStore` | `upsert`, `search`, `delete_*`, `count` | yes | yes (`upsert` is unsupported: chunks need their document) |
| `TextSearchStore` | `search_text` | BM25 | `ts_rank` |
| `DocumentIndex` | `index_document`, `delete_source`, `list_sources` | no | yes (atomic) |

`IngestionService` picks the write path from the store's capabilities: a `DocumentIndex` is
written atomically in one call (and its state is restored on start-up); any other store uses
the write-new-then-delete-old path with compensating rollback.

### Decisions and trade-offs

- **Embedding space is a first-class value.** A store is bound to one space; comparisons across
  models raise; the pipeline fingerprint includes the embedder. Cost: switching embedders means
  re-indexing, which is the honest behaviour.
- **Lexical and semantic are labelled, not blurred.** `EmbeddingKind` travels with the space, the
  CLI banner states which is in use, and the evaluation report carries a disclaimer.
- **Ranks, not scores, are fused.** RRF avoids normalising BM25 against cosine; the cost is
  discarding score magnitude.
- **Filters live in the store.** Applying them before ranking (SQL `WHERE`) keeps `top_k`
  honest; the in-memory store shares one predicate with the SQL builder, and parity tests pin it.
- **Limits only at the outermost retriever.** Internal candidate pools are not user requests.
- **SQL is built in a pure module** (`storage/postgres/sql.py`): every value is a bound parameter
  and the builders are unit-tested without a database; behaviour is verified against a real one.
- **Exact search over approximate.** No ANN index: results are deterministic and comparable to the
  reference at the price of O(n) scans.
- **Registry stays in memory, state lives in PostgreSQL.** `restore()` rebuilds the cache; the
  database is the source of truth, which keeps the service API unchanged.
- **Optional dependencies behind guarded imports**, as in ingestion: a missing `psycopg` or `openai`
  is a typed `dependency_missing` error, never an import failure of the core package.

## RAG orchestration, providers and API

Details: [generation.md](generation.md) (orchestration, grounding, abstention, providers) and
[api.md](api.md) (HTTP boundaries and security).

```mermaid
flowchart TB
    subgraph api["api (optional extra)"]
        MW[RequestContextMiddleware] --> RT[Routes + bearer auth]
        RT --> TM[TaskManager<br/>bounded queue + workers]
        RT --> LIM[Concurrency limiter]
    end
    subgraph rag["rag"]
        RP[RagPipeline]
        EV[EvidencePolicy / assess]
        CB[ContextBudget / select_contexts]
        CV[CitationValidator]
        RP --> EV --> CB --> CV
    end
    subgraph gen["generation"]
        EX[Extractive - default, simulated]
        OA[OpenAIResponsesProvider]
        AN[AnthropicMessagesProvider]
        PR[prompt.py: instructions vs data]
        RS[resilience.py: retries, deadlines, error mapping]
        OA --> PR
        AN --> PR
        OA --> RS
        AN --> RS
    end
    TM --> ING[IngestionService]
    LIM --> RP
    RP --> RET[Retriever stack]
    RP --> gen
    ING --> ST[(Store)]
    RET --> ST
```

### Decisions and trade-offs

- **Orchestration returns outcomes, not exceptions.** "No results", "insufficient evidence",
  "model declined", "generation rejected" and "provider failure" are `RagAnswer` statuses.
  Only invalid requests and retrieval-infrastructure failures raise. The API turns the statuses
  that are *errors from the client's view* into 502/503/504 and keeps refusals as 200.
- **The evidence gate sits before generation.** Rejected evidence never reaches a model, which is
  both a cost and a safety property (documents that fail the gate cannot inject anything).
- **Per-kind acceptance rules, no global threshold.** Cosine, BM25 and RRF are different
  quantities; each is judged by a rule that fits it. The price is more configuration and the
  need to calibrate semantic embedders.
- **Structural citation validation, honestly named.** `entailment_verified` is a constant `false`
  in the answer model. Adding a verifier later changes a value, not the contract.
- **Providers speak one tiny structured contract** (`answer`, `citations`, `insufficient_evidence`).
  Both SDK adapters share the prompt, schema, retry and error-mapping code; only the call and the
  response shape differ. Our own retry policy replaces the SDKs' (their retries are disabled) so
  behaviour is explicit and testable.
- **Instructions and data never share a channel.** The system prompt is a constant; retrieved text
  is nonce-delimited data in the user message; clients cannot supply prompts.
- **The API is a thin shell.** Handlers convert domain objects to strict response models and call
  the same services as the CLIs. Infrastructure is built by the lifespan and can be injected for
  tests, so the *real* application is tested in-process and against real PostgreSQL.
- **Bounded everything.** Request bodies, uploads, queue, workers, per-task and per-request
  deadlines, concurrent queries; overload is a fast, retryable 503 rather than unbounded buffering.
- **Optional dependencies behind extras** (`api`, `anthropic`, `openai`, `postgres`, ...): the
  core package and every offline demo still work with none of them installed.

## Operations: admission control, observability and evaluation

Details: [evaluation.md](evaluation.md), [observability.md](observability.md),
[performance.md](performance.md), [threat-model.md](threat-model.md) and [../SECURITY.md](../SECURITY.md).

```mermaid
flowchart LR
    REQ[Request] --> MW
    subgraph MW["RequestContextMiddleware (pure ASGI)"]
        direction TB
        F1[in-flight cap] --> F2[per-peer rate limit] --> F3[body / upload size] --> F4[response cap + headers]
    end
    MW --> AUTH[Bearer auth + failure lockout]
    AUTH --> H[Handlers]
    H --> RP[RagPipeline]
    MW -. numbers only .-> T[(Telemetry registry)]
    H -. numbers only .-> T
    RP -. RagObserver .-> T
    EMB[Instrumented embedder] -.-> T
    GEN[Instrumented generator] -.-> T
    T --> METRICS[GET /metrics - authenticated]
    MW -. redacted JSON .-> LOG[(logs)]
    EV[Evaluation suite] --> RP
    EV --> RPT[JSON + Markdown report, thresholds]
```

### Decisions and trade-offs

- **Observability is injected, not woven in.** `RagPipeline` accepts an optional `RagObserver`
  protocol; the embedder and generator are wrapped by decorators; the middleware and task manager
  expose counters. The core pipeline never imports the metrics package, and telemetry code only
  ever sees numbers and enum values, so it cannot leak content by construction.
- **A hand-written metrics registry instead of a client library.** It is about 200 lines, has no
  dependency, and enforces what this project needs (closed label vocabularies, a series cap,
  deterministic rendering). The cost is that it is not a full Prometheus client (no multiprocess
  mode, no exemplars).
- **Admission control lives in the ASGI middleware**, before routing and authentication, so
  floods cost almost nothing and lockout state does not depend on handler behaviour. The cost is
  in-process, per-process state: it does not coordinate across workers or hosts.
- **Peer identity is conservative.** Forwarded headers are off by default because trusting them
  by default lets any client pick its own rate-limit identity.
- **Evaluation is a library plus a thin CLI.** `evaluation.suite` is pure scoring and reporting
  (no I/O, no clock); `eval_cli` wires stores and pipelines. Retrieval accuracy, grounding and
  answer/abstain behaviour are separate sections of the report on purpose.
- **Evidence acceptance gained one structural check** (keyword-list guard) rather than a new
  model: cheap, explainable, measurable, and openly limited.
- **CI mirrors local commands.** Workflows only call commands that run locally; the database job
  fails if any mandatory PostgreSQL test is skipped; actions are pinned by SHA and downloaded
  binaries by checksum.
