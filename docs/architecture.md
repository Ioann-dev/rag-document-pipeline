# Architecture (Phase 1)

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
  arrives with real tokenisers.
- **Brute-force store**: correct and deterministic (ties break on chunk id), deliberately not
  scalable; PostgreSQL/pgvector replaces it in Phase 3 behind the same protocol.
- **Fail-fast settings**: unknown `.env` keys are rejected so typos cannot silently leave a
  safeguard at its default.
