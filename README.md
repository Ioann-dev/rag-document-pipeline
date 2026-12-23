# rag-document-pipeline

An engineering reference architecture for document intelligence and Retrieval-Augmented
Generation (RAG), built phase by phase in Python.

> **Status: Phase 5 of 6: evaluation, security hardening, observability, benchmarks and CI.**
> This is an engineering reference project, not a commercial product and not production-ready.
> Parsing, chunking, storage, ranking, evidence gating and citation validation are real. By
> default everything runs offline: **lexical** (word-overlap) hashed embeddings, an in-memory
> store and a **simulated** extractive "answer" that quotes retrieved text. OpenAI embeddings,
> PostgreSQL, and OpenAI/Anthropic generation are optional; they need explicit network
> permission and credentials, and **no live provider has ever been called by this repository's
> tests or demos**. Citation validation is structural: it does not verify that the answer is
> true or that the cited text supports it, and it does not prevent hallucination or prompt
> injection. GitHub-hosted CI has **not** been run yet (workflows are validated locally only).

© 2026 Ioann Serediuk. All rights reserved. No license is granted by this repository;
third-party attributions are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Architectural goals

- **Contracts first.** Immutable, validated domain models and typed `Protocol` interfaces
  define the system; adapters are injected through constructors.
- **Verifiable provenance.** Content-derived identifiers; chunks are exact slices of canonical
  text; citations carry character spans and, where known, page and section.
- **Explicit failure.** One structured `PipelineError` with stage, code and retryability.
  Failures are per document and never abort a batch.
- **Untrusted input.** Root-confined loading, signature checks, archive and size limits,
  deadlines, no execution or fetching of document content.
- **Bounded by default.** Every size, count, depth, concurrency and time limit is configurable
  within hard bounds. No credentials, no network calls.
- **Honest quality gates.** Strict typing, strict linting, a 90% branch-coverage floor.

## What exists

| Area | Phase 1 | Phase 2 |
| --- | --- | --- |
| Domain | `Document`, `DocumentMetadata`, `DocumentSource`, `DocumentChunk`, `EmbeddingVector`, queries, results, `Citation`, generation contracts, `ProcessingStatus`, `PipelineError` | `source_hash`, `StructureSpan`, warnings, chunk/citation page and section, new typed error codes |
| Loading | in-memory loader | `LocalFileLoader` (files, directories, explicit recursion, sorted discovery, symlink/traversal/sensitive-file protection) |
| Parsing | UTF-8 text | Markdown, **PDF**, **DOCX**, text; format signature checks; metadata; image-only/encrypted/corrupt detection |
| Normalisation | none | NFC, line endings, controls, whitespace, paragraph separation (`NORMALIZATION_VERSION = "1"`) |
| Chunking | fixed window | + paragraph, sentence, heading-aware; chunk limits; oversize handling |
| Lifecycle | simple ingestion function | `IngestionService`: bounded concurrency, deadlines, idempotence, revisions, duplicate detection, rollback, typed reports |
| CLI | `rag-pipeline-demo` | `rag-pipeline-ingest` |
| Simulated | hashing embedder, in-memory store, extractive generator | unchanged defaults |

**Phase 3 additions**

| Area | What exists |
| --- | --- |
| Embeddings | `EmbeddingSpace` (lexical vs semantic, bound per store); optional `OpenAIEmbeddingProvider` (official SDK; batching, bounded concurrency, timeouts, controlled retries, strict response validation, typed errors; tested via mocked HTTP only) |
| Storage | `PostgresVectorStore` (async, pgvector, versioned checksummed migrations, atomic document revisions with rollback, persisted ingestion state, advisory-lock concurrency, deletion); `DocumentIndex` and `TextSearchStore` protocols; in-memory store gains BM25 and metadata filters |
| Retrieval | exact cosine, full-text (BM25 in memory / `ts_rank` in PostgreSQL), **hybrid Reciprocal Rank Fusion** with weights and per-result score components, metadata/document filters applied before ranking, heuristic reranker behind a `Reranker` protocol, duplicate-aware collapsing that keeps provenance |
| Evaluation | synthetic dataset with graded chunk-level judgments, paraphrases and negative controls; Hit@K, Precision@K, Recall@K, MRR, nDCG@K; deterministic reports (`rag-pipeline-eval`) |
| Infrastructure | isolated, localhost-only pgvector Docker Compose (digest-pinned); `rag-pipeline-db migrate/status` |

**Phase 4 additions**

| Area | What exists |
| --- | --- |
| Orchestration | `RagPipeline`: normalise question, retrieve (filters before ranking), **evidence policy**, optional rerank, token-budgeted context, generate, **citation validation**; returns a `RagAnswer` stating exactly why it ended (`answered`, `no_results`, `insufficient_evidence`, `context_budget_exhausted`, `model_declined`, `generation_rejected`, `provider_failure`) |
| Abstention | score-kind-aware acceptance (cosine / BM25-`ts_rank` coverage + relative score / RRF by components / rerank); no generation call when evidence is rejected; evaluated on unrelated, vague, adjacent, decoy and held-out cases, with failures reported |
| Providers | offline extractive (default, simulated); optional **OpenAI Responses API** and **Anthropic Messages API** adapters on the official SDKs: strict structured output, bounded concurrency, deadlines, controlled retries with `Retry-After`, usage, typed secret-free errors |
| Grounding | citations only to retrieved context, with identity, canonical span, page, section and duplicate-source attribution; instructions and untrusted data kept in separate channels |
| API | FastAPI app: documents (upload/list/get/delete), search, query, tasks, health/ready; bearer auth, request ids, body/upload limits, bounded ingestion queue, structured errors, lifespan-managed database, loopback-only by default |
| CLIs | `rag-pipeline-ask`, `rag-pipeline-api` (+ `rag-pipeline-eval --abstention`) |

**Phase 5 additions**

| Area | What exists |
| --- | --- |
| Evaluation | versioned, bounded `independent` suite (paraphrases, unrelated, ambiguous, **conflicting evidence**, keyword decoys); Hit/Precision/Recall@K, MRR, nDCG, citation validity, source attribution, evidence coverage, answerable-handled, correct abstention, false-answer and false-abstention rates; per-category reports; deterministic JSON + Markdown; explicit thresholds (`--enforce`). Retrieval accuracy, structural grounding and answer/abstain behaviour are reported separately; **semantic correctness is not measured** |
| Evidence acceptance | a keyword-list guard for stop-word-free decoys (measured: 1 of the 2 Phase 4 decoy failures fixed; a stop-word-padded decoy still passes) |
| Security hardening | per-peer rate limiting, authentication-failure lockout, global in-flight cap, safe forwarded-header handling (off by default), response-size cap, filter-value validation, `no-store` everywhere; a 48-test security regression suite with synthetic documents |
| Observability | bounded Prometheus registry at authenticated `GET /metrics` (closed label sets, estimated vs provider-reported tokens kept apart), JSON logs with a redaction filter |
| Benchmarks | `benchmarks/run_benchmarks.py`: normalisation, chunking, embeddings, lexical/vector/hybrid retrieval (in-memory and PostgreSQL), simulated end-to-end RAG, concurrent API, queue saturation, cleanup; median/p95/throughput; no timing thresholds |
| CI | `ci`, `security` (gitleaks, bandit, pip-audit, actionlint), `codeql`, manual `benchmarks`; actions pinned by SHA, checksum-verified binaries, minimal permissions, DB job fails on skipped PostgreSQL tests; Dependabot |

Documentation: **[docs/evaluation.md](docs/evaluation.md)**, **[docs/observability.md](docs/observability.md)**,
**[docs/performance.md](docs/performance.md)**, **[docs/threat-model.md](docs/threat-model.md)** and
**[SECURITY.md](SECURITY.md)**.

Documentation: **[docs/generation.md](docs/generation.md)** (lifecycle, abstention, prompts,
citations, providers) and **[docs/api.md](docs/api.md)** (endpoints, boundaries, security).

Documentation: **[docs/retrieval.md](docs/retrieval.md)** (embedding spaces, score semantics, RRF,
reranking, evaluation) and **[docs/database.md](docs/database.md)** (schema, migrations, atomic
indexing, Docker, real vs mocked tests).

```mermaid
flowchart LR
    F[Files] --> I[Ingestion: parse, normalise, chunk]
    I --> E{Embedder}
    E -->|default| H[hashing: lexical, offline]
    E -.->|opt-in| O[OpenAI: semantic, network]
    H --> S
    O --> S
    S{{Store}} -->|default| M[(in-memory)]
    S -.->|opt-in| PG[(PostgreSQL + pgvector)]
    M --> R[Retrieval: vector / lexical / hybrid RRF]
    PG --> R
    R --> X[optional rerank + duplicate collapse]
```

Detailed documentation: **[docs/ingestion.md](docs/ingestion.md)** (formats, normalisation,
chunking, identity and hashes, provenance, limits, security model) and
**[docs/architecture.md](docs/architecture.md)** (layers, decisions, Mermaid diagrams).

```mermaid
flowchart LR
    A[Local files] --> B[LocalFileLoader]
    B --> C[Parsers + normalisation]
    C --> D[Chunkers]
    D --> E[Embedder - simulated]
    E --> F[(Vector store - in memory)]
    B & C & D -.-> G[IngestionReport]
```

## Repository structure

```
src/rag_pipeline/
  domain/          models, errors, status, identifier and hashing rules
  ingestion/       loader protocol, in-memory + local loaders, service, registry, reports
  processing/      parser protocol, normalisation, format detection, text/Markdown/PDF/DOCX parsers
  chunking/        chunker protocol, fixed + paragraph + sentence + heading strategies
  embeddings/      provider protocol, hashing (lexical, offline) and OpenAI (semantic, optional)
  storage/         store protocols, in-memory store (+BM25), postgres/ (pgvector, migrations)
  retrieval/       vector, lexical, hybrid (RRF), reranker, duplicate-aware, limits
  rag/             evidence policy, context budget, citation validator, RagPipeline
  generation/      extractive (simulated), OpenAI Responses and Anthropic Messages adapters, prompts
  evaluation/      metrics, synthetic datasets, mode comparison, abstention evaluation
  api/             FastAPI app, auth, admission control, middleware, uploads, task manager
  observability/   bounded metrics registry, Prometheus text, redacting JSON logs, telemetry
  execution.py     bounded concurrency and timeouts
  infrastructure/  settings, wiring, Phase 1 demo, ingestion CLI
tests/unit/ tests/integration/ tests/api/ tests/security/ tests/builders.py (synthetic builders)
benchmarks/ scripts/    local benchmarks; API smoke test (neither is part of the wheel)
.github/                workflows (ci, security, codeql, benchmarks) and Dependabot
examples/sample_docs/   original synthetic documents
docker/compose.pgvector.yaml   isolated local PostgreSQL + pgvector
docs/
```

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+ (`.python-version` pins 3.12).

```bash
uv sync                     # core only: domain, text/Markdown, chunking, Phase 1 demo
uv sync --extra documents   # + PDF (pypdf) and DOCX (python-docx)
uv sync --extra pdf         # or just one of them (--extra docx)
uv sync --extra postgres    # PostgreSQL + pgvector store (psycopg, psycopg-pool)
uv sync --extra openai      # optional semantic embeddings + OpenAI Responses generation
uv sync --extra anthropic   # optional Anthropic Messages generation
uv sync --extra api         # FastAPI, uvicorn, python-multipart
uv sync --extra all         # everything optional
cp .env.example .env        # optional; every value has a safe default
```

Without an extra, PDF/DOCX files fail *individually* with `dependency_missing`; everything else
keeps working.

## Runnable offline examples

Local document ingestion (synthetic fixtures in `examples/`):

```bash
uv run rag-pipeline-ingest examples/sample_docs --recursive
uv run rag-pipeline-ingest examples/sample_docs --recursive --strategy heading \
    --chunk-size 200 --chunk-overlap 20 --query "which page covers citations"
uv run rag-pipeline-ingest examples/sample_docs/report.pdf --strategy paragraph
uv run rag-pipeline-ingest examples/sample_docs --recursive --report-json /tmp/report.json --show-chunks 0
```

The report keeps *source provenance* (URI, raw-byte hash), *canonical text* (length, text
hash), *chunks* (offsets, page, section, short preview) and *simulated downstream* output in
separate, labelled sections. Exit codes: `0` ok, `2` some documents failed, `1` fatal.

Retrieval modes and evaluation (offline, deterministic):

```bash
uv run rag-pipeline-ingest examples/sample_docs --recursive --mode hybrid --rerank \
    --collapse-duplicates --query "which page covers citations"
uv run rag-pipeline-eval            # lexical vs vector vs hybrid on the synthetic dataset
uv run rag-pipeline-eval --json
```

Local PostgreSQL (needs Docker; see [docs/database.md](docs/database.md)):

```bash
export RAG_PG_PASSWORD="$(openssl rand -hex 16)"
docker compose -f docker/compose.pgvector.yaml up -d --wait
export RAG_POSTGRES_DSN="postgresql://rag:${RAG_PG_PASSWORD}@127.0.0.1:55432/rag"
uv sync --extra postgres --extra documents
uv run rag-pipeline-db migrate
uv run rag-pipeline-ingest examples/sample_docs --recursive --store postgres --mode hybrid \
    --query "which page covers citations"          # run it twice: the second run is all "unchanged"
uv run rag-pipeline-eval --store postgres
docker compose -f docker/compose.pgvector.yaml down -v
```

Question answering with validated citations, and refusal when evidence is missing
(offline; the answer is **simulated** and labelled as such):

```bash
uv run rag-pipeline-ask examples/sample_docs "which page covers citations" --recursive --mode hybrid
uv run rag-pipeline-ask examples/sample_docs "what is the capital of australia" --recursive \
    --show-decisions            # exit code 3: insufficient evidence, no generation call made
uv run rag-pipeline-eval --abstention     # answer-vs-abstain evaluation, failures included
```

The HTTP API (needs `--extra api`; binds to loopback; the token is required):

```bash
export RAG_API_AUTH_TOKEN="$(openssl rand -hex 24)"
uv run rag-pipeline-api &
T="Authorization: Bearer $RAG_API_AUTH_TOKEN"
curl -s -H "$T" -F file=@examples/sample_docs/report.pdf localhost:8000/api/v1/documents
curl -s -H "$T" -H 'content-type: application/json' localhost:8000/api/v1/query \
     -d '{"question":"which page covers citations"}'
```

With PostgreSQL (start the container as above, set `RAG_STORE_BACKEND=postgres` and
`RAG_POSTGRES_DSN`): the same commands work with `--store postgres`, and the API restores its
document catalogue from the database at start-up.

Phase 1 demonstration (unchanged):

```bash
uv run rag-pipeline-demo
uv run rag-pipeline-demo --question "Where should credentials live?"
```

As a library: see the example in [docs/ingestion.md](docs/ingestion.md#examples).

## Development and testing

```bash
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest        # branch coverage with a hard 90% floor; real-database tests skip without a DSN

# Real PostgreSQL integration tests (container from docker/compose.pgvector.yaml running):
RAG_TEST_POSTGRES_DSN="postgresql://rag:${RAG_PG_PASSWORD}@127.0.0.1:55432/rag" uv run pytest
uv build

# Phase 5 checks (the same commands CI runs):
uv run rag-pipeline-eval --suite independent --enforce      # evaluation thresholds
uv run bandit --recursive src --configfile pyproject.toml --severity-level medium
uv export --locked --all-extras --no-hashes --no-emit-project > /tmp/req.txt && \
  uv run pip-audit --requirement /tmp/req.txt --no-deps --disable-pip --strict
uv run python scripts/api_smoke.py .venv/bin/rag-pipeline-api
uv run python benchmarks/run_benchmarks.py --scale small
```

### Dependencies

| Package | Why | Where |
| --- | --- | --- |
| `pydantic` | immutable validated models, mypy plugin | core |
| `pydantic-settings` | validated environment configuration | core |
| `pypdf` | pure-Python PDF text extraction, encryption detection | extra `pdf` |
| `python-docx` | structured DOCX reading (pulls in `lxml`) | extra `docx` |
| `psycopg[binary]`, `psycopg-pool` | async PostgreSQL driver and bounded connection pool | extra `postgres` |
| `openai` | official SDK: optional semantic embedder and Responses API generation (retries disabled; policy is ours) | extra `openai` |
| `anthropic` | official SDK: optional Messages API generation | extra `anthropic` |
| `fastapi`, `uvicorn`, `python-multipart` | ASGI application, server, multipart uploads | extra `api` |
| dev: `httpx` | in-process ASGI test client | dev only |
| dev: `bandit`, `pip-audit` | static security analysis, dependency audit (also run in CI) | dev only |
| `pytest`, `pytest-asyncio`, `pytest-cov`, `mypy`, `ruff` | quality gates | dev only |

`pypdf` and `python-docx` are widely used and permissively licensed; the DOCX archive is
inspected with the standard library *before* python-docx parses any XML.

## Security notes

Documents are treated as untrusted. Controls include root confinement, no symlink following,
hidden/sensitive-file refusal, signature checks, input/extracted-text/page/archive limits,
compression-ratio checks, per-document deadlines, and errors that never echo file contents or
absolute paths. **In-process parsing with cooperative timeouts is not a sandbox**: a malicious
file can still exploit a parser bug or exhaust resources. Run untrusted ingestion in an
isolated, resource-limited process or container. Details in
[docs/ingestion.md](docs/ingestion.md#security-model).

## Known limitations

- **CI has not run on GitHub.** The workflows pass `actionlint` and their commands were run
  locally; CodeQL and Dependabot are untested. CodeQL is skipped for private repositories unless
  `CODEQL_ENABLED=true` and for fork pull requests ([`codeql.yml`](.github/workflows/codeql.yml)).
- **Rate limiting and lockout are per process and per peer address**: users behind one NAT share
  them, and they do not stop distributed attacks. See [docs/api.md](docs/api.md).
- **Evaluation numbers are synthetic** (26 and 45 cases, lexical embeddings, simulated generator);
  paraphrases are mostly refused and a stop-word-padded decoy is accepted
  ([docs/evaluation.md](docs/evaluation.md)).
- **Benchmarks are single-machine and offline-only**; they say nothing about real provider latency.

- **Grounding is structural.** Citations are verified to point at the evidence supplied; nothing
  verifies that the cited text supports the answer. Hallucination and prompt injection are
  mitigated (separate channels, nonce delimiters, strict output schema, no tools), not solved.
- **Abstention is a filter, not a truth detector.** It refuses unrelated and vague questions, but
  accepts on-topic questions the corpus does not answer and keyword-stuffed decoys, and refuses
  paraphrases under lexical embeddings. Thresholds for semantic embeddings are uncalibrated.
- **Live providers are untested against the real services** (mocked HTTP only). Token budgeting
  uses a `chars / 4` heuristic.
- **The API is single-tenant**: one static token, no users or quotas, no TLS (use a proxy), task
  state in process memory, one process per database.

- Offsets refer to canonical (normalised) text, never to raw bytes or PDF coordinates.
- No OCR: image-only pages are reported, not read. Layout-heavy PDFs may extract imperfectly.
- DOCX headers/footers/footnotes/text boxes/nested tables are skipped; no page numbers.
- Sentence splitting is rule-based and over-splits after abbreviations.
- Deduplication is exact only (identical bytes or identical canonical text); duplicates are
  flagged, not suppressed. The registry and index are in memory.
- The default hashing embedder is **lexical**: "vector" retrieval with it is word overlap, not
  semantic search. The OpenAI embedder is semantic but has only been tested against a mocked
  transport, never the live service.
- Vector search is exact and O(n) (no ANN index); PostgreSQL stores float32 so near-tied scores can
  order differently from the Python reference. Full-text uses the `simple` configuration.
- The reranker is a heuristic, not a model. The generator is extractive and simulated.
- The evaluation dataset is small and synthetic: it validates the machinery, not model quality.
- One embedding space per database; forward-only migrations; the registry is rebuilt from
  PostgreSQL via `restore()` (a service that skips it reports `indexed` instead of `updated`).
- No file watching, deletion detection, remote URLs, observability, CI or application containers
  yet.

## Implementation roadmap

1. **Phase 1 (done):** foundation, domain contracts, interfaces, offline adapters.
2. **Phase 2 (done):** local ingestion, PDF/DOCX/Markdown/text parsing, normalisation,
   intelligent chunking, deduplication and lifecycle.
3. **Phase 3 (done):** embeddings, PostgreSQL/pgvector storage, hybrid retrieval, reranking
   protocol, retrieval evaluation.
4. **Phase 4 (done):** RAG orchestration, grounded answers, citations, abstention, provider
   adapters, FastAPI.
5. **Phase 5 (done):** evaluation framework, security hardening, observability, benchmarks, CI.
6. Phase 6: Docker infrastructure, engineering documentation, release validation.
