# rag-document-pipeline

An engineering **reference architecture** for document intelligence and Retrieval-Augmented
Generation (RAG) in Python: secure ingestion of PDF, DOCX, Markdown and text; exact-offset
provenance; hybrid retrieval over PostgreSQL + pgvector; evidence-based abstention; validated
citations; a FastAPI service; and a hardened Docker setup. Everything runs **offline by default**.

> **Maturity: version 1.0.0, a complete reference project, not a production-ready product.**
> It is single-tenant, has no TLS, and its evaluation data is small and synthetic.
> What is and is not verified is stated explicitly below; please read
> [Known limitations](#known-limitations).

## At a glance

| | |
| --- | --- |
| Verified | unit, integration, API and security tests including **real PostgreSQL + pgvector**; the Docker stack end to end |
| Not verified | **any live OpenAI or Anthropic call** (adapters are tested over mocked HTTP only); **GitHub-hosted CI, CodeQL and Dependabot have never run** |
| Generation | a deterministic **simulated** extractive generator by default; provider adapters are optional and opt-in |
| Citations | **structurally** validated against the supplied evidence; *not* checked for semantic support |
| Evaluation | **synthetic** (26 + 45 cases, lexical embeddings); says nothing about real-world quality |

## Architectural goals

- **Provenance first:** every chunk is an exact slice of canonical text with page and section
  metadata, so a citation can be re-derived and checked.
- **Layered and injectable:** pure domain models, protocols for every collaborator, adapters behind
  them ([ADR 0001](docs/adr/0001-layered-architecture-and-dependency-injection.md)).
- **Honest abstention:** weak evidence is refused *before* any model call, with distinct, explicit
  outcomes.
- **Safe by default:** loopback only, offline providers, bounded resources, no secrets or content in
  logs, metrics or errors.
- **Reproducible claims:** deterministic evaluation, seeded benchmarks, locked dependencies.

## Technology stack

Python 3.12 · [uv](https://docs.astral.sh/uv/) · Pydantic v2 / pydantic-settings · FastAPI +
uvicorn · PostgreSQL 16 + pgvector via psycopg 3 · pypdf, python-docx · optional OpenAI and
Anthropic SDKs · pytest, ruff, mypy (strict), bandit, pip-audit, gitleaks, actionlint · Docker and
Compose · GitHub Actions.

## Key capabilities

| Area | What exists |
| --- | --- |
| Ingestion | PDF, DOCX, Markdown, text; normalisation; content-addressed identity; fixed/paragraph/sentence/heading chunking; exact and fingerprint-based deduplication; resource limits; atomic revisions ([docs/ingestion.md](docs/ingestion.md)) |
| Retrieval | vector, lexical (BM25 / `ts_rank`) and hybrid (weighted RRF); heuristic reranker; duplicate-aware results; filters applied before ranking ([docs/retrieval.md](docs/retrieval.md)) |
| RAG | evidence policy per score kind, token-budgeted context, nonce-delimited prompt, strict structured output, structural citation validation, seven explicit outcomes ([docs/generation.md](docs/generation.md)) |
| Providers | offline hashing embeddings and extractive generator (default); optional OpenAI embeddings/Responses and Anthropic Messages adapters |
| API | upload, list, get, delete, search, query, tasks, health, ready, metrics; bearer auth, rate limiting, lockout, bounded queue ([docs/api.md](docs/api.md)) |
| Operations | Prometheus `/metrics` with closed label sets, redacted JSON logs ([docs/observability.md](docs/observability.md)) |
| Quality | versioned evaluation suite, benchmarks, security regression tests ([docs/evaluation.md](docs/evaluation.md), [docs/performance.md](docs/performance.md)) |
| Containers | hardened image and Compose stack with explicit migrations ([docs/docker.md](docs/docker.md)) |

## System architecture

```mermaid
flowchart LR
    client([Client]) -->|HTTP, bearer token| api
    subgraph app["Application (FastAPI)"]
        api[Middleware: limits, rate limit, auth] --> routes[Routes]
        routes --> tasks[Bounded ingestion queue]
        routes --> rag[RagPipeline]
        tasks --> ing[IngestionService]
    end
    ing --> parse[Loader and parsers]
    ing --> emb[EmbeddingProvider]
    ing --> store
    rag --> ret[Retriever: vector, lexical, hybrid]
    ret --> store[(Store: PostgreSQL + pgvector<br/>or in-memory)]
    ret --> emb
    rag --> pol[Evidence policy and context budget]
    rag --> gen[GenerationProvider: simulated by default]
    rag --> val[Citation validator]
    api -.numbers only.-> met[(Metrics)]
```

## End-to-end RAG request

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant P as RagPipeline
    participant R as Retriever and store
    participant G as Generator
    C->>A: POST /api/v1/query (token)
    A->>A: size limit, rate limit, auth
    A->>P: question
    P->>P: normalise and validate
    P->>R: retrieve (filters first)
    R-->>P: ranked chunks
    P->>P: evidence policy per score kind
    alt nothing accepted
        P-->>A: insufficient_evidence (no generation call)
    else evidence accepted
        P->>P: budget context, build prompt (data separated from instructions)
        P->>G: generate (structured output)
        G-->>P: answer with citation numbers
        P->>P: validate citations against supplied evidence
        P-->>A: answered, or generation_rejected / provider_failure
    end
    A-->>C: answer, citations (URI, span, page, section), evidence, decisions
```

## Document ingestion lifecycle

```mermaid
flowchart TD
    up[Upload or local path] --> load[Loader: root confinement, size, signature]
    load --> parse[Parser with limits and deadline]
    parse --> norm[Normalise to canonical text]
    norm --> id[Content-addressed document id]
    id --> chk{Unchanged? same hash and fingerprint}
    chk -->|yes| skip[Report unchanged]
    chk -->|no| chunk[Chunk: exact slices, pages, sections]
    chunk --> embed[Embed in bounded batches]
    embed --> tx[Atomic revision: advisory lock, supersede old, insert new]
    tx --> reg[Update registry]
    tx -.failure.-> keep[Rollback: previous revision stays searchable]
```

## Hybrid retrieval

```mermaid
flowchart LR
    q[Question] --> v[Vector search<br/>cosine] --> f
    q --> l[Lexical search<br/>BM25 or ts_rank] --> f
    f[Reciprocal rank fusion<br/>sum of weight / 60 + rank] --> d[Duplicate-aware collapse] --> rr[Optional heuristic rerank]
    rr --> pol[Evidence policy: rule per score kind]
```

Ranks, not scores, are fused, because cosine, BM25 and RRF values are not comparable
([ADR 0004](docs/adr/0004-hybrid-retrieval-and-rrf.md)).

## Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). No network, API key or database is needed.

```bash
uv sync --all-extras
uv run rag-pipeline-demo                                   # offline demo, labelled SIMULATED
uv run rag-pipeline-ask examples/sample_docs "which page covers citations" --recursive --mode hybrid
uv run rag-pipeline-ask examples/sample_docs "what is the capital of australia" --recursive
#   -> insufficient evidence, exit code 3, no generation call
uv run rag-pipeline-eval --suite independent --enforce     # evaluation with thresholds
```

The answer in these examples is a **simulation** that quotes retrieved text; it is labelled as such.
Install only what you need, for example `uv sync --extra api --extra postgres --extra pdf --extra docx`
(extras: `pdf`, `docx`, `postgres`, `openai`, `anthropic`, `api`, `all`). The core wheel installs
with only `pydantic` and `pydantic-settings`.

## Docker Compose

```bash
export RAG_PG_PASSWORD="$(openssl rand -hex 16)"
export RAG_API_AUTH_TOKEN="$(openssl rand -hex 24)"
docker compose up -d --build --wait      # postgres -> migrate (one-shot) -> app
curl -s http://127.0.0.1:8000/ready      # {"status":"ready"}   (set RAG_API_PORT=18080 if 8000 is busy)
docker compose down                      # keeps the database volume; `down -v` deletes it
```

The API is published on `127.0.0.1` only; PostgreSQL has no published port. The image runs as
uid 10001 with a read-only root filesystem, no capabilities and CPU/memory limits. Details, the
verification list and the vulnerability-scan results are in [docs/docker.md](docs/docker.md).

## API usage

```bash
T="Authorization: Bearer $RAG_API_AUTH_TOKEN"
curl -s -H "$T" -F file=@examples/sample_docs/report.pdf http://127.0.0.1:8000/api/v1/documents
curl -s -H "$T" http://127.0.0.1:8000/api/v1/tasks/<task_id>
curl -s -H "$T" -H 'content-type: application/json' http://127.0.0.1:8000/api/v1/search \
     -d '{"query":"which page covers citations","mode":"hybrid","top_k":3}'
curl -s -H "$T" -H 'content-type: application/json' http://127.0.0.1:8000/api/v1/query \
     -d '{"question":"which page covers citations"}'
```

A query response states its outcome (`answered`, `insufficient_evidence`, `no_results`, ...), the
citations (source URI, document id, chunk id, character span, page, section), the evidence shown to
the model, the per-chunk acceptance decisions, whether generation ran and whether it was simulated.
`citation_check` is always `"structural"` and `entailment_verified` is always `false`.

Without Docker: `export RAG_API_AUTH_TOKEN="$(openssl rand -hex 24)"; uv run rag-pipeline-api`.

## PostgreSQL and pgvector

Optional (`postgres` extra). One database holds documents, chunks (vector and `tsvector` columns)
and the embedding space it is bound to. Migrations are explicit (`rag-pipeline-db migrate`, or the
Compose `migrate` service), and a revision replaces the previous one atomically under an advisory
lock. Search is exact (no ANN index). See [docs/database.md](docs/database.md) and
[ADR 0003](docs/adr/0003-postgresql-and-pgvector.md) /
[0005](docs/adr/0005-transactional-document-revisions.md).

## Evaluation results

Synthetic corpora, **lexical** hashed embeddings, **simulated** generator, K=5. Retrieval accuracy,
structural grounding and answer/abstain behaviour are reported separately, and **semantic answer
correctness is not measured**. Source: `uv run rag-pipeline-eval --suite independent` (deterministic
JSON/Markdown, 26 cases; [docs/evaluation.md](docs/evaluation.md)).

| Hybrid mode | Result |
| --- | --- |
| Hit@5 / Recall@5 / MRR / nDCG@5 | 1.00 / 1.00 / 0.96 / 0.97 |
| Answerable handled / correct abstention | 71% / 67% |
| False-answer rate / false-abstention rate | 33% / 29% |
| Citation validity (structural) / source attribution | 100% / 72% |

By category: exact 6/6, ambiguous 4/4, conflicting evidence 3/3 (both sources surfaced), unrelated
4/5, **paraphrase 1/5**, **keyword decoys 0/3**. Paraphrases are retrieved but refused by the evidence
policy; a stop-word-padded decoy is accepted. On the separate 45-case abstention baseline the
keyword-list guard moved correct abstention from 75% to 80% (answerable handled stayed at 68%).

## Performance benchmarks

`uv run python benchmarks/run_benchmarks.py --scale medium`, seeded, on Apple Silicon (12 CPUs,
16 GiB), Python 3.12, 200 documents (2.5 MB, 6,632 chunks). **Simulated generation only: this says
nothing about real LLM or embedding-API latency**, and no timing threshold exists in CI.

| Per query, median / p95 ms | In-memory | PostgreSQL + pgvector |
| --- | --- | --- |
| lexical | 5.9 / 10.5 | 12.2 / 22.1 |
| vector | 30.9 / 56.5 | 11.8 / 14.5 |
| hybrid | 38.4 / 64.8 | 13.9 / 16.8 |
| end-to-end simulated RAG | 39.3 / 65.7 | 16.2 / 22.8 |

Ingest: about 19,000 chunks/s in memory and 3,000 chunks/s on PostgreSQL. In-process API: about 365
requests/s. Under a burst of 30 uploads against 1 worker and 4 slots, 25 were rejected with 503 and
no temp files remained. More in [docs/performance.md](docs/performance.md).

## Security controls

- **Boundary:** clients send content and questions only: no paths, providers, keys, DSNs or prompts.
  Unknown request fields are rejected.
- **Access:** constant-time bearer check; loopback default (non-loopback is an explicit opt-in);
  per-peer rate limit, authentication-failure lockout, global in-flight cap; forwarded headers
  ignored unless a trusted proxy count is configured.
- **Limits:** body, upload and response size; bounded queue, workers, query concurrency; deadlines.
- **Documents are untrusted:** sanitised private temp files, signature checks, archive and page
  limits. Retrieved text reaches the model only as nonce-delimited data under a fixed system prompt.
- **No leakage:** typed errors with fixed messages; redacting logs; metrics with closed label sets.
- **Supply chain:** locked dependencies, `pip-audit`, bandit, gitleaks, Dependabot, SHA-pinned
  Actions, digest-pinned images.
- **Containers:** non-root, read-only, all capabilities dropped, internal-only database network.

Residual risks and the threat model: [docs/threat-model.md](docs/threat-model.md),
[SECURITY.md](SECURITY.md).

## Testing and CI

```bash
uv lock --check && uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run pytest                  # branch coverage gate: 90%; PostgreSQL tests skip without a DSN
uv build
```

Final verification of this release, all run locally: **1,134 tests pass** against real
PostgreSQL + pgvector (67 of them real-database tests, none skipped) at **98.28%**
coverage; the database-free mode passes 1,067 tests with 67 skipped at
95.79%; strict mypy and ruff are clean; the wheel was installed clean with and without each
extra; the evaluation, API smoke test and Docker verification pass. Security scans run locally:
bandit (no medium or high findings), pip-audit (none), gitleaks (history and working tree: none),
actionlint (clean), and Trivy on the image ([docs/docker.md](docs/docker.md#vulnerability-scan)).

Four GitHub Actions workflows (`ci`, `security`, `codeql`, manual `benchmarks`) and Dependabot are
configured. **They have not run on GitHub yet, so CI, CodeQL and Dependabot behaviour is unverified
until they do.** No status badges are shown for that reason.

## Repository structure

```
src/rag_pipeline/
  domain/ ingestion/ processing/ chunking/    contracts, loaders, parsers, normalisation, chunking
  embeddings/ storage/ retrieval/             providers, in-memory and PostgreSQL stores, retrievers
  rag/ generation/                            evidence policy, citations, pipeline, providers, prompts
  api/ observability/                         FastAPI app, admission control, metrics, logs
  evaluation/ infrastructure/                 suites and reports; settings, wiring, CLIs
tests/ (unit, integration, api, security)     benchmarks/ scripts/ (not shipped in the wheel)
Dockerfile compose.yaml docker/               image, full stack, database-only dev compose
docs/ docs/adr/                               engineering documentation and decision records
.github/                                      workflows and Dependabot
```

| Document | Topic |
| --- | --- |
| [architecture](docs/architecture.md), [adr/](docs/adr/README.md) | layers, decisions |
| [ingestion](docs/ingestion.md), [retrieval](docs/retrieval.md), [database](docs/database.md) | data path |
| [generation](docs/generation.md), [api](docs/api.md) | RAG and HTTP |
| [evaluation](docs/evaluation.md), [observability](docs/observability.md), [performance](docs/performance.md) | measurement |
| [threat-model](docs/threat-model.md), [docker](docs/docker.md), [release](docs/release.md) | security, containers, publication |
| [CONTRIBUTING](CONTRIBUTING.md), [CHANGELOG](CHANGELOG.md), [SECURITY](SECURITY.md) | project |

## Known limitations

- **Unverified externally:** live OpenAI/Anthropic behaviour; GitHub-hosted CI, CodeQL, Dependabot.
- **Citation validity is structural.** Nothing checks that a cited passage supports the answer;
  hallucination and prompt injection are mitigated, not prevented.
- **Abstention is a heuristic filter.** It accepts on-topic non-answers and stop-word-padded decoys,
  refuses most paraphrases under lexical embeddings, and thresholds for semantic embeddings are
  uncalibrated.
- **Evaluation is synthetic and small**; benchmarks are single-machine and offline-only.
- **Single tenant:** one shared token, no TLS, per-process and per-address limits, in-memory task state.
- **Parsers run in-process**, which is not a sandbox; the container limits blast radius only.
- **Search is exact (O(n))**, one embedding space per database, offsets refer to normalised text.
- **Image:** the Debian base has unfixed OS CVEs (see docker.md); secrets are environment variables.

## Future improvements

Calibrate and evaluate a real semantic embedder; an entailment/faithfulness check; ANN indexes with a
recall study; sandboxed parsing in a separate process; multi-tenant authentication and TLS; a distroless
base image and image scanning in CI; secrets from files; OpenTelemetry traces; verification of the live
provider adapters by their owner with real keys.

## Copyright and third-party notices

Copyright (c) 2026 Ioann Serediuk. All rights reserved. **No license is granted by this
repository.** Third-party attributions are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
All sample documents and evaluation data are original and synthetic.
