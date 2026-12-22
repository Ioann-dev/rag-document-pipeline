# rag-document-pipeline

An engineering reference architecture for document intelligence and Retrieval-Augmented
Generation (RAG), built phase by phase in Python.

> **Status: Phase 1 of 6: engineering foundation and domain architecture.**
> This is an engineering reference project, not a commercial product and not production-ready.
> Everything runnable today is offline and **simulated**: no real embeddings, no language
> model, no database, no network.

© 2026 Ioann Serediuk. All rights reserved. No license is granted by this repository;
third-party attributions are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Architectural goals

- **Contracts first.** Immutable, validated domain models and typed `Protocol` interfaces
  define the system before any real integration exists.
- **Swappable parts.** Stages depend on protocols and receive collaborators through
  constructors (dependency injection); the offline adapters can be replaced one by one.
- **Verifiable provenance.** Identifiers and hashes are derived from content, chunks are exact
  slices of their document, and citations point at exact character spans.
- **Explicit failure.** One structured `PipelineError` contract, with stage, code and
  retryability, instead of ad-hoc exceptions.
- **Bounded by default.** Every size, count, concurrency and time limit is configurable within
  hard bounds. No credentials, no network calls.
- **Honest quality gates.** Strict typing, strict linting, and a 90% branch-coverage floor
  enforced on every `pytest` run.

## Implemented in Phase 1

| Area | What exists |
| --- | --- |
| Domain | `Document`, `DocumentMetadata`, `DocumentSource`, `DocumentChunk`, `EmbeddingVector`, `RetrievalQuery`, `RetrievalResult`, `Citation`, `GenerationRequest`, `GenerationResponse`, `ProcessingStatus` (+ `ProcessingRecord`), `PipelineError` (+ `PipelineException`) |
| Interfaces | `DocumentLoader`, `DocumentParser`, `TextChunker`, `EmbeddingProvider`, `VectorStore`, `Retriever`, `GenerationProvider` (runtime-checkable protocols; async where I/O is expected) |
| Configuration | `Settings` (Pydantic Settings, `RAG_` prefix, bounded values, fail-fast on unknown keys) |
| Offline adapters | in-memory loader, UTF-8 text parser, fixed-window chunker, hashing embedder, brute-force vector store, vector retriever, extractive generator |
| Evaluation | deterministic hit-rate and MRR over labelled queries |
| Infrastructure | dependency wiring, bounded concurrency, timeouts, offline demo CLI |

Identity rules: `content_hash = sha256(content)`; `document_id = "doc_" + sha256(uri + content_hash)[:32]`;
`chunk_id = "chk_" + sha256(document_id + index + text_hash)[:32]`. Models re-verify these
on construction, so a tampered or inconsistent object cannot be built.

## Repository structure

```
src/rag_pipeline/
  domain/          models, errors, status, identifier and hashing rules
  ingestion/       DocumentLoader protocol, in-memory loader
  processing/      DocumentParser protocol, plain-text parser
  chunking/        TextChunker protocol, fixed-size chunker
  embeddings/      EmbeddingProvider protocol, hashing fake embedder
  storage/         VectorStore protocol, in-memory store
  retrieval/       Retriever protocol, vector retriever
  generation/      GenerationProvider protocol, simulated extractive generator
  evaluation/      retrieval metrics
  infrastructure/  settings, limits, DI wiring, offline demo
tests/unit/        domain invariants, adapters, config, limits, protocol conformance
tests/integration/ end-to-end offline pipeline and CLI
docs/architecture.md
```

## Installation

Requires [uv](https://docs.astral.sh/uv/). Python 3.12+ is used (`.python-version` pins 3.12).

```bash
uv sync            # creates .venv from uv.lock
cp .env.example .env   # optional; all values have safe defaults
```

## Offline demonstration

```bash
uv run rag-pipeline-demo
uv run rag-pipeline-demo --question "Where should credentials live?"
RAG_CHUNK_SIZE=120 RAG_CHUNK_OVERLAP=20 uv run rag-pipeline-demo   # several chunks per document
```

The output is labelled `SIMULATED`. Similarity scores reflect word overlap from a hashing
embedder, and the "answer" is text extracted from retrieved chunks; neither says anything about
the quality of a real embedding model or LLM.

## Development and testing

```bash
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest        # includes --cov-branch and fails below 90% coverage
uv build
```

### Dependencies

| Package | Why |
| --- | --- |
| `pydantic` | immutable validated models and the strict-typing plugin for mypy |
| `pydantic-settings` | environment-based, validated configuration |
| dev: `pytest`, `pytest-asyncio`, `pytest-cov` | tests, async tests, branch coverage |
| dev: `mypy`, `ruff` | strict typing; linting and formatting |

## Known limitations

- Only plain text and Markdown (as text) are parsed; no PDF/HTML, no normalisation.
- The chunker is a character window; it ignores sentence and section boundaries.
- The hashing embedder is lexical, not semantic; the vector store is O(n) and in-memory only.
- The generator is extractive and simulated; there is no grounding check against a real model.
- Only a loader for in-memory data exists; there are no file or network loaders.
- Retrieval metrics are computed on a three-case sample and are not a benchmark.
- No PostgreSQL, pgvector, hybrid search, reranking, API, observability, CI or Docker yet.
- The `.env` file accepts only known `RAG_*` keys; anything else is rejected on purpose.

## Implementation roadmap

1. **Phase 1 (done):** foundation, domain contracts, interfaces, offline adapters.
2. Phase 2: ingestion, parsing, normalisation and chunking strategies.
3. Phase 3: embeddings, vector storage, PostgreSQL/pgvector, hybrid retrieval, reranking.
4. Phase 4: RAG orchestration, grounded answers, citations, provider adapters, FastAPI.
5. Phase 5: evaluation, security hardening, observability, performance, CI.
6. Phase 6: Docker infrastructure, engineering documentation, release validation.
