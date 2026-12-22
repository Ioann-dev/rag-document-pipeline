# rag-document-pipeline

An engineering reference architecture for document intelligence and Retrieval-Augmented
Generation (RAG), built phase by phase in Python.

> **Status: Phase 2 of 6: secure local ingestion, real parsers, normalisation, structure-aware
> chunking and deduplication.** This is an engineering reference project, not a commercial
> product and not production-ready. Parsing, normalisation and chunking are real; embeddings,
> retrieval scores and answers are still **simulated** (no real embedding model, language model,
> database or network access).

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
| Simulated | hashing embedder, in-memory store, extractive generator | unchanged |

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
  embeddings/ storage/ retrieval/ generation/ evaluation/   Phase 1 contracts and offline adapters
  execution.py     bounded concurrency and timeouts
  infrastructure/  settings, wiring, Phase 1 demo, ingestion CLI
tests/unit/ tests/integration/ tests/builders.py (synthetic PDF/DOCX/ZIP builders)
examples/sample_docs/   original synthetic documents
docs/
```

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+ (`.python-version` pins 3.12).

```bash
uv sync                     # core only: domain, text/Markdown, chunking, Phase 1 demo
uv sync --extra documents   # + PDF (pypdf) and DOCX (python-docx)
uv sync --extra pdf         # or just one of them (--extra docx)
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
uv run pytest        # branch coverage with a hard 90% floor
uv build
```

### Dependencies

| Package | Why | Where |
| --- | --- | --- |
| `pydantic` | immutable validated models, mypy plugin | core |
| `pydantic-settings` | validated environment configuration | core |
| `pypdf` | pure-Python PDF text extraction, encryption detection | extra `pdf` |
| `python-docx` | structured DOCX reading (pulls in `lxml`) | extra `docx` |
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

- Offsets refer to canonical (normalised) text, never to raw bytes or PDF coordinates.
- No OCR: image-only pages are reported, not read. Layout-heavy PDFs may extract imperfectly.
- DOCX headers/footers/footnotes/text boxes/nested tables are skipped; no page numbers.
- Sentence splitting is rule-based and over-splits after abbreviations.
- Deduplication is exact only (identical bytes or identical canonical text); duplicates are
  flagged, not suppressed. The registry and index are in memory.
- The hashing embedder is lexical, the vector store is O(n), and the generator is extractive.
- No file watching, deletion detection, remote URLs, PostgreSQL, pgvector, real embeddings,
  LLM providers, API, observability, CI or Docker yet.

## Implementation roadmap

1. **Phase 1 (done):** foundation, domain contracts, interfaces, offline adapters.
2. **Phase 2 (done):** local ingestion, PDF/DOCX/Markdown/text parsing, normalisation,
   intelligent chunking, deduplication and lifecycle.
3. Phase 3: embeddings, vector storage, PostgreSQL/pgvector, hybrid retrieval, reranking.
4. Phase 4: RAG orchestration, grounded answers, citations, provider adapters, FastAPI.
5. Phase 5: evaluation, security hardening, observability, performance, CI.
6. Phase 6: Docker infrastructure, engineering documentation, release validation.
