# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/). This is a reference project: "1.0.0" marks a complete,
documented feature set, **not** production readiness (see the README's known limitations).

## [1.0.0] - 2026-12-23

First complete release of the reference architecture. Nothing has been published or deployed.

### Added
- **Containers:** multi-stage `Dockerfile` (digest-pinned bases, locked `uv` install, non-root,
  health check), `compose.yaml` (app + PostgreSQL/pgvector, explicit migration job, loopback-only
  API port, read-only filesystems, dropped capabilities), `scripts/docker_verify.py` and a CI
  job that runs it. Verified on linux/arm64 (full stack) and linux/amd64 (app smoke, emulated).
- **Documentation:** rewritten README, `docs/docker.md`, the threat model, ten architecture
  decision records under `docs/adr/`, `CONTRIBUTING.md`, release notes and a publication checklist.
- Container image scan with Trivy 0.77.0 (documented in `docs/docker.md`).

### Changed
- Version `1.0.0` (single source: `pyproject.toml`; `rag_pipeline.__version__` and the API
  metadata read it); trove classifier `Development Status :: 4 - Beta`.
- All 11 `assert` statements in `src/` were replaced with explicit checks that survive
  `python -O` (new `infrastructure.config.required`), with tests; a test now forbids new ones.

### Security
- Runtime image removes `pip`, `setuptools` and `wheel` (six pip advisories in the base image no
  longer apply to the image).

## [0.5.0] - Phase 5: evaluation, security hardening, observability, CI

- Versioned `independent` evaluation suite, JSON/Markdown reports with thresholds; keyword-list
  evidence guard; per-peer rate limiting, authentication lockout, in-flight and response caps;
  authenticated Prometheus `/metrics`, redacting JSON logs; benchmarks; four GitHub Actions
  workflows and Dependabot; filter-value validation; 114 new tests.

## [0.4.0] - Phase 4: RAG orchestration, providers, FastAPI

- `RagPipeline` with evidence policy, context budget and structural citation validation;
  offline extractive provider plus OpenAI Responses and Anthropic Messages adapters (mocked-HTTP
  tested only); FastAPI service with bearer auth, bounded ingestion queue, structured errors.

## [0.3.0] - Phase 3: embeddings, PostgreSQL/pgvector, hybrid retrieval

- Hashing and OpenAI embeddings, PostgreSQL + pgvector store with migrations and atomic
  revisions, vector/lexical/hybrid (RRF) retrieval, retrieval evaluation.

## [0.2.0] - Phase 2: ingestion

- Secure local ingestion, PDF/DOCX/Markdown/text parsing, canonical normalisation and offsets,
  chunking strategies, deduplication.

## [0.1.0] - Phase 1: foundation

- Domain models, protocols, settings, offline adapters and demo.
