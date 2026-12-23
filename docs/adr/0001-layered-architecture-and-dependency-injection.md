# 0001. Layered architecture and dependency injection

**Status:** Accepted

## Context
The project must be testable offline, swap storage and providers without touching core logic, and
keep optional dependencies (PDF, PostgreSQL, OpenAI, Anthropic, FastAPI) out of the core install.

## Decision
- A pure **domain layer** of immutable, validated Pydantic models and typed errors, with no I/O.
- **Protocols** for every collaborator (loader, parser, chunker, embedder, store, retriever,
  reranker, generator). Concrete adapters live beside them and are **injected**, never imported by
  the code that uses them.
- A thin **wiring layer** (`infrastructure/wiring.py`) builds object graphs from validated
  `Settings`; the CLIs and the FastAPI lifespan call it. Tests inject fakes through the same seams.
- Optional dependencies are imported lazily behind guarded imports and surface as a typed
  `dependency_missing` error, never as an import failure of the core package.

## Consequences
+ Every layer is unit-testable without network, database or model; offline demos are real
  pipelines with deterministic adapters.
+ The core wheel installs with only `pydantic` and `pydantic-settings`.
− More indirection and more small modules than a script would need; wiring code must be kept in
  step with new settings (a test checks every setting is documented in `.env.example`).

## Alternatives considered
A framework container (extra dependency, hidden magic); module-level singletons (untestable);
one big service class (couples everything to the heaviest dependency).
