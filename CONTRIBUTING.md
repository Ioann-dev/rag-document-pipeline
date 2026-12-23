# Contributing

This is an engineering reference project maintained by one person. Issues and pull requests are
welcome in principle, but there is **no license grant** in this repository (see the README): by
contributing you agree that your contribution may be included under the same terms as the rest of
the code, which the owner decides. Report security problems privately, as described in
[SECURITY.md](SECURITY.md).

## Setup

```bash
uv sync --all-extras        # Python 3.12+, locked dependencies, dev tools
uv run pytest               # database tests skip without a DSN
```

For the real-database tests start the isolated development database (see
[docs/database.md](docs/database.md)):

```bash
export RAG_PG_PASSWORD="$(openssl rand -hex 16)"
docker compose -f docker/compose.pgvector.yaml up -d --wait
export RAG_TEST_POSTGRES_DSN="postgresql://rag:${RAG_PG_PASSWORD}@127.0.0.1:55432/rag"
uv run pytest
docker compose -f docker/compose.pgvector.yaml down -v
```

## Quality gates (all must pass; CI runs the same commands)

```bash
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run mypy                                  # strict, includes tests, benchmarks, scripts
uv run pytest                                # branch coverage floor 90%
uv build
uv run rag-pipeline-eval --suite independent --enforce
uv run python scripts/api_smoke.py .venv/bin/rag-pipeline-api
uv run python scripts/docker_verify.py       # needs Docker; builds and checks the real stack
```

Security checks used in CI: `uv run bandit --recursive src --configfile pyproject.toml
--severity-level medium`, `pip-audit` on the exported lock file, `gitleaks`, and `actionlint` for the
workflows (see `.github/workflows/security.yml` for the exact commands).

## Conventions

- **Architecture:** depend on protocols, inject adapters, wire in `infrastructure/wiring.py`
  ([ADR 0001](docs/adr/0001-layered-architecture-and-dependency-injection.md)). Keep optional
  dependencies behind guarded imports so the core install stays small.
- **Contracts:** domain models are frozen and validated; offsets refer to canonical text; errors are
  typed `PipelineException`s with fixed messages. No `assert` in `src/` (a test enforces this): use
  explicit checks.
- **Security:** never log or return document text, questions, prompts, secrets, provider bodies or
  absolute paths. New metric labels need a closed vocabulary. New settings need bounds and an entry
  in `.env.example` (a test checks completeness).
- **Tests:** deterministic and offline. Use mocked HTTP transports for providers: never call a live
  OpenAI or Anthropic endpoint. Do not weaken a test to make it pass; fix the cause or document an
  intentional contract change in the commit.
- **Suppressions:** `noqa`/`nosec`/`gitleaks:allow` must be line-level with a reason. Today there are
  exactly two audited `nosec B608` lines (constant SQL fragments, bound values) and one synthetic
  canary key. Do not add configuration-wide ignores.
- **Docs:** claims must be reproducible. Keep tested code, live-provider behaviour (unverified),
  structural citation validity versus semantic correctness, and synthetic versus real-world
  evaluation clearly separate. Update the relevant document and the changelog with the change.
- **Commits:** small, imperative subject lines.

## Releasing (maintainer)

See [docs/release.md](docs/release.md): version bump in `pyproject.toml` (the Dockerfile label and
changelog are checked by a test), full verification, then tag manually.
