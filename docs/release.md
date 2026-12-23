# Release 1.0.0: publication preparation

Nothing here has been published. No repository, release, tag or deployment exists yet; these are
suggestions and a checklist for the owner. Test counts and coverage are intentionally **not**
restated in this file: take them from the final verification run of the commit you release
(see the README, "Testing and CI").

## Suggested repository description

> Engineering reference architecture for document RAG in Python: secure ingestion, hybrid retrieval
> (pgvector + BM25 with RRF), validated citations, evidence-based abstention, FastAPI, Docker. Offline
> by default.

It says "reference architecture" and "offline by default" rather than implying production use.

## Suggested topics

`rag` · `retrieval-augmented-generation` · `python` · `fastapi` · `pgvector` · `postgresql` ·
`hybrid-search` · `reciprocal-rank-fusion` · `docker` · `pydantic` · `document-processing` ·
`citations` · `evaluation` · `reference-architecture`

## Suggested repository settings

| Setting | Recommendation |
| --- | --- |
| Visibility | the owner's choice. **CodeQL needs a public repository or GitHub Advanced Security**; on a private one the job is skipped unless the variable `CODEQL_ENABLED=true` is set |
| Default branch | `main`; require pull requests and the `CI` checks to pass before merging |
| Actions permissions | allow only GitHub-authored and the pinned third-party actions; default `GITHUB_TOKEN` read-only (workflows already declare minimal permissions) |
| Security features | enable private vulnerability reporting (`SECURITY.md` points to it), Dependabot alerts and security updates, secret scanning and push protection, code scanning (CodeQL) if available |
| Branch protection | no force pushes or deletions on `main`; linear history optional |
| Issues / Discussions | Issues on; Discussions optional |
| Packages | not used; the image is not published anywhere |
| License | **none, by the owner's decision**: the README states "all rights reserved, no license granted". Without a license others cannot legally reuse the code; choose one before inviting reuse |

## Draft release notes: v1.0.0

**rag-document-pipeline 1.0.0** is a complete, documented reference architecture for
Retrieval-Augmented Generation over local documents. "1.0.0" means the feature set is complete and
documented; it does **not** mean production-ready.

What it includes:

- Secure local ingestion of PDF, DOCX, Markdown and text with canonical normalisation, exact
  character offsets, page and section provenance, chunking strategies and deduplication.
- Embeddings (offline lexical hashing; optional OpenAI), an in-memory store and a PostgreSQL +
  pgvector store with migrations and atomic, transactional revisions.
- Vector, lexical and hybrid (reciprocal rank fusion) retrieval, optional heuristic reranking.
- A RAG pipeline with score-kind-aware evidence acceptance, token-budgeted context, structural
  citation validation and explicit outcomes (answered, insufficient evidence, provider failure, ...).
  Offline simulated generator by default; OpenAI and Anthropic adapters tested against mocked HTTP.
- A FastAPI service with bearer authentication, rate limiting and lockout, size limits, a bounded
  ingestion queue, structured errors and authenticated Prometheus metrics.
- A versioned evaluation suite, reproducible benchmarks, and security regression tests.
- A hardened Docker image and Compose stack (non-root, read-only, capabilities dropped,
  internal-only database, explicit migrations) with an end-to-end verification script.
- Four GitHub Actions workflows (CI, security, CodeQL, manual benchmarks), a Docker verification
  job, and Dependabot.

## Remaining limitations (state these in the release)

- **GitHub-hosted CI, CodeQL and Dependabot have never run**; workflows are `actionlint`-clean and
  their commands were run locally.
- **No live OpenAI or Anthropic request has ever been made.** Provider adapters, model names and
  limits are unverified against the real services.
- Citation validation is **structural**: nothing checks that a cited passage supports a claim. No
  hallucination or prompt-injection guarantee.
- Evaluation is **synthetic and tiny** (26 and 45 cases, lexical embeddings, simulated generator);
  it is not evidence of real-world quality. Paraphrases are mostly refused; a stop-word-padded decoy
  is accepted.
- Single tenant, one shared bearer token, no TLS, per-process and per-address limits; in-memory task
  state; one API process per database.
- Document parsers run in-process: not a sandbox.
- Exact (O(n)) vector search only; one embedding space per database.
- The container image's Debian base carries unfixed OS-level CVEs (113 unique as of the 2026-12-23
  Trivy scan, none with a fixed package then); secrets are environment variables visible to local
  Docker users.
- No license is granted.

## Publication-readiness checklist

Before the first push (owner actions; none were performed):

- [ ] Decide visibility and, if public, whether to add a license (this repository deliberately has none).
- [ ] Review `git status` and `git diff`; confirm no `.env`, keys, local paths, scratch output or build
      artefacts are tracked (`git ls-files`, plus `gitleaks git` and `gitleaks dir`).
- [ ] Confirm the author name and email in commits are what you want public.
- [ ] Re-run the full verification (below) on the final commit and put the real numbers in the release.
- [ ] Create the repository, push, and enable the settings above (private vulnerability reporting
      first, so `SECURITY.md` is accurate).
- [ ] Watch the first CI, Security and CodeQL runs; fix anything that only fails on GitHub (service
      container networking, the Docker job, action availability). Do not claim CI status until green.
- [ ] Add status badges **only after** the workflows have run.
- [ ] Review the first Dependabot pull requests (digest bumps for base images are expected).
- [ ] Tag `v1.0.0` and create the release from the notes above (manually; not done here).

Verification commands for the final commit:

```bash
uv lock --check && uv run ruff check . && uv run ruff format --check . && uv run mypy
RAG_TEST_POSTGRES_DSN=... uv run pytest          # and once without it
uv build
uv run rag-pipeline-eval --suite independent --enforce
uv run python scripts/api_smoke.py .venv/bin/rag-pipeline-api
uv run python scripts/docker_verify.py
uv run bandit --recursive src --configfile pyproject.toml --severity-level medium
gitleaks git --redact . && gitleaks dir --redact .
```
