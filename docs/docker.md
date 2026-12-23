# Docker and Docker Compose

A multi-stage image of the API and a local Compose environment (API + PostgreSQL/pgvector).
The deterministic **offline providers stay the defaults**: no paid API key is needed to start.
This is a local/reference setup: it is not a production deployment guide (see
[limits](#limits-and-honest-caveats)).

## Quick start

```bash
export RAG_PG_PASSWORD="$(openssl rand -hex 16)"       # hex only: it is embedded in a DSN
export RAG_API_AUTH_TOKEN="$(openssl rand -hex 24)"
docker compose up -d --build --wait                    # postgres -> migrate (one-shot) -> app
curl -s http://127.0.0.1:8000/ready                    # {"status":"ready"}

T="Authorization: Bearer $RAG_API_AUTH_TOKEN"
curl -s -H "$T" -F file=@examples/sample_docs/report.pdf http://127.0.0.1:8000/api/v1/documents
curl -s -H "$T" -H 'content-type: application/json' http://127.0.0.1:8000/api/v1/query \
     -d '{"question":"which page covers citations"}'

docker compose down            # stops everything, KEEPS the database volume
docker compose down -v         # also deletes the data volume
```

- Both variables are **required** (`${VAR:?}`); Compose refuses to start without them, and every
  Compose command (including `down`) needs them to be set. For `down`/`logs` any placeholder value
  works: `RAG_PG_PASSWORD=x RAG_API_AUTH_TOKEN=x docker compose down`.
- If host port 8000 is taken, set `RAG_API_PORT=18080`.
- The database password is fixed **inside the volume** when it is first created. Generating a
  new `RAG_PG_PASSWORD` for an existing volume makes the migration fail with "database is
  unavailable"; either reuse the old value or `down -v` to start fresh.
- Optional: `RAG_API_ENABLE_DOCS=true` exposes `/docs`; `RAG_IMAGE_EXTRAS="api postgres pdf docx
  openai anthropic"` builds an image with the provider SDKs (live providers additionally need
  `RAG_ALLOW_NETWORK=true` and a key, which this repository's tests never use).

## Architecture

```mermaid
flowchart LR
    host([Host: curl / browser]) -->|127.0.0.1:8000 only| app
    subgraph backend["backend network (internal: no route to the outside)"]
        app["app: rag-pipeline-api<br/>non-root, read-only"]
        migrate["migrate: one-shot<br/>rag-pipeline-db migrate"]
        pg[("postgres: pgvector pg16<br/>volume rag_document_pipeline_pgdata")]
    end
    migrate -->|"1. after postgres is healthy"| pg
    app -->|"2. after migrate exits 0"| pg
```

The app is also attached to a second, ordinary `frontend` network, which is what lets Docker
publish its port on the host loopback; PostgreSQL and the migrator are on the internal network only.

Start-up order is enforced by health checks and `depends_on` conditions:
`postgres` (healthy) → `migrate` (exits 0) → `app` (healthy via `/ready`).
**Migrations are an explicit step**: the app never migrates implicitly and refuses to start on an
unmigrated database. Re-running `migrate` is safe.

## The image

| Property | Value |
| --- | --- |
| Base | `python:3.12-slim-trixie` pinned by multi-architecture **index digest** (linux/amd64, linux/arm64), plus the `uv` image pinned by digest |
| Build | stage 1 installs exactly `uv.lock` (`uv sync --locked --no-dev --no-editable`) into `/opt/venv`; stage 2 copies only that venv |
| Contents | runtime dependencies for extras `api postgres pdf docx` (default; override with `--build-arg EXTRAS=…`); no `uv`, compiler, tests, sources, caches, `pip`, `setuptools` or `wheel` |
| User | `rag`, uid/gid 10001, no shell, no home directory |
| Size | about 290 MB (286 MB measured, arm64) |
| Health check | `GET /ready` (store reachable and workers alive) |
| Shutdown | `STOPSIGNAL SIGTERM`; uvicorn drains for up to `RAG_API_SHUTDOWN_GRACE_SECONDS` |
| Build context | `.dockerignore` denies everything except `pyproject.toml`, `uv.lock`, `README.md` and `src/` |
| Credentials | none at build time; secrets come from the environment at run time |

Refresh the pinned digests deliberately (`docker buildx imagetools inspect python:3.12-slim-trixie`)
or let Dependabot propose them. A digest guarantees *which* bytes you get, not that they are free of
vulnerabilities.

## Runtime hardening (Compose)

| Control | app | migrate | postgres |
| --- | --- | --- | --- |
| Non-root | uid 10001 | uid 10001 | postgres user (entrypoint drops from root) |
| Read-only root filesystem | yes | yes | yes |
| Writable storage | `/tmp` tmpfs 128 MB (uid 10001, mode 0700): upload staging | tmpfs 16 MB | tmpfs `/tmp`, `/run/postgresql`; data volume |
| Capabilities | all dropped | all dropped | all dropped except CHOWN, DAC_OVERRIDE, FOWNER, SETGID, SETUID |
| `no-new-privileges` | yes | yes | yes |
| Limits | 1 CPU, 768 MB, 128 pids | 0.5 CPU, 256 MB, 64 pids | 1.5 CPU, 1 GB, 200 pids |
| Network | frontend + internal backend | internal backend | internal backend only |
| Published ports | `127.0.0.1:${RAG_API_PORT:-8000}` | none | **none** |
| Init process | yes (`init: true`) | n/a | n/a |

The database has no published port and sits on an `internal` network with no route to the outside.

## Verification

`scripts/docker_verify.py` builds the image, starts an isolated Compose project (`-p
rag-document-pipeline`, random secrets, free loopback port), runs the checks and always removes the
project and its volume. It touches nothing else on the machine. Checks (all passed on 2026-12-23,
linux/arm64):

- compose up with health gates; database healthy; migration applied by the `migrate` service;
- `/health`, `/ready`, 401 without a token, authenticated `/metrics`;
- ingestion of the PDF, DOCX, Markdown and text samples; lexical, vector and hybrid search;
- a simulated RAG answer with a validated citation carrying the PDF page; the insufficient-evidence
  outcome with no generation call;
- a revision replacing the previous one; deletion (204, then 404);
- uid 10001, read-only root, `touch` outside the tmpfs fails, tmpfs writable, all capabilities
  dropped, `no-new-privileges`, CPU/memory limits, API on loopback only, PostgreSQL port not
  published;
- no temporary files after ingestion; no secret value in container logs, `/metrics` or the image
  history/metadata; no build tools or sources in the image;
- documents survive `restart` of the app and a full `down`/`up` on the same volume, and queries still
  work afterwards;
- graceful shutdown: `docker compose stop app` completed in about 0.4 s.

`python scripts/docker_verify.py --amd64-smoke` builds the **linux/amd64** image and runs the app
(in-memory store, so PostgreSQL is not part of this check) under emulation on the arm64 host: image
platform, readiness, non-root, ingestion, validated citations, abstention, and removal of the
staging area at shutdown all passed. The full amd64 stack, including an amd64 PostgreSQL, was **not**
run. CI runs the full-stack script on an amd64 GitHub runner (`docker-verify` job); until it has
actually run there, treat that as unverified.

## Vulnerability scan

Trivy 0.77.0 (run from its container image, pinned by digest, against `docker save` output; no
Docker socket was mounted) scanned the final image on 2026-12-23:

| Layer | Result |
| --- | --- |
| Python packages | **0** findings (the base image's `pip` was removed; it had 6 advisories) |
| Debian 13.8 OS packages | 113 unique CVEs (16 high, 42 medium, 35 low, 20 unknown) in packages of the base image (glibc, util-linux, sqlite, ncurses, systemd libraries, perl-base, ...), **none with a fixed version available** at scan time |

What that means: nothing was fixable by rebuilding or upgrading on the day of the scan, and these are
a point-in-time snapshot of a moving database. They are the usual footprint of a general-purpose
Debian base. The runtime mitigations above (non-root, read-only, no capabilities, no published
database port, no shell for the service user) limit what such a flaw could be used for; they do not
remove it. A smaller base (for example a distroless image) would shrink the surface and is listed
under future improvements. Rescan before any real use; CI does not scan images.

## Limits and honest caveats

- **Secrets are visible to local Docker users.** The token and DSN are passed as environment
  variables, so `docker inspect` shows them. Docker secrets or a secret manager would be better;
  the application only reads environment variables.
- **Rate limiting sees one peer.** Requests from the host reach the container through Docker's
  gateway, so all host clients share one rate-limit and lockout identity. Behind a real reverse
  proxy set `RAG_API_TRUSTED_PROXY_HOPS` to the exact number of proxies.
- **No TLS.** The API speaks plain HTTP on loopback. Terminate TLS in a proxy you control.
- **Exit code 143 on `stop`.** uvicorn drains and then re-raises SIGTERM, so a clean stop exits
  with 143. A `restart: on-failure` policy would treat that as a failure; the shipped file uses
  `restart: "no"` for that reason.
- **Single process, single tenant.** One API container per database; task state is in memory.
- **Parsing is still in-process.** The container limits blast radius; it does not make parsing
  hostile files safe ([ingestion.md](ingestion.md#security-model)).
- **Docker Desktop on macOS/Windows** runs containers in a VM; the "loopback only" property then
  refers to the host's loopback. `docker/compose.pgvector.yaml` remains the database-only
  development file used by the test suite.
