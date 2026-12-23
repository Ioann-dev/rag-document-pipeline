# 0010. Container architecture

**Status:** Accepted

## Context
A reviewer should be able to run the whole system with one command, safely, without keys or cost,
and the container must not weaken the security posture.

## Decision
- A **multi-stage Dockerfile**: base images pinned by index digest; dependencies installed from
  `uv.lock` into a venv that alone is copied to the runtime stage; non-root user (uid 10001); no
  build tools, `pip` or sources; a health check; SIGTERM graceful stop; deny-by-default
  `.dockerignore`. Provider SDKs are optional build arguments.
- **Compose**: PostgreSQL (digest-pinned) on an `internal` network with **no published port**; an
  explicit one-shot `migrate` service gating the app; the API published on `127.0.0.1` only; read-only
  root filesystems with explicit tmpfs; all capabilities dropped (PostgreSQL keeps five);
  `no-new-privileges`; CPU, memory and pid limits; secrets required from the environment; a named
  volume for data; offline providers as defaults.
- `scripts/docker_verify.py` checks all of this against the real stack, and a CI job runs it.

## Consequences
+ One command starts a hardened, persistent stack; the same script verifies it locally and in CI.
− Secrets are environment variables (visible to `docker inspect`); no TLS; Docker Desktop NATs
  clients into one rate-limit peer; the Debian base carries unfixed OS CVEs (see
  [docker.md](../docker.md)); exit code 143 on stop; amd64 was verified only as an emulated app smoke
  test locally.

## Alternatives considered
Distroless/Chainguard bases (smaller surface, harder debugging, a candidate improvement); implicit
migrations on start-up (races with multiple replicas, hides failures); Docker secrets (needs file
support in the settings loader).
