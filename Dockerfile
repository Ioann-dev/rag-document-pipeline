# Multi-stage image for the rag-document-pipeline reference API.
#
#   docker build -t rag-document-pipeline:local .
#   docker build --build-arg EXTRAS="api postgres pdf docx openai anthropic" -t rag-document-pipeline:providers .
#
# Base images are pinned by multi-architecture index digest (linux/amd64 and linux/arm64).
# Refresh them deliberately:  docker buildx imagetools inspect python:3.12-slim-trixie
# Dependabot (docker ecosystem) proposes updates. No credentials are read or written at build
# time; configuration is supplied at run time through RAG_* environment variables.

ARG PYTHON_IMAGE=python:3.12-slim-trixie@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027

FROM ${UV_IMAGE} AS uv

# ---- build stage: resolve and install exactly what uv.lock says -------------------------
FROM ${PYTHON_IMAGE} AS builder
# Optional dependency groups installed into the image. The default needs no provider SDKs and
# no API keys: offline providers remain the defaults. Add "openai anthropic" to enable them.
ARG EXTRAS="api postgres pdf docx"
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /build
# Dependencies first (cached until the lock file changes) ...
COPY pyproject.toml uv.lock README.md ./
RUN set -eu; extras=""; for e in ${EXTRAS}; do extras="${extras} --extra ${e}"; done; \
    uv sync --locked --no-dev --no-install-project ${extras}
# ... then the project itself, installed as a regular (non-editable) wheel.
COPY src ./src
RUN set -eu; extras=""; for e in ${EXTRAS}; do extras="${extras} --extra ${e}"; done; \
    uv sync --locked --no-dev --no-editable ${extras}

# ---- runtime stage: only the virtual environment, as an unprivileged user ----------------
FROM ${PYTHON_IMAGE} AS runtime
LABEL org.opencontainers.image.title="rag-document-pipeline" \
      org.opencontainers.image.description="Engineering reference RAG pipeline: FastAPI service with offline defaults" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.authors="Ioann Serediuk" \
      org.opencontainers.image.licenses="NOASSERTION"
RUN groupadd --system --gid 10001 rag \
 && useradd --system --uid 10001 --gid rag --no-create-home --home-dir /nonexistent \
        --shell /usr/sbin/nologin rag
# The application needs no package manager at run time: remove the base image's pip and friends
# (smaller attack surface; also removes pip advisories that apply only to the base image).
RUN python -m pip uninstall -y pip setuptools wheel >/dev/null 2>&1 || true \
 && rm -f /usr/local/bin/pip /usr/local/bin/pip3 /usr/local/bin/pip3.12 /usr/local/bin/wheel
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=random \
    RAG_API_HOST=0.0.0.0 \
    RAG_API_PORT=8000 \
    RAG_API_ALLOW_NON_LOOPBACK=true \
    TMPDIR=/tmp
# Uploads are staged under $TMPDIR; with a read-only root filesystem mount a tmpfs there.
USER 10001:10001
WORKDIR /tmp
EXPOSE 8000
# /ready checks the store and the worker pool (no authentication, returns only a status word).
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import sys,urllib.request as u; sys.exit(0 if u.urlopen('http://127.0.0.1:8000/ready', timeout=4).status == 200 else 1)"]
# uvicorn handles SIGTERM with a graceful shutdown (bounded by RAG_API_SHUTDOWN_GRACE_SECONDS).
STOPSIGNAL SIGTERM
ENTRYPOINT ["rag-pipeline-api"]
