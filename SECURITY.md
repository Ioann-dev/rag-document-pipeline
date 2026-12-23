# Security policy

`rag-document-pipeline` is an engineering reference project. It is **not** a hardened product, it
has had no third-party security review, and it makes no claim of being secure against a
determined attacker. See [docs/threat-model.md](docs/threat-model.md) for what is and is not
defended.

## Supported versions

Only the latest commit on the default branch is supported. There are no released versions yet.

## Reporting a vulnerability

Please **do not open a public issue** for a suspected vulnerability.

1. Use GitHub's private vulnerability reporting: on the repository page open **Security →
   Report a vulnerability**. This works once the repository is hosted on GitHub with private
   vulnerability reporting enabled by its owner.
2. If that option is not available, contact the repository owner through the contact method on
   their GitHub profile and ask for a private channel *before* sending details.

Please include: the affected commit or file, a minimal reproduction using **synthetic** data, the
impact you believe it has, and any suggested fix. Do not send real documents, credentials or
personal data.

No response-time commitment is made; this is a personal reference project. Reports will be
acknowledged on a best-effort basis and credited if you wish.

## Scope

In scope: the ingestion, retrieval, generation orchestration and HTTP API code in this
repository, the CI workflows, and the documented deployment defaults.

Out of scope: vulnerabilities in third-party dependencies (report them upstream; `pip-audit`
runs in CI against the lock file), the behaviour of third-party LLM providers, denial of service
that requires an authenticated client to exceed documented limits, and the known limitations
below.

## Known limitations (by design of a reference project)

- **Single tenant.** One shared index and one static bearer token; no users, roles, quotas or
  per-tenant isolation. Do not expose it to the internet.
- **No TLS** in the application. Terminate TLS at a reverse proxy you control.
- **Prompt injection and hallucination are mitigated, not prevented.** Citation validation is
  structural; nothing verifies that an answer is true or that a cited passage supports it.
- **Parsers run in-process.** Resource limits and cooperative timeouts are not a sandbox: a
  hostile PDF or DOCX can still exploit a parser bug or exhaust memory. Ingest untrusted files in
  an isolated, resource-limited container.
- **Evidence gating is heuristic.** It rejects unrelated and vague questions but accepts on-topic
  non-answers and stop-word-padded keyword decoys (measured in [docs/evaluation.md](docs/evaluation.md)).
- **Live OpenAI and Anthropic adapters have never been exercised against the real services**; they
  are tested against mocked HTTP transports only.
- **GitHub-hosted CI has not been executed yet.** The workflows are validated with `actionlint`
  and their commands were run locally.

## Secure configuration checklist

- Generate the token with `openssl rand -hex 24`; never commit it. Rotate by restarting.
- Keep `RAG_API_HOST=127.0.0.1`. Set `RAG_API_ALLOW_NON_LOOPBACK=true` only behind a TLS-terminating
  proxy and a network policy; then set `RAG_API_TRUSTED_PROXY_HOPS` to the exact proxy count.
- Leave `RAG_API_ENABLE_DOCS=false` outside development.
- Provide provider keys and the database DSN through the environment, never through the API.
- Live providers require `RAG_ALLOW_NETWORK=true` **and** a key; both are explicit opt-ins.
