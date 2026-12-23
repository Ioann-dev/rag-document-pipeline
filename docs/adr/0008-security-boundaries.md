# 0008. Security boundaries

**Status:** Accepted

## Context
The service parses hostile files, feeds untrusted text to models, and exposes an HTTP API. It is a
single-tenant reference application, and the claims it can honestly make are limited.

## Decision
- **Clients supply content and questions only**: no server paths, provider choice, credentials,
  connection strings or prompts. Request models forbid unknown fields.
- **One bearer token**, verified in constant time; refuse to start without one. Loopback by default;
  non-loopback needs an explicit opt-in. Forwarded headers are ignored unless a trusted proxy count
  is configured.
- **Bounded everything**: body and upload size (declared and streamed), response size, queue,
  workers, concurrency, in-flight requests, per-peer rate, authentication-failure lockout, deadlines.
- Documents are untrusted: uploads are staged as private temp files with sanitised names and always
  removed; the ingestion loader, signature checks and parser limits apply. Retrieved text reaches the
  model only as nonce-delimited data under a fixed system prompt.
- Errors and logs carry codes and route templates, never content, secrets or absolute paths.

## Consequences
+ Each control has a named test; the residual risks are listed in [threat-model.md](../threat-model.md).
− Single tenant; no TLS; per-process, per-address limits; **in-process parsers are not a sandbox**;
  prompt injection is mitigated, not solved.

## Alternatives considered
OAuth/JWT and multi-tenancy (out of scope for a reference app, and a larger attack surface to get
right); sandboxed parsing in a separate process (the right production answer, not built here).
