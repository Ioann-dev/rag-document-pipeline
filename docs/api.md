# HTTP API (Phase 4)

An optional FastAPI application over the RAG pipeline. It is a **single-tenant reference
application**: one shared index, one static bearer token, no users, roles, quotas or per-tenant
isolation. It is not a multi-tenant SaaS and should not be exposed to the internet as it stands.

```bash
uv sync --extra api
export RAG_API_AUTH_TOKEN="$(openssl rand -hex 24)"      # required, >= 16 characters
uv run rag-pipeline-api                                   # 127.0.0.1:8000, docs disabled
```

## Boundaries

```mermaid
flowchart LR
    subgraph client["Remote client (untrusted)"]
        C[HTTP client]
    end
    subgraph edge["ASGI edge"]
        MW[Request context middleware<br/>request id, body limits, headers, access log]
        AU[Bearer auth<br/>constant-time]
    end
    subgraph app["Application (single tenant)"]
        UP[Upload: sanitised name,<br/>bounded private temp file]
        Q[(Bounded task queue<br/>N workers, deadlines)]
        ING[IngestionService<br/>Phase 2 loader, parsers, limits]
        SR[Search / Query handlers<br/>bounded concurrency]
        RP[RagPipeline]
    end
    subgraph infra["Operator-configured infrastructure"]
        ST[(Store: memory or PostgreSQL)]
        GEN[[Generation provider]]
    end
    C -->|HTTPS terminated elsewhere| MW --> AU
    AU --> UP --> Q --> ING --> ST
    AU --> SR --> RP --> ST
    RP --> GEN
    C -. cannot choose .-x GEN
    C -. cannot supply .-x ST
```

**What clients can do:** upload a document, list/inspect/delete indexed documents, search, ask
questions, poll tasks. **What clients cannot do:** name a server path (uploads are *content*; the
stored name is a sanitised basename), choose or configure providers and models, supply API keys
or connection strings, or send or alter prompts. Request models reject unknown fields, so these
cannot be smuggled in; the OpenAPI schema contains no such parameters.

## Endpoints

| Method and path | Auth | Purpose | Success |
| --- | --- | --- | --- |
| `GET /health` | no | liveness; `{"status":"ok"}` only | 200 |
| `GET /ready` | no | store reachable, workers alive; `{"status":"ready"}` or `not_ready` | 200 / 503 |
| `POST /api/v1/documents` | yes | multipart upload (`file`); queues ingestion | 202 `{task_id, status_url}` |
| `GET /api/v1/documents?limit&offset` | yes | paginated list, sorted by source URI | 200 |
| `GET /api/v1/documents/{document_id}` | yes | one indexed document (current revision) | 200 / 404 |
| `DELETE /api/v1/documents/{document_id}` | yes | remove the source and **all** its revisions | 204 / 404 |
| `POST /api/v1/search` | yes | ranked chunks; `mode`, `top_k`, `filters` | 200 |
| `POST /api/v1/query` | yes | RAG answer or an explicit refusal | 200 / 502 / 503 / 504 |
| `GET /api/v1/tasks/{task_id}` | yes | ingestion task state and result | 200 / 404 |
| `GET /metrics` | yes | Prometheus metrics ([observability.md](observability.md)) | 200 / 404 if disabled |

`/docs` and `/openapi.json` exist only with `RAG_API_ENABLE_DOCS=true` (or `--docs`).

### Example

```bash
T="Authorization: Bearer $RAG_API_AUTH_TOKEN"
curl -s -H "$T" -F file=@examples/sample_docs/report.pdf localhost:8000/api/v1/documents
# {"request_id":"…","task_id":"…","filename":"report.pdf","status_url":"/api/v1/tasks/…"}
curl -s -H "$T" localhost:8000/api/v1/tasks/<task_id>
curl -s -H "$T" -H 'content-type: application/json' localhost:8000/api/v1/query \
     -d '{"question":"which page covers citations"}'
```

A query response contains `status` (see [generation.md](generation.md)), `answer`, `citations`
(with `source_uri`, `document_id`, `chunk_id`, `page_start/end`, `section`, canonical
`start_char/end_char`, `excerpt`, `also_found_in`), the `evidence` shown to the model, the policy's
per-chunk `decisions`, and `generation` (`invoked`, `model_id`, **`simulated`**, `usage`).
`citation_check` is `"structural"` and `entailment_verified` is always `false`.

## Errors

Every failure has one shape, including 401, 404, 405, 413 and unexpected 500s:

```json
{"error": {"code": "invalid_request", "message": "the request is invalid",
           "request_id": "…", "retryable": false,
           "details": [{"loc": "body.top_k", "msg": "Input should be a valid integer"}]}}
```

Validation details name *where* and *why*, never the submitted value. 5xx messages are generic;
exception text, SQL and paths never reach a response. Provider failures: timeout → 504,
rate-limited/retryable → 503, other upstream (including authentication to the provider, which is
never a client 401) → 502. `busy` and `queue_full` are 503 with `Retry-After`.

## Security controls

| Concern | Control | Where tested |
| --- | --- | --- |
| Authentication | bearer token on every `/api/v1` route; SHA-256 digests compared with `hmac.compare_digest` (equal length, constant time); app refuses to start without a ≥16-char token | `TestAuthentication` |
| Network exposure | binds `127.0.0.1` by default; any non-loopback host is refused unless `RAG_API_ALLOW_NON_LOOPBACK=true`; no TLS here: terminate it at a proxy | `TestBindingRules` |
| Body size | per-route limits enforced by ASGI middleware via `Content-Length` *and* while streaming (chunked bodies); one 413 envelope | `TestBodyAndUploadLimits` |
| Uploads | stored content-only: basename sanitised (`[A-Za-z0-9._-]`), hidden/unsupported names refused, private `0600` temp file with a random name, size-capped while streaming; then the **Phase 2** loader (root confinement, signature check), parsers and limits | `TestUploadsAndTheDocumentLifecycle` |
| Temp files | removed on success, failure, cancellation and shutdown; the staging directory is deleted at shutdown | `test_shutdown_cancels…`, subprocess test |
| Queues and concurrency | fixed worker pool, bounded queue (full → 503), per-task deadline, bounded concurrent queries (excess → 503) | `TestBackgroundTasks`, concurrency tests |
| Cancellation | shutdown refuses new work, cancels queued tasks, gives running ones a grace period, then cancels; PostgreSQL work rolls back | cancellation tests (memory and real PostgreSQL) |
| Logging | only request id, method, route *template*, status and duration; never bodies, questions, file names, tokens or paths | `test_logs_carry_ids…` |
| Admission | in-flight cap, per-peer rate limit, auth-failure lockout, response cap (above) | `TestRateLimiting`, `TestAuthenticationLockout`, `TestMiddlewareLimits` |
| Responses | `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `X-Request-ID` | `test_every_response_is_hardened…` |

### Admission control (Phase 5)

Applied by the ASGI middleware before authentication, in this order:

| Control | Behaviour | Setting |
| --- | --- | --- |
| In-flight cap | more than N requests being handled → 503 `overloaded`, `Retry-After: 1` | `RAG_API_MAX_IN_FLIGHT` (64) |
| Per-peer rate limit | token bucket per peer address → 429 `rate_limited` with `Retry-After`; `/health` and `/ready` exempt; the peer table is bounded (LRU) | `RAG_API_RATE_LIMIT_PER_MINUTE` (120, 0 disables), `_BURST` (30), `_MAX_PEERS` |
| Authentication lockout | a peer that sends `RAG_API_AUTH_MAX_FAILURES` bad tokens within the window is refused with 429 `locked_out` (even for the right token) until the lockout ends; a valid token clears the count | `RAG_API_AUTH_MAX_FAILURES` (5), `_FAILURE_WINDOW_SECONDS`, `_LOCKOUT_SECONDS` |
| Response cap | a response larger than the limit is replaced by a generic 500 `response_too_large` (never truncated) | `RAG_API_MAX_RESPONSE_BYTES` (2 MiB) |

**Peer identity.** The peer is the socket address. `X-Forwarded-For` is **ignored** unless
`RAG_API_TRUSTED_PROXY_HOPS` is greater than zero; then the address appended by your proxy
(the hop-th entry from the right) is used, because everything to its left is client-controlled.
Invalid addresses are ignored. Setting hops above zero while clients can reach the app directly
lets them choose their own identity, so only do it behind a proxy that overwrites or appends the
header.

Caveats: limits are per process and in memory; clients sharing one address (NAT) share a bucket
and a lockout, so an attacker can lock out peers behind the same address; none of this stops a
distributed attack.

Request ids are accepted from clients only if they match `[A-Za-z0-9._-]{8,64}`; otherwise a UUID
is generated.

## Lifecycle

The application is built by `create_app(settings, components=None)`. A FastAPI **lifespan**
owns everything: it builds (or accepts injected) embedder, store and generator; opens the
PostgreSQL pool; **restores persisted ingestion state** (so documents survive restarts); creates
a private staging directory; starts the task workers. On shutdown it stops the workers, closes the
pool and clients it created (never injected ones) and removes the staging directory. A database
that is missing or not migrated makes startup fail cleanly with a configuration error.

## Limitations

- Single tenant, one static token: no rotation, scopes, rate limiting per client, or audit trail.
- Task state and the document catalogue live in process memory (the catalogue is rebuilt from
  PostgreSQL at start-up; with the in-memory store nothing survives a restart). Run **one** API
  process per database; there is no cross-process task queue or catalogue sync.
- `document_id` identifies a revision; deleting it removes the whole source.
- Upload size is bounded but a hostile document can still stress the in-process parsers
  (see the Phase 2 security notes: this is not a sandbox).
- No streaming responses, no CORS, no pagination cursors (offset only), no frontend.
