# Threat model and security controls

A deliberately modest threat model for a single-tenant reference application. It lists what is
defended, how that is tested, and what is **not** defended. It is a description of intent and
current behaviour, not a certification.

## Assets

| Asset | Why it matters |
| --- | --- |
| Indexed document content | may be confidential; the API can return it |
| API token and provider keys | grant access / cost money |
| Database credentials | direct access to all content |
| Availability of the service | bounded resources on one machine |
| Integrity of answers and citations | users act on them |

## Trust boundaries and data flow

```mermaid
flowchart LR
    subgraph untrusted["Untrusted"]
        U[API client / network peer]
        D[Document bytes + names + metadata]
        R[Retrieved passages]
        M[Model output]
    end
    subgraph edge["Edge (ASGI middleware)"]
        A1[in-flight cap, per-peer rate limit]
        A2[body and upload size limits]
        A3[bearer auth + failure lockout]
    end
    subgraph core["Trusted application code"]
        UP[Upload staging: sanitised name, 0600 temp file]
        ING[Ingestion: loader, signature check, parser limits]
        POL[Evidence policy + context budget]
        PR[Prompt builder: fixed instructions, nonce-delimited data]
        VAL[Strict output schema + citation validator]
        OBS[Metrics + redacting logs]
    end
    subgraph infra["Operator-controlled infrastructure"]
        DB[(PostgreSQL / memory store)]
        LLM[[LLM / embedding provider]]
    end
    U --> A1 --> A2 --> A3
    A3 --> UP --> ING --> DB
    A3 --> POL
    DB --> R --> POL --> PR --> LLM
    D --> UP
    LLM --> M --> VAL --> A3
    core -.-> OBS
```

Crossings that matter: *client → edge* (everything the client sends is hostile), *document →
parser* (hostile bytes inside the process), *retrieved text → model* (hostile instructions inside
data), *model → client* (hostile or wrong output), *application → provider/database*
(credentials, outbound requests).

## Security assumptions

- The host, Python runtime and dependencies are not compromised.
- The operator keeps the server on loopback or behind a TLS proxy and a network policy.
- There is one trusted user population sharing one index (single tenant).
- The operator reviews documents before indexing them, or ingests in an isolated container.
- Provider SDKs and the providers themselves behave as documented.

## Threats and controls

| # | Threat | Controls | Residual risk | Evidence |
| --- | --- | --- | --- | --- |
| T1 | Unauthenticated access | bearer on every `/api/v1` route and `/metrics`; constant-time SHA-256-digest compare; startup refuses a weak/absent token | single shared token; no rotation, scopes | `TestAuthentication`, `TestUnauthorizedRequests` (every route x method) |
| T2 | Credential guessing | per-peer failure lockout (default 5 in 300 s → 300 s); lockout checked before the token is evaluated | an attacker behind a shared NAT can lock out peers sharing that address | `TestAuthenticationLockout` |
| T3 | Request flooding | per-peer token bucket (429), global in-flight cap (503), bounded queue/workers/query concurrency, request and upload byte limits enforced via `Content-Length` and while streaming | distributed floods; limits are in-process and per-process | `TestRateLimiting`, `TestMiddlewareLimits`, `TestResourceExhaustion` |
| T4 | Spoofed client address (`X-Forwarded-For`) | header ignored unless `API_TRUSTED_PROXY_HOPS > 0`; then the address appended by the proxy (counted from the right) is used; invalid values ignored | wrong hop count behind a proxy lets clients choose their identity | `test_a_forged_forwarded_header…`, `TestPeerIdentity` |
| T5 | Path traversal / unsafe names | uploads are content, not paths; basename sanitised to `[A-Za-z0-9._-]`, hidden/unsupported refused; private `0600` random temp file; ingestion-loader root-confinement | filename collisions replace a previous revision of the same name (by design) | `test_hostile_file_names…`, `test_control_characters…` |
| T6 | Oversized or decompression-bomb uploads | size caps; parser limits (pages, entries, expansion ratio, timeouts); temp files always removed | in-process parsers are **not a sandbox** (see below) | `test_oversized_upload…`, `test_a_decompression_bomb…` |
| T7 | Malicious document: parser exploit | bounded parsing, signature/extension agreement, cooperative timeouts | a parser CVE or CPU-bound parse can still hurt the process; run ingestion isolated | ingestion tests; documented limitation |
| T8 | Prompt injection via documents | fixed system prompt; retrieved text only in the user message inside per-request nonce delimiters; delimiter look-alikes neutralised; metadata flattened; no tools/actions exposed to the model; clients cannot supply prompts | **not solved**: a model may still follow injected text; a model that obeys while citing a real source passes validation | `TestPromptInjection`; `test_limitation_a_model_that_obeys…` |
| T9 | Fabricated or tampered citations | citations must match supplied evidence by chunk id, document id, URI, canonical span, page, section and excerpt; invalid ⇒ answer withheld (502) | structural only: no entailment check; a *real* passage can be cited for a false claim | `TestFabricatedCitations` |
| T10 | Cross-document contamination | filters applied before ranking; answers cite only the supplied contexts; deleted documents unretrievable | one shared index: any authorised client can search all documents | `TestCrossDocumentContamination` |
| T11 | Malformed / hostile provider output | strict JSON schema (unknown fields rejected), citation range checks, refusal/truncation handled, fixed error messages, raw responses never logged or returned | a well-formed but wrong answer is accepted | `TestMalformedProviderResponses` |
| T12 | SQL injection | all user values are bound parameters; interpolated fragments are constants/indices; filter values length- and control-character-validated | none known; bandit `B608` is suppressed on exactly two audited lines | PG hostile-filter test, `test_sql_looking_filter_values_are_plain_data` |
| T13 | Secret leakage | `SecretStr`; fixed error messages; redacting log filter; metrics hold numbers only with closed label sets; canary tests across responses, logs and metrics | secrets pasted into a *document* are indexed like any other text | `TestSecretLeakage`, `test_metrics_cover…` |
| T14 | Metrics cardinality / info leak | labels come from closed vocabularies (unknown → `other`); per-metric series cap; `/metrics` requires the token | the endpoint still reveals traffic volume to token holders | `test_label_cardinality_stays_bounded…` |
| T15 | Failed revision corrupts the index | atomic revisions; a failed ingest leaves the previous revision searchable; PostgreSQL work is transactional | in-memory store is lost on restart | `TestFailedRevisions`, PG rollback tests |
| T16 | Supply chain | lock file with exact versions; `pip-audit` on the lock; Dependabot; CI actions pinned to full commit SHAs; downloaded binaries checksum-verified; no secrets in CI | transitive compromise before an advisory exists | `.github/` |
| T17 | Cached sensitive responses | `Cache-Control: no-store` on every response including errors | intermediaries that ignore it | `test_every_protected_route_is_no_store…` |
| T18 | Unintended network egress | live providers need `RAG_ALLOW_NETWORK=true` plus a key; offline default; tests use mocked transports | none known | config tests |

## Container controls and audit notes (1.0.0)

The Docker/Compose deployment ([docker.md](docker.md)) adds: a non-root user, read-only root
filesystems with explicit tmpfs, all capabilities dropped, `no-new-privileges`, CPU/memory/pid
limits, an internal-only database network with no published database port, and an API published on
loopback only. These contain a compromised process; they do not make parsing hostile files safe.

Findings of the final audit and what was done about them:

| Finding | Action |
| --- | --- |
| 11 low-severity Bandit `B101` hits: `assert` used for invariants in `src/` (vanish under `python -O`, turning a clear error into an `AttributeError`) | all replaced by explicit checks (`required()`, typed errors, early returns); a test forbids new ones |
| 2 medium Bandit `B608` hits on SQL built from fragments | audited: only constant column lists and index-derived placeholder names are interpolated; every value is a bound parameter. Kept as two line-level `nosec B608`, covered by a hostile-filter test against real PostgreSQL |
| Gitleaks `generic-api-key` on a synthetic canary in a test | kept as a single line-level `gitleaks:allow`; the value is not a credential and exists to prove secrets never leak |
| 6 `pip` advisories in the base image | `pip`, `setuptools` and `wheel` removed from the runtime image |
| 113 unique OS CVEs in the Debian base, no fixed versions available | documented, not hidden ([docker.md](docker.md#vulnerability-scan)); candidate improvement: distroless base |
| Secrets as environment variables are visible via `docker inspect` | documented limitation |
| `/docs` and `/openapi.json`, when enabled, are unauthenticated | disabled by default; documented |
| Stale documentation and phase wording | corrected across the docs |

Reviewed with no change required: SQL parameterisation (all values bound; the one DDL statement
interpolates a validated integer), authentication boundaries (every `/api/v1` route and `/metrics`
tested for 401), proxy-header handling (ignored unless a hop count is configured), request, upload
and response limits, temporary-file cleanup (including shutdown), and secret exposure in responses,
logs and metrics (canary tests).

## Not defended (explicitly)

- A malicious **authorised** client (single shared token: all-or-nothing).
- Multi-tenant isolation, per-user authorisation, audit trails, token rotation.
- Network attackers on a plaintext connection (no TLS in the app).
- Denial of service by a determined distributed attacker.
- Compromise of the host, the database, or a dependency.
- Hallucination, misleading-but-grounded answers, and prompt injection that does not break the
  output contract.
- Exploitation of in-process document parsers.

## Verification status

- Unit, integration, API and security-regression tests run in-process and against real
  PostgreSQL; scanners were run locally (commands in CONTRIBUTING.md): `bandit`, `pip-audit`,
  `gitleaks`, `actionlint`.
- **GitHub-hosted CI, CodeQL and Dependabot have not run yet.**
- **No live OpenAI or Anthropic request has ever been made** by this repository's tests or demos.
