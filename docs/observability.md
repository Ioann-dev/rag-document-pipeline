# Observability (Phase 5)

A bounded metrics registry (no external dependency) with Prometheus text exposition, and
structured JSON logging with a defensive redaction filter. Nothing here ever records document
content, questions, prompts, credentials, raw provider responses or sensitive paths.

## Endpoint

`GET /metrics` returns Prometheus text format 0.0.4 and **requires the bearer token**
(`Cache-Control: no-store`). Disable it with `RAG_API_METRICS_ENABLED=false` (then it is a 404).

```yaml
# prometheus.yml (example)
scrape_configs:
  - job_name: rag-pipeline
    authorization: { type: Bearer, credentials_file: /run/secrets/rag_token }
    static_configs: [{ targets: ["127.0.0.1:8000"] }]
```

## Metrics

| Metric | Type | Labels (closed vocabularies) | Meaning |
| --- | --- | --- | --- |
| `rag_http_requests_total` | counter | method, route (template), status_class | requests handled |
| `rag_http_request_duration_seconds` | histogram | route | latency per route template |
| `rag_http_requests_in_flight` | gauge | | requests being handled |
| `rag_http_rejected_total` | counter | reason: rate_limited, auth_lockout, busy, overloaded, too_large, queue_full | admission-control refusals |
| `rag_ingestion_documents_total` | counter | disposition: indexed, updated, unchanged, failed | ingestion results |
| `rag_ingestion_duration_seconds` | histogram | disposition | per-document ingestion time |
| `rag_parse_failures_total` | counter | media_type, error_code | failures before indexing |
| `rag_embedding_requests_total` | counter | provider, outcome | embedding calls |
| `rag_embedding_texts_total` | counter | provider | texts embedded |
| `rag_embedding_duration_seconds` | histogram | provider | embedding call time |
| `rag_embedding_retries_total` | counter | provider | retries performed |
| `rag_retrieval_duration_seconds` | histogram | mode | retrieval + evidence policy |
| `rag_retrieved_chunks` / `rag_accepted_chunks` | histogram | mode | chunks retrieved / accepted per request |
| `rag_generation_requests_total` | counter | provider, outcome (`ok` or an error code) | generation calls and failures |
| `rag_generation_duration_seconds` | histogram | provider | generation call time |
| `rag_generation_retries_total` | counter | provider | retries performed |
| `rag_tokens_total` | counter | provider, direction, **source** | see below |
| `rag_answers_total` | counter | outcome (the seven termination reasons) | answers and abstentions |
| `rag_ingest_queue_depth` / `rag_ingest_tasks_active` | gauge | | sampled at scrape time |
| `rag_db_operation_failures_total` | counter | kind: unavailable, timeout, conflict, rejected_data, other | storage failures |
| `rag_metrics_dropped_series_total` | counter | | series refused by the cardinality cap |

### Estimated versus provider-reported tokens

`rag_tokens_total` has a `source` label that is never mixed:

- `source="provider_reported"`: the provider's own usage counters (input and output). The
  simulated extractive provider reports none, so this series is **absent** unless a live provider
  is used; the system does not invent provider usage.
- `source="estimated"`: our `ceil(characters / 4)` heuristic for the **context sent**
  (input only). It is a budgeting estimate, not a count from any tokenizer or bill.

## Cardinality and safety design

- Every label has a **closed vocabulary**; any other value is recorded as `other`. Route labels
  are route *templates* (`/api/v1/documents/{document_id}`), so document ids, task ids, file
  names, URIs and questions cannot become label values. 400 hostile requests produce at most a
  handful of series (tested).
- Each metric has a hard **series cap** (default 200); extra series are dropped and counted.
- Histograms use fixed buckets; non-finite and negative observations are ignored.
- Telemetry code receives numbers and enum values only, never text; tests scrape `/metrics` after
  traffic containing secret markers and assert none appears.

## Logging

`rag-pipeline-api` installs a JSON handler (`RAG_API_LOG_JSON=true`) on the `rag_pipeline` logger:

```json
{"ts":"2026-12-22T10:00:00.123+00:00","level":"INFO","logger":"rag_pipeline.api","message":"request","request_id":"5f0c…","route":"/api/v1/query","status":200,"duration_ms":6}
```

- Fields are allow-listed (`request_id`, `route`, `status`, `duration_ms`); exceptions are logged
  as a **type name only**, never message or traceback.
- A `RedactingFilter` masks bearer tokens, `sk-…` style keys, `api_key=`/`token=`/`password=`
  pairs, PostgreSQL DSN passwords and absolute filesystem paths if they ever reach a record. It is
  a second line of defence; the code does not log such values in the first place.

## Not included

No distributed tracing, no exemplars, no push gateway, no per-document or per-user metrics (they
would be unbounded), and no alerting rules. Metrics live in process memory and reset on restart;
run one process per database.
