# Performance (Phase 5)

Reproducible local benchmarks for the **offline** parts of the system. They say how expensive the
pipeline stages and the HTTP layer are on one machine. They do **not** measure real LLM or
embedding-API latency (the generator is simulated and embeddings are lexical hashes), accuracy, or
production load.

```bash
uv run python benchmarks/run_benchmarks.py --scale small  --out-dir bench-out    # about 3 s
uv run python benchmarks/run_benchmarks.py --scale medium --out-dir bench-out    # about 50 s
RAG_BENCH_POSTGRES_DSN=postgresql://… uv run python benchmarks/run_benchmarks.py --scale medium
```

Outputs `report.json` (sorted keys; environment, dataset sizes and all statistics) and
`report.md`. Data is generated from a fixed seed (`20260101`); only timings vary between runs.
The PostgreSQL section needs a database with the schema migrated (`rag-pipeline-db migrate`) and
removes the rows it created. The GitHub Actions `Benchmarks` workflow is **manual only**
(`workflow_dispatch`) and uploads the reports as an artifact.

**No timing threshold exists anywhere** (CI or tests): shared runners are noisy and a threshold
would produce flaky failures or false comfort. Compare runs only on the same machine.

## What is measured

| Benchmark | How |
| --- | --- |
| Normalisation, chunking | median / p95 over repeated passes of the whole corpus; MB/s and chunks/s |
| Batched embeddings | 512 chunk texts in provider-sized batches of 64 |
| Lexical / vector / hybrid retrieval | per-query latency over fixed queries, top-5, per store |
| End-to-end simulated RAG | retrieval, evidence policy, context budget, extractive generation, citation validation |
| Concurrent API requests | in-process ASGI queries at concurrency 1, 8, 32 |
| Queue saturation | a burst of 30 uploads against 1 worker and 4 queue slots |
| Resource cleanup | staging directory removed at shutdown; leftover temp files; open file descriptors before/after |

Half of the queries quote real sentences (answerable), half are random words (mostly refused), so
the outcome counts are reported next to latencies: refusals skip generation and are cheaper.

## Reference results

Darwin arm64 (Apple Silicon), 12 CPUs, 16 GiB, Python 3.12.16, 200 documents × ~12 KB (2.5 MB,
6,632 chunks), 200 queries, PostgreSQL 16 + pgvector in a local container on loopback.

**Stages**

| stage | median ms | p95 ms | throughput |
| --- | --- | --- | --- |
| normalise (whole corpus) | 60.0 | 64.5 | 41.6 MB/s |
| chunk (whole corpus) | 30.0 | 30.5 | 221,000 chunks/s |
| embed 512 texts | 11.2 | 11.8 | 45,700 texts/s |

**Retrieval (per query, top-5)**

| operation | in-memory median / p95 ms | PostgreSQL median / p95 ms |
| --- | --- | --- |
| lexical | 5.9 / 10.5 | 12.2 / 22.1 |
| vector | 30.9 / 56.5 | 11.8 / 14.5 |
| hybrid | 38.4 / 64.8 | 13.9 / 16.8 |
| end-to-end simulated RAG | 39.3 / 65.7 | 16.2 / 22.8 |

Ingest: in-memory 6,632 chunks in 0.35 s (19,000 chunks/s); PostgreSQL 2.2 s (3,000 chunks/s,
including transactions and index maintenance).

**HTTP API (in-process ASGI, 10 documents indexed, 400 queries per level)**

| load | median ms | p95 ms | requests/s | outcomes |
| --- | --- | --- | --- | --- |
| concurrency 1 | 2.7 | 2.9 | 364 | 260 answered, 140 insufficient evidence |
| concurrency 8 | 2.7 | 2.8 | 367 | same |
| concurrency 32 | 2.7 | 2.8 | 368 | same |

Queue saturation: 30 uploads → 5 accepted (1 running + 4 queued), 25 rejected with 503;
0 leftover temp files; staging directory removed at shutdown; open file descriptors 7 → 7.

## Interpretation (and what not to conclude)

- The in-memory **vector** search is an O(n) pure-Python scan, so it is slower than PostgreSQL's
  exact pgvector scan at 6,600 chunks, and its cost grows linearly; PostgreSQL's advantage here
  is not a statement about ANN indexes (none are used; search is exact).
- PostgreSQL **lexical** (full-text) is slower than the in-memory BM25 at this size; the extra
  cost is plausibly the protocol round trip and `ts_rank` computation (not profiled here).
- Throughput does not rise with concurrency because the application is one asyncio process and
  the work is CPU-bound Python; the levels measure scheduling overhead, not scale-out.
- Real deployments add provider latency (hundreds of milliseconds to seconds) that dwarfs every
  number above. Nothing here predicts it.
- The queue-saturation figures show the **shedding behaviour** (bounded memory, retryable 503),
  not a performance target.

## Practical sizing

Measured on the machine above: `small` takes about 3 s and peaks at about 150 MB resident;
`medium` takes about 50 s and peaks at about 220 MB (both without the PostgreSQL section).
There is no `large` scale on purpose.
