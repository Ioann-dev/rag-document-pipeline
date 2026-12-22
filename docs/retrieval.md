# Embeddings and retrieval (Phase 3)

How chunks become vectors, how they are retrieved, how rankings are fused, and what each score
means. Everything here runs offline by default; the OpenAI provider and PostgreSQL are opt-in.

## Embedding spaces: lexical vs semantic

```mermaid
flowchart LR
    C[Chunk text] --> P{EmbeddingProvider}
    P -->|default, offline| H["HashingEmbeddingProvider<br/>space kind: lexical_offline<br/>word overlap only"]
    P -->|opt-in, network| O["OpenAIEmbeddingProvider<br/>space kind: semantic<br/>learned model"]
    H --> V[EmbeddingVector<br/>model_id + values]
    O --> V
    V --> S[(Store bound to ONE embedding space)]
```

| | `hashing` (default) | `openai` (optional) |
| --- | --- | --- |
| Kind (`EmbeddingSpace.kind`) | `lexical_offline` | `semantic` |
| What similarity means | shared *words*; no synonyms, no meaning | learned semantic similarity |
| Needs | nothing | `openai` extra, `RAG_ALLOW_NETWORK=true`, `RAG_OPENAI_API_KEY` |
| Network | never | yes |

Every provider exposes an `EmbeddingSpace(provider, model, dimensions, kind, vector_model_id)`.
Vectors carry `vector_model_id`; stores are **bound to exactly one space**: the in-memory store
locks on first insert, PostgreSQL records it in `index_config` and adds a `CHECK
(vector_dims(embedding) = N)` constraint. Mixing spaces is refused (`invalid_input`), and
`cosine_similarity` refuses cross-model comparisons. The ingestion fingerprint contains the
embedder model and dimensions, so switching embedders re-indexes instead of silently mixing.

### OpenAI provider behaviour

Built on the official `openai` SDK (its own retries are disabled so policy is explicit):

- **Batching/concurrency**: inputs are split into batches of `embedding_batch_size`; batches run
  concurrently up to `embedding_max_concurrency`; output order always matches input order.
- **Timeouts**: SDK request timeout plus an overall per-request deadline.
- **Retries** (`embedding_max_retries`, default 3) with exponential backoff (no jitter, so tests
  are deterministic) honouring `Retry-After`, capped at 8 s: rate limits (429), timeouts,
  connection failures and 5xx are retried; 400/404/422 are not.
- **Typed errors**: `authentication` (401/403, never retried), `rate_limited`, `timeout`,
  `provider_failure`. Messages are fixed strings: they never contain the API key, request text,
  provider response bodies or SDK exception text.
- **Strict response validation**: vector count, `index` permutation (re-sorted by index),
  dimensionality, finite values, non-zero norm. Anything else is `provider_failure`.
- `text-embedding-3-*` models receive the `dimensions` parameter (server-side shortening).

The test-suite exercises the **real SDK** through a mocked HTTP transport. No request to OpenAI
has ever been made by this project's tests or demos.

## Retrieval modes

```mermaid
flowchart TB
    Q[RetrievalQuery<br/>text, top_k, min_score, document_ids, filters] --> B[BoundedRetriever<br/>user limits, outermost only]
    B --> D[DuplicateAwareRetriever<br/>optional]
    D --> R[RerankingRetriever<br/>optional]
    R --> M{mode}
    M -->|vector| V[VectorRetriever<br/>embed query + exact cosine]
    M -->|lexical| L[LexicalRetriever<br/>BM25 / ts_rank]
    M -->|hybrid| H[HybridRetriever<br/>weighted RRF]
    H --> V
    H --> L
    V --> ST[(VectorStore)]
    L --> ST
```

All filtering (document ids, metadata) happens **inside the store before ranking**, in SQL
`WHERE` clauses for PostgreSQL and the same predicate in memory. Limits (`max_query_chars`,
`max_top_k`) are enforced once, at the outermost layer, because hybrid/rerank/dedup legitimately
ask their members for larger candidate pools than the caller requested.

### Filters

`RetrievalQuery.filters` is an AND-list of `MetadataFilter(field, value)` equality tests:

| Field | Matches |
| --- | --- |
| `media_type`, `language`, `source_uri` | exact text equality |
| `tag` | membership in the document's tags |
| anything else | a document metadata attribute (`year`, `draft`, ...) |

Typing is strict in both stores: `True` never matches `1`; `2021` matches `2021.0`; a text
field compared with a non-string, or `tag` with a non-string, matches nothing.

### Score semantics

Scores of different kinds are **not comparable**. Every result states its kind
(`RetrievalResult.score_kind`).

| Kind | Produced by | Range / meaning |
| --- | --- | --- |
| `cosine` | vector search | cosine similarity in [-1, 1]; PostgreSQL computes `1 - (a <=> b)` in float32 storage |
| `lexical` | in-memory: **BM25** (k1 = 1.5, b = 0.75, corpus statistics from the whole index); PostgreSQL: **`ts_rank`** over a `simple` tsvector | positive, unbounded, store-specific; only chunks sharing at least one query term are returned |
| `rrf` | hybrid | `sum(weight / (rrf_k + rank))`; tiny positive numbers, meaningful only for ordering within one result list; maximum `sum(weights) / (rrf_k + 1)` |
| `rerank` | `LexicalOverlapReranker` | `0.8 * term_coverage + 0.2 * phrase_bonus` in [0, 1] |

`min_score` is a cosine threshold: it applies to vector retrieval (and the vector leg of
hybrid) and is ignored by text search. **Ties** break on `chunk_id` everywhere, so rankings are
deterministic (with one caveat for PostgreSQL float32 near-ties, below).

### Hybrid retrieval with Reciprocal Rank Fusion

```mermaid
sequenceDiagram
    participant C as Caller
    participant H as HybridRetriever
    participant V as vector member
    participant L as lexical member
    C->>H: query (top_k = 5)
    H->>V: same filters, top_k = min(100, 5 x multiplier)
    H->>L: same filters, same pool
    V-->>H: ranking by cosine
    L-->>H: ranking by BM25 / ts_rank
    Note over H: score(chunk) = sum over members of weight / (rrf_k + rank)<br/>missing from a member = contributes nothing
    H-->>C: top 5 by (-score, chunk_id), each with ScoreComponents
```

RRF uses ranks only, which is why cosine and BM25 can be fused without normalising their
scales. Each fused result lists its `components` (member, rank, raw score, kind) so a ranking
can always be explained. Weights are configurable (`hybrid_vector_weight`,
`hybrid_lexical_weight`); `rrf_k` defaults to 60.

### Reranking (heuristic, not machine learning)

`Reranker` is a typed protocol. The shipped `LexicalOverlapReranker` rewards the fraction of
distinct query terms present in a chunk and the presence of an adjacent query word pair. It is a
**deterministic heuristic**; there is no model, no learning, and it knows nothing about meaning.
A model-backed reranker can be added behind the same protocol later.

### Duplicate-aware retrieval

`DuplicateAwareRetriever` collapses results whose chunk text is byte-identical (same `text_hash`)
and lists the other copies in `also_found_in` (`source_uri`, `document_id`, `chunk_id`).
Nothing is removed from the index and no provenance is lost. It over-fetches so collapsing does
not shrink the result list. Exact duplicates only; no near-duplicate detection.

## Evaluation

```bash
uv run rag-pipeline-eval              # in-memory, offline
uv run rag-pipeline-eval --json       # deterministic JSON
uv run rag-pipeline-eval --store postgres   # same dataset on a real database (cleans up after itself)
```

The dataset (`rag_pipeline.evaluation.dataset`) is 12 short original documents, 36 chunks and 22
queries: 13 exact-vocabulary, 4 paraphrase, 1 multi-document, and 4 **negative controls**
with no relevant chunk. Judgments are graded (gain 1-3) and chunk-level: a retrieved chunk is
relevant if it belongs to the judged document and contains the judgment's marker phrase.

Metrics (macro-averaged over the 18 positive queries): **Hit Rate@K**, **Precision@K**,
**Recall@K** (distinct judgments found / judgments), **MRR**, **nDCG@K** (`2^gain - 1` gains,
log2 discount). Negative controls report how many queries still returned results and the top
score. Floats are rounded to 6 decimals, so identical inputs give a byte-identical report.

Results with the offline hashing embedder (256 dimensions, `min_score = 0.1`), in memory:

| Mode | Hit@1 | MRR@5 | nDCG@5 | Hit@3 | Hit@5 | Recall@5 | Neg. returned |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lexical (BM25) | 0.833 | 0.861 | 0.849 | 0.889 | 0.889 | 0.889 | 1 / 4 |
| vector (hashing) | 0.667 | 0.764 | 0.769 | 0.833 | 0.889 | 0.806 | 4 / 4 |
| hybrid (RRF) | 0.722 | 0.824 | 0.821 | 0.944 | 0.944 | 0.889 | 4 / 4 |

On the same data in PostgreSQL (`ts_rank` instead of BM25, float32 vectors): lexical Hit@1 0.722,
MRR@5 0.807; vector MRR@5 0.755; hybrid Hit@5 0.944, MRR@5 0.819.

**How to read this honestly.**

- The corpus is tiny and synthetic; differences of one query are 5-6 percentage points.
- The "vector" mode uses *lexical* hashed embeddings, so it is a noisy word-overlap method, not a
  semantic one. It does worst on paraphrases for the same reason BM25 does. **These numbers say
  nothing about how a real embedding model would perform.**
- Lexical retrieval looks best at rank 1 here because most queries share vocabulary with their
  answers; hybrid helps at deeper cutoffs. Neither conclusion transfers to real corpora.
- Negative controls: vector and hybrid always return *something* because stop-words ("what is
  the...") overlap; a deployed system needs a score threshold or a "no answer" policy.
- PostgreSQL stores float32 vectors. Exact cosine scores agree with the Python reference to
  ~1e-6, but when many scores are near-tied the order can differ; at 64 dimensions the metrics
  were identical, at 256 they differed by at most about 0.01 (pinned by tests).

## From retrieval to an answer: evidence acceptance

Retrieval always returns *something*, so Phase 4 adds a score-kind-aware acceptance step between
retrieval and generation (cosine thresholds, BM25/`ts_rank` coverage plus *relative* score, RRF
judged by its components, never one global threshold). See [generation.md](generation.md) for the
rules, the abstention evaluation (including the cases it fails) and the calibration warning.

## Limitations

- Vector search is exact (a sequential scan), O(n) per query; there is no ANN index (HNSW/IVFFlat)
  because that would make results approximate. Fine for thousands of chunks, not millions.
- Lexical search is bag-of-words: no stemming, synonyms or phrase queries (`simple` configuration).
  In-memory BM25 and PostgreSQL `ts_rank` tokenise differently and produce different orders.
- OpenAI embeddings are implemented and tested against a mocked transport only; they have not
  been exercised against the live service.
- The reranker is a heuristic. The default embedder is lexical, not semantic.
