# 0004. Hybrid retrieval and reciprocal rank fusion

**Status:** Accepted

## Context
Vector similarity finds paraphrases; lexical search finds exact terms and identifiers. Their scores
(cosine, BM25 or `ts_rank`) are on unrelated scales, and raw scores must not be compared.

## Decision
Run vector and lexical retrieval separately and fuse **ranks** with weighted reciprocal rank fusion:
`score = sum(weight / (k + rank))`, `k = 60`. Results keep per-member component scores so a fused
result is explainable. A heuristic lexical-overlap reranker and duplicate-aware collapsing are
optional stages; user limits (top-k, query length) are enforced only at the outermost layer.
Score kinds (`cosine`, `lexical`, `rrf`, `rerank`) are explicit and never compared across kinds.

## Consequences
+ No score normalisation, no calibration data needed; works the same in memory and PostgreSQL.
+ Each result can say why it ranked where it did.
− RRF discards score magnitude, so it cannot express "no good match"; that job belongs to the
  evidence policy ([0007](0007-evidence-acceptance-and-abstention.md)).
− With the offline lexical hashing embedder, "vector" search is word overlap, not semantics. On the
  synthetic corpus hybrid helped at deeper cutoffs (Hit@3 0.944 vs 0.889) while BM25 alone was best at
  rank 1 ([retrieval.md](../retrieval.md)); with 18 queries one query is 5-6 points, and none of this
  says how a real semantic embedder would behave (the OpenAI embedder was only tested through a mocked
  transport).

## Alternatives considered
Score interpolation (needs normalisation and tuning); a learned reranker (needs a model and data).
