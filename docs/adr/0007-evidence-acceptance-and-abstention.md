# 0007. Evidence acceptance and abstention

**Status:** Accepted

## Context
Retrieval always returns something, even for unrelated questions, and a model given weak evidence
will still answer. Cosine, BM25 and RRF scores are not comparable, so one global threshold is wrong.

## Decision
- A deterministic **evidence policy** judges each retrieved chunk with a rule per score kind: cosine
  threshold (plus term overlap for lexical embeddings), BM25/`ts_rank` by term coverage and
  *relative* score, RRF by its components, rerank by its own threshold. A keyword-list guard rejects
  stop-word-free chunks.
- **No generation call is made** when evidence is rejected. Outcomes are explicit and distinct:
  `no_results`, `insufficient_evidence`, `context_budget_exhausted`, `model_declined`,
  `generation_rejected`, `provider_failure`, `answered`.
- Citation validation is **structural** (identity, span, page, section against supplied evidence). The
  answer model carries `citation_check="structural"` and `entailment_verified=false` as constants.
- Defaults were fixed before the evaluation cases were written and are reported honestly with their
  failures.

## Consequences
+ Cheap, explainable refusals; no cost or injection exposure for rejected evidence.
− It is a filter, not a truth detector: it accepts on-topic non-answers and stop-word-padded decoys,
  refuses most paraphrases under lexical embeddings, and the semantic-embedding thresholds are
  uncalibrated (see [evaluation.md](../evaluation.md)).
− Structural validity does not prevent hallucination or prompt injection.

## Alternatives considered
One global score threshold (wrong across kinds); an LLM judge (cost, nondeterminism, itself
injectable); an NLI entailment model (a dependency and a calibration task not undertaken here).
