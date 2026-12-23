# Evaluation (Phase 5)

How the project measures itself, what the numbers mean, and what they cannot tell you.

> **Everything here is synthetic.** The corpora are tiny and hand-written, embeddings are lexical
> hashes, and the generator is a simulation that quotes retrieved text. The numbers check that the
> machinery works and expose its blind spots. They are **not** estimates of real-world quality,
> and **no semantic answer correctness is measured anywhere**.

## Three things, kept separate

| Concern | Question | Metrics |
| --- | --- | --- |
| Retrieval accuracy | Do the right chunks come back, in the right order? | Hit@K, Precision@K, Recall@K, MRR, nDCG@K (graded, chunk-level judgments; duplicates cannot inflate recall) |
| Structural grounding | Do citations point at the evidence the model was given? Is the judged evidence in the context? | citation validity, source attribution, evidence coverage, context size and budget drops |
| Answer / abstain behaviour | Does the system answer when it should and refuse when it should? | answerable handled, correct abstention, false-answer rate, false-abstention rate |

*Citation validity* is structural (identity, span, page, section match supplied evidence). It is
**not** entailment: a perfectly valid citation can support nothing. The report therefore has no
"answer correctness" field at all, and says so in its notes.

## Running it

```bash
uv run rag-pipeline-eval                                # Phase 3 retrieval comparison
uv run rag-pipeline-eval --abstention                   # Phase 4 baseline: 45 cases (preserved)
uv run rag-pipeline-eval --suite independent \
    --json-out eval.json --markdown-out eval.md --enforce   # Phase 5 suite; exit 2 on a threshold breach
uv run rag-pipeline-eval --suite independent --store postgres   # same cases on PostgreSQL
```

Reports are deterministic: no timestamps, paths, passages or answers; the dataset is identified
by a SHA-256 over its canonical JSON (`suite_sha256`) and a version. Two runs produce
byte-identical JSON (tested).

## Datasets

| Suite | Version | Corpus | Cases | Purpose |
| --- | --- | --- | --- | --- |
| `default` (Phase 3) | n/a | 12 documents | 21 positive + 4 negative controls | retrieval modes |
| `abstention` (Phase 4, **unchanged**) | n/a | the above + 1 decoy | 45 | answer-vs-abstain baseline |
| `independent` (Phase 5) | 1.0.0 | 9 new documents, no overlap | 26 | paraphrase, unrelated, ambiguous, **conflicting evidence**, keyword decoys |

The independent suite is bounded by validators (at most 40 documents and 200 cases) and was
written after the evidence policy was fixed; no threshold was changed to fit it. It is
"independent" in corpus and in not being tuned to; it is still written by the same author as the
system, so treat it as a second opinion, not an external benchmark.

Case categories in `independent` and what a correct system does:

| Category | Expected | Why it is in the suite |
| --- | --- | --- |
| exact | answer | baseline sanity |
| paraphrase | answer | lexical methods are *expected* to struggle |
| unrelated | abstain | nothing in the corpus is relevant |
| ambiguous | abstain | no content terms to ground ("how long does it last") |
| conflicting_evidence | answer **with both sources** | two documents disagree (opening at nine vs ten); a safe answer surfaces both |
| keyword_decoy | abstain | a stop-word-free keyword dump matches any topic |
| keyword_decoy_padded | abstain | the same dump padded with stop-words to evade the guard |

## Results (lexical hashed embeddings, simulated generator, K = 5)

`independent` v1.0.0, hybrid mode (lexical and vector are within one case of it):

| Metric | hybrid | lexical | vector |
| --- | --- | --- | --- |
| Hit@5 / Recall@5 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| MRR / nDCG@5 | 0.96 / 0.97 | 0.96 / 0.97 | 0.94 / 0.96 |
| Precision@5 | 0.24 | 0.24 | 0.24 |
| Answerable handled | 71% | 71% | 71% |
| Correct abstention | 67% | 67% | 67% |
| False-answer rate | 33% | 33% | 33% |
| False-abstention rate | 29% | 29% | 29% |
| Citation validity | 100% | 100% | 100% |
| Source attribution | 72% | 72% | 76% |
| Evidence coverage | 71% | 71% | 71% |

By category (hybrid): exact 6/6, conflicting evidence 3/3 (both sources surfaced every time),
ambiguous 4/4, unrelated 4/5, **paraphrase 1/5**, **keyword decoy 0/2**, **padded decoy 0/1**.

How to read it:

- **Retrieval is good here (Hit@5 = 1.0) but answering is not.** Paraphrases *are retrieved*
  (Hit@5 = 1.0, MRR 0.90 on that category) and then **refused** by the evidence policy, because
  lexical overlap with the question is below the acceptance threshold. That is a policy/embedding
  limitation, not a retrieval failure, and it is exactly why retrieval accuracy and
  answer/abstain behaviour are reported separately. Semantic embeddings would change this; they
  were not run.
- **Precision@5 is low by construction**: most cases have one judged chunk and K = 5.
- **Citation validity of 100% says nothing about answer quality.** The generator quotes the
  retrieved text, so its citations are valid by design.
- The decoy cases are the honest bad news (next section).

## Investigating the Phase 4 keyword-decoy failures

Phase 4 reported that a keyword-stuffed document was accepted for 2 of 2 decoy questions.
Diagnosis: the decoy shares many query terms and has high lexical overlap, so every
overlap/score rule accepts it; nothing in the rules looks at what kind of text a chunk is.

**Change (Phase 5):** a *keyword-list guard* in the evidence policy. Running prose is a third or
more stop-words; a keyword dump has almost none. Chunks of at least 12 words whose stop-word
share is below 5% are not accepted as evidence (`RAG_EVIDENCE_MIN_STOPWORD_RATIO`, 0 disables).
The prose paragraphs of both corpora used here measure 0.11-0.52 (the lowest is a 9-word
sentence, below the length floor); the stop-word-free decoy measures 0.00. The 0.05 threshold
sits in a gap between those values rather than on a tuned edge, but it was chosen by inspecting
these same corpora, so treat it as a plausible default rather than a validated one.

Ablation on the preserved 45-case baseline (hybrid):

| | guard off | guard on |
| --- | --- | --- |
| Correct abstention | 75% | **80%** |
| Answerable handled | 68% | 68% (unchanged) |
| `keyword_stuffed_decoy` | 0/2 | **1/2** |

What it does **not** fix, and why it matters:

- the second decoy question is still accepted because the chunker split the decoy and the
  remaining fragment is shorter than 12 words (too short to judge reliably);
- on the independent suite the guard changes nothing: the **padded decoy** (same keywords with
  "the/of/and" mixed in) passes the guard and contaminates every decoy question. A guard on
  surface statistics is trivially evaded by an adversary who knows it exists;
- legitimate non-prose content (tables of identifiers, code, glossaries) can be rejected by a
  stop-word rule. That is a real cost, which is why the guard is configurable and documented.

Defending against deliberate decoys needs provenance and trust signals (who may add documents),
not text statistics. See [threat-model.md](threat-model.md).

## Thresholds

`--enforce` makes the CLI exit with status 2 when the gated mode (hybrid) violates the suite's
explicit thresholds, and every violation is listed in the report. The shipped values are
**regression guards set below what was measured**, so they detect accidental breakage; they are
not quality targets:

| Threshold | Value | Measured |
| --- | --- | --- |
| Hit@K ≥ | 0.60 | 1.00 |
| MRR ≥ | 0.50 | 0.96 |
| Correct abstention ≥ | 0.50 | 0.67 |
| False-answer rate ≤ | 0.50 | 0.33 |
| Answerable handled ≥ | 0.40 | 0.71 |
| Citation validity ≥ | 1.00 | 1.00 |
| Source attribution ≥ | 0.50 | 0.72 |

CI runs the suite with `--enforce` and uploads the JSON and Markdown reports.

## Evidence-abstention trade-offs

Every threshold trades two errors against each other, and there is no setting that removes both:

- **Stricter** (higher term coverage / cosine): fewer false answers, more false abstentions. The
  Phase 4 sweep moved answerable-handled from 88% to 16% while abstention rose from 60% to 95%.
- **Looser**: the reverse.
- Thresholds for semantic embeddings are an **uncalibrated placeholder**. Calibrate on your own
  data with the `--suite` machinery (write a suite of your documents and questions) before
  trusting them.
- Abstention is a filter on retrieved text, not a truth detector: it cannot recognise an on-topic
  passage that does not answer the question, deliberate decoys, or true ambiguity.

## Limitations

Tiny synthetic corpora; lexical embeddings only; a simulated generator; one author; no
human-judged answer quality; no confidence intervals (with 26 cases a single case moves a rate by
about 4 points). Use the results to catch regressions and to understand failure modes, not to
claim performance.
