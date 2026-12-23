# Generation, grounding and abstention

How a question becomes a cited answer, when the system refuses to answer, and what the checks do
and do **not** guarantee.

> **Read this first.** Citation validation proves that every citation points at evidence that was
> actually supplied for this request, with the right identity, span, page and section. It does
> **not** prove that the cited text supports the claim (no entailment check), and it does **not**
> stop hallucination or prompt injection. The API and CLI say so in every answer
> (`citation_check: "structural"`, `entailment_verified: false`).

## Request lifecycle

```mermaid
flowchart TD
    Q[Question] --> N[Normalise + validate<br/>NFC, controls removed, whitespace, length]
    N --> R[Retrieve candidates<br/>filters applied before ranking]
    R -->|nothing| NR[/no_results/]
    R --> E[Evidence policy<br/>score-kind-aware accept / reject per chunk]
    E -->|fewer than min_evidence_chunks| IE[/insufficient_evidence/]
    E --> RR[Optional rerank of accepted chunks]
    RR --> C[Context selection under token budget<br/>whole chunks only, never truncated]
    C -->|none fits| BX[/context_budget_exhausted/]
    C --> G[[Generation provider]]
    G -->|exception| PF[/provider_failure/]
    G -->|invalid structured output| GR[/generation_rejected/]
    G -->|model says insufficient| MD[/model_declined/]
    G --> V[Citation validation<br/>against the supplied contexts]
    V -->|violations| GR
    V --> A[/answered: text + validated citations + provenance/]
```

`NR`, `IE` and `BX` happen **before** any provider call: nothing is sent to a model when evidence
is missing, rejected or does not fit. Each ending is a distinct `TerminationReason`:

| Status | Meaning | Provider called? | Carries an answer? | HTTP |
| --- | --- | --- | --- | --- |
| `answered` | validated answer with citations | yes | yes | 200 |
| `no_results` | retrieval returned nothing | no | no | 200 |
| `insufficient_evidence` | results existed, none passed the policy | no | no | 200 |
| `context_budget_exhausted` | accepted evidence did not fit the budget | no | no | 200 |
| `model_declined` | the model itself judged the sources insufficient | yes | no | 200 |
| `generation_rejected` | output unusable or citations invalid; **answer withheld** | yes | no | 502 |
| `provider_failure` | the call failed (typed, secret-free error) | yes | no | 502/503/504 |

A refusal is a normal outcome (200), not an error. Only invalid requests and infrastructure
failures raise errors.

## Evidence acceptance (abstention)

Retrieval evaluation showed that vector and hybrid retrieval return *something* for every query. The evidence
policy decides whether what came back is good enough to answer from. There is deliberately **no
single threshold**, because the score kinds are not comparable:

| Score kind | Rule | Why |
| --- | --- | --- |
| `cosine` | `score >= min_cosine`; for **lexical** (hashed) embeddings also `term coverage >= 0.5` | cosine thresholds are model-specific; for hashed vectors cosine is just word overlap, so overlap is required explicitly |
| `lexical` (BM25 / `ts_rank`) | content-term coverage `>= 0.5` **and** `score / best_lexical_score >= 0.3` | raw BM25/`ts_rank` values are unbounded and store-specific, so they are never compared with a constant; coverage and *relative* score are scale-free |
| `rrf` | accepted when at least `min_supporting_signals` of its *component* rankings pass their own kind's rule | an RRF score depends only on ranks and weights, so it is never thresholded |
| `rerank` | `score >= min_rerank` | the heuristic reranker's own [0, 1] score |

A **keyword-list guard** runs first for every kind: a chunk of at least 12 words whose stop-word
share is below 5% is rejected as "keyword-list-like" (`RAG_EVIDENCE_MIN_STOPWORD_RATIO`, 0
disables). It catches stop-word-free keyword dumps and is trivially evaded by padding them with
stop-words; see [evaluation.md](evaluation.md) for the measured effect and its costs.

*Content terms* are the question's tokens minus stop-words and one-character tokens. A question
with no content terms ("what does it say?") is never accepted by an overlap rule. The policy also
has `min_evidence_chunks` (default 1). Every chunk gets a recorded decision and a human-readable
reason (`--show-decisions`, `decisions` in the API).

**Calibration warning.** Defaults for lexical embeddings (`min_cosine = 0.20`, overlap required)
were fixed from first principles *before* the abstention cases were written. For semantic
embeddings the defaults are an **uncalibrated placeholder** (`min_cosine = 0.30`, overlap not
required, because paraphrases share no words). Calibrate on your own data before relying on them.

### What the evaluation shows (and what it does not)

`uv run rag-pipeline-eval --abstention` runs 45 cases against the synthetic corpus plus one
keyword-stuffed decoy, using the lexical hashed embedder. No generation is involved.

| Category (expected) | hybrid | vector |
| --- | --- | --- |
| unrelated questions (abstain) | 6 / 6 | 6 / 6 |
| the 4 original negative controls (abstain) | 4 / 4 | 4 / 4 |
| vague questions, e.g. "what does it say" (abstain) | 2 / 4 | 3 / 4 |
| on-topic but unanswerable (abstain) | 3 / 4 | 3 / 4 |
| keyword-stuffed decoy (abstain) | **0 / 2** | **0 / 2** |
| held-out answerable (answer) | 7 / 8 | 7 / 8 |
| original answerable, incl. paraphrases (answer) | 10 / 17 | 9 / 17 |

Without a policy 100% of the abstain-expected questions would have been "answered". With it,
abstention is 75% (hybrid) / 80% (vector) and answerable questions are handled 68% / 64%.
A threshold sweep (`min_term_coverage` 0.25 → 1.0) moves answerable-handled from 88% to 16% and
abstention from 60% to 95%: the trade-off is real and there is no free lunch.

What is **not** solved, by design of the policy and reported as failures:

- paraphrases (`p01`–`p04`): a lexical embedder cannot match meaning, so they are refused;
- an on-topic question the corpus does not answer (`a04`, "tidal range … in meters"): its words
  *are* in the corpus, so the policy accepts it;
- keyword stuffing (`d01`, `d02`): the original policy accepted both; the keyword-list guard now
  rejects the long stop-word-free decoy chunk (1 of 2 fixed) but not a short fragment of it nor a
  decoy padded with stop-words, which still contaminates evidence;
- true ambiguity: the policy cannot tell that a question is ambiguous.

The thresholds were not tuned to these cases. The numbers come from a tiny synthetic corpus and
check the mechanism; they do not predict real-world behaviour.

## Prompt construction and untrusted content

```mermaid
flowchart LR
    subgraph trusted["Trusted channel"]
        SP[SYSTEM_PROMPT<br/>fixed constant]
    end
    subgraph data["Data channel (user message only)"]
        QQ[Question]
        S1["&lt;&lt;&lt;SOURCE 1 nonce=…&gt;&gt;&gt;<br/>retrieved text (untrusted)<br/>&lt;&lt;&lt;END SOURCE 1 nonce=…&gt;&gt;&gt;"]
        S2[more sources]
    end
    SP --> M((model))
    QQ --> M
    S1 --> M
    S2 --> M
    M --> O[Structured output<br/>answer, citations, insufficient_evidence]
    O --> VAL[Strict schema validation]
    VAL --> CV[Citation validator<br/>against supplied contexts]
```

- The **system/instructions** text is a module constant. No request field, document, setting or
  API client can alter it; the API accepts no prompt text at all.
- Retrieved text is **data**. It appears only in the user message, inside per-request delimiters
  containing a random nonce, so a document cannot forge the end of its block. Runs of three or
  more angle brackets in source text are neutralised, and document-derived metadata (URI, title,
  section) is flattened to a single line.
- The model is told to treat sources as untrusted quoted data and to answer only from them.
- The adapters expose **no tools or actions** a document could trigger (OpenAI: no `tools`;
  Anthropic: one tool, `submit_answer`, that only returns the structured answer).
- The offline extractive provider never executes anything; `[n]` sequences inside quoted source
  text are rewritten to `(n)` so a document cannot forge citation markers.

### What this does not do

Prompt injection is **mitigated, not solved**. A model may still be persuaded by text it was told
to treat as data, and the structural validator cannot see it: a model that obeys an injected
instruction while citing a real, supplied source passes validation. This is pinned by a test
(`test_limitation_a_model_that_obeys_while_citing_a_real_source_is_not_caught`) so the limitation
cannot be forgotten. Defence in depth is still needed: least-privilege tools, human review for
consequential actions, output filtering and monitoring.

## Citation validation

For every citation the validator checks, against the contexts actually supplied:

- the label refers to a supplied source (`1..n`); the chunk id, document id, source URI,
  canonical `[start, end)` span, page range, section and duplicate-source attribution equal
  those of that source;
- the excerpt occurs in that chunk's text; every inline `[n]` marker has a citation, and an
  answer has at least one citation and one marker;
- optionally (`content_lookup`), the span matches canonical document content.

"Canonical document content" is checked at two levels. Always: the chunk's text, hash, id and
length are mutually consistent (enforced by the domain model, and by `CHECK` constraints in
PostgreSQL), and the citation equals the chunk. Optionally: a `content_lookup` hook compares
`content[start:end]` with the chunk text; the shipped CLI/API do not store full document text, so
they use the first level only.

## Providers

| Provider | Adapter | SDK call | Structured output |
| --- | --- | --- | --- |
| `extractive` (default) | `ExtractiveGenerationProvider` | none | n/a (simulated: quotes retrieved text) |
| `openai` | `OpenAIResponsesProvider` | `client.responses.create` | `text.format = json_schema` (strict) |
| `anthropic` | `AnthropicMessagesProvider` | `client.messages.create` | tool `submit_answer` (+ strict JSON text fallback) |

Verified against the **installed SDK types** (`openai 3.74.1`, `anthropic 2.24.0`) and the
official documentation:

- OpenAI Structured Outputs on the Responses API use `text.format` with `type: "json_schema"`,
  `strict: true`; incomplete responses (`status == "incomplete"`, reason such as
  `max_output_tokens`) and refusal parts are **not** parseable output and are handled explicitly.
- Anthropic documents forced `tool_choice` as unsupported by some current models, so the adapter
  uses the default (auto) choice, tells the model to call the tool, tolerates a missing tool block
  and accepts a text reply only if it is strictly valid JSON for the same schema.
- Model names (`gpt-4o-mini`, `claude-haiku-4-5`) are configuration defaults, not
  recommendations; check current model availability before use.

Shared behaviour (identical tests run against both SDKs through mocked HTTP):

- **Bounded concurrency** (semaphore), a **per-attempt deadline**, and **controlled retries**
  with exponential backoff (no jitter, capped), honouring `Retry-After`, for 429, timeouts,
  connection failures and 5xx; 401/403 and other 4xx fail immediately. SDK retries are disabled.
- **Typed errors** (`authentication`, `rate_limited`, `timeout`, `provider_failure`,
  `invalid_output`) with fixed messages: never the API key, request text, provider response bodies
  or SDK exception text.
- **Strict output validation**: exact schema (unknown fields rejected), citation numbers within
  the supplied sources, no duplicates, non-empty answer, truncation or refusal is invalid output.
- **Usage reporting** (`TokenUsage`) from the provider's own counters; token budgeting before the
  call is a documented heuristic (`ceil(chars / 4)`).
- **Cleanup**: `aclose()` closes clients the provider created, never injected ones.

Live providers need the matching extra, `RAG_ALLOW_NETWORK=true` and a key. **Nothing in this
repository's tests, demos or CI-style runs calls a live provider**; all adapter tests use mocked
HTTP transports against the real SDKs.

## Limitations

- No entailment or faithfulness check; no hallucination detection; prompt injection is mitigated only.
- The token estimate is rough; budget with headroom.
- Evidence policy thresholds are uncalibrated for semantic embeddings and cannot detect keyword
  stuffing, on-topic non-answers or ambiguity.
- Only structured single-turn answers: no streaming, tool use, conversation memory or multi-hop
  reasoning.
- Live adapters have never been exercised against the real services here.
