# 0009. Observability and evaluation

**Status:** Accepted

## Context
Operational visibility must not become a data leak, and quality claims must be reproducible and
honest about what they measure.

## Decision
- **Metrics:** a small in-process registry with **closed label vocabularies** (unknown values become
  `other`), a per-metric series cap and Prometheus text exposition at an authenticated `/metrics`.
  Telemetry code receives numbers and enums only. Estimated tokens (chars/4) and provider-reported
  tokens are separate series. Logs are JSON with allow-listed fields and a redaction filter.
- **Evaluation:** a deterministic suite scores retrieval accuracy, structural grounding and
  answer/abstain behaviour **separately**, emits byte-identical JSON/Markdown, and enforces explicit
  regression thresholds. Semantic answer correctness is not measured and the report says so.
- **Benchmarks** are manual, seeded, record their environment, and have no timing thresholds.

## Consequences
+ Cardinality and leakage are bounded by construction and by tests.
− The registry is not a full Prometheus client (no multi-process mode); numbers reset on restart.
− All evaluation data is synthetic and small (26 and 45 cases): it finds regressions and failure
  modes, not real-world quality.

## Alternatives considered
`prometheus_client`/OpenTelemetry (extra dependencies and harder cardinality control); LLM-as-judge
scoring (nondeterministic, cannot run offline).
