# 0006. Provider abstraction

**Status:** Accepted

## Context
Embeddings and generation may come from offline code, OpenAI or Anthropic. Tests, demos and the
default Docker setup must run without network access, keys or cost; live adapters must fail safe.

## Decision
- Narrow protocols (`EmbeddingProvider`, `GenerationProvider`). The defaults are **offline and
  deterministic**: lexical hashing embeddings and an extractive generator that quotes retrieved text
  and labels itself `simulated`.
- OpenAI (Responses API) and Anthropic (Messages API) adapters use the **official SDKs** with SDK
  retries disabled; one shared policy implements deadlines, bounded concurrency, exponential backoff,
  `Retry-After`, typed errors with fixed messages (never keys, prompts or response bodies) and strict
  structured-output validation.
- A live provider needs `RAG_ALLOW_NETWORK=true` **and** a key; both are explicit opt-ins.
- Adapters are tested against the real SDK classes over mocked HTTP transports only.

## Consequences
+ Swapping providers is configuration; behaviour on failure is uniform.
+ Nothing in the repository's tests or demos spends money or leaves the machine.
− **No live provider call has ever been made**, so real-service behaviour, model names and limits are
  unverified; model identifiers are configuration defaults to be checked before use.
− The shared output contract (`answer`, `citations`, `insufficient_evidence`) is deliberately small:
  no streaming, tools or multi-turn memory.

## Alternatives considered
A provider-agnostic framework (heavy dependency, opaque retries); calling raw HTTP (re-implements
what the SDKs maintain).
