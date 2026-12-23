"""Evidence acceptance: decide whether retrieved chunks are good enough to answer from.

Scores of different kinds are not comparable, so there is **no single threshold**. Each result
is judged by rules that fit its ``ScoreKind``:

* ``cosine``: an absolute cosine threshold, which is only meaningful for one embedding space
  and must be calibrated per model. For *lexical* (hashed) embeddings cosine is just a
  word-overlap number, so the policy additionally requires real query-term overlap.
* ``lexical`` (BM25 / ``ts_rank``): raw scores are unbounded and store-specific, so they are
  never compared to a constant. Instead the chunk must contain enough of the query's *content
  terms* (coverage) and score at least a fraction of the best lexical score in the same result
  list (a scale-free, relative check).
* ``rrf``: a fused score depends only on ranks and weights, so it is never thresholded. A fused
  result is accepted when enough of its *component* rankings (each judged by its own kind's
  rule) support it.
* ``rerank``: the reranker's own [0, 1] score against ``min_rerank``.

None of this measures truth. It filters out evidence that has no lexical or geometric support
for the question; it cannot detect misleading but on-topic text or true ambiguity.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated

from pydantic import Field

from rag_pipeline.domain import (
    EmbeddingKind,
    RetrievalResult,
    ScoreComponent,
    ScoreKind,
)
from rag_pipeline.domain.primitives import ChunkId, DomainModel
from rag_pipeline.rag.models import EvidenceDecision
from rag_pipeline.storage.filters import tokenize

STOPWORDS = frozenset(
    (
        "a",
        "about",
        "after",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "may",
        "me",
        "more",
        "most",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "should",
        "so",
        "some",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "too",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    )
)


def stopword_ratio(text: str) -> tuple[int, float]:
    """``(token count, share of tokens that are stop-words)`` for ``text``."""
    tokens = tokenize(text)
    if not tokens:
        return 0, 0.0
    return len(tokens), sum(t in STOPWORDS for t in tokens) / len(tokens)


def _keyword_list_reason(text: str, policy: "EvidencePolicy") -> str | None:
    if policy.min_stopword_ratio <= 0:
        return None
    count, ratio = stopword_ratio(text)
    if count >= policy.keyword_list_min_tokens and ratio < policy.min_stopword_ratio:
        floor = policy.min_stopword_ratio
        return f"keyword-list-like text (stop-word share {ratio:.2f} < {floor:.2f})"
    return None


def content_terms(text: str) -> frozenset[str]:
    """Distinct lower-cased terms of ``text`` without stop-words and one-character tokens."""
    return frozenset(t for t in tokenize(text) if len(t) > 1 and t not in STOPWORDS)


def term_coverage(query_terms: frozenset[str], chunk_text: str) -> float:
    """Fraction of ``query_terms`` that occur in ``chunk_text`` (0.0 when there are none)."""
    if not query_terms:
        return 0.0
    return len(query_terms & set(tokenize(chunk_text))) / len(query_terms)


class EvidencePolicy(DomainModel):
    """Configurable, score-kind-aware acceptance rules. See the module docstring."""

    min_cosine: Annotated[float, Field(ge=-1.0, le=1.0)] = 0.20
    cosine_requires_term_overlap: bool = True
    min_term_coverage: Annotated[float, Field(ge=0.0, le=1.0)] = 0.5
    min_lexical_relative: Annotated[float, Field(ge=0.0, le=1.0)] = 0.3
    min_rerank: Annotated[float, Field(ge=0.0, le=1.0)] = 0.4
    min_supporting_signals: Annotated[int, Field(ge=1, le=8)] = 1
    min_evidence_chunks: Annotated[int, Field(ge=1, le=50)] = 1
    # Keyword-list guard: running prose is a third or more stop-words ("the", "of", "when");
    # a keyword dump has almost none. Chunks of at least ``keyword_list_min_tokens`` words with a
    # stop-word share below ``min_stopword_ratio`` are not accepted as evidence. 0.0 disables.
    # It is a cheap structural check, not a defence: padding a decoy with stop-words defeats it.
    min_stopword_ratio: Annotated[float, Field(ge=0.0, le=0.5)] = 0.05
    keyword_list_min_tokens: Annotated[int, Field(ge=5, le=200)] = 12

    @classmethod
    def for_embedding_kind(cls, kind: EmbeddingKind) -> "EvidencePolicy":
        """Defaults appropriate for an embedding kind.

        Lexical (hashed) embeddings: cosine is word overlap, so overlap is required. Semantic
        embeddings: paraphrases legitimately share no words, so overlap is *not* required and
        the cosine threshold (0.30) is an **uncalibrated placeholder** to tune per model.
        """
        if kind is EmbeddingKind.SEMANTIC:
            return cls(min_cosine=0.30, cosine_requires_term_overlap=False)
        return cls()


@dataclass(frozen=True, slots=True)
class _Context:
    """Everything a rule needs besides the score itself."""

    terms: frozenset[str]
    policy: EvidencePolicy
    best_lexical: float
    text: str


def _cosine_rule(score: float, ctx: _Context) -> tuple[bool, str]:
    if score < ctx.policy.min_cosine:
        return False, f"cosine {score:.3f} < {ctx.policy.min_cosine:.3f}"
    if ctx.policy.cosine_requires_term_overlap:
        coverage = term_coverage(ctx.terms, ctx.text)
        if coverage < ctx.policy.min_term_coverage:
            return False, f"term coverage {coverage:.2f} < {ctx.policy.min_term_coverage:.2f}"
    return True, f"cosine {score:.3f}"


def _lexical_rule(score: float, ctx: _Context) -> tuple[bool, str]:
    coverage = term_coverage(ctx.terms, ctx.text)
    if coverage < ctx.policy.min_term_coverage:
        return False, f"term coverage {coverage:.2f} < {ctx.policy.min_term_coverage:.2f}"
    relative = score / ctx.best_lexical if ctx.best_lexical > 0 else 0.0
    if relative < ctx.policy.min_lexical_relative:
        return False, f"relative score {relative:.2f} < {ctx.policy.min_lexical_relative:.2f}"
    return True, f"coverage {coverage:.2f}, relative {relative:.2f}"


def _rerank_rule(score: float, ctx: _Context) -> tuple[bool, str]:
    if score < ctx.policy.min_rerank:
        return False, f"rerank {score:.3f} < {ctx.policy.min_rerank:.3f}"
    return True, f"rerank {score:.3f}"


_RULES = {
    ScoreKind.COSINE: _cosine_rule,
    ScoreKind.LEXICAL: _lexical_rule,
    ScoreKind.RERANKED: _rerank_rule,
}


def _judge(kind: ScoreKind, score: float, ctx: _Context) -> tuple[bool, str]:
    rule = _RULES.get(kind)
    return rule(score, ctx) if rule else (False, f"no rule for score kind {kind.value}")


def _decide(result: RetrievalResult, ctx: _Context) -> tuple[bool, str]:
    if result.score_kind is not ScoreKind.FUSED:
        return _judge(result.score_kind, result.score, ctx)
    passed, notes = 0, []
    for part in result.components:
        ok, why = _judge(part.score_kind, part.score, ctx)
        passed += ok
        notes.append(f"{part.retriever}:{'ok' if ok else 'no'}({why})")
    needed = ctx.policy.min_supporting_signals
    return passed >= needed, f"{passed} supporting signal(s), need {needed}; " + "; ".join(notes)


def assess(
    query: str, results: Sequence[RetrievalResult], policy: EvidencePolicy
) -> list[EvidenceDecision]:
    """One decision per result, in input order. Pure and deterministic."""
    terms = content_terms(query)
    lexical_scores = [r.score for r in results if r.score_kind is ScoreKind.LEXICAL]
    for result in results:
        lexical_scores += [c.score for c in result.components if c.score_kind is ScoreKind.LEXICAL]
    best_lexical = max(lexical_scores, default=0.0)
    decisions: list[EvidenceDecision] = []
    for result in results:
        keyword_list = _keyword_list_reason(result.chunk.text, policy)
        if keyword_list is not None:
            accepted, reason = False, keyword_list
        elif not terms and result.score_kind is not ScoreKind.RERANKED:
            accepted, reason = False, "the question has no content terms"
        else:
            accepted, reason = _decide(
                result, _Context(terms, policy, best_lexical, result.chunk.text)
            )
        decisions.append(
            EvidenceDecision(
                chunk_id=result.chunk.chunk_id,
                source_uri=result.chunk.source_uri,
                rank=result.rank,
                score_kind=result.score_kind,
                score=result.score,
                accepted=accepted,
                reason=reason[:300],
            )
        )
    return decisions


def accepted_ids(decisions: Sequence[EvidenceDecision]) -> set[ChunkId]:
    """Chunk ids of accepted decisions."""
    return {d.chunk_id for d in decisions if d.accepted}


__all__ = [
    "STOPWORDS",
    "EvidencePolicy",
    "ScoreComponent",
    "accepted_ids",
    "assess",
    "content_terms",
    "term_coverage",
]
