"""Rank-based retrieval metrics over graded, chunk-level judgments.

A retrieved chunk is *relevant* when it belongs to a judged document and its text contains the
judgment's marker (case-insensitive). Each judgment can be satisfied by at most one rank (its
first matching chunk), so duplicate chunks do not inflate recall or nDCG.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from rag_pipeline.domain import RetrievalResult
from rag_pipeline.evaluation.dataset import EvalQuery


@dataclass(frozen=True, slots=True)
class QueryMetrics:
    """Metrics of one query at one cutoff ``k``."""

    hit: float
    precision: float
    recall: float
    reciprocal_rank: float
    ndcg: float


def match_judgments(query: EvalQuery, ranked: Sequence[RetrievalResult]) -> list[int | None]:
    """For each rank, the index of the judgment it satisfies (first satisfier only), or ``None``."""
    satisfied: set[int] = set()
    matches: list[int | None] = []
    for result in ranked:
        text = result.chunk.text.lower()
        found: int | None = None
        for index, judgment in enumerate(query.judgments):
            if (
                index not in satisfied
                and result.chunk.source_uri == f"memory://{judgment.document}"
                and judgment.marker.lower() in text
            ):
                found = index
                satisfied.add(index)
                break
        matches.append(found)
    return matches


def _dcg(gains: Sequence[int]) -> float:
    return sum((2**gain - 1) / math.log2(position + 2) for position, gain in enumerate(gains))


def query_metrics(query: EvalQuery, ranked: Sequence[RetrievalResult], k: int) -> QueryMetrics:
    """Hit, precision, recall, reciprocal rank and nDCG at cutoff ``k`` for a positive query."""
    if query.negative:
        msg = "metrics are undefined for negative controls"
        raise ValueError(msg)
    top = list(ranked[:k])
    matches = match_judgments(query, top)
    relevant_positions = [i for i, m in enumerate(matches) if m is not None]
    gains = [query.judgments[m].gain if m is not None else 0 for m in matches]
    ideal = sorted((j.gain for j in query.judgments), reverse=True)[:k]
    return QueryMetrics(
        hit=1.0 if relevant_positions else 0.0,
        precision=len(relevant_positions) / k,
        recall=len(relevant_positions) / len(query.judgments),
        reciprocal_rank=1.0 / (relevant_positions[0] + 1) if relevant_positions else 0.0,
        ndcg=_dcg(gains) / _dcg(ideal),
    )
