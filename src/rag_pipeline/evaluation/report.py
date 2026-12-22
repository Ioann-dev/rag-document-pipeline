"""Deterministic comparison of retrieval modes on a dataset."""

from collections.abc import Mapping, Sequence
from statistics import fmean
from typing import Annotated

from pydantic import BeforeValidator, Field

from rag_pipeline.domain import ErrorCode, PipelineException, PipelineStage, RetrievalQuery
from rag_pipeline.domain.primitives import DomainModel
from rag_pipeline.evaluation.dataset import EvalDataset
from rag_pipeline.evaluation.metrics import QueryMetrics, query_metrics
from rag_pipeline.retrieval.interfaces import Retriever

_MAX_K = 100
DISCLAIMER = (
    "Synthetic dataset and offline lexical embeddings. These numbers check that indexing, "
    "filtering, ranking, fusion and metrics work; they are NOT evidence of semantic model "
    "quality on real documents."
)


def _round(value: float) -> float:
    return round(value, 6)


Rounded = Annotated[float, BeforeValidator(_round)]
Unit = Annotated[Rounded, Field(ge=0.0, le=1.0)]


class CutoffMetrics(DomainModel):
    """Macro-averaged metrics over positive queries at one cutoff."""

    k: int
    hit_rate: Unit
    precision: Unit
    recall: Unit
    mrr: Unit
    ndcg: Unit


class NegativeControl(DomainModel):
    """How a mode behaves on queries with no relevant chunk (lower is better)."""

    queries: int
    with_results: int
    mean_top_score: Rounded
    max_top_score: Rounded


class ModeReport(DomainModel):
    """Everything measured for one retrieval mode."""

    mode: str
    cutoffs: tuple[CutoffMetrics, ...]
    negative: NegativeControl
    per_query_first_relevant_rank: dict[str, int | None]


class EvaluationReport(DomainModel):
    """Side-by-side report; identical inputs always produce an identical report."""

    disclaimer: str
    documents: int
    chunks_indexed: int
    positive_queries: int
    negative_queries: int
    k_values: tuple[int, ...]
    modes: tuple[ModeReport, ...]

    def render(self) -> str:
        """Fixed-width text table."""
        lines = [
            "RETRIEVAL EVALUATION (synthetic data)",
            self.disclaimer,
            f"documents={self.documents} chunks={self.chunks_indexed} "
            f"positive_queries={self.positive_queries} negative_controls={self.negative_queries}",
            "",
        ]
        for k in self.k_values:
            lines.append(
                f"@{k:<2} {'mode':<8} {'hit':>6} {'prec':>6} {'recall':>6} {'mrr':>6} {'ndcg':>6}"
            )
            for mode in self.modes:
                row = next(c for c in mode.cutoffs if c.k == k)
                lines.append(
                    f"    {mode.mode:<8} {row.hit_rate:6.3f} {row.precision:6.3f} "
                    f"{row.recall:6.3f} {row.mrr:6.3f} {row.ndcg:6.3f}"
                )
            lines.append("")
        lines.append("negative controls (results returned for queries with no relevant chunk):")
        lines.append(
            f"    {'mode':<8} {'returned':>9} {'mean top score':>15} {'max top score':>14}"
        )
        for mode in self.modes:
            n = mode.negative
            lines.append(
                f"    {mode.mode:<8} {n.with_results:>4}/{n.queries:<4} "
                f"{n.mean_top_score:15.4f} {n.max_top_score:14.4f}"
            )
        return "\n".join(lines)


async def evaluate_modes(
    dataset: EvalDataset,
    retrievers: Mapping[str, Retriever],
    *,
    chunks_indexed: int,
    k_values: Sequence[int] = (1, 3, 5),
    min_score: float = 0.0,
) -> EvaluationReport:
    """Run every query through every retriever and aggregate metrics (macro average)."""
    if not retrievers or not k_values or any(not 1 <= k <= _MAX_K for k in k_values):
        raise PipelineException.of(
            ErrorCode.INVALID_INPUT,
            PipelineStage.EVALUATE,
            "need at least one retriever and cutoffs between 1 and 100",
        )
    cutoffs = tuple(sorted(set(k_values)))
    depth = cutoffs[-1]
    positives = [q for q in dataset.queries if not q.negative]
    negatives = [q for q in dataset.queries if q.negative]
    reports: list[ModeReport] = []
    for mode in sorted(retrievers):
        retriever = retrievers[mode]
        per_k: dict[int, list[QueryMetrics]] = {k: [] for k in cutoffs}
        first_rank: dict[str, int | None] = {}
        for query in positives:
            ranked = await retriever.retrieve(
                RetrievalQuery(text=query.text, top_k=depth, min_score=min_score)
            )
            for k in cutoffs:
                per_k[k].append(query_metrics(query, ranked, k))
            full = query_metrics(query, ranked, depth)
            first_rank[query.query_id] = (
                round(1 / full.reciprocal_rank) if full.reciprocal_rank else None
            )
        top_scores: list[float] = []
        returned = 0
        for query in negatives:
            ranked = await retriever.retrieve(
                RetrievalQuery(text=query.text, top_k=depth, min_score=min_score)
            )
            if ranked:
                returned += 1
                top_scores.append(ranked[0].score)
        reports.append(
            ModeReport(
                mode=mode,
                cutoffs=tuple(
                    CutoffMetrics(
                        k=k,
                        hit_rate=fmean(m.hit for m in per_k[k]),
                        precision=fmean(m.precision for m in per_k[k]),
                        recall=fmean(m.recall for m in per_k[k]),
                        mrr=fmean(m.reciprocal_rank for m in per_k[k]),
                        ndcg=fmean(m.ndcg for m in per_k[k]),
                    )
                    for k in cutoffs
                ),
                negative=NegativeControl(
                    queries=len(negatives),
                    with_results=returned,
                    mean_top_score=fmean(top_scores) if top_scores else 0.0,
                    max_top_score=max(top_scores) if top_scores else 0.0,
                ),
                per_query_first_relevant_rank=first_rank,
            )
        )
    return EvaluationReport(
        disclaimer=DISCLAIMER,
        documents=len(dataset.documents),
        chunks_indexed=chunks_indexed,
        positive_queries=len(positives),
        negative_queries=len(negatives),
        k_values=cutoffs,
        modes=tuple(reports),
    )
