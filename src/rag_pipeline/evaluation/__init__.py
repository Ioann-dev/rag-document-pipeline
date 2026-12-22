"""Retrieval evaluation: simple labelled-query metrics and a synthetic dataset comparison."""

from rag_pipeline.evaluation.abstention import (
    AbstentionDataset,
    AbstentionReport,
    abstention_dataset,
    evaluate_abstention,
)
from rag_pipeline.evaluation.dataset import (
    EvalDataset,
    EvalDocument,
    EvalQuery,
    Judgment,
    default_dataset,
)
from rag_pipeline.evaluation.metrics import QueryMetrics, match_judgments, query_metrics
from rag_pipeline.evaluation.report import (
    DISCLAIMER,
    EvaluationReport,
    ModeReport,
    evaluate_modes,
)
from rag_pipeline.evaluation.retrieval import RetrievalCase, RetrievalEvaluation, evaluate_retrieval

__all__ = [
    "DISCLAIMER",
    "AbstentionDataset",
    "AbstentionReport",
    "EvalDataset",
    "EvalDocument",
    "EvalQuery",
    "EvaluationReport",
    "Judgment",
    "ModeReport",
    "QueryMetrics",
    "RetrievalCase",
    "RetrievalEvaluation",
    "abstention_dataset",
    "default_dataset",
    "evaluate_abstention",
    "evaluate_modes",
    "evaluate_retrieval",
    "match_judgments",
    "query_metrics",
]
