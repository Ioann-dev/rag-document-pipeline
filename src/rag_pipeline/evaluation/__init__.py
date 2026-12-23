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
from rag_pipeline.evaluation.independent import independent_suite
from rag_pipeline.evaluation.metrics import QueryMetrics, match_judgments, query_metrics
from rag_pipeline.evaluation.report import (
    DISCLAIMER,
    EvaluationReport,
    ModeReport,
    evaluate_modes,
)
from rag_pipeline.evaluation.retrieval import RetrievalCase, RetrievalEvaluation, evaluate_retrieval
from rag_pipeline.evaluation.suite import (
    EvalSuite,
    EvalThresholds,
    SuiteCase,
    SuiteReport,
    evaluate_suite,
)

__all__ = [
    "DISCLAIMER",
    "AbstentionDataset",
    "AbstentionReport",
    "EvalDataset",
    "EvalDocument",
    "EvalQuery",
    "EvalSuite",
    "EvalThresholds",
    "EvaluationReport",
    "Judgment",
    "ModeReport",
    "QueryMetrics",
    "RetrievalCase",
    "RetrievalEvaluation",
    "SuiteCase",
    "SuiteReport",
    "abstention_dataset",
    "default_dataset",
    "evaluate_abstention",
    "evaluate_modes",
    "evaluate_retrieval",
    "evaluate_suite",
    "independent_suite",
    "match_judgments",
    "query_metrics",
]
