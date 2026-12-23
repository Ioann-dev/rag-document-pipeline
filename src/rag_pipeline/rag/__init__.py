"""RAG orchestration: evidence gating, context budgeting, citation validation, the pipeline."""

from rag_pipeline.rag.citations import CitationValidator
from rag_pipeline.rag.context import ContextBudget, estimate_tokens, select_contexts
from rag_pipeline.rag.evidence import EvidencePolicy, assess, content_terms, term_coverage
from rag_pipeline.rag.models import EvidenceDecision, EvidenceItem, RagAnswer, TerminationReason
from rag_pipeline.rag.pipeline import RagObserver, RagPipeline

__all__ = [
    "CitationValidator",
    "ContextBudget",
    "EvidenceDecision",
    "EvidenceItem",
    "EvidencePolicy",
    "RagAnswer",
    "RagObserver",
    "RagPipeline",
    "TerminationReason",
    "assess",
    "content_terms",
    "estimate_tokens",
    "select_contexts",
    "term_coverage",
]
