"""The RAG application service: retrieve, gate on evidence, budget, generate, validate."""

import logging
import time
from collections.abc import Sequence
from typing import Protocol

from rag_pipeline.domain import (
    ErrorCode,
    FinishReason,
    GenerationRequest,
    GenerationResponse,
    MetadataFilter,
    PipelineError,
    PipelineException,
    PipelineStage,
    RetrievalQuery,
    RetrievalResult,
)
from rag_pipeline.domain.primitives import MAX_QUERY_CHARS
from rag_pipeline.execution import with_timeout
from rag_pipeline.generation import GenerationProvider
from rag_pipeline.processing import normalize_text
from rag_pipeline.rag.citations import CitationValidator
from rag_pipeline.rag.context import ContextBudget, select_contexts
from rag_pipeline.rag.evidence import EvidencePolicy, assess
from rag_pipeline.rag.models import (
    MAX_DECISIONS,
    EvidenceItem,
    RagAnswer,
    TerminationReason,
)
from rag_pipeline.retrieval import Reranker, Retriever

logger = logging.getLogger("rag_pipeline.rag")


class RagObserver(Protocol):
    """Receives numeric events only: never questions, passages or answers."""

    def retrieval(self, seconds: float, retrieved: int, accepted: int) -> None:
        """Retrieval and the evidence policy finished."""

    def outcome(self, status: str, estimated_context_tokens: int, provider: str) -> None:
        """The request ended. ``estimated_context_tokens`` is a heuristic, not provider usage."""


_MAX_POOL = 100


class RagPipeline:
    """Coordinates one question end to end. Every collaborator is injected.

    Order of work: normalise and validate the question -> retrieve (filters are applied by the
    store before ranking) -> judge each result with the :class:`EvidencePolicy` -> optional
    rerank of the accepted results -> select context under the token budget -> call the
    generation provider **only if evidence survived** -> validate the answer's citations ->
    return a :class:`RagAnswer` stating exactly why the request ended.

    Invalid *requests* raise ``PipelineException``; retrieval-infrastructure failures propagate
    the same way. Everything that is a normal outcome of answering (no results, insufficient
    evidence, a failing provider, an invalid model output) is a ``RagAnswer`` status.
    """

    def __init__(
        self,
        *,
        retriever: Retriever,
        generator: GenerationProvider,
        policy: EvidencePolicy | None = None,
        budget: ContextBudget | None = None,
        reranker: Reranker | None = None,
        validator: CitationValidator | None = None,
        max_query_chars: int = 1000,
        candidate_pool: int = 10,
        max_output_tokens: int = 256,
        generation_timeout_seconds: float = 60.0,
        observer: RagObserver | None = None,
        provider_label: str = "other",
    ) -> None:
        if not 1 <= max_query_chars <= MAX_QUERY_CHARS:
            msg = f"max_query_chars must be between 1 and {MAX_QUERY_CHARS}"
            raise ValueError(msg)
        if not 1 <= candidate_pool <= _MAX_POOL or not 1 <= max_output_tokens <= 4096:  # noqa: PLR2004
            msg = "candidate_pool must be 1..100 and max_output_tokens 1..4096"
            raise ValueError(msg)
        if generation_timeout_seconds <= 0:
            msg = "generation_timeout_seconds must be positive"
            raise ValueError(msg)
        self._retriever = retriever
        self._generator = generator
        self._policy = policy or EvidencePolicy()
        self._budget = budget or ContextBudget()
        self._reranker = reranker
        self._validator = validator or CitationValidator()
        self._max_query_chars = max_query_chars
        self._pool = candidate_pool
        self._max_output = max_output_tokens
        self._timeout = generation_timeout_seconds
        self._observer = observer
        self._provider_label = provider_label

    def normalize_question(self, question: str) -> str:
        """NFC, control characters removed, whitespace collapsed; reject blank or oversize."""
        cleaned = " ".join(normalize_text(question).text.split())
        if not cleaned:
            raise PipelineException.of(
                ErrorCode.INVALID_INPUT, PipelineStage.RETRIEVE, "the question is empty"
            )
        if len(cleaned) > self._max_query_chars:
            raise PipelineException.of(
                ErrorCode.LIMIT_EXCEEDED,
                PipelineStage.RETRIEVE,
                f"the question has {len(cleaned)} characters; the limit is {self._max_query_chars}",
            )
        return cleaned

    async def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        filters: Sequence[MetadataFilter] = (),
    ) -> RagAnswer:
        """Answer ``question`` from the indexed documents, or say precisely why not."""
        answer = await self._ask(question, top_k, filters)
        if self._observer is not None:
            self._observer.outcome(
                answer.status.value, answer.context_tokens_estimate, self._provider_label
            )
        return answer

    async def _ask(
        self, question: str, top_k: int | None, filters: Sequence[MetadataFilter]
    ) -> RagAnswer:
        text = self.normalize_question(question)
        wanted = min(top_k or self._budget.max_contexts, self._budget.max_contexts)
        pool = min(_MAX_POOL, max(self._pool, wanted))
        began = time.perf_counter()
        results = await self._retriever.retrieve(
            RetrievalQuery(text=text, top_k=pool, min_score=-1.0, filters=tuple(filters))
        )
        if not results:
            self._observe_retrieval(began, 0, 0)
            return RagAnswer(question=text, status=TerminationReason.NO_RESULTS)

        decisions = assess(text, results, self._policy)
        shown = tuple(decisions[:MAX_DECISIONS])
        accepted = [r for r, d in zip(results, decisions, strict=True) if d.accepted]
        self._observe_retrieval(began, len(results), len(accepted))
        if len(accepted) < self._policy.min_evidence_chunks:
            return RagAnswer(
                question=text, status=TerminationReason.INSUFFICIENT_EVIDENCE, decisions=shown
            )
        if self._reranker is not None:
            accepted = await self._reranker.rerank(text, accepted)

        selection = select_contexts(accepted[:wanted] if wanted else accepted, self._budget)
        if len(selection.selected) < self._policy.min_evidence_chunks:
            return RagAnswer(
                question=text,
                status=TerminationReason.CONTEXT_BUDGET_EXHAUSTED,
                decisions=shown,
                dropped_for_budget=len(selection.dropped),
            )
        contexts = selection.selected
        evidence = tuple(EvidenceItem.from_result(r, i) for i, r in enumerate(contexts, start=1))
        base = {
            "question": text,
            "decisions": shown,
            "evidence": evidence,
            "context_tokens_estimate": selection.tokens,
            "dropped_for_budget": len(selection.dropped),
        }
        return await self._generate(text, contexts, base)

    def _observe_retrieval(self, began: float, retrieved: int, accepted: int) -> None:
        if self._observer is not None:
            self._observer.retrieval(time.perf_counter() - began, retrieved, accepted)

    async def _generate(
        self, text: str, contexts: Sequence[RetrievalResult], base: dict[str, object]
    ) -> RagAnswer:
        """Call the provider with the selected contexts and turn the outcome into an answer."""
        try:
            response = await with_timeout(
                self._generator.generate(
                    GenerationRequest(
                        query=text, contexts=tuple(contexts), max_output_tokens=self._max_output
                    )
                ),
                seconds=self._timeout,
                stage=PipelineStage.GENERATE,
            )
        except PipelineException as exc:
            if exc.error.code is ErrorCode.INVALID_OUTPUT:  # the model replied, but unusably
                return RagAnswer(
                    **base,  # type: ignore[arg-type]
                    status=TerminationReason.GENERATION_REJECTED,
                    generation_invoked=True,
                    violations=(exc.error.message[:300],),
                )
            return self._failure(base, exc.error)
        except Exception as exc:
            return self._failure(
                base,
                PipelineError(
                    code=ErrorCode.INTERNAL,
                    stage=PipelineStage.GENERATE,
                    message=f"unexpected {type(exc).__name__} from the generation provider",
                ),
            )
        return await self._finish(base, response, contexts)

    def _failure(self, base: dict[str, object], error: PipelineError) -> RagAnswer:
        logger.warning("generation failed code=%s retryable=%s", error.code, error.retryable)
        return RagAnswer(
            **base,  # type: ignore[arg-type]
            status=TerminationReason.PROVIDER_FAILURE,
            generation_invoked=True,
            error=error,
        )

    async def _finish(
        self,
        base: dict[str, object],
        response: GenerationResponse,
        contexts: Sequence[RetrievalResult],
    ) -> RagAnswer:
        common = {
            **base,
            "generation_invoked": True,
            "model_id": response.model_id,
            "simulated": response.simulated,
            "usage": response.usage,
        }
        if response.finish_reason is FinishReason.NO_CONTEXT:
            return RagAnswer(**common, status=TerminationReason.MODEL_DECLINED)  # type: ignore[arg-type]
        violations = await self._validator.validate(response, contexts)
        if violations:
            logger.warning("generation rejected violations=%d", len(violations))
            return RagAnswer(
                **common,  # type: ignore[arg-type]
                status=TerminationReason.GENERATION_REJECTED,
                violations=tuple(v[:300] for v in violations[:20]),
            )
        return RagAnswer(
            **common,  # type: ignore[arg-type]
            status=TerminationReason.ANSWERED,
            answer=response.text,
            citations=response.citations,
            truncated=response.finish_reason is FinishReason.LENGTH,
        )
