import math

import pytest
from pydantic import ValidationError

from rag_pipeline.domain import (
    Citation,
    DocumentMetadata,
    EmbeddingVector,
    ErrorCode,
    FinishReason,
    GenerationRequest,
    GenerationResponse,
    PipelineError,
    PipelineException,
    PipelineStage,
    ProcessingRecord,
    ProcessingStatus,
    RetrievalQuery,
)
from tests.factories import make_chunk, make_document, make_result


def vec(*values: float, model: str = "m1") -> EmbeddingVector:
    return EmbeddingVector(model_id=model, values=values)


class TestEmbeddingVector:
    def test_basic_properties(self) -> None:
        v = vec(3.0, 4.0)
        assert v.dimensions == 2
        assert v.norm == 5.0

    @pytest.mark.parametrize("values", [(), (0.0, 0.0), (math.nan, 1.0), (math.inf, 1.0)])
    def test_rejects_empty_zero_and_non_finite(self, values: tuple[float, ...]) -> None:
        with pytest.raises(ValidationError):
            EmbeddingVector(model_id="m", values=values)

    def test_rejects_overflowing_magnitude(self) -> None:
        with pytest.raises(ValidationError, match="too large"):
            vec(1e200, 1e200)

    def test_rejects_too_many_dimensions(self) -> None:
        with pytest.raises(ValidationError):
            EmbeddingVector(model_id="m", values=(1.0,) * 4097)

    def test_rejects_bad_model_id(self) -> None:
        with pytest.raises(ValidationError):
            vec(1.0, model="bad id!")

    def test_cosine_similarity_known_values(self) -> None:
        assert vec(1.0, 0.0).cosine_similarity(vec(1.0, 0.0)) == pytest.approx(1.0)
        assert vec(1.0, 0.0).cosine_similarity(vec(0.0, 1.0)) == pytest.approx(0.0)
        assert vec(1.0, 0.0).cosine_similarity(vec(-1.0, 0.0)) == pytest.approx(-1.0)
        assert vec(1.0, 1.0).cosine_similarity(vec(1.0, 0.0)) == pytest.approx(math.sqrt(0.5))

    def test_cosine_is_clamped_against_rounding(self) -> None:
        v = vec(0.1, 0.2, 0.3)
        assert -1.0 <= v.cosine_similarity(v) <= 1.0

    @pytest.mark.parametrize("other", [vec(1.0, 0.0, 0.0), vec(1.0, 0.0, model="m2")])
    def test_cosine_rejects_incomparable_vectors(self, other: EmbeddingVector) -> None:
        with pytest.raises(PipelineException) as info:
            vec(1.0, 0.0).cosine_similarity(other)
        assert info.value.error.code is ErrorCode.INVALID_INPUT


class TestRetrievalModels:
    def test_query_defaults(self) -> None:
        q = RetrievalQuery(text="hello")
        assert (q.top_k, q.min_score, q.document_ids) == (5, 0.0, None)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"text": "   "},
            {"text": "x" * 2001},
            {"text": "ok", "top_k": 0},
            {"text": "ok", "top_k": 101},
            {"text": "ok", "min_score": 1.5},
            {"text": "ok", "min_score": -1.5},
            {"text": "ok", "document_ids": frozenset()},
            {"text": "ok", "document_ids": frozenset({"not-an-id"})},
        ],
    )
    def test_query_rejects_invalid(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            RetrievalQuery(**kwargs)  # type: ignore[arg-type]

    def test_query_accepts_boundary_values(self) -> None:
        assert RetrievalQuery(text="x" * 2000, top_k=100, min_score=-1.0).top_k == 100

    def test_result_validation_and_rank_copy(self) -> None:
        result = make_result(rank=1)
        moved = result.with_rank(4)
        assert (moved.rank, moved.chunk, moved.score) == (4, result.chunk, result.score)
        with pytest.raises(ValidationError):
            make_result(rank=0)
        with pytest.raises(ValidationError):
            make_result(score=math.nan)
        with pytest.raises(ValidationError):
            make_result(score=math.inf)


class TestCitation:
    def test_from_result_preserves_provenance(self) -> None:
        doc = make_document(metadata=DocumentMetadata(title="Greek"))
        chunk = make_chunk(doc, start=0, end=17)
        citation = Citation.from_result(make_result(chunk), label=2)
        assert citation.label == 2
        assert citation.chunk_id == chunk.chunk_id
        assert citation.document_id == doc.document_id
        assert citation.source_uri == "memory://a.txt"
        assert citation.title == "Greek"
        assert (citation.start_char, citation.end_char) == (0, 17)
        assert citation.excerpt == "Alpha beta gamma."

    def test_excerpt_is_whitespace_normalised_and_truncated(self) -> None:
        doc = make_document(content="a   b\n\nc " + "word " * 50)
        chunk = make_chunk(doc, start=0, end=len(doc.content))
        citation = Citation.from_result(make_result(chunk), label=1, max_excerpt_chars=12)
        assert citation.excerpt == "a b c word w"

    def test_rejects_invalid_spans_and_excerpts(self) -> None:
        good = Citation.from_result(make_result(), label=1)
        with pytest.raises(ValidationError, match="greater than start"):
            Citation(**{**good.model_dump(), "start_char": 9, "end_char": 9})
        with pytest.raises(ValidationError, match="longer than"):
            Citation(**{**good.model_dump(), "end_char": good.start_char + 3})
        with pytest.raises(ValidationError):
            Citation(**{**good.model_dump(), "label": 0})


class TestGeneration:
    def test_request_bounds(self) -> None:
        with pytest.raises(ValidationError):
            GenerationRequest(query=" ")
        with pytest.raises(ValidationError):
            GenerationRequest(query="q", max_output_tokens=0)
        with pytest.raises(ValidationError):
            GenerationRequest(query="q", max_output_tokens=4097)
        with pytest.raises(ValidationError):
            GenerationRequest(query="q", instructions=" ")

    def test_request_rejects_duplicate_contexts(self) -> None:
        result = make_result()
        with pytest.raises(ValidationError, match="same chunk twice"):
            GenerationRequest(query="q", contexts=(result, result.with_rank(2)))

    def test_request_rejects_too_many_contexts(self) -> None:
        doc = make_document(content="word " * 400)
        results = tuple(
            make_result(make_chunk(doc, index=i, start=i * 5, end=i * 5 + 5), rank=i + 1)
            for i in range(51)
        )
        with pytest.raises(ValidationError):
            GenerationRequest(query="q", contexts=results)

    def test_response_requires_explicit_simulated_flag(self) -> None:
        with pytest.raises(ValidationError, match="simulated"):
            GenerationResponse(text="a", model_id="m", finish_reason=FinishReason.STOP)  # type: ignore[call-arg]

    def test_response_rejects_duplicate_labels(self) -> None:
        c = Citation.from_result(make_result(), label=1)
        with pytest.raises(ValidationError, match="unique"):
            GenerationResponse(
                text="a",
                citations=(c, c),
                model_id="m",
                simulated=True,
                finish_reason=FinishReason.STOP,
            )

    def test_no_context_response_cannot_cite(self) -> None:
        c = Citation.from_result(make_result(), label=1)
        with pytest.raises(ValidationError, match="no_context"):
            GenerationResponse(
                text="a",
                citations=(c,),
                model_id="m",
                simulated=True,
                finish_reason=FinishReason.NO_CONTEXT,
            )


class TestErrors:
    def test_exception_carries_structured_error(self) -> None:
        exc = PipelineException.of(
            ErrorCode.TIMEOUT,
            PipelineStage.EMBED,
            "too slow",
            retryable=True,
            source_uri="memory://a",
        )
        assert exc.error.retryable is True
        assert exc.error.source_uri == "memory://a"
        assert str(exc) == "[embed/timeout] too slow"

    def test_error_is_immutable_and_validated(self) -> None:
        error = PipelineError(code=ErrorCode.INTERNAL, stage=PipelineStage.PIPELINE, message=" x ")
        assert error.message == "x"
        assert error.retryable is False
        with pytest.raises(ValidationError):
            error.message = "y"  # type: ignore[misc]
        with pytest.raises(ValidationError):
            PipelineError(code=ErrorCode.INTERNAL, stage=PipelineStage.PIPELINE, message="  ")
        with pytest.raises(ValidationError):
            PipelineError(
                code=ErrorCode.INTERNAL,
                stage=PipelineStage.PIPELINE,
                message="m",
                document_id="bad",
            )


class TestProcessingStatus:
    def test_happy_path_is_strictly_sequential(self) -> None:
        order = [s for s in ProcessingStatus if s is not ProcessingStatus.FAILED]
        for i, status in enumerate(order[:-1]):
            assert status.can_transition_to(order[i + 1])
            for later in order[i + 2 :]:
                assert not status.can_transition_to(later)

    def test_terminal_states_cannot_transition(self) -> None:
        for status in (ProcessingStatus.INDEXED, ProcessingStatus.FAILED):
            assert status.is_terminal
            assert not any(status.can_transition_to(t) for t in ProcessingStatus)
        assert not ProcessingStatus.PENDING.is_terminal

    def test_record_advances_and_fails(self) -> None:
        record = ProcessingRecord(source_uri="memory://a")
        record = record.advance(ProcessingStatus.LOADED)
        assert record.status is ProcessingStatus.LOADED
        error = PipelineError(
            code=ErrorCode.INVALID_INPUT, stage=PipelineStage.PARSE, message="bad"
        )
        failed = record.fail(error)
        assert failed.status is ProcessingStatus.FAILED
        assert failed.error == error

    def test_record_rejects_skips_and_fail_via_advance(self) -> None:
        record = ProcessingRecord(source_uri="memory://a")
        with pytest.raises(PipelineException, match="illegal status transition"):
            record.advance(ProcessingStatus.PARSED)
        with pytest.raises(PipelineException, match="illegal status transition"):
            record.advance(ProcessingStatus.FAILED)

    def test_cannot_fail_terminal_record(self) -> None:
        error = PipelineError(code=ErrorCode.INTERNAL, stage=PipelineStage.PIPELINE, message="x")
        failed = ProcessingRecord(source_uri="memory://a").fail(error)
        with pytest.raises(PipelineException, match="already failed"):
            failed.fail(error)

    def test_error_iff_failed_invariant(self) -> None:
        error = PipelineError(code=ErrorCode.INTERNAL, stage=PipelineStage.PIPELINE, message="x")
        with pytest.raises(ValidationError, match="error must be present"):
            ProcessingRecord(source_uri="memory://a", status=ProcessingStatus.FAILED)
        with pytest.raises(ValidationError, match="error must be present"):
            ProcessingRecord(source_uri="memory://a", status=ProcessingStatus.LOADED, error=error)
