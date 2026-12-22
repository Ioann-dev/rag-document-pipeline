"""The strict structured output both LLM providers are asked for, and its validation."""

import json
from collections.abc import Sequence
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rag_pipeline.domain import (
    Citation,
    ErrorCode,
    FinishReason,
    GenerationResponse,
    PipelineException,
    PipelineStage,
    RetrievalResult,
    TokenUsage,
)

DECLINED_TEXT = "The provided sources do not contain enough information to answer."

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "description": "The answer, using inline [n] markers for the sources it relies on.",
        },
        "citations": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "The numbers n of every source cited with a [n] marker.",
        },
        "insufficient_evidence": {
            "type": "boolean",
            "description": "True if the sources do not contain the answer.",
        },
    },
    "required": ["answer", "citations", "insufficient_evidence"],
    "additionalProperties": False,
}


class ModelOutput(BaseModel):
    """What the model must return. Unknown fields and wrong types are rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    answer: Annotated[str, Field(max_length=20_000)]
    citations: Annotated[list[int], Field(max_length=50)]
    insufficient_evidence: bool


def invalid_output(reason: str) -> PipelineException:
    """The typed error for any unusable model output (never contains the output itself)."""
    return PipelineException.of(
        ErrorCode.INVALID_OUTPUT, PipelineStage.GENERATE, f"invalid model output: {reason}"
    )


def parse_model_output(raw: str | dict[str, Any]) -> ModelOutput:
    """Parse and strictly validate the model's structured output."""
    try:
        payload = json.loads(raw) if isinstance(raw, str) else raw
        return ModelOutput.model_validate(payload)
    except (ValueError, ValidationError):  # JSONDecodeError is a ValueError
        raise invalid_output("not valid JSON for the required schema") from None


def to_response(
    output: ModelOutput,
    contexts: Sequence[RetrievalResult],
    *,
    model_id: str,
    usage: TokenUsage | None,
) -> GenerationResponse:
    """Turn validated model output into a ``GenerationResponse`` with citations built from the
    *supplied* contexts only. Labels outside ``1..len(contexts)`` are fabricated sources."""
    if output.insufficient_evidence:
        return GenerationResponse(
            text=DECLINED_TEXT,
            model_id=model_id,
            simulated=False,
            finish_reason=FinishReason.NO_CONTEXT,
            usage=usage,
        )
    if not output.answer.strip():
        raise invalid_output("empty answer")
    labels = output.citations
    if not labels:
        raise invalid_output("an answer without citations")
    if len(set(labels)) != len(labels):
        raise invalid_output("duplicate citation numbers")
    unknown = [n for n in labels if not 1 <= n <= len(contexts)]
    if unknown:
        raise invalid_output(f"citation {unknown[0]} refers to a source that was not provided")
    citations = tuple(Citation.from_result(contexts[n - 1], label=n) for n in sorted(labels))
    return GenerationResponse(
        text=output.answer,
        citations=citations,
        model_id=model_id,
        simulated=False,
        finish_reason=FinishReason.STOP,
        usage=usage,
    )
