"""Context selection under an explicit token budget."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated

from pydantic import Field

from rag_pipeline.domain import RetrievalResult
from rag_pipeline.domain.primitives import DomainModel

CHARS_PER_TOKEN = 4
PER_SOURCE_OVERHEAD_TOKENS = 24  # delimiters and provenance header around each source


def estimate_tokens(text: str) -> int:
    """A deliberately simple estimate: ``ceil(characters / 4)``.

    No tokenizer is bundled, so this is a heuristic that is only roughly right for English
    prose and can be far off for code or CJK text. The budget therefore leaves headroom;
    provider-reported usage is the ground truth.
    """
    return math.ceil(len(text) / CHARS_PER_TOKEN)


class ContextBudget(DomainModel):
    """Limits on what may be placed in the prompt."""

    max_contexts: Annotated[int, Field(ge=1, le=50)] = 6
    max_context_tokens: Annotated[int, Field(ge=16, le=200_000)] = 3000


@dataclass(frozen=True, slots=True)
class Selection:
    """Chunks that fit, those that did not, and the estimated tokens used."""

    selected: tuple[RetrievalResult, ...]
    dropped: tuple[RetrievalResult, ...]
    tokens: int


def select_contexts(results: Sequence[RetrievalResult], budget: ContextBudget) -> Selection:
    """Take results in rank order while they fit. Nothing is ever truncated.

    A chunk that would overflow the remaining token budget (or the context count) is dropped
    whole and recorded; later, smaller chunks may still fit.
    """
    selected: list[RetrievalResult] = []
    dropped: list[RetrievalResult] = []
    used = 0
    for result in results:
        cost = estimate_tokens(result.chunk.text) + PER_SOURCE_OVERHEAD_TOKENS
        if len(selected) >= budget.max_contexts or used + cost > budget.max_context_tokens:
            dropped.append(result)
            continue
        selected.append(result)
        used += cost
    return Selection(tuple(selected), tuple(dropped), used)
