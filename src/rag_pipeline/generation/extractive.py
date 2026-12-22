"""Simulated generation provider: stitches retrieved text together. No model is called."""

import re

from rag_pipeline.domain import (
    Citation,
    FinishReason,
    GenerationRequest,
    GenerationResponse,
)

_MARKER_LIKE = re.compile(r"\[(\d{1,3})\]")


def _defuse(text: str) -> str:
    """Rewrite ``[n]`` in quoted text as ``(n)`` so documents cannot forge citation markers."""
    return _MARKER_LIKE.sub(r"(\1)", text)


SIMULATION_BANNER = "[SIMULATED - extractive offline adapter, not a language model]"


class ExtractiveGenerationProvider:
    """Builds an answer by quoting the top contexts with ``[n]`` markers.

    Output length is capped by approximating one token per whitespace-delimited word.
    """

    model_id = "fake-extractive-v1"

    def __init__(self, *, max_excerpt_chars: int = 200) -> None:
        self._max_excerpt_chars = max_excerpt_chars

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Answer from ``request.contexts`` only."""
        if not request.contexts:
            return GenerationResponse(
                text=f"{SIMULATION_BANNER} No relevant context was retrieved; no answer is given.",
                model_id=self.model_id,
                simulated=True,
                finish_reason=FinishReason.NO_CONTEXT,
            )
        citations = tuple(
            Citation.from_result(result, label=label, max_excerpt_chars=self._max_excerpt_chars)
            for label, result in enumerate(request.contexts, start=1)
        )
        body = " ".join(f"{_defuse(c.excerpt)} [{c.label}]" for c in citations)
        words = f"{SIMULATION_BANNER} {body}".split()
        truncated = len(words) > request.max_output_tokens
        return GenerationResponse(
            text=" ".join(words[: request.max_output_tokens]),
            citations=citations,
            model_id=self.model_id,
            simulated=True,
            finish_reason=FinishReason.LENGTH if truncated else FinishReason.STOP,
        )
