"""Generation provider contract."""

from typing import Protocol, runtime_checkable

from rag_pipeline.domain import GenerationRequest, GenerationResponse


@runtime_checkable
class GenerationProvider(Protocol):
    """Produces a grounded, cited answer. Responses must declare ``simulated``."""

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Answer ``request`` using only ``request.contexts``."""
        ...
