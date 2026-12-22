"""Loader contract."""

from typing import Protocol, runtime_checkable

from rag_pipeline.domain import RawDocument


@runtime_checkable
class DocumentLoader(Protocol):
    """Fetches raw bytes plus provenance for a location.

    Implementations must enforce their own size limits and raise
    ``PipelineException`` (stage ``load``) rather than return partial data.
    """

    async def load(self, location: str) -> RawDocument:
        """Load the document stored at ``location``."""
        ...
