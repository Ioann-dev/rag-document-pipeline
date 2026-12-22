"""Parser contract."""

from typing import Protocol, runtime_checkable

from rag_pipeline.domain import Document, RawDocument


@runtime_checkable
class DocumentParser(Protocol):
    """Turns a raw payload into a validated :class:`Document`.

    Parsing is CPU-bound and therefore synchronous.
    """

    def supports(self, media_type: str | None) -> bool:
        """Whether this parser can handle ``media_type``."""
        ...

    def parse(self, raw: RawDocument) -> Document:
        """Parse ``raw`` or raise ``PipelineException`` (stage ``parse``)."""
        ...
