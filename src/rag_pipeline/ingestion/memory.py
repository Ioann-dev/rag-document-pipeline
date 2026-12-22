"""In-memory loader for offline use and tests."""

from collections.abc import Mapping

from rag_pipeline.domain import (
    DocumentSource,
    ErrorCode,
    PipelineException,
    PipelineStage,
    RawDocument,
    SourceKind,
)


class InMemoryDocumentLoader:
    """Serves pre-registered text from a dict; no I/O is ever performed."""

    name = "in-memory-loader"

    def __init__(self, documents: Mapping[str, str | bytes], *, max_bytes: int) -> None:
        if max_bytes < 1:
            msg = "max_bytes must be positive"
            raise ValueError(msg)
        self._documents = dict(documents)
        self._max_bytes = max_bytes

    async def load(self, location: str) -> RawDocument:
        """Return the payload registered under ``location``."""
        uri = f"memory://{location}"
        if location not in self._documents:
            raise PipelineException.of(
                ErrorCode.NOT_FOUND,
                PipelineStage.LOAD,
                "no such in-memory document",
                source_uri=uri,
            )
        payload = self._documents[location]
        data = payload.encode("utf-8") if isinstance(payload, str) else payload
        if len(data) > self._max_bytes:
            raise PipelineException.of(
                ErrorCode.LIMIT_EXCEEDED,
                PipelineStage.LOAD,
                f"document is {len(data)} bytes; the limit is {self._max_bytes}",
                source_uri=uri,
            )
        source = DocumentSource(
            uri=uri, kind=SourceKind.MEMORY, loader=self.name, media_type="text/plain"
        )
        return RawDocument(source=source, data=data)
