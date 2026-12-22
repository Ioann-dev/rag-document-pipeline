"""UTF-8 plain-text parser."""

from rag_pipeline.domain import (
    Document,
    ErrorCode,
    PipelineException,
    PipelineStage,
    RawDocument,
)

_SUPPORTED = frozenset({"text/plain", "text/markdown"})


class PlainTextParser:
    """Strictly decodes UTF-8 text. Normalisation is deliberately left to Phase 2."""

    def supports(self, media_type: str | None) -> bool:
        """Plain text and Markdown are accepted; unknown media types are not."""
        return media_type in _SUPPORTED

    def parse(self, raw: RawDocument) -> Document:
        """Decode ``raw`` and build a :class:`Document`."""
        uri = raw.source.uri
        if not self.supports(raw.source.media_type):
            raise PipelineException.of(
                ErrorCode.UNSUPPORTED,
                PipelineStage.PARSE,
                f"unsupported media type {raw.source.media_type!r}",
                source_uri=uri,
            )
        try:
            text = raw.data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PipelineException.of(
                ErrorCode.INVALID_INPUT,
                PipelineStage.PARSE,
                "content is not valid UTF-8",
                source_uri=uri,
            ) from exc
        if "\x00" in text or not text.strip():
            raise PipelineException.of(
                ErrorCode.INVALID_INPUT,
                PipelineStage.PARSE,
                "content is blank or contains NUL characters",
                source_uri=uri,
            )
        return Document.create(source=raw.source, content=text, metadata=raw.metadata)
