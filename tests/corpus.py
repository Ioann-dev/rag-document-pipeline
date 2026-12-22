"""Helpers to build small indexed corpora for retrieval tests."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from rag_pipeline.chunking import ParagraphChunker
from rag_pipeline.domain import (
    Document,
    DocumentChunk,
    DocumentMetadata,
    DocumentSource,
    EmbeddingVector,
    MetadataAttribute,
    RawDocument,
    SourceKind,
)
from rag_pipeline.embeddings import HashingEmbeddingProvider
from rag_pipeline.processing import PlainTextParser


@dataclass(frozen=True)
class Prepared:
    document: Document
    chunks: list[DocumentChunk]
    vectors: list[EmbeddingVector]


def make_prepared(
    name: str,
    text: str,
    embedder: HashingEmbeddingProvider,
    *,
    media_type: str = "text/plain",
    tags: Sequence[str] = (),
    language: str | None = None,
    attributes: Mapping[str, str | int | float | bool] | None = None,
    title: str | None = None,
    max_chars: int = 200,
) -> Prepared:
    source = DocumentSource(
        uri=f"memory://{name}", kind=SourceKind.MEMORY, loader="t", media_type=media_type
    )
    metadata = DocumentMetadata(
        title=title,
        language=language,
        tags=tuple(tags),
        attributes=tuple(MetadataAttribute(key=k, value=v) for k, v in (attributes or {}).items()),
    )
    raw = RawDocument(source=source, data=text.encode(), metadata=metadata)
    document = PlainTextParser().parse(raw)
    chunks = ParagraphChunker(max_chars=max_chars).chunk(document)
    return Prepared(document, chunks, [])


async def embed_all(
    items: Sequence[Prepared], embedder: HashingEmbeddingProvider
) -> list[Prepared]:
    out = []
    for item in items:
        vectors = await embedder.embed([c.text for c in item.chunks])
        out.append(Prepared(item.document, item.chunks, vectors))
    return out
