"""Small builders shared by tests."""

from rag_pipeline.domain import (
    Document,
    DocumentChunk,
    DocumentMetadata,
    DocumentSource,
    RetrievalResult,
    SourceKind,
)

TEXT = "Alpha beta gamma. Delta epsilon zeta. Eta theta iota."


def make_source(
    uri: str = "memory://a.txt", kind: SourceKind = SourceKind.MEMORY
) -> DocumentSource:
    return DocumentSource(uri=uri, kind=kind, loader="test-loader", media_type="text/plain")


def make_document(
    content: str = TEXT, uri: str = "memory://a.txt", metadata: DocumentMetadata | None = None
) -> Document:
    return Document.create(source=make_source(uri), content=content, metadata=metadata)


def make_chunk(
    document: Document | None = None, *, index: int = 0, start: int = 0, end: int = 17
) -> DocumentChunk:
    return DocumentChunk.from_document(
        document or make_document(), index=index, start=start, end=end
    )


def make_result(
    chunk: DocumentChunk | None = None, *, score: float = 0.5, rank: int = 1
) -> RetrievalResult:
    return RetrievalResult(
        chunk=chunk or make_chunk(), score=score, rank=rank, retriever="test-retriever"
    )
