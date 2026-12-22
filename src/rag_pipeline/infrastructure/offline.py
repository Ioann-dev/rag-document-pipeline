"""Dependency-injection wiring and ingestion for the offline adapters."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from rag_pipeline.chunking import FixedSizeChunker, TextChunker
from rag_pipeline.domain import (
    ErrorCode,
    PipelineException,
    PipelineStage,
    ProcessingRecord,
    ProcessingStatus,
)
from rag_pipeline.embeddings import EmbeddingProvider, HashingEmbeddingProvider
from rag_pipeline.generation import ExtractiveGenerationProvider, GenerationProvider
from rag_pipeline.infrastructure.config import Settings
from rag_pipeline.infrastructure.limits import gather_bounded
from rag_pipeline.ingestion import DocumentLoader, InMemoryDocumentLoader
from rag_pipeline.processing import DocumentParser, PlainTextParser
from rag_pipeline.retrieval import Retriever, VectorRetriever
from rag_pipeline.storage import InMemoryVectorStore, VectorStore


@dataclass(frozen=True, slots=True)
class Components:
    """Pipeline collaborators, typed by contract rather than by implementation."""

    loader: DocumentLoader
    parser: DocumentParser
    chunker: TextChunker
    embedder: EmbeddingProvider
    store: VectorStore
    retriever: Retriever
    generator: GenerationProvider


def build_offline_components(settings: Settings, corpus: Mapping[str, str | bytes]) -> Components:
    """Wire fully offline, deterministic adapters from ``settings`` and an in-memory corpus."""
    embedder = HashingEmbeddingProvider(
        dimensions=settings.embedding_dimensions, max_batch_size=settings.embedding_batch_size
    )
    store = InMemoryVectorStore()
    return Components(
        loader=InMemoryDocumentLoader(corpus, max_bytes=settings.max_document_bytes),
        parser=PlainTextParser(),
        chunker=FixedSizeChunker(chunk_size=settings.chunk_size, overlap=settings.chunk_overlap),
        embedder=embedder,
        store=store,
        retriever=VectorRetriever(
            embedder,
            store,
            max_query_chars=settings.max_query_chars,
            max_top_k=settings.max_top_k,
        ),
        generator=ExtractiveGenerationProvider(),
    )


async def _ingest_one(
    components: Components, settings: Settings, location: str
) -> ProcessingRecord:
    record = ProcessingRecord(source_uri=f"memory://{location}")
    try:
        raw = await components.loader.load(location)
        record = record.advance(ProcessingStatus.LOADED)
        document = components.parser.parse(raw)
        record = record.advance(ProcessingStatus.PARSED)
        chunks = list(components.chunker.chunk(document))
        if not chunks:
            raise PipelineException.of(
                ErrorCode.INVALID_INPUT,
                PipelineStage.CHUNK,
                "document produced no chunks",
                source_uri=raw.source.uri,
                document_id=document.document_id,
            )
        record = record.advance(ProcessingStatus.CHUNKED)
        vectors = []
        batch = settings.embedding_batch_size
        for start in range(0, len(chunks), batch):
            vectors.extend(
                await components.embedder.embed([c.text for c in chunks[start : start + batch]])
            )
        record = record.advance(ProcessingStatus.EMBEDDED)
        await components.store.upsert(chunks, vectors)
        return record.advance(ProcessingStatus.INDEXED)
    except PipelineException as exc:
        return record.fail(exc.error)


async def ingest_locations(
    components: Components, settings: Settings, locations: Sequence[str]
) -> tuple[ProcessingRecord, ...]:
    """Ingest locations with bounded concurrency; a failing source is recorded, not fatal."""
    records = await gather_bounded(
        [lambda loc=loc: _ingest_one(components, settings, loc) for loc in locations],
        limit=settings.max_concurrency,
    )
    return tuple(records)
