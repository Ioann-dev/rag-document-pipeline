"""Composition root for local-document ingestion (still fully offline and simulated downstream)."""

import os
from dataclasses import dataclass

from rag_pipeline.chunking import (
    FixedSizeChunker,
    HeadingAwareChunker,
    ParagraphChunker,
    SentenceChunker,
    TextChunker,
)
from rag_pipeline.embeddings import EmbeddingProvider, HashingEmbeddingProvider
from rag_pipeline.generation import ExtractiveGenerationProvider, GenerationProvider
from rag_pipeline.infrastructure.config import Settings
from rag_pipeline.ingestion import LocalFileLoader
from rag_pipeline.ingestion.service import IngestionLimits, IngestionService
from rag_pipeline.processing import ParserLimits, build_default_parser
from rag_pipeline.retrieval import Retriever, VectorRetriever
from rag_pipeline.storage import InMemoryVectorStore, VectorStore


def parser_limits(settings: Settings) -> ParserLimits:
    """Map settings to parser safeguards."""
    return ParserLimits(
        max_extracted_chars=settings.max_extracted_chars,
        max_pdf_pages=settings.max_pdf_pages,
        max_docx_entries=settings.max_docx_entries,
        max_docx_uncompressed_bytes=settings.max_docx_uncompressed_bytes,
        max_compression_ratio=settings.max_compression_ratio,
    )


def build_chunker(settings: Settings) -> TextChunker:
    """Create the chunker named by ``settings.chunk_strategy``."""
    size, overlap, cap = (
        settings.chunk_size,
        settings.chunk_overlap,
        settings.max_chunks_per_document,
    )
    if settings.chunk_strategy == "fixed":
        return FixedSizeChunker(chunk_size=size, overlap=overlap, max_chunks=cap)
    if settings.chunk_strategy == "paragraph":
        return ParagraphChunker(max_chars=size, overlap_chars=overlap, max_chunks=cap)
    if settings.chunk_strategy == "sentence":
        return SentenceChunker(max_chars=size, overlap_chars=overlap, max_chunks=cap)
    return HeadingAwareChunker(max_chars=size, overlap_chars=overlap, max_chunks=cap)


@dataclass(frozen=True, slots=True)
class LocalPipeline:
    """Everything the CLI needs, typed by contract where a contract exists."""

    loader: LocalFileLoader
    service: IngestionService
    embedder: EmbeddingProvider
    store: VectorStore
    retriever: Retriever
    generator: GenerationProvider


def build_local_pipeline(
    settings: Settings, root: str | os.PathLike[str], *, preview_chunks: int = 0
) -> LocalPipeline:
    """Wire the local loader, real parsers and chunkers to the offline fake embedder/store."""
    loader = LocalFileLoader(
        root,
        max_bytes=settings.max_document_bytes,
        max_files=settings.max_batch_files,
        max_depth=settings.max_directory_depth,
    )
    embedder = HashingEmbeddingProvider(
        dimensions=settings.embedding_dimensions, max_batch_size=settings.embedding_batch_size
    )
    store = InMemoryVectorStore()
    service = IngestionService(
        loader=loader,
        parser=build_default_parser(parser_limits(settings)),
        chunker=build_chunker(settings),
        embedder=embedder,
        store=store,
        limits=IngestionLimits(
            max_batch_size=settings.max_batch_files,
            max_concurrency=settings.max_concurrency,
            document_timeout_seconds=settings.document_timeout_seconds,
            embedding_batch_size=settings.embedding_batch_size,
            preview_chunks=preview_chunks,
        ),
        chunker_fingerprint=(
            f"{settings.chunk_strategy}/{settings.chunk_size}/{settings.chunk_overlap}"
            f"/{settings.max_chunks_per_document}"
        ),
    )
    return LocalPipeline(
        loader=loader,
        service=service,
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
