"""Protocol compatibility: adapters satisfy contracts, and incompatible objects do not."""

import pytest

from rag_pipeline.chunking import FixedSizeChunker, TextChunker
from rag_pipeline.embeddings import EmbeddingProvider, HashingEmbeddingProvider
from rag_pipeline.generation import ExtractiveGenerationProvider, GenerationProvider
from rag_pipeline.ingestion import DocumentLoader, InMemoryDocumentLoader
from rag_pipeline.processing import DocumentParser, PlainTextParser
from rag_pipeline.retrieval import Retriever, VectorRetriever
from rag_pipeline.storage import InMemoryVectorStore, VectorStore


def test_offline_adapters_satisfy_every_contract() -> None:
    embedder = HashingEmbeddingProvider(dimensions=8)
    store = InMemoryVectorStore()
    assert isinstance(InMemoryDocumentLoader({}, max_bytes=1), DocumentLoader)
    assert isinstance(PlainTextParser(), DocumentParser)
    assert isinstance(FixedSizeChunker(chunk_size=10, overlap=1), TextChunker)
    assert isinstance(embedder, EmbeddingProvider)
    assert isinstance(store, VectorStore)
    assert isinstance(VectorRetriever(embedder, store, max_query_chars=1, max_top_k=1), Retriever)
    assert isinstance(ExtractiveGenerationProvider(), GenerationProvider)


@pytest.mark.parametrize(
    "contract",
    [
        DocumentLoader,
        DocumentParser,
        TextChunker,
        EmbeddingProvider,
        VectorStore,
        Retriever,
        GenerationProvider,
    ],
)
def test_unrelated_objects_do_not_satisfy_contracts(contract: type) -> None:
    assert not isinstance(object(), contract)
