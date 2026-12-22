import pytest
from pydantic import ValidationError

from rag_pipeline.chunking import FixedSizeChunker
from rag_pipeline.domain import (
    DocumentSource,
    ErrorCode,
    FinishReason,
    GenerationRequest,
    PipelineException,
    RawDocument,
    RetrievalQuery,
    SourceKind,
)
from rag_pipeline.embeddings import HashingEmbeddingProvider
from rag_pipeline.evaluation import RetrievalCase, evaluate_retrieval
from rag_pipeline.generation import ExtractiveGenerationProvider
from rag_pipeline.generation.extractive import SIMULATION_BANNER
from rag_pipeline.ingestion import InMemoryDocumentLoader
from rag_pipeline.processing import PlainTextParser
from rag_pipeline.retrieval import VectorRetriever
from rag_pipeline.storage import InMemoryVectorStore
from tests.factories import make_chunk, make_document, make_result, make_source


def code_of(info: pytest.ExceptionInfo[PipelineException]) -> ErrorCode:
    return info.value.error.code


class TestLoader:
    async def test_loads_str_and_bytes_with_provenance(self) -> None:
        loader = InMemoryDocumentLoader({"a": "héllo", "b": b"raw"}, max_bytes=100)
        raw = await loader.load("a")
        assert raw.data == "héllo".encode()
        assert raw.source.uri == "memory://a"
        assert raw.source.kind is SourceKind.MEMORY
        assert raw.source.loader == "in-memory-loader"
        assert (await loader.load("b")).data == b"raw"

    async def test_missing_location(self) -> None:
        with pytest.raises(PipelineException) as info:
            await InMemoryDocumentLoader({}, max_bytes=10).load("nope")
        assert code_of(info) is ErrorCode.NOT_FOUND
        assert info.value.error.source_uri == "memory://nope"

    async def test_size_limit_boundary(self) -> None:
        loader = InMemoryDocumentLoader({"ok": "x" * 10, "big": "x" * 11}, max_bytes=10)
        assert len((await loader.load("ok")).data) == 10
        with pytest.raises(PipelineException) as info:
            await loader.load("big")
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED

    async def test_limit_counts_bytes_not_characters(self) -> None:
        loader = InMemoryDocumentLoader({"u": "é" * 6}, max_bytes=10)
        with pytest.raises(PipelineException):
            await loader.load("u")

    def test_rejects_non_positive_limit(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            InMemoryDocumentLoader({}, max_bytes=0)

    async def test_does_not_alias_caller_mapping(self) -> None:
        source = {"a": "one"}
        loader = InMemoryDocumentLoader(source, max_bytes=10)
        source["a"] = "two"
        assert (await loader.load("a")).data == b"one"


class TestParser:
    def raw(self, data: bytes, media_type: str | None = "text/plain") -> RawDocument:
        source = DocumentSource(
            uri="memory://p", kind=SourceKind.MEMORY, loader="t", media_type=media_type
        )
        return RawDocument(source=source, data=data)

    def test_parses_text_and_markdown(self) -> None:
        parser = PlainTextParser()
        assert parser.parse(self.raw(b"hello")).content == "hello"
        assert parser.parse(self.raw(b"# hi", "text/markdown")).content == "# hi"

    def test_supports(self) -> None:
        parser = PlainTextParser()
        assert parser.supports("text/plain")
        assert not parser.supports("application/pdf")
        assert not parser.supports(None)

    def test_parse_is_deterministic(self) -> None:
        parser = PlainTextParser()
        assert parser.parse(self.raw(b"same")) == parser.parse(self.raw(b"same"))

    @pytest.mark.parametrize(
        ("data", "media_type", "code"),
        [
            (b"\xff\xfe\x00bad", "text/plain", ErrorCode.INVALID_INPUT),
            (b"   \n", "text/plain", ErrorCode.INVALID_INPUT),
            (b"a\x00b", "text/plain", ErrorCode.INVALID_INPUT),
            (b"x", "application/pdf", ErrorCode.UNSUPPORTED),
            (b"x", None, ErrorCode.UNSUPPORTED),
        ],
    )
    def test_rejections(self, data: bytes, media_type: str | None, code: ErrorCode) -> None:
        with pytest.raises(PipelineException) as info:
            PlainTextParser().parse(self.raw(data, media_type))
        assert code_of(info) is code
        assert info.value.error.source_uri == "memory://p"


class TestChunker:
    def test_rejects_invalid_parameters(self) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            FixedSizeChunker(chunk_size=0, overlap=0)
        with pytest.raises(ValueError, match="overlap"):
            FixedSizeChunker(chunk_size=10, overlap=10)
        with pytest.raises(ValueError, match="overlap"):
            FixedSizeChunker(chunk_size=10, overlap=-1)

    def test_short_document_yields_single_chunk(self) -> None:
        doc = make_document(content="short text")
        (chunk,) = FixedSizeChunker(chunk_size=100, overlap=10).chunk(doc)
        assert (chunk.start_char, chunk.end_char, chunk.index) == (0, 10, 0)

    def test_windows_overlap_and_cover_content(self) -> None:
        doc = make_document(content="abcdefghij" * 3)  # 30 chars
        chunks = FixedSizeChunker(chunk_size=12, overlap=4).chunk(doc)
        assert [(c.start_char, c.end_char) for c in chunks] == [
            (0, 12),
            (8, 20),
            (16, 28),
            (24, 30),
        ]
        assert [c.index for c in chunks] == [0, 1, 2, 3]
        assert all(c.matches(doc) for c in chunks)
        assert chunks[0].text[-4:] == chunks[1].text[:4]

    def test_exact_multiple_has_no_empty_tail(self) -> None:
        chunks = FixedSizeChunker(chunk_size=10, overlap=0).chunk(make_document(content="a" * 20))
        assert [(c.start_char, c.end_char) for c in chunks] == [(0, 10), (10, 20)]

    def test_whitespace_only_windows_are_skipped_with_contiguous_indexes(self) -> None:
        doc = make_document(content="aaaa" + " " * 8 + "bbbb")
        chunks = FixedSizeChunker(chunk_size=4, overlap=0).chunk(doc)
        assert [c.text for c in chunks] == ["aaaa", "bbbb"]
        assert [c.index for c in chunks] == [0, 1]
        assert chunks[1].start_char == 12

    def test_is_deterministic(self) -> None:
        doc = make_document()
        chunker = FixedSizeChunker(chunk_size=20, overlap=5)
        assert chunker.chunk(doc) == chunker.chunk(doc)


class TestEmbedder:
    async def test_vectors_are_deterministic_normalised_and_tagged(self) -> None:
        embedder = HashingEmbeddingProvider(dimensions=32)
        (a,), (b,) = await embedder.embed(["Hello, World"]), await embedder.embed(["hello world"])
        assert a == b
        assert a.model_id == embedder.model_id == "fake-hashing-v1"
        assert a.dimensions == embedder.dimensions == 32
        assert a.norm == pytest.approx(1.0)

    async def test_lexical_overlap_orders_similarity(self) -> None:
        embedder = HashingEmbeddingProvider(dimensions=512)
        base, near, far = await embedder.embed(
            ["red apple pie", "red apple tart", "quantum chromodynamics lecture"]
        )
        assert base.cosine_similarity(near) > base.cosine_similarity(far)

    async def test_batch_limit_boundary(self) -> None:
        embedder = HashingEmbeddingProvider(dimensions=8, max_batch_size=2)
        assert len(await embedder.embed(["a b", "c d"])) == 2
        with pytest.raises(PipelineException) as info:
            await embedder.embed(["a", "b", "c"])
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED

    async def test_empty_batch_returns_empty_list(self) -> None:
        assert await HashingEmbeddingProvider(dimensions=8).embed([]) == []

    async def test_text_without_tokens_is_rejected(self) -> None:
        with pytest.raises(PipelineException) as info:
            await HashingEmbeddingProvider(dimensions=8).embed(["?!..."])
        assert code_of(info) is ErrorCode.INVALID_INPUT

    def test_rejects_invalid_construction(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            HashingEmbeddingProvider(dimensions=0)
        with pytest.raises(ValueError, match="positive"):
            HashingEmbeddingProvider(dimensions=8, max_batch_size=0)


class TestStore:
    async def populated(self) -> tuple[InMemoryVectorStore, HashingEmbeddingProvider]:
        embedder = HashingEmbeddingProvider(dimensions=256)
        store = InMemoryVectorStore()
        docs = {
            "a": make_document(content="apples and oranges are fruit", uri="memory://a"),
            "b": make_document(content="cars and trucks are vehicles", uri="memory://b"),
        }
        for doc in docs.values():
            chunk = make_chunk(doc, start=0, end=len(doc.content))
            await store.upsert([chunk], await embedder.embed([chunk.text]))
        return store, embedder

    async def test_search_ranks_by_similarity_with_one_based_ranks(self) -> None:
        store, embedder = await self.populated()
        (q,) = await embedder.embed(["fruit and apples"])
        results = await store.search(q, RetrievalQuery(text="fruit and apples", min_score=-1.0))
        assert [r.chunk.source_uri for r in results] == ["memory://a", "memory://b"]
        assert [r.rank for r in results] == [1, 2]
        assert results[0].score > results[1].score
        assert results[0].retriever == "in-memory-store"

    async def test_top_k_min_score_and_document_filter(self) -> None:
        store, embedder = await self.populated()
        (q,) = await embedder.embed(["fruit and apples"])
        assert len(await store.search(q, RetrievalQuery(text="x", top_k=1, min_score=-1.0))) == 1
        assert len(await store.search(q, RetrievalQuery(text="x", min_score=0.99))) == 0
        only_b = make_document(content="cars and trucks are vehicles", uri="memory://b").document_id
        filtered = await store.search(
            q, RetrievalQuery(text="x", min_score=-1.0, document_ids=frozenset({only_b}))
        )
        assert [r.chunk.source_uri for r in filtered] == ["memory://b"]

    async def test_ties_break_deterministically_on_chunk_id(self) -> None:
        embedder = HashingEmbeddingProvider(dimensions=64)
        store = InMemoryVectorStore()
        doc = make_document(content="same same same same")
        chunks = [
            make_chunk(doc, index=0, start=0, end=9),
            make_chunk(doc, index=1, start=10, end=19),
        ]
        vectors = await embedder.embed([c.text for c in chunks])
        await store.upsert(chunks, vectors)
        (q,) = await embedder.embed(["same"])
        results = await store.search(q, RetrievalQuery(text="same"))
        assert results[0].score == results[1].score
        assert [r.chunk.chunk_id for r in results] == sorted(c.chunk_id for c in chunks)

    async def test_upsert_replaces_by_chunk_id(self) -> None:
        store, embedder = await self.populated()
        before = await store.count()
        doc = make_document(content="apples and oranges are fruit", uri="memory://a")
        chunk = make_chunk(doc, start=0, end=len(doc.content))
        await store.upsert([chunk], await embedder.embed([chunk.text]))
        assert await store.count() == before

    async def test_upsert_length_mismatch_and_atomicity(self) -> None:
        embedder = HashingEmbeddingProvider(dimensions=16)
        other = HashingEmbeddingProvider(dimensions=8)
        store = InMemoryVectorStore()
        doc = make_document()
        c0, c1 = (
            make_chunk(doc, index=0, start=0, end=17),
            make_chunk(doc, index=1, start=18, end=37),
        )
        with pytest.raises(PipelineException) as info:
            await store.upsert([c0, c1], await embedder.embed([c0.text]))
        assert code_of(info) is ErrorCode.INVALID_INPUT
        good = (await embedder.embed([c0.text]))[0]
        bad = (await other.embed([c1.text]))[0]
        with pytest.raises(PipelineException, match="differs from the index"):
            await store.upsert([c0, c1], [good, bad])
        assert await store.count() == 0  # nothing partially written

    async def test_index_signature_is_locked_after_first_upsert(self) -> None:
        store, _ = await self.populated()
        other = HashingEmbeddingProvider(dimensions=8)
        chunk = make_chunk()
        with pytest.raises(PipelineException, match="differs from the index"):
            await store.upsert([chunk], await other.embed([chunk.text]))
        (q,) = await other.embed(["apples"])
        with pytest.raises(PipelineException, match="query vector"):
            await store.search(q, RetrievalQuery(text="apples"))

    async def test_delete_document_and_signature_reset(self) -> None:
        store, _ = await self.populated()
        doc_a = make_document(content="apples and oranges are fruit", uri="memory://a")
        assert await store.delete_document(doc_a.document_id) == 1
        assert await store.delete_document(doc_a.document_id) == 0
        assert await store.count() == 1
        doc_b = make_document(content="cars and trucks are vehicles", uri="memory://b")
        await store.delete_document(doc_b.document_id)
        other = HashingEmbeddingProvider(dimensions=8)
        chunk = make_chunk()
        await store.upsert([chunk], await other.embed([chunk.text]))  # new dimensionality accepted
        assert await store.count() == 1

    async def test_search_empty_store(self) -> None:
        (q,) = await HashingEmbeddingProvider(dimensions=8).embed(["x"])
        assert await InMemoryVectorStore().search(q, RetrievalQuery(text="x")) == ()


class TestRetriever:
    async def build(self, **limits: int) -> VectorRetriever:
        embedder = HashingEmbeddingProvider(dimensions=256)
        store = InMemoryVectorStore()
        chunk = make_chunk(make_document(content="vector search finds passages"), end=28)
        await store.upsert([chunk], await embedder.embed([chunk.text]))
        return VectorRetriever(
            embedder,
            store,
            max_query_chars=limits.get("max_query_chars", 50),
            max_top_k=limits.get("max_top_k", 5),
        )

    async def test_retrieves_through_embedder_and_store(self) -> None:
        results = await (await self.build()).retrieve(RetrievalQuery(text="vector search"))
        assert results[0].chunk.text.startswith("vector search")

    async def test_enforces_query_length_boundary(self) -> None:
        retriever = await self.build(max_query_chars=13)
        await retriever.retrieve(RetrievalQuery(text="vector search"))
        with pytest.raises(PipelineException) as info:
            await retriever.retrieve(RetrievalQuery(text="vector search!"))
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED

    async def test_enforces_top_k_boundary(self) -> None:
        retriever = await self.build(max_top_k=2)
        await retriever.retrieve(RetrievalQuery(text="vector", top_k=2))
        with pytest.raises(PipelineException) as info:
            await retriever.retrieve(RetrievalQuery(text="vector", top_k=3))
        assert code_of(info) is ErrorCode.LIMIT_EXCEEDED


class TestGenerator:
    async def test_no_context_is_declared_and_uncited(self) -> None:
        response = await ExtractiveGenerationProvider().generate(GenerationRequest(query="q"))
        assert response.finish_reason is FinishReason.NO_CONTEXT
        assert response.simulated is True
        assert response.citations == ()
        assert SIMULATION_BANNER in response.text

    async def test_cites_every_context_in_order(self) -> None:
        doc = make_document()
        r1 = make_result(make_chunk(doc, index=0, start=0, end=17), rank=1)
        r2 = make_result(make_chunk(doc, index=1, start=18, end=37), rank=2)
        response = await ExtractiveGenerationProvider().generate(
            GenerationRequest(query="q", contexts=(r1, r2))
        )
        assert response.simulated is True
        assert response.finish_reason is FinishReason.STOP
        assert [c.label for c in response.citations] == [1, 2]
        assert [c.chunk_id for c in response.citations] == [r1.chunk.chunk_id, r2.chunk.chunk_id]
        assert "Alpha beta gamma. [1]" in response.text
        assert "[2]" in response.text

    async def test_output_budget_truncates_and_reports_length(self) -> None:
        request = GenerationRequest(query="q", contexts=(make_result(),), max_output_tokens=3)
        response = await ExtractiveGenerationProvider().generate(request)
        assert response.finish_reason is FinishReason.LENGTH
        assert len(response.text.split()) == 3

    async def test_excerpt_limit_is_honoured(self) -> None:
        provider = ExtractiveGenerationProvider(max_excerpt_chars=5)
        response = await provider.generate(GenerationRequest(query="q", contexts=(make_result(),)))
        assert response.citations[0].excerpt == "Alpha"


class TestEvaluation:
    async def test_metrics_for_hit_at_rank_one_and_two_and_miss(self) -> None:
        embedder = HashingEmbeddingProvider(dimensions=512)
        store = InMemoryVectorStore()
        for name, text in {
            "fruit": "apples oranges pears",
            "cars": "engines wheels brakes",
        }.items():
            doc = make_document(content=text, uri=f"memory://{name}")
            chunk = make_chunk(doc, start=0, end=len(text))
            await store.upsert([chunk], await embedder.embed([chunk.text]))
        retriever = VectorRetriever(embedder, store, max_query_chars=100, max_top_k=10)

        cases = [
            RetrievalCase(query="apples pears", relevant_source_uris=frozenset({"memory://fruit"})),
            RetrievalCase(query="engines", relevant_source_uris=frozenset({"memory://cars"})),
            RetrievalCase(
                query="unrelated words", relevant_source_uris=frozenset({"memory://zzz"})
            ),
        ]
        result = await evaluate_retrieval(retriever, cases, top_k=2)
        assert result.cases == 3
        assert result.hit_rate == pytest.approx(2 / 3)
        assert result.mean_reciprocal_rank == pytest.approx(2 / 3)

    async def test_rank_two_hit_contributes_half(self) -> None:
        embedder = HashingEmbeddingProvider(dimensions=512)
        store = InMemoryVectorStore()
        for name, text in {"x": "apples apples apples", "y": "apples pears"}.items():
            doc = make_document(content=text, uri=f"memory://{name}")
            chunk = make_chunk(doc, start=0, end=len(text))
            await store.upsert([chunk], await embedder.embed([chunk.text]))
        retriever = VectorRetriever(embedder, store, max_query_chars=100, max_top_k=10)
        case = RetrievalCase(query="apples", relevant_source_uris=frozenset({"memory://y"}))
        result = await evaluate_retrieval(retriever, [case], top_k=2)
        assert (result.hit_rate, result.mean_reciprocal_rank) == (1.0, 0.5)

    async def test_requires_cases(self) -> None:
        retriever = VectorRetriever(
            HashingEmbeddingProvider(dimensions=8),
            InMemoryVectorStore(),
            max_query_chars=10,
            max_top_k=1,
        )
        with pytest.raises(PipelineException) as info:
            await evaluate_retrieval(retriever, [])
        assert code_of(info) is ErrorCode.INVALID_INPUT

    def test_case_requires_relevant_sources(self) -> None:
        with pytest.raises(ValidationError):
            RetrievalCase(query="q", relevant_source_uris=frozenset())


def test_make_source_helper_is_valid() -> None:
    assert make_source().uri == "memory://a.txt"
