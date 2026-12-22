import pytest

from rag_pipeline.domain import (
    DocumentChunk,
    ErrorCode,
    MetadataFilter,
    PipelineException,
    PipelineStage,
    RetrievalQuery,
    RetrievalResult,
    ScoreKind,
)
from rag_pipeline.embeddings import HashingEmbeddingProvider
from rag_pipeline.infrastructure import Settings
from rag_pipeline.infrastructure.wiring import build_retriever
from rag_pipeline.retrieval import (
    BoundedRetriever,
    DuplicateAwareRetriever,
    HybridRetriever,
    LexicalOverlapReranker,
    LexicalRetriever,
    Reranker,
    RerankingRetriever,
    Retriever,
    VectorRetriever,
    WeightedRetriever,
)
from rag_pipeline.storage import InMemoryVectorStore
from tests.corpus import embed_all, make_prepared
from tests.factories import make_chunk, make_document


class Fixed:
    """A retriever returning a fixed ranking (records the query it received)."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        scores: list[float] | None = None,
        kind: ScoreKind = ScoreKind.COSINE,
    ) -> None:
        self.chunks = chunks
        self.scores = scores or [1.0 / (i + 1) for i in range(len(chunks))]
        self.kind = kind
        self.seen: list[RetrievalQuery] = []

    async def retrieve(self, query: RetrievalQuery) -> tuple[RetrievalResult, ...]:
        self.seen.append(query)
        return tuple(
            RetrievalResult(chunk=c, score=s, rank=i, retriever="fixed", score_kind=self.kind)
            for i, (c, s) in enumerate(zip(self.chunks, self.scores, strict=True), start=1)
        )[: query.top_k]


def chunks_for(*texts: str) -> list[DocumentChunk]:
    doc = make_document(content="\n\n".join(texts), uri="memory://d.txt")
    out, position = [], 0
    for index, text in enumerate(texts):
        start = doc.content.index(text, position)
        out.append(make_chunk(doc, index=index, start=start, end=start + len(text)))
        position = start + len(text)
    return out


class TestHybridRrf:
    async def test_rrf_scores_match_the_formula_exactly(self) -> None:
        a, b, c = chunks_for("alpha one", "bravo two", "charlie three")
        vector = Fixed([a, b, c])  # ranks a=1 b=2 c=3
        lexical = Fixed([c, a], kind=ScoreKind.LEXICAL)  # ranks c=1 a=2
        hybrid = HybridRetriever(
            [WeightedRetriever("vector", vector, 1.0), WeightedRetriever("lexical", lexical, 2.0)],
            rrf_k=10,
        )
        results = await hybrid.retrieve(RetrievalQuery(text="q", top_k=3))
        expected = {
            a.chunk_id: 1 / (10 + 1) + 2 / (10 + 2),
            b.chunk_id: 1 / (10 + 2),
            c.chunk_id: 1 / (10 + 3) + 2 / (10 + 1),
        }
        assert {r.chunk.chunk_id: r.score for r in results} == pytest.approx(expected)
        assert [r.chunk.chunk_id for r in results] == [
            c.chunk_id,
            a.chunk_id,
            b.chunk_id,
        ]  # c: 0.2706, a: 0.2576, b: 0.0833
        assert [r.rank for r in results] == [1, 2, 3]
        assert all(r.score_kind is ScoreKind.FUSED and r.retriever == "hybrid" for r in results)

    async def test_components_explain_each_contribution(self) -> None:
        a, b = chunks_for("alpha one", "bravo two")
        hybrid = HybridRetriever(
            [
                WeightedRetriever("vector", Fixed([a, b])),
                WeightedRetriever("lexical", Fixed([b], kind=ScoreKind.LEXICAL)),
            ]
        )
        results = await hybrid.retrieve(RetrievalQuery(text="q", top_k=2))
        by_chunk = {r.chunk.chunk_id: r for r in results}
        parts = {c.retriever: c for c in by_chunk[b.chunk_id].components}
        assert (parts["vector"].rank, parts["lexical"].rank) == (2, 1)
        assert parts["lexical"].score_kind is ScoreKind.LEXICAL
        assert [c.retriever for c in by_chunk[a.chunk_id].components] == ["vector"]

    async def test_ties_break_on_chunk_id_deterministically(self) -> None:
        a, b = chunks_for("alpha one", "bravo two")
        hybrid = HybridRetriever(
            [WeightedRetriever("x", Fixed([a])), WeightedRetriever("y", Fixed([b]))]
        )
        first = await hybrid.retrieve(RetrievalQuery(text="q", top_k=2))
        assert [r.chunk.chunk_id for r in first] == sorted([a.chunk_id, b.chunk_id])
        assert first == await hybrid.retrieve(RetrievalQuery(text="q", top_k=2))

    async def test_candidate_pool_is_bounded_and_filters_pass_through(self) -> None:
        member = Fixed(chunks_for("alpha one"))
        hybrid = HybridRetriever([WeightedRetriever("m", member)], candidate_multiplier=4)
        rule = MetadataFilter(field="tag", value="x")
        await hybrid.retrieve(RetrievalQuery(text="q", top_k=10, filters=(rule,)))
        await hybrid.retrieve(RetrievalQuery(text="q", top_k=50))
        assert [q.top_k for q in member.seen] == [40, 100]
        assert member.seen[0].filters == (rule,)

    async def test_top_k_truncates_fused_list(self) -> None:
        cs = chunks_for("a1", "b2", "c3", "d4")
        hybrid = HybridRetriever([WeightedRetriever("m", Fixed(cs))])
        assert len(await hybrid.retrieve(RetrievalQuery(text="q", top_k=2))) == 2

    async def test_member_failure_is_reported_as_typed_error(self) -> None:
        class Broken:
            async def retrieve(self, query: RetrievalQuery) -> tuple[RetrievalResult, ...]:
                raise PipelineException.of(
                    ErrorCode.PROVIDER_FAILURE, PipelineStage.RETRIEVE, "db down", retryable=True
                )

        hybrid = HybridRetriever([WeightedRetriever("db", Broken())])
        with pytest.raises(PipelineException) as info:
            await hybrid.retrieve(RetrievalQuery(text="q"))
        assert info.value.error.retryable is True
        assert "hybrid member failed" in info.value.error.message

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"members": []},
            {"members": [WeightedRetriever("a", Fixed([])), WeightedRetriever("a", Fixed([]))]},
            {"members": [WeightedRetriever("a", Fixed([]), 0.0)]},
            {"members": [WeightedRetriever("a", Fixed([]), float("nan"))]},
            {"members": [WeightedRetriever("Bad Name", Fixed([]))]},
            {"members": [WeightedRetriever("a", Fixed([]))], "rrf_k": 0},
            {"members": [WeightedRetriever("a", Fixed([]))], "candidate_multiplier": 0},
        ],
    )
    def test_constructor_validation(self, kwargs: dict[str, object]) -> None:
        with pytest.raises((ValueError, Exception)):
            HybridRetriever(**kwargs)  # type: ignore[arg-type]


class TestReranker:
    async def test_rewards_term_coverage_and_phrases_and_is_labelled_heuristic(self) -> None:
        low, high, mid = chunks_for(
            "moon tides here", "spring tides occur at new moon", "tides only"
        )
        incoming = Fixed([low, high, mid])
        reranked = await LexicalOverlapReranker().rerank(
            "spring tides", list(await incoming.retrieve(RetrievalQuery(text="q", top_k=3)))
        )
        assert [r.chunk.chunk_id for r in reranked] == [high.chunk_id, low.chunk_id, mid.chunk_id]
        assert reranked[0].score == pytest.approx(0.8 * 1.0 + 0.2 * 1.0)  # both terms + phrase
        assert reranked[1].score == pytest.approx(0.8 * 0.5)  # one of two terms, no phrase
        assert reranked[2].score == reranked[1].score  # tie: incoming order is kept
        assert all(r.score_kind is ScoreKind.RERANKED for r in reranked)
        assert reranked[0].components[0].rank == 2  # remembers the rank it came from
        assert [r.rank for r in reranked] == [1, 2, 3]

    async def test_ties_keep_incoming_order(self) -> None:
        a, b = chunks_for("zzz one", "yyy two")
        reranked = await LexicalOverlapReranker().rerank(
            "unrelated", list(await Fixed([b, a]).retrieve(RetrievalQuery(text="q")))
        )
        assert [r.chunk.chunk_id for r in reranked] == [b.chunk_id, a.chunk_id]

    async def test_empty_query_terms_score_zero(self) -> None:
        (a,) = chunks_for("something here")
        (only,) = await LexicalOverlapReranker().rerank(
            "???", list(await Fixed([a]).retrieve(RetrievalQuery(text="q")))
        )
        assert only.score == 0.0

    async def test_reranking_retriever_widens_the_pool_then_cuts(self) -> None:
        cs = chunks_for("noise one", "noise two", "target phrase here", "noise four")
        base = Fixed(cs)
        retriever = RerankingRetriever(base, LexicalOverlapReranker(), candidate_multiplier=4)
        results = await retriever.retrieve(RetrievalQuery(text="target phrase", top_k=1))
        assert [r.chunk.text for r in results] == ["target phrase here"]
        assert base.seen[0].top_k == 4

    def test_reranker_protocol_and_validation(self) -> None:
        assert isinstance(LexicalOverlapReranker(), Reranker)
        with pytest.raises(ValueError, match="at least 1"):
            RerankingRetriever(Fixed([]), LexicalOverlapReranker(), candidate_multiplier=0)


class TestDuplicateAware:
    async def test_collapses_identical_text_but_keeps_every_source(self) -> None:
        embedder = HashingEmbeddingProvider(dimensions=64)
        items = await embed_all(
            [
                make_prepared("a.txt", "shared passage about glaciers", embedder),
                make_prepared("b.txt", "shared passage about glaciers", embedder),
                make_prepared("c.txt", "unrelated text about deserts", embedder),
            ],
            embedder,
        )
        store = InMemoryVectorStore()
        for item in items:
            await store.upsert(item.chunks, item.vectors)
        base = VectorRetriever(embedder, store, max_query_chars=100, max_top_k=100)
        query = RetrievalQuery(text="glaciers passage", top_k=2, min_score=-1)
        plain = await base.retrieve(query)
        assert {r.chunk.source_uri for r in plain[:2]} == {"memory://a.txt", "memory://b.txt"}

        collapsed = await DuplicateAwareRetriever(base).retrieve(query)
        assert len(collapsed) == 2
        winner = collapsed[0]
        assert winner.chunk.text == "shared passage about glaciers"
        assert len(winner.also_found_in) == 1
        other = {"memory://a.txt", "memory://b.txt"} - {winner.chunk.source_uri}
        assert {ref.source_uri for ref in winner.also_found_in} == other
        assert collapsed[1].chunk.source_uri == "memory://c.txt"  # over-fetch refilled the list
        assert [r.rank for r in collapsed] == [1, 2]

    async def test_same_chunk_returned_twice_is_not_listed_as_a_copy(self) -> None:
        (a,) = chunks_for("only chunk")
        results = await DuplicateAwareRetriever(Fixed([a, a])).retrieve(
            RetrievalQuery(text="q", top_k=2)
        )
        assert len(results) == 1
        assert results[0].also_found_in == ()

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            DuplicateAwareRetriever(Fixed([]), over_fetch=0)


class TestLimitsAndWiring:
    async def test_bounded_retriever_enforces_user_limits_only_outermost(self) -> None:
        inner = Fixed(chunks_for("alpha one"))
        bounded = BoundedRetriever(inner, max_query_chars=10, max_top_k=3)
        await bounded.retrieve(RetrievalQuery(text="x" * 10, top_k=3))
        with pytest.raises(PipelineException, match="characters"):
            await bounded.retrieve(RetrievalQuery(text="x" * 11))
        with pytest.raises(PipelineException, match="top_k"):
            await bounded.retrieve(RetrievalQuery(text="x", top_k=4))

    async def test_hybrid_stack_accepts_pools_larger_than_max_top_k(self) -> None:
        embedder = HashingEmbeddingProvider(dimensions=64)
        store = InMemoryVectorStore()
        for item in await embed_all(
            [
                make_prepared(f"d{i}.txt", f"document number {i} about topic", embedder)
                for i in range(12)
            ],
            embedder,
        ):
            await store.upsert(item.chunks, item.vectors)
        settings = Settings.model_validate(
            {
                "retrieval_mode": "hybrid",
                "rerank": True,
                "collapse_duplicates": True,
                "max_top_k": 5,
            }
        )
        retriever = build_retriever(settings, embedder, store)
        results = await retriever.retrieve(
            RetrievalQuery(text="document topic", top_k=5, min_score=-1)
        )
        assert len(results) == 5
        with pytest.raises(PipelineException, match="top_k 6"):
            await retriever.retrieve(RetrievalQuery(text="document", top_k=6))

    @pytest.mark.parametrize("mode", ["vector", "lexical", "hybrid"])
    async def test_build_retriever_modes_return_the_expected_score_kind(self, mode: str) -> None:
        embedder = HashingEmbeddingProvider(dimensions=64)
        store = InMemoryVectorStore()
        for item in await embed_all(
            [make_prepared("a.txt", "glaciers melt slowly", embedder)], embedder
        ):
            await store.upsert(item.chunks, item.vectors)
        retriever: Retriever = build_retriever(Settings(), embedder, store, mode=mode)
        (result,) = await retriever.retrieve(RetrievalQuery(text="glaciers", min_score=-1))
        assert (
            result.score_kind
            is {
                "vector": ScoreKind.COSINE,
                "lexical": ScoreKind.LEXICAL,
                "hybrid": ScoreKind.FUSED,
            }[mode]
        )

    async def test_text_modes_need_a_text_search_store(self) -> None:
        class VectorOnly:
            async def upsert(self, *a: object) -> None: ...
            async def search(self, *a: object) -> tuple[()]:
                return ()

            async def delete_document(self, _id: str) -> int:
                return 0

            async def delete_chunks(self, _ids: object) -> int:
                return 0

            async def count(self) -> int:
                return 0

        with pytest.raises(PipelineException) as info:
            build_retriever(
                Settings(),
                HashingEmbeddingProvider(dimensions=8),
                VectorOnly(),
                mode="hybrid",
            )
        assert info.value.error.code is ErrorCode.CONFIGURATION

    async def test_lexical_retriever_limits(self) -> None:
        store = InMemoryVectorStore()
        lexical = LexicalRetriever(store, max_query_chars=5, max_top_k=2)
        assert await lexical.retrieve(RetrievalQuery(text="abc", top_k=2)) == ()
        with pytest.raises(PipelineException):
            await lexical.retrieve(RetrievalQuery(text="abcdef"))
