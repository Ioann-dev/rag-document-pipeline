import math

import pytest
from pydantic import ValidationError

from rag_pipeline.domain import (
    DocumentMetadata,
    EmbeddingKind,
    EmbeddingSpace,
    MetadataAttribute,
    MetadataFilter,
    RetrievalQuery,
    ScoreComponent,
    ScoreKind,
    SourceRef,
)
from rag_pipeline.embeddings import HashingEmbeddingProvider
from rag_pipeline.storage import InMemoryVectorStore
from rag_pipeline.storage.filters import chunk_matches, same_value, tokenize
from tests.corpus import embed_all, make_prepared
from tests.factories import make_chunk, make_document, make_result


class TestDomain:
    def test_hashing_space_is_labelled_lexical(self) -> None:
        space = HashingEmbeddingProvider(dimensions=16).space
        assert space.kind is EmbeddingKind.LEXICAL_OFFLINE
        assert space.identifier == "hashing/fake-hashing-v1/16"
        assert space.vector_model_id == "fake-hashing-v1"

    def test_space_is_immutable_and_validated(self) -> None:
        space = EmbeddingSpace(
            provider="x",
            model="m",
            dimensions=8,
            kind=EmbeddingKind.SEMANTIC,
            vector_model_id="x:m",
        )
        with pytest.raises(ValidationError):
            space.dimensions = 9  # type: ignore[misc]
        with pytest.raises(ValidationError):
            EmbeddingSpace(
                provider="X",
                model="m",
                dimensions=0,
                kind=EmbeddingKind.SEMANTIC,
                vector_model_id="m",
            )

    def test_chunk_carries_document_metadata_and_media_type(self) -> None:
        doc = make_document(
            metadata=DocumentMetadata(
                title="T",
                language="en",
                tags=("a",),
                attributes=(MetadataAttribute(key="k", value=1),),
            )
        )
        chunk = make_chunk(doc)
        assert chunk.media_type == "text/plain"
        assert chunk.metadata.tags == ("a",)
        assert chunk.metadata.attribute("k") == 1

    @pytest.mark.parametrize("bad", [math.nan, math.inf])
    def test_filter_values_must_be_finite(self, bad: float) -> None:
        with pytest.raises(ValidationError):
            MetadataFilter(field="k", value=bad)

    def test_filter_field_pattern_and_query_bound(self) -> None:
        with pytest.raises(ValidationError):
            MetadataFilter(field="Bad Field", value=1)
        rules = tuple(MetadataFilter(field="k", value=i) for i in range(9))
        with pytest.raises(ValidationError):
            RetrievalQuery(text="x", filters=rules)

    def test_result_defaults_and_with_rank_preserve_extra_fields(self) -> None:
        plain = make_result()
        assert plain.score_kind is ScoreKind.COSINE
        assert (plain.components, plain.also_found_in) == ((), ())
        rich = type(plain)(
            chunk=plain.chunk,
            score=0.1,
            rank=1,
            retriever="hybrid",
            score_kind=ScoreKind.FUSED,
            components=(
                ScoreComponent(retriever="vector", rank=2, score=0.5, score_kind=ScoreKind.COSINE),
            ),
            also_found_in=(
                SourceRef(
                    source_uri="memory://b",
                    document_id="doc_" + "1" * 32,
                    chunk_id="chk_" + "2" * 32,
                ),
            ),
        )
        moved = rich.with_rank(7)
        assert moved.rank == 7
        assert (moved.score_kind, moved.components, moved.also_found_in) == (
            rich.score_kind,
            rich.components,
            rich.also_found_in,
        )


class TestFilterSemantics:
    @pytest.mark.parametrize(
        ("left", "right", "expected"),
        [
            (1, 1, True),
            (1, 1.0, True),
            (True, 1, False),
            (1, True, False),
            (True, True, True),
            ("a", "a", True),
            ("1", 1, False),
            (None, "a", False),
        ],
    )
    def test_same_value_keeps_booleans_distinct_from_numbers(
        self, left: object, right: object, expected: bool
    ) -> None:
        assert same_value(left, right) is expected

    def test_tokenize_lowercases_and_splits_on_non_word_characters(self) -> None:
        assert tokenize("Hello, WORLD! snake_case 42-x") == [
            "hello",
            "world",
            "snake_case",
            "42",
            "x",
        ]

    def test_each_reserved_field_and_attribute(self) -> None:
        doc = make_document(
            uri="memory://a.md",
            metadata=DocumentMetadata(
                language="de",
                tags=("alpha", "beta"),
                attributes=(
                    MetadataAttribute(key="year", value=2024),
                    MetadataAttribute(key="draft", value=False),
                ),
            ),
        )
        chunk = make_chunk(doc)

        def match(field: str, value: str | int | float | bool) -> bool:
            return chunk_matches(chunk, [MetadataFilter(field=field, value=value)])

        assert match("media_type", "text/plain")
        assert not match("media_type", "application/pdf")
        assert match("language", "de")
        assert not match("language", "en")
        assert match("source_uri", "memory://a.md")
        assert match("tag", "beta")
        assert not match("tag", "gamma")
        assert not match("tag", 1)
        assert match("year", 2024)
        assert match("year", 2024.0)
        assert not match("year", "2024")
        assert match("draft", False)
        assert not match("draft", 0)
        assert not match("missing", 1)

    def test_filters_are_and_combined(self) -> None:
        chunk = make_chunk(make_document(metadata=DocumentMetadata(tags=("a",), language="en")))
        both = [
            MetadataFilter(field="tag", value="a"),
            MetadataFilter(field="language", value="en"),
        ]
        assert chunk_matches(chunk, both)
        assert not chunk_matches(chunk, [*both, MetadataFilter(field="tag", value="zzz")])
        assert chunk_matches(chunk, [])


class TestInMemoryFilteringAndBm25:
    async def build(self) -> tuple[InMemoryVectorStore, HashingEmbeddingProvider]:
        embedder = HashingEmbeddingProvider(dimensions=128)
        items = await embed_all(
            [
                make_prepared(
                    "tides.txt",
                    "tides follow the moon and the sea",
                    embedder,
                    tags=["sea"],
                    attributes={"year": 2020},
                ),
                make_prepared(
                    "bread.md",
                    "bread needs wild yeast and flour",
                    embedder,
                    media_type="text/markdown",
                    tags=["food"],
                    language="en",
                ),
                make_prepared(
                    "risotto.txt",
                    "risotto needs rice and stock and yeast free",
                    embedder,
                    tags=["food"],
                    attributes={"year": 2021},
                ),
            ],
            embedder,
        )
        store = InMemoryVectorStore()
        for item in items:
            await store.upsert(item.chunks, item.vectors)
        return store, embedder

    async def test_filters_apply_before_ranking(self) -> None:
        store, embedder = await self.build()
        (vec,) = await embedder.embed(["yeast flour"])
        everything = await store.search(vec, RetrievalQuery(text="yeast", top_k=5, min_score=-1))
        assert len(everything) == 3
        only_food = await store.search(
            vec,
            RetrievalQuery(
                text="yeast",
                top_k=1,
                min_score=-1,
                filters=(MetadataFilter(field="tag", value="food"),),
            ),
        )
        assert [r.chunk.source_uri for r in only_food] == ["memory://bread.md"]
        scoped = await store.search(
            vec,
            RetrievalQuery(
                text="yeast", min_score=-1, filters=(MetadataFilter(field="year", value=2021),)
            ),
        )
        assert [r.chunk.source_uri for r in scoped] == ["memory://risotto.txt"]

    async def test_bm25_ranks_only_matching_chunks_with_documented_score_kind(self) -> None:
        store, _ = await self.build()
        results = await store.search_text(RetrievalQuery(text="needs yeast flour"))
        assert [r.chunk.source_uri for r in results] == [
            "memory://bread.md",
            "memory://risotto.txt",
        ]
        assert all(r.score_kind is ScoreKind.LEXICAL and r.score > 0 for r in results)
        assert [r.rank for r in results] == [1, 2]
        assert results[0].score > results[1].score
        assert results[0].retriever == "in-memory-store-text"

    async def test_bm25_filters_before_ranking_and_no_overlap_returns_nothing(self) -> None:
        store, _ = await self.build()
        md_only = await store.search_text(
            RetrievalQuery(
                text="needs", filters=(MetadataFilter(field="media_type", value="text/markdown"),)
            )
        )
        assert [r.chunk.source_uri for r in md_only] == ["memory://bread.md"]
        assert await store.search_text(RetrievalQuery(text="quantum chromodynamics")) == ()
        assert await store.search_text(RetrievalQuery(text="!!! ???")) == ()
        assert await InMemoryVectorStore().search_text(RetrievalQuery(text="anything")) == ()

    async def test_bm25_is_deterministic_and_respects_top_k(self) -> None:
        store, _ = await self.build()
        query = RetrievalQuery(text="needs and", top_k=1)
        first = await store.search_text(query)
        assert first == await store.search_text(query)
        assert len(first) == 1

    async def test_bm25_rare_terms_outweigh_common_terms(self) -> None:
        embedder = HashingEmbeddingProvider(dimensions=64)
        items = await embed_all(
            [
                make_prepared("a.txt", "common words everywhere rare", embedder),
                make_prepared("b.txt", "common words everywhere again", embedder),
                make_prepared("c.txt", "common words everywhere once more", embedder),
            ],
            embedder,
        )
        store = InMemoryVectorStore()
        for item in items:
            await store.upsert(item.chunks, item.vectors)
        (top, *_) = await store.search_text(RetrievalQuery(text="common rare"))
        assert top.chunk.source_uri == "memory://a.txt"

    async def test_deleting_chunks_removes_them_from_text_search(self) -> None:
        store, _ = await self.build()
        bread = make_prepared(
            "bread.md",
            "bread needs wild yeast and flour",
            HashingEmbeddingProvider(dimensions=128),
            media_type="text/markdown",
        )
        await store.delete_chunks([c.chunk_id for c in bread.chunks])
        results = await store.search_text(RetrievalQuery(text="yeast flour"))
        assert all(r.chunk.source_uri != "memory://bread.md" for r in results)
