"""REAL PostgreSQL + pgvector behaviour (not mocked).

Skipped unless RAG_TEST_POSTGRES_DSN is set (see docker/compose.pgvector.yaml).
"""

import asyncio
import operator
from functools import reduce

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from rag_pipeline.domain import (
    ErrorCode,
    MetadataFilter,
    PipelineException,
    PipelineStage,
    RetrievalQuery,
    ScoreKind,
)
from rag_pipeline.embeddings import HashingEmbeddingProvider
from rag_pipeline.storage import DocumentIndex, InMemoryVectorStore, TextSearchStore, VectorStore
from rag_pipeline.storage.postgres import PostgresVectorStore, apply_migrations, latest_version
from rag_pipeline.storage.postgres.migrate import applied_versions, load_migrations
from tests.corpus import Prepared, embed_all, make_prepared
from tests.integration.postgres.conftest import query_rows

pytestmark = pytest.mark.postgres

HOSTILE = "'; DROP TABLE chunks; --"
SYSTEM_TABLES = "SELECT {} FROM pg_{} WHERE schemaname = 'public'"


async def one(
    embedder: HashingEmbeddingProvider, name: str, text: str, **kwargs: object
) -> Prepared:
    """A single embedded document."""
    prepared = make_prepared(name, text, embedder, **kwargs)  # type: ignore[arg-type]
    return (await embed_all([prepared], embedder))[0]


async def count(dsn: str, sql: str, *params: object) -> int:
    """First column of the first row, as an int."""
    value = (await query_rows(dsn, sql, params))[0][0]
    assert isinstance(value, int)
    return value


async def index(store: PostgresVectorStore, item: Prepared, fingerprint: str = "f") -> None:
    await store.index_document(item.document, item.chunks, item.vectors, fingerprint=fingerprint)


async def corpus(embedder: HashingEmbeddingProvider) -> list[Prepared]:
    return [
        await one(
            embedder,
            "tides.txt",
            "tides follow the moon and the sea\n\nspring tides are largest",
            tags=["sea", "physics"],
            attributes={"year": 2020, "draft": False},
            language="en",
            max_chars=40,
        ),
        await one(
            embedder,
            "bread.md",
            "bread needs wild yeast and flour\n\nrest the dough overnight",
            media_type="text/markdown",
            tags=["food"],
            attributes={"year": 2021, "draft": True},
            language="de",
            max_chars=40,
        ),
        await one(
            embedder,
            "risotto.txt",
            "risotto needs rice and stock\n\nstir in butter at the end",
            tags=["food"],
            attributes={"year": 2021},
            max_chars=40,
        ),
    ]


class TestMigrations:
    async def test_apply_is_idempotent_versioned_and_checksummed(self, raw_database: str) -> None:
        async with await psycopg.AsyncConnection.connect(raw_database) as conn:
            assert await applied_versions(conn) == {}
            assert await apply_migrations(conn) == [1]
            assert await apply_migrations(conn) == []
            recorded = await applied_versions(conn)
        assert recorded == {m.version: m.checksum for m in load_migrations()}
        assert max(recorded) == latest_version()

    async def test_a_modified_applied_migration_is_refused(self, dsn: str) -> None:
        async with await psycopg.AsyncConnection.connect(dsn) as conn:
            await conn.execute("UPDATE schema_migrations SET checksum = 'x' WHERE version = 1")
            await conn.commit()
            with pytest.raises(PipelineException, match="modified after being applied"):
                await apply_migrations(conn)

    async def test_concurrent_migrators_apply_exactly_once(self, raw_database: str) -> None:
        async def migrate() -> list[int]:
            async with await psycopg.AsyncConnection.connect(raw_database) as conn:
                return await apply_migrations(conn)

        results = await asyncio.gather(*(migrate() for _ in range(5)))
        assert sorted(reduce(operator.iadd, results, [])) == [1]
        assert await count(raw_database, "SELECT count(*) FROM schema_migrations") == 1

    async def test_schema_has_the_expected_tables_and_indexes(self, dsn: str) -> None:
        tables = {r[0] for r in await query_rows(dsn, SYSTEM_TABLES.format("tablename", "tables"))}
        assert {"documents", "chunks", "index_config", "schema_migrations"} <= tables
        indexes = {
            r[0] for r in await query_rows(dsn, SYSTEM_TABLES.format("indexname", "indexes"))
        }
        assert {"documents_one_current_per_source", "chunks_tsv_idx"} <= indexes
        assert "chunks_text_hash_idx" in indexes

    async def test_store_refuses_to_open_on_an_unmigrated_database(
        self, raw_database: str, embedder: HashingEmbeddingProvider
    ) -> None:
        with pytest.raises(PipelineException) as info:
            await PostgresVectorStore(raw_database, embedder.space).open()
        assert info.value.error.code is ErrorCode.CONFIGURATION
        assert "migrations" in info.value.error.message


class TestRoundTripAndPersistence:
    async def test_chunks_round_trip_exactly_with_offsets_and_provenance(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider
    ) -> None:
        items = await corpus(embedder)
        for item in items:
            await index(store, item)
        (vec,) = await embedder.embed(["spring tides largest"])
        results = await store.search(vec, RetrievalQuery(text="x", top_k=20, min_score=-1))
        originals = {c.chunk_id: c for item in items for c in item.chunks}
        assert len(results) == len(originals) == await store.count()
        for result in results:
            assert result.chunk == originals[result.chunk.chunk_id]  # full model equality
        tides_doc = next(i.document for i in items if i.document.source.uri.endswith("tides.txt"))
        tides = [r.chunk for r in results if r.chunk.source_uri == "memory://tides.txt"]
        assert tides
        assert all(c.matches(tides_doc) for c in tides)  # canonical offsets survive the database

    async def test_data_and_ingestion_state_persist_across_connections(
        self, dsn: str, embedder: HashingEmbeddingProvider
    ) -> None:
        items = await corpus(embedder)
        async with PostgresVectorStore(dsn, embedder.space) as first:
            for item in items:
                await index(first, item, fingerprint="fp-1")
        async with PostgresVectorStore(dsn, embedder.space) as second:  # a new "process"
            sources = await second.list_sources()
            assert [s.source_uri for s in sources] == [
                "memory://bread.md",
                "memory://risotto.txt",
                "memory://tides.txt",
            ]
            assert {s.fingerprint for s in sources} == {"fp-1"}
            tides = next(s for s in sources if s.source_uri == "memory://tides.txt")
            expected = next(i for i in items if i.document.source.uri == tides.source_uri)
            assert tides.document_id == expected.document.document_id
            assert tides.content_hash == expected.document.content_hash
            assert tides.source_hash == expected.document.source_hash
            assert tides.chunk_ids == tuple(c.chunk_id for c in expected.chunks)
            (vec,) = await embedder.embed(["wild yeast"])
            hits = await second.search(vec, RetrievalQuery(text="yeast", min_score=0.2))
            assert hits[0].chunk.source_uri == "memory://bread.md"

    async def test_store_implements_the_expected_protocols(
        self, store: PostgresVectorStore
    ) -> None:
        assert isinstance(store, VectorStore)
        assert isinstance(store, TextSearchStore)
        assert isinstance(store, DocumentIndex)


class TestRetrievalParityWithTheInMemoryReference:
    async def both(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider
    ) -> InMemoryVectorStore:
        memory = InMemoryVectorStore()
        for item in await corpus(embedder):
            await index(store, item)
            await memory.upsert(item.chunks, item.vectors)
        return memory

    @pytest.mark.parametrize(
        "text", ["tides moon sea", "yeast flour dough", "rice stock butter", "the"]
    )
    async def test_exact_cosine_matches_the_reference(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider, text: str
    ) -> None:
        memory = await self.both(store, embedder)
        (vec,) = await embedder.embed([text])
        query = RetrievalQuery(text=text, top_k=10, min_score=-1)
        pg, ref = await store.search(vec, query), await memory.search(vec, query)
        assert [r.chunk.chunk_id for r in pg] == [r.chunk.chunk_id for r in ref]
        assert [r.score for r in pg] == pytest.approx([r.score for r in ref], abs=1e-6)
        assert all(r.score_kind is ScoreKind.COSINE for r in pg)

    @pytest.mark.parametrize(
        "filters",
        [
            (MetadataFilter(field="media_type", value="text/markdown"),),
            (MetadataFilter(field="language", value="en"),),
            (MetadataFilter(field="source_uri", value="memory://risotto.txt"),),
            (MetadataFilter(field="tag", value="food"),),
            (MetadataFilter(field="tag", value="food"), MetadataFilter(field="year", value=2021)),
            (MetadataFilter(field="draft", value=True),),
            (MetadataFilter(field="draft", value=False),),
            (MetadataFilter(field="year", value=2021.0),),
            (MetadataFilter(field="year", value="2021"),),
            (MetadataFilter(field="draft", value=1),),
            (MetadataFilter(field="tag", value=3),),
            (MetadataFilter(field="nope", value=1),),
            (MetadataFilter(field="tag", value=HOSTILE),),
        ],
    )
    async def test_filters_select_the_same_chunks_as_the_reference(
        self,
        store: PostgresVectorStore,
        embedder: HashingEmbeddingProvider,
        filters: tuple[MetadataFilter, ...],
    ) -> None:
        memory = await self.both(store, embedder)
        (vec,) = await embedder.embed(["needs and the"])
        query = RetrievalQuery(text="needs and the", top_k=20, min_score=-1, filters=filters)
        pg_vec = [r.chunk.chunk_id for r in await store.search(vec, query)]
        assert pg_vec == [r.chunk.chunk_id for r in await memory.search(vec, query)]
        pg_txt = {r.chunk.chunk_id for r in await store.search_text(query)}
        assert pg_txt == {r.chunk.chunk_id for r in await memory.search_text(query)}

    async def test_document_id_filter_restricts_before_ranking(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider
    ) -> None:
        items = await corpus(embedder)
        for item in items:
            await index(store, item)
        bread = next(i for i in items if i.document.source.uri == "memory://bread.md")
        (vec,) = await embedder.embed(["tides"])
        query = RetrievalQuery(
            text="tides",
            top_k=1,
            min_score=-1,
            document_ids=frozenset({bread.document.document_id}),
        )
        (only,) = await store.search(vec, query)
        assert only.chunk.document_id == bread.document.document_id  # a worse match, but allowed

    async def test_full_text_search_matches_terms_and_orders_deterministically(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider
    ) -> None:
        await self.both(store, embedder)
        query = RetrievalQuery(text="Which spring tides need yeast?", top_k=10)
        results = await store.search_text(query)
        assert results
        assert all(r.score_kind is ScoreKind.LEXICAL and r.score > 0 for r in results)
        assert [r.rank for r in results] == list(range(1, len(results) + 1))
        assert results == await store.search_text(query)  # stable
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)
        assert await store.search_text(RetrievalQuery(text="quantum chromodynamics")) == ()
        assert await store.search_text(RetrievalQuery(text="!!! ???")) == ()

    async def test_hostile_query_text_is_data_not_sql(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider, dsn: str
    ) -> None:
        await self.both(store, embedder)
        (vec,) = await embedder.embed(["drop table chunks"])
        query = RetrievalQuery(
            text=HOSTILE, filters=(MetadataFilter(field="note", value=HOSTILE),), min_score=-1
        )
        assert await store.search(vec, query) == ()
        assert await store.search_text(RetrievalQuery(text=HOSTILE)) == ()
        assert await count(dsn, "SELECT count(*) FROM chunks") > 0  # the table is intact


class TestAtomicRevisionsAndRollback:
    async def test_revision_replaces_old_chunks_in_one_commit_and_keeps_a_log(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider, dsn: str
    ) -> None:
        v1 = await one(embedder, "a.txt", "first version about lighthouses")
        v2 = await one(embedder, "a.txt", "second version about windmills")
        await index(store, v1)
        await index(store, v2)
        (source,) = await store.list_sources()
        assert source.document_id == v2.document.document_id
        assert await store.count() == len(v2.chunks)
        rows = await query_rows(
            dsn,
            "SELECT document_id, revision, is_current, superseded_at IS NOT NULL "
            "FROM documents WHERE source_uri = 'memory://a.txt' ORDER BY revision",
        )
        assert rows == [
            (v1.document.document_id, 1, False, True),
            (v2.document.document_id, 2, True, False),
        ]
        old = await count(
            dsn, "SELECT count(*) FROM chunks WHERE document_id = %s", v1.document.document_id
        )
        assert old == 0  # superseded revisions keep their row, never their chunks
        (vec,) = await embedder.embed(["lighthouses"])
        assert await store.search(vec, RetrievalQuery(text="x", min_score=0.1)) == ()

    async def test_reindexing_the_same_document_replaces_its_chunks(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider
    ) -> None:
        item = await one(embedder, "a.txt", "alpha text\n\nbravo text", max_chars=12)
        await index(store, item, fingerprint="one")
        await index(store, item, fingerprint="two")
        assert await store.count() == len(item.chunks) == 2
        (source,) = await store.list_sources()
        assert source.fingerprint == "two"

    async def test_going_back_to_an_older_revision_is_supported(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider, dsn: str
    ) -> None:
        a = await one(embedder, "a.txt", "version a text")
        b = await one(embedder, "a.txt", "version b text")
        for item in (a, b, a):
            await index(store, item)
        (source,) = await store.list_sources()
        assert source.document_id == a.document.document_id
        assert await count(dsn, "SELECT count(*) FROM documents WHERE is_current") == 1

    async def test_failed_indexing_rolls_back_everything_and_keeps_the_previous_revision(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider, dsn: str
    ) -> None:
        v1 = await one(embedder, "a.txt", "first version about lighthouses")
        v2 = await one(embedder, "a.txt", "second version\n\nabout windmills", max_chars=20)
        await index(store, v1)
        before = await query_rows(dsn, "SELECT chunk_id FROM chunks ORDER BY chunk_id")
        # A duplicated chunk violates the primary key halfway through the insert.
        chunks, vectors = [*v2.chunks, v2.chunks[0]], [*v2.vectors, v2.vectors[0]]
        with pytest.raises(PipelineException) as info:
            await store.index_document(v2.document, chunks, vectors, fingerprint="f")
        assert info.value.error.code is ErrorCode.PROVIDER_FAILURE
        assert info.value.error.message == "database rejected the data"
        assert await query_rows(dsn, "SELECT chunk_id FROM chunks ORDER BY chunk_id") == before
        (source,) = await store.list_sources()
        assert source.document_id == v1.document.document_id  # still the current revision
        assert await count(dsn, "SELECT count(*) FROM documents") == 1  # no stray row
        await index(store, v2)  # and the store is healthy afterwards
        assert (await store.list_sources())[0].document_id == v2.document.document_id

    async def test_invalid_batches_are_rejected_before_touching_the_database(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider
    ) -> None:
        item = await one(embedder, "a.txt", "some text")
        foreign = await one(embedder, "b.txt", "other text")
        wrong_dims = await HashingEmbeddingProvider(dimensions=16).embed(
            [c.text for c in item.chunks]
        )
        for chunks, vectors in (
            (item.chunks, []),
            (item.chunks, wrong_dims),
            (foreign.chunks, foreign.vectors),
        ):
            with pytest.raises(PipelineException) as info:
                await store.index_document(item.document, chunks, vectors, fingerprint="f")
            assert info.value.error.code is ErrorCode.INVALID_INPUT
        assert await store.count() == 0

    async def test_cancellation_while_blocked_leaves_no_partial_data(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider, dsn: str
    ) -> None:
        item = await one(embedder, "a.txt", "text to index")
        blocker = await psycopg.AsyncConnection.connect(dsn)
        try:
            await blocker.execute("LOCK TABLE chunks IN ACCESS EXCLUSIVE MODE")
            task = asyncio.create_task(index(store, item))
            await asyncio.sleep(0.5)  # now waiting on the table lock inside its transaction
            assert not task.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            await blocker.rollback()
            await blocker.close()
        assert await count(dsn, "SELECT count(*) FROM documents") == 0
        assert await count(dsn, "SELECT count(*) FROM chunks") == 0
        await index(store, item)  # the pool recovered: the same operation now succeeds
        assert await store.count() == len(item.chunks)


class TestConcurrency:
    async def test_concurrent_revisions_of_one_source_end_in_one_consistent_state(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider, dsn: str
    ) -> None:
        versions = [
            await one(
                embedder, "same.txt", f"revision number {i}\n\nwith some more words {i}",
                max_chars=30,
            )
            for i in range(8)
        ]  # fmt: skip
        await asyncio.gather(*(index(store, v) for v in versions))
        (source,) = await store.list_sources()
        winners = [v for v in versions if v.document.document_id == source.document_id]
        assert len(winners) == 1
        assert await store.count() == len(winners[0].chunks) == len(source.chunk_ids)
        rows = await query_rows(
            dsn,
            "SELECT count(*), count(*) FILTER (WHERE is_current), count(DISTINCT revision), "
            "max(revision) FROM documents",
        )
        assert rows == [(8, 1, 8, 8)]  # full revision log, exactly one current, no gaps
        orphans = await count(
            dsn,
            "SELECT count(*) FROM chunks c JOIN documents d USING (document_id) "
            "WHERE NOT d.is_current",
        )
        assert orphans == 0

    async def test_concurrent_indexing_of_many_sources_is_isolated_and_complete(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider
    ) -> None:
        items = [
            await one(
                embedder, f"doc{i}.txt", f"document {i}\n\nparagraph two of {i}", max_chars=20
            )
            for i in range(24)
        ]
        await asyncio.gather(*(index(store, item) for item in items))
        assert await store.count() == sum(len(i.chunks) for i in items)
        assert len(await store.list_sources()) == 24

    async def test_readers_never_see_a_mix_of_revisions_while_a_writer_replaces_a_document(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider
    ) -> None:
        versions = [
            await one(
                embedder, "a.txt",
                "\n\n".join(f"v{v} paragraph {p} words" for p in range(4)), max_chars=30,
            )
            for v in range(6)
        ]  # fmt: skip
        await index(store, versions[0])
        (vec,) = await embedder.embed(["paragraph words"])
        stop = asyncio.Event()
        sizes: set[int] = set()

        async def reader() -> None:
            while not stop.is_set():
                results = await store.search(vec, RetrievalQuery(text="x", top_k=50, min_score=-1))
                sizes.add(len(results))
                assert len({r.chunk.document_id for r in results}) == 1
                await asyncio.sleep(0)

        readers = [asyncio.create_task(reader()) for _ in range(3)]
        for version in versions[1:]:
            await index(store, version)
        stop.set()
        await asyncio.gather(*readers)
        assert sizes == {4}  # never partially populated, never empty


class TestDeletion:
    async def test_delete_source_document_and_chunks(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider, dsn: str
    ) -> None:
        items = await corpus(embedder)
        for item in items:
            await index(store, item)
        total = await store.count()
        tides = next(i for i in items if i.document.source.uri == "memory://tides.txt")
        assert await store.delete_chunks([tides.chunks[0].chunk_id, "chk_" + "0" * 32]) == 1
        assert await store.count() == total - 1
        assert await store.delete_source("memory://tides.txt") == len(tides.chunks) - 1
        assert await store.delete_source("memory://tides.txt") == 0
        bread = next(i for i in items if i.document.source.uri == "memory://bread.md")
        assert await store.delete_document(bread.document.document_id) == len(bread.chunks)
        assert [s.source_uri for s in await store.list_sources()] == ["memory://risotto.txt"]
        gone = "SELECT count(*) FROM documents WHERE source_uri = 'memory://tides.txt'"
        assert await count(dsn, gone) == 0

    async def test_deleting_a_source_removes_its_whole_revision_history(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider, dsn: str
    ) -> None:
        for text in ("one version", "two version"):
            await index(store, await one(embedder, "a.txt", text))
        await store.delete_source("memory://a.txt")
        assert await count(dsn, "SELECT count(*) FROM documents") == 0


class TestEmbeddingSpaceAndIntegrityGuards:
    async def test_a_database_is_bound_to_one_embedding_space(
        self, store: PostgresVectorStore, dsn: str
    ) -> None:
        other = HashingEmbeddingProvider(dimensions=16)
        with pytest.raises(PipelineException) as info:
            await PostgresVectorStore(dsn, other.space).open()
        assert info.value.error.code is ErrorCode.INVALID_INPUT
        assert "different embedding space" in info.value.error.message
        renamed = HashingEmbeddingProvider(dimensions=32, model_id="another-model")
        with pytest.raises(PipelineException):
            await PostgresVectorStore(dsn, renamed.space).open()

    async def test_the_database_itself_rejects_wrong_dimension_vectors(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider, dsn: str
    ) -> None:
        await index(store, await one(embedder, "a.txt", "some text"))
        sql = (
            "INSERT INTO chunks (chunk_id, document_id, chunk_index, text, text_hash, "
            "start_char, end_char, embedding) SELECT 'chk_" + "9" * 32 + "', document_id, 99, "
            "'x', repeat('a', 64), 0, 1, '[1,2,3]'::vector FROM documents LIMIT 1"
        )
        async with await psycopg.AsyncConnection.connect(dsn) as conn:
            with pytest.raises(psycopg.errors.CheckViolation):
                await conn.execute(sql.encode())

    async def test_a_wrong_space_query_vector_is_refused(self, store: PostgresVectorStore) -> None:
        (vec,) = await HashingEmbeddingProvider(dimensions=16).embed(["x"])
        with pytest.raises(PipelineException) as info:
            await store.search(vec, RetrievalQuery(text="x"))
        assert info.value.error.code is ErrorCode.INVALID_INPUT

    async def test_the_database_enforces_chunk_offset_integrity(
        self, store: PostgresVectorStore, embedder: HashingEmbeddingProvider, dsn: str
    ) -> None:
        await index(store, await one(embedder, "a.txt", "some text"))
        sql = (
            "INSERT INTO chunks (chunk_id, document_id, chunk_index, text, text_hash, "
            "start_char, end_char, embedding) SELECT 'chk_" + "8" * 32 + "', document_id, 50, "
            "'abc', repeat('a', 64), 0, 10, array_fill(1, ARRAY[32])::vector "
            "FROM documents LIMIT 1"  # span of 10 characters, text of 3: must be refused
        )
        async with await psycopg.AsyncConnection.connect(dsn) as conn:
            with pytest.raises(psycopg.errors.CheckViolation):
                await conn.execute(sql.encode())


class TestFailureHandling:
    async def test_connection_failure_is_typed_retryable_and_leaks_nothing(
        self, dsn: str, embedder: HashingEmbeddingProvider
    ) -> None:
        unreachable = make_conninfo(dsn, port=1)
        store = PostgresVectorStore(unreachable, embedder.space, acquire_timeout_seconds=1.5)
        with pytest.raises(PipelineException) as info:
            await store.open()
        error = info.value.error
        assert (error.code, error.retryable) == (ErrorCode.PROVIDER_FAILURE, True)
        password = str(conninfo_to_dict(dsn)["password"])
        assert password not in str(info.value)

    async def test_statement_timeout_is_a_retryable_timeout_error(
        self, dsn: str, embedder: HashingEmbeddingProvider
    ) -> None:
        async with PostgresVectorStore(dsn, embedder.space, statement_timeout_seconds=0.3) as slow:
            with pytest.raises(PipelineException) as info:
                async with slow._connection(PipelineStage.RETRIEVE) as conn:
                    await conn.execute("SELECT pg_sleep(5)")
            error = info.value.error
            assert (error.code, error.retryable) == (ErrorCode.TIMEOUT, True)
            assert await slow.count() == 0  # the pool is still usable

    async def test_the_pool_recovers_after_the_server_drops_every_connection(
        self,
        store: PostgresVectorStore,
        embedder: HashingEmbeddingProvider,
        dsn: str,
        admin_dsn: str,
    ) -> None:
        item = await one(embedder, "a.txt", "some text")
        await index(store, item)
        async with await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin:
            await admin.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = %s AND pid <> pg_backend_pid()",
                (conninfo_to_dict(dsn)["dbname"],),
            )
        errors: list[PipelineException] = []
        for _ in range(4):
            try:
                assert await store.count() == len(item.chunks)
                break
            except PipelineException as exc:
                errors.append(exc)
        else:
            pytest.fail("the store never recovered")
        assert all(e.error.retryable for e in errors)

    async def test_close_releases_the_pool_and_is_idempotent(
        self, dsn: str, embedder: HashingEmbeddingProvider
    ) -> None:
        opened = await PostgresVectorStore(dsn, embedder.space).open()
        await opened.close()
        await opened.close()
        with pytest.raises(PipelineException) as info:
            await opened.count()
        assert info.value.error.code is ErrorCode.INTERNAL
