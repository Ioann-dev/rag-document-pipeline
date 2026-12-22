"""PostgreSQL adapter logic that needs no server: SQL construction, migrations, error mapping.

These are *mocked/pure* tests. Real-database behaviour is covered separately in
``tests/integration/postgres`` (marker ``postgres``).
"""

import psycopg
import pytest
from psycopg import errors as pg_errors

from rag_pipeline.domain import (
    EmbeddingKind,
    EmbeddingSpace,
    ErrorCode,
    MetadataFilter,
    PipelineException,
    PipelineStage,
    RetrievalQuery,
)
from rag_pipeline.storage.postgres import (
    PostgresVectorStore,
    latest_version,
    load_migrations,
    map_database_error,
    postgres_support_available,
    run_guarded,
)
from rag_pipeline.storage.postgres import store as store_module
from rag_pipeline.storage.postgres.sql import (
    build_filters,
    text_query,
    text_search_sql,
    vector_literal,
    vector_search_sql,
)

SPACE = EmbeddingSpace(
    provider="hashing",
    model="m",
    dimensions=4,
    kind=EmbeddingKind.LEXICAL_OFFLINE,
    vector_model_id="m",
)
PF = ErrorCode.PROVIDER_FAILURE
HOSTILE = "'; DROP TABLE chunks; --"


class TestFilterSql:
    def test_no_filters_only_restricts_to_current_revisions(self) -> None:
        where, params = build_filters(RetrievalQuery(text="x"))
        assert (where, params) == ("d.is_current", {})

    def test_every_filter_kind_becomes_a_bound_parameter(self) -> None:
        query = RetrievalQuery(
            text="x",
            document_ids=frozenset({"doc_" + "b" * 32, "doc_" + "a" * 32}),
            filters=(
                MetadataFilter(field="media_type", value="text/plain"),
                MetadataFilter(field="language", value="en"),
                MetadataFilter(field="source_uri", value="memory://a"),
                MetadataFilter(field="tag", value="t"),
                MetadataFilter(field="year", value=2024),
            ),
        )
        where, params = build_filters(query)
        assert where == (
            "d.is_current AND d.document_id = ANY(%(document_ids)s) AND d.media_type = %(f0)s "
            "AND d.language = %(f1)s AND d.source_uri = %(f2)s AND %(f3)s = ANY(d.tags) "
            "AND d.attributes @> %(f4)s::jsonb"
        )
        assert params["document_ids"] == ["doc_" + "a" * 32, "doc_" + "b" * 32]  # sorted: stable
        assert params["f4"] == '{"year": 2024}'

    def test_hostile_values_never_reach_the_sql_text(self) -> None:
        query = RetrievalQuery(
            text=HOSTILE,
            filters=(
                MetadataFilter(field="tag", value=HOSTILE),
                MetadataFilter(field="media_type", value=HOSTILE),
                MetadataFilter(field="note", value=HOSTILE),
            ),
        )
        where, params = build_filters(query)
        assert "DROP" not in where
        assert HOSTILE in params.values() or HOSTILE in str(params)

    def test_text_fields_compared_with_non_strings_match_nothing(self) -> None:
        for field in ("media_type", "language", "source_uri", "tag"):
            where, params = build_filters(
                RetrievalQuery(text="x", filters=(MetadataFilter(field=field, value=3),))
            )
            assert where == "d.is_current AND FALSE"
            assert params == {}

    def test_boolean_attribute_filter_is_json_boolean(self) -> None:
        _, params = build_filters(
            RetrievalQuery(text="x", filters=(MetadataFilter(field="draft", value=False),))
        )
        assert params["f0"] == '{"draft": false}'


class TestSearchSql:
    def test_vector_search_is_exact_cosine_with_deterministic_ties(self) -> None:
        sql, params = vector_search_sql(
            RetrievalQuery(text=HOSTILE, top_k=7, min_score=0.25), (1.0, 0.5, 0.0, 2.0)
        )
        assert "<=> %(vec)s::vector" in sql
        assert "ORDER BY c.embedding <=> %(vec)s::vector ASC, c.chunk_id ASC" in sql
        assert "LIMIT %(k)s" in sql
        assert HOSTILE not in sql
        assert params["vec"] == "[1.0,0.5,0.0,2.0]"
        assert (params["k"], params["min_score"]) == (7, 0.25)

    def test_text_search_uses_a_bound_or_query_and_stable_ordering(self) -> None:
        tsquery = text_query("Which pages cover citations?")
        assert tsquery == "citations | cover | pages | which"
        sql, params = text_search_sql(RetrievalQuery(text="x", top_k=3), tsquery)
        assert "to_tsquery('simple', %(tsq)s)" in sql
        assert "ORDER BY score DESC, c.chunk_id ASC" in sql
        assert params["tsq"] == tsquery

    @pytest.mark.parametrize("text", ["", "   ", "!!! ??? ...", HOSTILE.replace("DROP", "")])
    def test_text_query_contains_only_word_tokens(self, text: str) -> None:
        result = text_query(text)
        if result is not None:
            assert all(part.replace("_", "").isalnum() for part in result.split(" | "))
        else:
            assert not any(ch.isalnum() for ch in text)

    def test_vector_literal_round_trips_floats_exactly(self) -> None:
        values = (0.1, 1e-9, -3.5, 2.0)
        parsed = tuple(float(p) for p in vector_literal(values).strip("[]").split(","))
        assert parsed == values


class TestMigrationsPackaging:
    def test_packaged_migrations_are_contiguous_and_checksummed(self) -> None:
        migrations = load_migrations()
        assert [m.version for m in migrations] == list(range(1, len(migrations) + 1))
        assert latest_version() == len(migrations)
        assert len({m.checksum for m in migrations}) == len(migrations)
        assert all(len(m.checksum) == 64 for m in migrations)

    def test_initial_schema_declares_the_integrity_guarantees(self) -> None:
        sql = load_migrations()[0].sql
        for needle in (
            "CREATE EXTENSION IF NOT EXISTS vector",
            "documents_one_current_per_source",
            "ON DELETE CASCADE",
            "end_char - start_char = char_length(text)",
            "tsvector GENERATED ALWAYS",
            "USING gin (tsv)",
        ):
            assert needle in sql

    def test_gaps_in_numbering_are_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from rag_pipeline.storage.postgres import migrate  # noqa: PLC0415

        class Entry:
            def __init__(self, name: str) -> None:
                self.name = name

            def read_text(self, _encoding: str) -> str:
                return "SELECT 1"

        class Dir:
            def joinpath(self, _name: str) -> "Dir":
                return self

            def iterdir(self) -> list[Entry]:
                return [Entry("0001_a.sql"), Entry("0003_c.sql"), Entry("notes.txt")]

        monkeypatch.setattr(migrate, "files", lambda _pkg: Dir())
        with pytest.raises(PipelineException) as info:
            migrate.load_migrations()
        assert info.value.error.code is ErrorCode.CONFIGURATION


class TestErrorMapping:
    @pytest.mark.parametrize(
        ("exc", "code", "retryable"),
        [
            (
                psycopg.OperationalError("connection to postgres://u:p@h failed"),
                ErrorCode.PROVIDER_FAILURE,
                True,
            ),
            (psycopg.InterfaceError("closed"), PF, True),
            (pg_errors.QueryCanceled("statement timeout"), ErrorCode.TIMEOUT, True),
            (pg_errors.SerializationFailure("x"), PF, True),
            (pg_errors.DeadlockDetected("x"), PF, True),
            (
                pg_errors.UniqueViolation("duplicate key value (secret-row)"),
                ErrorCode.PROVIDER_FAILURE,
                False,
            ),
            (pg_errors.DataError("bad data secret-row"), PF, False),
            (
                psycopg.ProgrammingError("syntax error near secret-row"),
                ErrorCode.PROVIDER_FAILURE,
                False,
            ),
        ],
    )
    def test_driver_errors_are_typed_with_fixed_messages(
        self, exc: Exception, code: ErrorCode, retryable: bool
    ) -> None:
        error = map_database_error(exc, PipelineStage.STORE).error
        assert (error.code, error.retryable) == (code, retryable)
        for leaked in ("postgres://", "secret-row", "u:p"):
            assert leaked not in error.message

    def test_pool_errors_are_recognised_by_name(self) -> None:
        class PoolTimeout(Exception):  # noqa: N818
            pass

        error = map_database_error(
            PoolTimeout("no connection available"), PipelineStage.STORE
        ).error
        assert (error.code, error.retryable) == (PF, True)

    async def test_run_guarded_maps_and_passes_through(self) -> None:
        async def ok() -> int:
            return 3

        async def typed() -> int:
            raise PipelineException.of(ErrorCode.NOT_FOUND, PipelineStage.STORE, "x")

        async def driver() -> int:
            raise psycopg.OperationalError("dsn=secret")

        assert await run_guarded(PipelineStage.STORE, ok) == 3
        with pytest.raises(PipelineException) as typed_info:
            await run_guarded(PipelineStage.STORE, typed)
        assert typed_info.value.error.code is ErrorCode.NOT_FOUND
        with pytest.raises(PipelineException) as driver_info:
            await run_guarded(PipelineStage.STORE, driver)
        assert "secret" not in str(driver_info.value)


class TestStoreConstruction:
    def test_repr_hides_the_dsn(self) -> None:
        store = PostgresVectorStore("postgresql://user:hunter2@127.0.0.1/db", SPACE)
        assert "hunter2" not in repr(store)
        assert "redacted" in repr(store)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"min_pool_size": 0},
            {"min_pool_size": 3, "max_pool_size": 2},
            {"acquire_timeout_seconds": 0},
            {"statement_timeout_seconds": 0},
        ],
    )
    def test_invalid_pool_configuration(self, kwargs: dict[str, float]) -> None:
        with pytest.raises(ValueError, match="must"):
            PostgresVectorStore("postgresql://x@127.0.0.1/db", SPACE, **kwargs)  # type: ignore[arg-type]

    def test_missing_driver_is_a_typed_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(store_module, "psycopg", None)
        assert not postgres_support_available()
        with pytest.raises(PipelineException) as info:
            PostgresVectorStore("postgresql://x@127.0.0.1/db", SPACE)
        assert info.value.error.code is ErrorCode.DEPENDENCY_MISSING
        assert "rag-document-pipeline[postgres]" in info.value.error.message

    async def test_unopened_store_refuses_work_and_upsert_is_unsupported(self) -> None:
        store = PostgresVectorStore("postgresql://x@127.0.0.1/db", SPACE)
        with pytest.raises(PipelineException) as info:
            await store.count()
        assert info.value.error.code is ErrorCode.INTERNAL
        with pytest.raises(PipelineException) as unsupported:
            await store.upsert([], [])
        assert unsupported.value.error.code is ErrorCode.UNSUPPORTED

    async def test_unreachable_server_fails_fast_with_a_retryable_typed_error(self) -> None:
        store = PostgresVectorStore(
            "postgresql://u:topsecret@127.0.0.1:1/db?connect_timeout=1",
            SPACE,
            acquire_timeout_seconds=1.5,
        )
        with pytest.raises(PipelineException) as info:
            await store.open()
        assert (info.value.error.code, info.value.error.retryable) == (
            ErrorCode.PROVIDER_FAILURE,
            True,
        )
        assert "topsecret" not in str(info.value)
        await store.close()  # safe after a failed open
