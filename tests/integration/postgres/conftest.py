"""Fixtures for REAL PostgreSQL + pgvector integration tests.

These tests talk to an actual server. They run only when ``RAG_TEST_POSTGRES_DSN`` points at
an administrative connection (for example the local container from
``docker/compose.pgvector.yaml``); otherwise they are skipped with a clear reason. Every test
gets its own freshly created database, dropped afterwards, so tests never see each other's
data and nothing else on the server is touched.
"""

import os
import uuid
from collections.abc import AsyncIterator

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from rag_pipeline.embeddings import HashingEmbeddingProvider
from rag_pipeline.storage.postgres import PostgresVectorStore, apply_migrations

ENV = "RAG_TEST_POSTGRES_DSN"


@pytest.fixture(scope="session")
def admin_dsn() -> str:
    dsn = os.environ.get(ENV)
    if not dsn:
        pytest.skip(f"real PostgreSQL tests need {ENV} (see docker/compose.pgvector.yaml)")
    return dsn


@pytest.fixture
async def raw_database(admin_dsn: str) -> AsyncIterator[str]:
    """A new, empty (un-migrated) database; yields its DSN."""
    name = f"rag_test_{uuid.uuid4().hex[:12]}"
    async with await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin:
        await admin.execute(f'CREATE DATABASE "{name}"'.encode())
    try:
        yield make_conninfo(admin_dsn, dbname=name)
    finally:
        async with await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin:
            await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'.encode())


@pytest.fixture
async def dsn(raw_database: str) -> str:
    """A migrated database."""
    async with await psycopg.AsyncConnection.connect(raw_database) as conn:
        await apply_migrations(conn)
    return raw_database


@pytest.fixture
def embedder() -> HashingEmbeddingProvider:
    return HashingEmbeddingProvider(dimensions=32)


@pytest.fixture
async def store(dsn: str, embedder: HashingEmbeddingProvider) -> AsyncIterator[PostgresVectorStore]:
    opened = await PostgresVectorStore(dsn, embedder.space, max_pool_size=6).open()
    try:
        yield opened
    finally:
        await opened.close()


async def query_rows(
    dsn: str, sql: str, params: tuple[object, ...] = ()
) -> list[tuple[object, ...]]:
    """Run a read-only query on a separate connection (independent of the store's pool)."""
    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        cursor = await conn.execute(sql.encode(), params or None)
        return [tuple(row) for row in await cursor.fetchall()]
