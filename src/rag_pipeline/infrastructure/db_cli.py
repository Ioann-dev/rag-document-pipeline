"""``rag-pipeline-db``: apply and inspect PostgreSQL migrations (extra ``postgres``)."""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING

from rag_pipeline.domain import ErrorCode, PipelineException, PipelineStage
from rag_pipeline.infrastructure.config import load_settings
from rag_pipeline.storage.postgres import (
    apply_migrations,
    latest_version,
    load_migrations,
    map_database_error,
    postgres_support_available,
)
from rag_pipeline.storage.postgres.migrate import applied_versions

if TYPE_CHECKING:
    from psycopg import AsyncConnection


async def _connect(dsn: str) -> "AsyncConnection":
    import psycopg  # noqa: PLC0415

    try:
        return await psycopg.AsyncConnection.connect(dsn, connect_timeout=10)
    except Exception as exc:
        raise map_database_error(exc, PipelineStage.STORE) from None


async def _run(command: str) -> list[str]:
    if not postgres_support_available():
        raise PipelineException.of(
            ErrorCode.DEPENDENCY_MISSING,
            PipelineStage.STORE,
            "PostgreSQL support requires the optional dependency: "
            "pip install 'rag-document-pipeline[postgres]'",
        )
    settings = load_settings(store_backend="postgres")
    assert settings.postgres_dsn is not None  # noqa: S101 - enforced by Settings
    conn = await _connect(settings.postgres_dsn.get_secret_value())
    try:
        if command == "migrate":
            applied = await apply_migrations(conn)
            return [f"applied migrations: {applied or 'none (already up to date)'}"]
        done = await applied_versions(conn)
        return [
            f"{m.version:04d} {m.name:<24} {'applied' if m.version in done else 'PENDING'}"
            for m in load_migrations()
        ] + [f"latest packaged version: {latest_version()}"]
    except PipelineException:
        raise
    except Exception as exc:
        raise map_database_error(exc, PipelineStage.STORE) from None
    finally:
        await conn.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point; the DSN comes from ``RAG_POSTGRES_DSN``, never from arguments."""
    parser = argparse.ArgumentParser(prog="rag-pipeline-db", description=__doc__)
    parser.add_argument("command", choices=["migrate", "status"])
    args = parser.parse_args(argv)
    try:
        lines = asyncio.run(_run(args.command))
    except PipelineException as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0
