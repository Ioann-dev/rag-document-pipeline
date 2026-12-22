"""Versioned, checksummed, forward-only SQL migrations."""

import hashlib
import re
from dataclasses import dataclass
from importlib.resources import files
from typing import TYPE_CHECKING

from rag_pipeline.domain import ErrorCode, PipelineException, PipelineStage

if TYPE_CHECKING:
    from psycopg import AsyncConnection

_NAME = re.compile(r"^(\d{4})_([a-z0-9_]+)\.sql$")
_LOCK_KEY = "rag_pipeline.schema_migrations"
_BOOTSTRAP = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    integer PRIMARY KEY,
    name       text        NOT NULL,
    checksum   text        NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now()
)
"""


@dataclass(frozen=True, slots=True)
class Migration:
    """One packaged migration file."""

    version: int
    name: str
    sql: str

    @property
    def checksum(self) -> str:
        """SHA-256 of the SQL text, recorded when applied."""
        return hashlib.sha256(self.sql.encode("utf-8")).hexdigest()


def load_migrations() -> list[Migration]:
    """Packaged migrations in version order. Versions must be unique and gap-free from 1."""
    found: list[Migration] = []
    for entry in files("rag_pipeline.storage.postgres").joinpath("migrations").iterdir():
        match = _NAME.match(entry.name)
        if match:
            found.append(Migration(int(match.group(1)), match.group(2), entry.read_text("utf-8")))
    found.sort(key=lambda migration: migration.version)
    if [m.version for m in found] != list(range(1, len(found) + 1)):
        raise PipelineException.of(
            ErrorCode.CONFIGURATION,
            PipelineStage.STORE,
            "packaged migrations must be numbered 0001.. without gaps or duplicates",
        )
    return found


def latest_version() -> int:
    """Highest packaged migration version."""
    return load_migrations()[-1].version


async def applied_versions(conn: "AsyncConnection") -> dict[int, str]:
    """``{version: checksum}`` of applied migrations (empty if the table does not exist)."""
    exists = await (await conn.execute("SELECT to_regclass('schema_migrations')")).fetchone()
    if exists is None or exists[0] is None:
        return {}
    rows = await (await conn.execute("SELECT version, checksum FROM schema_migrations")).fetchall()
    return {int(version): str(checksum) for version, checksum in rows}


async def apply_migrations(conn: "AsyncConnection") -> list[int]:
    """Apply every pending migration atomically (one transaction, serialised by an advisory lock).

    Already-applied migrations are verified against their recorded checksum; a modified
    migration is refused. Returns the versions applied by this call.
    """
    migrations = load_migrations()
    async with conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (_LOCK_KEY,))
        await conn.execute(_BOOTSTRAP)
        applied = await applied_versions(conn)
        for migration in migrations:
            recorded = applied.get(migration.version)
            if recorded is not None and recorded != migration.checksum:
                raise PipelineException.of(
                    ErrorCode.CONFIGURATION,
                    PipelineStage.STORE,
                    f"migration {migration.version:04d} was modified after being applied",
                )
        pending = [m for m in migrations if m.version not in applied]
        for migration in pending:
            await conn.execute(migration.sql.encode())
            await conn.execute(
                "INSERT INTO schema_migrations (version, name, checksum) VALUES (%s, %s, %s)",
                (migration.version, migration.name, migration.checksum),
            )
    return [m.version for m in pending]
