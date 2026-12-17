"""The schema directory is the migration history ``db.ensure_schema`` replays.

Every ``schema/NNN_*.sql`` runs once, in order, and its version is recorded in
``public.schema_version``. The consequence this pins: a table or column a later
migration drops is absent from any database the runner has brought up to date —
including a fresh one, where 001 creates it and 005 or 010 takes it away again in
the same pass.
"""

from __future__ import annotations

from typing import Any

import pytest

import db

# knowledge tables 001 created that no code ever read or wrote: the retired
# consolidation path's file-hash cache and an evolution watermark with no
# writer. schema/005 drops both.
_DROPPED_KNOWLEDGE_TABLES = {"consolidation_file_hashes", "evolution_state"}

# The knowledge tables the agent's memory actually uses.
_LIVE_KNOWLEDGE_TABLES = {"facts", "episodes", "entity_aliases", "consolidation_state"}

# sessions.sessions columns 001 created for the compaction warning, which is
# gone: nothing reads or writes them. schema/010 drops both.
_DROPPED_SESSION_COLUMNS = {"warned_about_compaction", "pending_system_warning"}

# The sessions.sessions columns the framework reads and writes.
_LIVE_SESSION_COLUMNS = {
    "id",
    "contact",
    "model",
    "compaction_count",
    "closed_at",
    "prompt_sent",
    "prompt_seen",
}


async def _session_columns(pool: Any) -> set[str]:
    rows = await pool.fetch(
        "SELECT column_name FROM information_schema.columns"
        " WHERE table_schema = 'sessions' AND table_name = 'sessions'",
    )
    return {r["column_name"] for r in rows}


async def _knowledge_tables(pool: Any) -> set[str]:
    rows = await pool.fetch(
        "SELECT tablename FROM pg_tables WHERE schemaname = 'knowledge'",
    )
    return {r["tablename"] for r in rows}


@pytest.mark.asyncio
async def test_every_migration_file_is_recorded_as_applied(pool: Any) -> None:
    """ensure_schema leaves a row in schema_version for each file in schema/."""
    on_disk = {version for version, _ in db._collect_migrations()}
    rows = await pool.fetch("SELECT version FROM public.schema_version")
    applied = {r["version"] for r in rows}
    assert on_disk <= applied, f"migrations never applied: {sorted(on_disk - applied)}"


@pytest.mark.asyncio
async def test_dead_knowledge_tables_are_dropped(pool: Any) -> None:
    """The two tables nothing read are gone once the migrations have run."""
    present = await _knowledge_tables(pool)
    assert not (present & _DROPPED_KNOWLEDGE_TABLES), (
        f"dropped tables still present: {sorted(present & _DROPPED_KNOWLEDGE_TABLES)}"
    )


@pytest.mark.asyncio
async def test_live_knowledge_tables_survive(pool: Any) -> None:
    """The drop migration takes exactly the dead tables and nothing else."""
    present = await _knowledge_tables(pool)
    assert _LIVE_KNOWLEDGE_TABLES <= present, (
        f"live tables missing: {sorted(_LIVE_KNOWLEDGE_TABLES - present)}"
    )


@pytest.mark.asyncio
async def test_the_compaction_warnings_session_columns_are_dropped(pool: Any) -> None:
    """The two columns of the removed compaction warning are gone once the migrations have run."""
    present = await _session_columns(pool)
    assert not (present & _DROPPED_SESSION_COLUMNS), (
        f"dropped columns still present: {sorted(present & _DROPPED_SESSION_COLUMNS)}"
    )


@pytest.mark.asyncio
async def test_live_session_columns_survive(pool: Any) -> None:
    """The column drop takes exactly the warning's two columns and nothing else."""
    present = await _session_columns(pool)
    assert _LIVE_SESSION_COLUMNS <= present, (
        f"live columns missing: {sorted(_LIVE_SESSION_COLUMNS - present)}"
    )
