"""Facts the agent's own maintenance session stored do not wake the next maintenance pass.

The harvest before a compaction runs on the maintenance session and stores the
day's facts, each already put past its neighbours by its own re-ask. A pass
woken by those facts alone has nothing left to do with them. A fact stored
in any other session — a user turn, or a writer the store cannot
name — still wakes the pass, and a pass that runs for any reason still shows
every new fact in its brief.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

import operations as ops
from tests.test_maintain import _config, _lock_factory, _quiesce, _session_mgr
from tools import set_dispatching_session
from tools.memory_write import configure, handle_memory_write

_MAINTENANCE = "maint-session-1"
_USER = "user-session-1"


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    (ws / "notes").mkdir(parents=True)
    (ws / "MAINTAIN.md").write_text("# protocol body\nRun your pass.")
    (ws / "MEMORY.md").write_text("memory")
    return ws


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


async def _sessions(pool: Any) -> None:
    for session_id, contact in (
        (_MAINTENANCE, "system:maintenance"),
        (_USER, "user:nicolas"),
    ):
        await pool.execute(
            "INSERT INTO sessions.sessions (id, contact, model) VALUES ($1, $2, 'm')",
            session_id,
            contact,
        )


async def _fact(pool: Any, attribute: str, value: str, writer: str) -> None:
    await pool.execute(
        "INSERT INTO knowledge.facts (entity, attribute, value, source_session) "
        "VALUES ('nicolas', $1, $2, $3)",
        attribute,
        value,
        writer,
    )


async def _maintain(
    workspace: Path, data_dir: Path, pool: Any
) -> tuple[dict[str, Any], AsyncMock]:
    pm = AsyncMock(return_value=True)
    with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
        result = await ops.handle_maintain(
            _config(workspace, data_dir),
            pool,
            None,
            _session_mgr(),
            pm,
            _lock_factory(),
        )
    return result, pm


@pytest.mark.asyncio
async def test_a_fact_its_own_harvest_stored_does_not_wake_the_pass(
    workspace: Path, data_dir: Path, pool: Any
) -> None:
    await _sessions(pool)
    _quiesce(workspace, data_dir, age_hours=6)
    await _fact(pool, "trip", "lisbon in march", _MAINTENANCE)

    result, pm = await _maintain(workspace, data_dir, pool)

    assert result["outcome"] == "skipped_nothing_new"
    pm.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_fact_stored_in_a_user_turn_still_wakes_the_pass(
    workspace: Path, data_dir: Path, pool: Any
) -> None:
    await _sessions(pool)
    _quiesce(workspace, data_dir, age_hours=6)
    await _fact(pool, "trip", "lisbon in march", _MAINTENANCE)
    await _fact(pool, "boots", "size 42", _USER)

    result, pm = await _maintain(workspace, data_dir, pool)

    assert result["outcome"] == "ran"
    assert result["trigger"] == "substance"
    pm.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_fact_whose_writer_the_store_cannot_name_still_wakes_the_pass(
    workspace: Path, data_dir: Path, pool: Any
) -> None:
    _quiesce(workspace, data_dir, age_hours=6)
    await _fact(pool, "boots", "size 42", "agent")

    result, pm = await _maintain(workspace, data_dir, pool)

    assert result["outcome"] == "ran"
    assert result["trigger"] == "substance"


@pytest.mark.asyncio
async def test_a_pass_that_runs_still_shows_the_facts_its_harvest_stored(
    workspace: Path, data_dir: Path, pool: Any
) -> None:
    await _sessions(pool)
    _quiesce(workspace, data_dir, age_hours=6)
    await _fact(pool, "trip", "lisbon in march", _MAINTENANCE)
    await _fact(pool, "boots", "size 42", _USER)

    result, pm = await _maintain(workspace, data_dir, pool)

    brief = pm.await_args.kwargs["text"]
    assert "  - nicolas · trip · lisbon in march" in brief
    assert "  - nicolas · boots · size 42" in brief
    assert result["new_facts"] == 2


@pytest.mark.asyncio
async def test_memory_write_records_the_session_of_the_turn_that_stored_the_fact(
    pool: Any,
) -> None:
    configure(pool=pool)
    set_dispatching_session(_MAINTENANCE)
    try:
        await handle_memory_write("nicolas", "trip", "lisbon in march")
    finally:
        set_dispatching_session("")
        configure(pool=None)

    writer = await pool.fetchval(
        "SELECT source_session FROM knowledge.facts "
        "WHERE entity = 'nicolas' AND attribute = 'trip' AND invalidated_at IS NULL"
    )
    assert writer == _MAINTENANCE
