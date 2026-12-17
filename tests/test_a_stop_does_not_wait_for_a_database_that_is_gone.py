"""A stop never waits out a database that no longer answers.

Once the message loop has returned, the daemon saves every loaded session and
closes the pool. On a host shutdown Postgres stops beside the agent, and a
firewall between them can drop what the daemon then sends instead of refusing
it: every save waits out a connect of its own and the close never ends, which
would hold an idle daemon until the supervisor's SIGKILL. The saves and the
close share one deadline; past it the pool is dropped and the stop goes on.

``run()`` is driven whole against the test database. The pool is a stand-in
at asyncpg's boundary: it passes everything to the real pool until the test
says the database is gone, and from then on ``acquire`` never returns and
``close`` never ends.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import asyncpg
import pytest

import db as lucyd_db
import lucyd
from api import HTTPApi
from lucyd import LucydDaemon
from tests.test_daemon_integration import _make_config

_WAIT_S = (
    5.0  # generous bound on a stop that takes milliseconds; a hang fails, not blocks
)
_DEADLINE_S = 0.2  # the stop's database deadline for these tests


class _NeverAcquired:
    """What ``acquire`` hands out once the database is gone: entering it never returns."""

    async def __aenter__(self) -> asyncpg.Connection:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async def __aexit__(self, *exc: object) -> None:
        return None


class _Pool:
    """The test pool until ``gone`` is set, a database that answers nothing after."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool
        self.gone = False
        self.closed = False
        self.terminated = False

    def acquire(self, **kwargs: Any) -> Any:  # asyncpg's PoolAcquireContext is untyped
        if self.gone:
            return _NeverAcquired()
        return self._pool.acquire(**kwargs)

    async def close(self) -> None:
        """The borrowed pool stays open for the fixture; a gone database never answers the goodbye."""
        if self.gone:
            await asyncio.Event().wait()
        self.closed = True

    def terminate(self) -> None:
        self.terminated = True

    def __getattr__(
        self, name: str
    ) -> Any:  # every other pool call goes to the real pool
        return getattr(self._pool, name)


async def _stop_an_idle_daemon(
    tmp_path: Path,
    pool: asyncpg.Pool,
    monkeypatch: pytest.MonkeyPatch,
    *,
    database_gone: bool,
) -> tuple[_Pool, str]:
    """Run the daemon to its stop with one loaded session holding an unsaved row; returns the pool and the session id."""
    config = _make_config(
        tmp_path,
        database={"url_env": "LUCYD_TEST_RUN_DSN"},
        models={"primary": {"provider": "smoke-local"}},
        tools={"enabled": [], "plugins_dir": str(tmp_path / "no-plugins")},
        paths={"data_dir": str(tmp_path / "data")},
    )
    monkeypatch.setenv("LUCYD_TEST_RUN_DSN", "postgres://borrowed-test-pool")
    monkeypatch.setattr(lucyd, "_DATABASE_STOP_TIMEOUT", _DEADLINE_S, raising=False)
    stand_in = _Pool(pool)
    daemon = LucydDaemon(config)
    session_ids: list[str] = []

    async def loop_returns_at_once(self: LucydDaemon) -> None:
        session = await self.session_mgr.get_or_create("user:testuser")
        session.messages.append({"role": "user", "content": "not saved yet"})
        session_ids.append(session.id)
        stand_in.gone = database_gone

    with (
        patch.object(LucydDaemon, "_setup_logging", lambda self: None),
        patch.object(LucydDaemon, "_setup_signals", lambda self, loop: None),
        patch("lucyd.set_non_dumpable", lambda: None),
        patch.object(lucyd_db, "create_pool", AsyncMock(return_value=stand_in)),
        patch.object(HTTPApi, "start", AsyncMock()),
        patch.object(HTTPApi, "stop", AsyncMock()),
        patch.object(LucydDaemon, "_message_loop", loop_returns_at_once),
    ):
        await asyncio.wait_for(daemon.run(), timeout=_WAIT_S)
    return stand_in, session_ids[0]


async def test_a_stop_ends_within_its_deadline_when_the_database_no_longer_answers(
    tmp_path: Path,
    pool: asyncpg.Pool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="lucyd"):
        stand_in, _ = await _stop_an_idle_daemon(
            tmp_path, pool, monkeypatch, database_gone=True
        )

    assert stand_in.terminated, "the pool was left open behind a database that is gone"
    assert not stand_in.closed
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1, warnings
    assert "the database did not answer" in warnings[0]
    assert caplog.records[-1].getMessage() == "Lucyd daemon stopped"
    assert not (tmp_path / "state" / "lucyd.pid").exists()


async def test_a_stop_saves_each_loaded_session_and_closes_the_pool_when_the_database_answers(
    tmp_path: Path,
    pool: asyncpg.Pool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="lucyd"):
        stand_in, session_id = await _stop_an_idle_daemon(
            tmp_path, pool, monkeypatch, database_gone=False
        )

    saved = await pool.fetchval(
        "SELECT count(*) FROM sessions.messages WHERE session_id = $1", session_id
    )
    assert saved == 1
    assert stand_in.closed
    assert not stand_in.terminated
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert caplog.records[-1].getMessage() == "Lucyd daemon stopped"
