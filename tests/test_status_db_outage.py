"""``/api/v1/status`` and ``/metrics`` keep answering while Postgres is down.

``LucydDaemon._build_status`` reads ``today_cost`` and ``active_sessions`` from
Postgres. When the database does not answer, those two fields are ``null``, the
body says ``"status": "degraded"`` and ``"db": "down"``, the ``lucyd_db_up``
gauge is 0, and both endpoints still answer 200: the daemon is alive, and a
healthcheck that failed would only restart a container that cannot fix
Postgres. The outage is logged once when it starts (WARNING) and once when it
ends (INFO), not on every poll.

The outages are the errors asyncpg itself raises: a refused connection (the
server is stopped), a pool that is already closed, and a connection the server
drops in the middle of the query.
"""

from __future__ import annotations

import logging
import socket
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any, NoReturn

import asyncpg
import pytest
from aiohttp import ClientSession
from prometheus_client import REGISTRY

import metrics
from lucyd import LucydDaemon
from metering import MeteringDB
from session import SessionManager
from tests.test_daemon_integration import _make_config
from tests.test_shutdown_drain import _api, _serving

_UPTIME_S = (
    7200  # far above any other test daemon's uptime, so a fresh gauge is recognisable
)


class _DroppedMidQueryPool:
    """A pool whose server terminates the backend while the query runs."""

    async def fetch(self, *_: object) -> NoReturn:
        raise asyncpg.ConnectionDoesNotExistError(
            "connection was closed in the middle of operation"
        )

    fetchval = fetch


@pytest.fixture
def refused_dsn() -> Iterator[str]:
    """A DSN whose port is bound but never listening: every connect() is refused."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    try:
        yield f"postgres://lucyd:lucyd@127.0.0.1:{sock.getsockname()[1]}/lucyd_test_unreachable"
    finally:
        sock.close()


@pytest.fixture(params=["refused", "closed_pool", "dropped_mid_query"])
async def down_pool(
    request: pytest.FixtureRequest, refused_dsn: str
) -> AsyncIterator[Any]:
    """A pool on which every query fails the way asyncpg fails when Postgres is down."""
    if request.param == "dropped_mid_query":
        yield _DroppedMidQueryPool()
        return
    pool = await asyncpg.create_pool(refused_dsn, min_size=0, max_size=1)
    if request.param == "closed_pool":
        await pool.close()
    try:
        yield pool
    finally:
        await pool.close()


def _daemon(tmp_path: Path, db: Any) -> LucydDaemon:
    daemon = LucydDaemon(_make_config(tmp_path))
    daemon.start_time = time.time() - _UPTIME_S
    _point_at(daemon, db)
    return daemon


def _point_at(daemon: LucydDaemon, db: Any) -> None:
    daemon.metering_db = MeteringDB(db)
    daemon.session_mgr = SessionManager(db)


def _gauge(name: str) -> float | None:
    return REGISTRY.get_sample_value(name)


# ─── _build_status ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_unreachable_database_reports_degraded_with_null_db_fields(
    tmp_path: Path,
    down_pool: Any,
) -> None:
    daemon = _daemon(tmp_path, down_pool)
    daemon.queue.put_nowait({"text": "queued"})

    status = await daemon._build_status()

    assert status["status"] == "degraded"
    assert status["db"] == "down"
    assert status["today_cost"] is None
    assert status["active_sessions"] is None
    assert status["uptime_seconds"] >= _UPTIME_S
    assert status["queue_depth"] == 1
    assert status["model"] == "test-model"


@pytest.mark.skipif(not metrics.ENABLED, reason="prometheus_client not installed")
@pytest.mark.asyncio
async def test_unreachable_database_zeroes_db_up_and_leaves_active_sessions_at_last_value(
    tmp_path: Path,
    down_pool: Any,
) -> None:
    daemon = _daemon(tmp_path, down_pool)
    metrics.ACTIVE_SESSIONS.set(7)  # the last count the database gave

    await daemon._build_status()

    assert _gauge("lucyd_db_up") == 0.0
    assert _gauge("lucyd_active_sessions") == 7.0
    assert _gauge("lucyd_uptime_seconds") >= _UPTIME_S


@pytest.mark.asyncio
async def test_outage_logs_one_warning_and_recovery_one_info(
    tmp_path: Path,
    refused_dsn: str,
    pool: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    down = await asyncpg.create_pool(refused_dsn, min_size=0, max_size=1)
    daemon = _daemon(tmp_path, down)
    try:
        with caplog.at_level(logging.INFO, logger="lucyd"):
            await daemon._build_status()
            await daemon._build_status()
            [warning] = [
                r
                for r in caplog.records
                if r.name == "lucyd" and r.levelno == logging.WARNING
            ]
            assert "ConnectionRefusedError" in warning.getMessage()
            caplog.clear()

            _point_at(daemon, pool)
            status = await daemon._build_status()
            await daemon._build_status()
    finally:
        await down.close()

    assert status["status"] == "ok"
    assert status["db"] == "up"
    assert status["today_cost"] == 0.0
    assert status["active_sessions"] == 0
    assert [r.levelno for r in caplog.records if r.name == "lucyd"] == [logging.INFO]
    if metrics.ENABLED:
        assert _gauge("lucyd_db_up") == 1.0


# ─── Over HTTP ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_status_and_metrics_answer_200_while_postgres_is_unreachable(
    tmp_path: Path,
    down_pool: Any,
) -> None:
    daemon = _daemon(tmp_path, down_pool)
    api = _api(daemon.queue, tmp_path, get_status=daemon._build_status)

    async with _serving(api) as url, ClientSession() as http:
        async with http.get(f"{url}/api/v1/status") as resp:
            assert resp.status == 200
            body = await resp.json()
        async with http.get(f"{url}/metrics") as resp:
            assert resp.status == 200
            exposition = await resp.text()

    assert body["status"] == "degraded"
    assert body["db"] == "down"
    assert body["today_cost"] is None
    assert body["active_sessions"] is None
    if metrics.ENABLED:
        samples = dict(
            line.rsplit(" ", 1)
            for line in exposition.splitlines()
            if line.startswith(("lucyd_db_up ", "lucyd_uptime_seconds "))
        )
        assert samples["lucyd_db_up"] == "0.0"
        assert float(samples["lucyd_uptime_seconds"]) >= _UPTIME_S
