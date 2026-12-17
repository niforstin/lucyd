"""Every time the framework writes for the agent is on one clock: ``[user] timezone``
(``Config.user_tz``) in ``config.USER_CLOCK_FMT``, and the user's day is the day in it.

A reminder's confirmation, the job list and the maintenance brief's ``Now:``
line write ``USER_CLOCK_FMT`` like every other stamp, rather than a format of
their own; no module parses the zone name again with its own fallback; the diary
turn's ``{date}`` and the weekly reset's day and week read the user's clock, not
the container clock, which is often UTC.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

import operations as ops
from config import USER_CLOCK_FMT, Config
from tools import reminder

_VIENNA = ZoneInfo("Europe/Vienna")
_DIARY_DIR = "notes/diary"


def _config(tmp_path: Path, timezone: str = "Europe/Vienna") -> Config:
    workspace = tmp_path / "workspace"
    (workspace / _DIARY_DIR).mkdir(parents=True, exist_ok=True)
    (workspace / "MAINTAIN.md").write_text("# protocol\nRun your pass.")
    (tmp_path / "data").mkdir(exist_ok=True)
    return Config(
        {
            "agent": {"name": "Mira", "workspace": str(workspace)},
            "user": {"name": "Alex", "timezone": timezone},
            "models": {
                "primary": {
                    "provider": "anthropic",
                    "model": "m",
                    "cost_per_mtok": [1.0, 1.0, 1.0, 1.0],
                }
            },
            "paths": {"data_dir": str(tmp_path / "data")},
            "maintain": {"enabled": True, "idle_minutes": 0, "quiet_hours": 0},
            "session": {"auto_reset": {"enabled": True, "idle_minutes": 60}},
            "behavior": {"compaction": {"diary_dir": _DIARY_DIR}},
        }
    )


@pytest.fixture(autouse=True)
def _job_scripts_in_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-in ``at`` never runs a job, so its script's ``rm -f`` never does."""
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


@pytest.fixture
def container_clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The process clock of the agent's container: UTC."""
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def _frozen(instant: _dt.datetime) -> SimpleNamespace:
    """``operations._dt`` with ``datetime.now`` pinned to *instant*."""

    class _Frozen(_dt.datetime):
        @classmethod
        def now(cls, tz: _dt.tzinfo | None = None) -> _dt.datetime:  # type: ignore[override]
            if tz is None:
                return instant.astimezone().replace(tzinfo=None)
            return instant.astimezone(tz)

    return SimpleNamespace(
        datetime=_Frozen,
        date=_dt.date,
        timedelta=_dt.timedelta,
        timezone=_dt.timezone,
        tzinfo=_dt.tzinfo,
        UTC=_dt.UTC,
    )


# ─── The scheduling tools ────────────────────────────────────────


async def _schedule(cfg: Config, when: str) -> str:
    reminder.configure(config=cfg)

    async def fake_at(_cmd: str, **_kwargs: object) -> MagicMock:
        proc = MagicMock()
        proc.communicate = AsyncMock(return_value=(b"", b"job 1 at ..."))
        proc.returncode = 0
        return proc

    with (
        patch("shutil.which", return_value="/usr/bin/at"),
        patch("asyncio.create_subprocess_shell", side_effect=fake_at),
    ):
        return await reminder.tool_remind_user("water the plants", when=when)


@pytest.mark.asyncio
async def test_a_reminders_confirmation_names_its_time_in_the_users_clock_format(
    tmp_path: Path,
) -> None:
    fires = (_dt.datetime.now(_VIENNA) + _dt.timedelta(hours=5)).replace(
        second=0, microsecond=0
    )
    result = await _schedule(_config(tmp_path), fires.strftime("%Y-%m-%d %H:%M"))
    assert result == f"Scheduled: reminder for {fires.strftime(USER_CLOCK_FMT)}"


def test_the_job_list_names_each_time_in_the_users_clock_format(
    tmp_path: Path,
) -> None:
    reminder.configure(config=_config(tmp_path))
    # `TZ=UTC at -l` prints 08:00 UTC: 09:00 in Vienna's winter.
    assert (
        reminder._to_user_tz_display("Fri Jan 15 08:00:00 2027")
        == "Fri, 15. Jan 2027 - 09:00 CET"
    )


@pytest.mark.asyncio
async def test_a_zone_the_system_lacks_is_warned_about_once_and_read_as_utc(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="lucyd"):
        cfg = _config(tmp_path, timezone="Mars/Olympus_Mons")
        fires = (_dt.datetime.now(_dt.UTC) + _dt.timedelta(hours=5)).replace(
            second=0, microsecond=0
        )
        result = await _schedule(cfg, fires.strftime("%Y-%m-%d %H:%M"))
    warned = [r for r in caplog.records if "Mars/Olympus_Mons" in r.getMessage()]
    assert len(warned) == 1
    assert result.endswith(" UTC")


# ─── The maintenance brief ───────────────────────────────────────


@pytest.mark.asyncio
async def test_the_maintenance_briefs_now_line_is_in_the_users_clock_format(
    tmp_path: Path,
) -> None:
    cfg = _config(tmp_path)
    pool = AsyncMock()
    pool.fetch = AsyncMock(return_value=[])
    pool.fetchval = AsyncMock(return_value=None)
    sessions = AsyncMock()
    sessions.list_contacts = AsyncMock(return_value=[])
    process_message = AsyncMock(return_value=True)
    locks: dict[str, Any] = {}
    with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
        await ops.handle_maintain(
            cfg,
            pool,
            None,
            sessions,
            process_message,
            lambda key: locks.setdefault(key, asyncio.Lock()),
        )
    text = process_message.await_args.kwargs["text"]
    stamp = next(ln for ln in text.splitlines() if ln.startswith("Now: "))[5:]
    wall, zone = stamp.rsplit(" ", 1)
    read = _dt.datetime.strptime(wall, USER_CLOCK_FMT.rsplit(" ", 1)[0])
    now = _dt.datetime.now(_VIENNA)
    assert zone == now.strftime("%Z")
    assert abs(read - now.replace(tzinfo=None)) < _dt.timedelta(minutes=2)


# ─── The user's day: the diary turn and the weekly reset ─────────


@pytest.mark.asyncio
async def test_the_diary_turns_date_is_the_users_day_not_the_containers(
    container_clock: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 23:30 UTC on 1 March is 00:30 on 2 March in Vienna.
    monkeypatch.setattr(
        ops, "_dt", _frozen(_dt.datetime(2027, 3, 1, 23, 30, tzinfo=_dt.UTC))
    )
    config = SimpleNamespace(
        user_name="Alex",
        diary_prompt="write the diary for {date}",
        diary_index_days=0,
        user_tz=_VIENNA,
        workspace=tmp_path,
    )
    sessions = MagicMock()
    sessions.has_session = AsyncMock(return_value=True)
    sessions.get_or_create = AsyncMock(
        return_value=SimpleNamespace(id="s1", messages=[], compaction_count=0)
    )
    texts: list[str] = []

    async def turn(**kwargs: object) -> bool:
        texts.append(str(kwargs["text"]))
        return True

    lock = MagicMock(__aenter__=AsyncMock(), __aexit__=AsyncMock(return_value=False))
    await ops.handle_compact(config, sessions, turn, lambda _k: lock, AsyncMock())
    assert texts == ["write the diary for 2027-03-02"]


def _reset_pool(created_at: _dt.datetime) -> AsyncMock:
    pool = AsyncMock()
    pool.fetchrow = AsyncMock(return_value={"id": "sess-old", "created_at": created_at})
    # Idle three hours on the real clock, which the idle gate reads.
    pool.fetchval = AsyncMock(return_value=time.time() - 3 * 3600)
    return pool


async def _reset(cfg: Config, created_at: _dt.datetime) -> dict[str, Any]:
    locks: dict[str, Any] = {}
    sessions = AsyncMock()
    return await ops.handle_session_reset(
        cfg,
        sessions,
        _reset_pool(created_at),
        lambda key: locks.setdefault(key, asyncio.Lock()),
    )


@pytest.mark.asyncio
async def test_the_weekly_reset_reads_the_diary_of_the_users_day(
    container_clock: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Tuesday 2 March, 00:30 in Vienna; still Monday 1 March in UTC.
    monkeypatch.setattr(
        ops, "_dt", _frozen(_dt.datetime(2027, 3, 1, 23, 30, tzinfo=_dt.UTC))
    )
    cfg = _config(tmp_path)
    (cfg.workspace / _DIARY_DIR / "2027-03-02.md").write_text("# diary")
    result = await _reset(cfg, _dt.datetime(2027, 2, 20, 9, 0, tzinfo=_dt.UTC))
    assert result["outcome"] == "reset"


@pytest.mark.asyncio
async def test_the_weekly_reset_counts_the_week_from_the_users_monday_midnight(
    container_clock: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Monday 1 March, 07:00 in Vienna.
    monkeypatch.setattr(
        ops, "_dt", _frozen(_dt.datetime(2027, 3, 1, 6, 0, tzinfo=_dt.UTC))
    )
    cfg = _config(tmp_path)
    (cfg.workspace / _DIARY_DIR / "2027-03-01.md").write_text("# diary")
    # Opened at 00:30 on Monday in Vienna (23:30 UTC on Sunday): this week's.
    opened = _dt.datetime(2027, 2, 28, 23, 30, tzinfo=_dt.UTC)
    assert (await _reset(cfg, opened))["outcome"] == "already_reset_this_week"
    # Opened at 23:30 on Sunday in Vienna: last week's.
    opened = _dt.datetime(2027, 2, 28, 22, 30, tzinfo=_dt.UTC)
    assert (await _reset(cfg, opened))["outcome"] == "reset"
