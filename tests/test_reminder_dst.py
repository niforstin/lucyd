"""Scheduling across the user's DST changes: what the tools echo is when the job fires."""

from __future__ import annotations

import datetime as dt
import os
import tempfile
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from config import USER_CLOCK_FMT

_VIENNA = ZoneInfo("Europe/Vienna")


@pytest.fixture(autouse=True)
def _job_scripts_in_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def _next_spring_forward_day() -> dt.date:
    """The next last-Sunday-of-March still ahead: a day whose 02:00-02:59 local does not exist in Vienna."""
    today = dt.datetime.now(dt.timezone.utc).date()
    for year in (today.year, today.year + 1):
        day = dt.date(year, 3, 31)
        day -= dt.timedelta(days=(day.weekday() + 1) % 7)
        if day > today + dt.timedelta(days=1):
            return day
    raise AssertionError("no spring-forward day within a year")


def test_resolve_when_echoes_the_wall_clock_the_job_fires_at_for_a_skipped_hour():
    """02:30 on the spring-forward night does not exist; the echo must name the time the job really fires."""
    from tools.reminder import _resolve_when, configure

    configure(http_auth_token="t", http_port=8100, user_tz=_VIENNA)
    day = _next_spring_forward_day()
    stamp, display, err = _resolve_when(f"{day.isoformat()} 02:30")
    assert err == ""
    fires = (
        dt.datetime.strptime(stamp, "%Y%m%d%H%M")
        .replace(tzinfo=dt.timezone.utc)
        .astimezone(_VIENNA)
    )
    assert display == fires.strftime(USER_CLOCK_FMT)


@pytest.mark.asyncio
async def test_list_scheduled_reads_at_in_utc_whatever_the_daemons_tz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """`at -l` prints in its process's TZ; the listing assumes UTC, so it must ask for UTC, as scheduling does."""
    from tools.reminder import configure, tool_list_scheduled

    configure(http_auth_token="t", http_port=8100, user_tz=_VIENNA)
    fire_utc = dt.datetime(2027, 1, 15, 8, 0, tzinfo=dt.timezone.utc)  # 09:00 CET
    fake = tmp_path / "bin"
    fake.mkdir()
    at = fake / "at"
    at.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-l" ]; then\n'
        f"  printf '7\\t%s a lucyd\\n' \"$(date -d @{int(fire_utc.timestamp())} '+%a %b %d %H:%M:%S %Y')\"\n"
        "else\n"
        '  echo \'{"message": "[Reminder] water the plants", "sender": "self"}\'\n'
        "fi\n"
    )
    at.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TZ", "Europe/Vienna")
    result = await tool_list_scheduled()
    assert "Fri, 15. Jan 2027 - 09:00 CET" in result
