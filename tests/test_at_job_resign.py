"""A job spooled before a LUCYD_HTTP_TOKEN rotation still fires.

Each at-job signs its body with a key derived from the bearer in force when it
was scheduled (``hardening.at_job_signature``), and ``/api/v1/agent/action``
checks it against the bearer in force when it fires: after a rotation every
job already in the spool posts a signature the API refuses (401), and the
reminder never reaches the user. At start the daemon re-spools each such job, same
body, same minute, signed under the current bearer.
"""

from __future__ import annotations

import datetime as dt
import logging
import shlex
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from hardening import AT_JOB_SIG_HEADER, at_job_signature
from tools import reminder

_OLD, _NEW = "bearer-before-rotation", "bearer-after-rotation"


class _FakeAt:
    """``at -l``, ``at -c``, ``at -t … -f``, ``atrm`` over an in-memory spool, as at 3.2 prints them."""

    def __init__(self) -> None:
        self.jobs: dict[int, tuple[dt.datetime, str]] = {}
        self.queue: dict[int, str] = {}
        self.next_id = 7
        self.removed: list[int] = []

    def add(self, when: dt.datetime, script: str, queue: str = "a") -> int:
        job = self.next_id
        self.next_id += 1
        self.jobs[job] = (when, script)
        self.queue[job] = queue
        return job

    async def shell(self, cmd: str, **_: object) -> AsyncMock:
        out, err, rc = "", "", 0
        argv = shlex.split(cmd)
        if argv[:3] == ["TZ=UTC", "at", "-l"]:
            out = "".join(
                f"{j}\t{w:%a %b %d %H:%M:%S %Y} {self.queue[j]} lucy\n"
                for j, (w, _) in sorted(self.jobs.items())
            )
        elif argv[:2] == ["at", "-c"]:
            job = int(argv[2])
            if job in self.jobs:
                out = (
                    "#!/bin/sh\n# atrun uid=1000 gid=1000\n# mail lucy 0\numask 22\n"
                    "PATH=/usr/bin:/bin; export PATH\ncd /app || {\n\t echo 'Execution directory "
                    "inaccessible' >&2\n\t exit 1\n}\n" + self.jobs[job][1]
                )
            else:
                err, rc = f"Cannot find jobid {job}\n", 1
        elif argv[:3] == ["TZ=UTC", "at", "-t"]:
            when = dt.datetime.strptime(argv[3], "%Y%m%d%H%M").replace(
                tzinfo=dt.timezone.utc
            )
            job = self.add(when, Path(argv[5]).read_text())
            err = f"job {job} at {when:%a %b %d %H:%M:%S %Y}\n"
        elif argv[0] == "atrm":
            job = int(argv[1])
            self.removed.append(job)
            if self.jobs.pop(job, None) is None:
                err, rc = f"Cannot find jobid {job}\n", 1
        else:
            raise AssertionError(f"unexpected command {cmd!r}")
        proc = AsyncMock()
        proc.communicate = AsyncMock(return_value=(out.encode(), err.encode()))
        proc.returncode = rc
        return proc


def _signed(script: str) -> tuple[str, str]:
    """The payload and signature a job's curl line posts."""
    line = next(ln for ln in script.splitlines() if ln.startswith("curl "))
    args = iter(shlex.split(line)[1:])
    payload = signature = ""
    for arg in args:
        if arg == "-H":
            name, _, value = next(args).partition(": ")
            if name == AT_JOB_SIG_HEADER:
                signature = value
        elif arg == "--data-binary":
            payload = next(args)
    return payload, signature


@pytest.fixture(autouse=True)
def _scripts_in_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A spooled job's temp script lands in the test's own directory, never in /tmp."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


@pytest.fixture
def at() -> _FakeAt:
    fake = _FakeAt()
    with (
        patch("shutil.which", return_value="/usr/bin/at"),
        patch("asyncio.create_subprocess_shell", side_effect=fake.shell),
    ):
        yield fake


def _future(days: int = 3) -> dt.datetime:
    return (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=days)).replace(
        second=0, microsecond=0
    )


async def test_a_job_spooled_under_the_old_token_is_respooled_signed_under_the_new_one(
    at: _FakeAt,
) -> None:
    reminder.configure(http_auth_token=_OLD, http_port=8100)
    when = _future()
    old_job = at.add(
        when,
        "#!/bin/sh\n"
        + reminder._at_job_body("[Reminder] call the vet")
        + "rm -f /tmp/x.sh\n",
    )
    old_payload, _ = _signed(at.jobs[old_job][1])
    reminder.configure(http_auth_token=_NEW, http_port=8100)

    moved = await reminder.resign_spooled_jobs()

    assert moved == 1
    assert old_job not in at.jobs
    [(new_when, new_script)] = at.jobs.values()
    payload, signature = _signed(new_script)
    assert new_when == when
    assert payload == old_payload
    assert signature == at_job_signature(_NEW, payload.encode())


async def test_a_job_signed_under_the_current_token_is_left_alone(at: _FakeAt) -> None:
    reminder.configure(http_auth_token=_NEW, http_port=8100)
    job = at.add(
        _future(),
        "#!/bin/sh\n" + reminder._at_job_body("[Scheduled task] tidy the notes"),
    )

    assert await reminder.resign_spooled_jobs() == 0
    assert list(at.jobs) == [job]
    assert at.removed == []


async def test_a_job_spooled_before_a_port_change_is_respooled_to_the_new_port(
    at: _FakeAt,
) -> None:
    reminder.configure(http_auth_token=_NEW, http_port=8100)
    at.add(_future(), "#!/bin/sh\n" + reminder._at_job_body("[Reminder] port"))
    reminder.configure(http_auth_token=_NEW, http_port=8200)

    assert await reminder.resign_spooled_jobs() == 1
    [(_, script)] = at.jobs.values()
    assert "http://localhost:8200/api/v1/agent/action" in script


async def test_a_job_of_another_shape_running_or_overdue_is_left_alone(
    at: _FakeAt,
) -> None:
    reminder.configure(http_auth_token=_OLD, http_port=8100)
    outbound = at.add(
        _future(),
        "#!/bin/sh\ncurl -s -X POST http://localhost:8100/api/v1/outbound/send "
        "-H 'Content-Type: application/json' -d '{\"text\": \"hi\"}'\n",
    )
    running = at.add(
        _future(), "#!/bin/sh\n" + reminder._at_job_body("[Reminder] now"), queue="="
    )
    overdue = at.add(
        _future(-1), "#!/bin/sh\n" + reminder._at_job_body("[Reminder] late")
    )
    reminder.configure(http_auth_token=_NEW, http_port=8100)

    assert await reminder.resign_spooled_jobs() == 0
    assert sorted(at.jobs) == sorted([outbound, running, overdue])


async def test_the_old_jobs_temp_script_goes_with_it(
    at: _FakeAt, tmp_path: Path
) -> None:
    reminder.configure(http_auth_token=_OLD, http_port=8100)
    leftover = tmp_path / "lucyd-scheduled-abc.sh"
    leftover.write_text("#!/bin/sh\n")
    at.add(
        _future(),
        "#!/bin/sh\n" + reminder._at_job_body("[Reminder] x") + f"rm -f {leftover}\n",
    )
    reminder.configure(http_auth_token=_NEW, http_port=8100)

    assert await reminder.resign_spooled_jobs() == 1
    assert not leftover.exists()


async def test_the_daemon_resigns_the_spool_once_its_token_is_known(
    tmp_path: Path,
    pool: object,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """lucyd.run awaits the re-sign after _init_tools and survives a spool it cannot list."""
    import db as lucyd_db
    import lucyd
    from lucyd import LucydDaemon
    from tests.test_daemon_integration import _make_config

    class _Stop(Exception):
        pass

    config = _make_config(
        tmp_path,
        database={"url_env": "LUCYD_TEST_RUN_DSN"},
        models={"primary": {"provider": "smoke-local"}},
        tools={"enabled": ["remind_user"], "plugins_dir": str(tmp_path / "no-plugins")},
        paths={"data_dir": str(tmp_path / "data")},
    )
    monkeypatch.setenv("LUCYD_TEST_RUN_DSN", "postgres://borrowed-test-pool")
    daemon = LucydDaemon(config)
    order: list[str] = []
    init_tools = LucydDaemon._init_tools

    def tools_then_note(self: LucydDaemon) -> None:
        init_tools(self)
        order.append("tools")

    async def resign() -> int:
        order.append("resign")
        raise OSError("at -l exited 1: atd not running")

    with (
        patch.object(LucydDaemon, "_setup_logging", lambda self: None),
        patch("lucyd.set_non_dumpable", lambda: None),
        patch.object(lucyd_db, "create_pool", AsyncMock(return_value=pool)),
        patch.object(lucyd_db, "close_pool", AsyncMock()),
        patch.object(LucydDaemon, "_init_tools", tools_then_note),
        patch.object(lucyd, "resign_spooled_jobs", resign),
        patch.object(LucydDaemon, "_write_tools_md", side_effect=_Stop),
        caplog.at_level(logging.ERROR, logger="lucyd"),
    ):
        with pytest.raises(_Stop):
            await daemon.run()

    assert order == ["tools", "resign"]
    assert "at-job re-sign failed: at -l exited 1: atd not running" in caplog.text
