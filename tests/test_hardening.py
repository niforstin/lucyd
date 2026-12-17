"""Tests for hardening.set_non_dumpable and its wiring into startup.

The behavioural test proves the real protection: after a process marks itself
non-dumpable, a same-uid child can no longer read the parent's
/proc/<pid>/environ. It runs in a fresh subprocess so the pytest runner is
never itself made non-dumpable, and skips on non-Linux and on root (root
bypasses the /proc ownership check, so it cannot demonstrate the denial).
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import textwrap
from unittest.mock import MagicMock, patch

import pytest

import hardening

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_non_linux_is_noop(monkeypatch):
    """On a non-Linux platform set_non_dumpable is a no-op returning False."""
    monkeypatch.setattr(hardening.platform, "system", lambda: "Darwin")
    assert hardening.set_non_dumpable() is False


@pytest.mark.skipif(
    platform.system() != "Linux", reason="prctl PR_SET_DUMPABLE is Linux-only"
)
def test_linux_sets_and_reads_back_non_dumpable():
    """In a child process, set_non_dumpable returns True and PR_GET_DUMPABLE==0.

    Run in a subprocess so this test process stays dumpable (coverage,
    debuggers, and other tests keep working).
    """
    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {REPO_ROOT!r})
        import ctypes
        from hardening import set_non_dumpable
        assert set_non_dumpable() is True
        libc = ctypes.CDLL(None, use_errno=True)
        assert libc.prctl(3, 0, 0, 0, 0) == 0  # PR_GET_DUMPABLE == SUID_DUMP_DISABLE
        print("OK")
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert out.returncode == 0, out.stderr
    assert "OK" in out.stdout


@pytest.mark.skipif(
    platform.system() != "Linux", reason="prctl PR_SET_DUMPABLE is Linux-only"
)
@pytest.mark.skipif(
    os.geteuid() == 0,
    reason="root bypasses /proc ownership; denial is for non-root same-uid",
)
def test_same_uid_child_cannot_read_environ_after_non_dumpable():
    """A same-uid child gets PermissionError reading a non-dumpable parent's environ."""
    script = textwrap.dedent(
        f"""
        import os, subprocess, sys
        sys.path.insert(0, {REPO_ROOT!r})
        os.environ["CANARY_SECRET_XYZ"] = "leaked-value-12345"
        from hardening import set_non_dumpable
        assert set_non_dumpable() is True
        pid = os.getpid()
        probe = (
            "import sys\\n"
            "try:\\n"
            "    data = open('/proc/%d/environ' % int(sys.argv[1]), 'rb').read()\\n"
            "    print('READABLE', b'CANARY_SECRET_XYZ' in data)\\n"
            "except PermissionError:\\n"
            "    print('DENIED')\\n"
        )
        r = subprocess.run([sys.executable, "-c", probe, str(pid)],
                           capture_output=True, text=True)
        sys.stdout.write(r.stdout)
        sys.stderr.write(r.stderr)
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert out.returncode == 0, out.stderr
    assert "DENIED" in out.stdout
    assert "READABLE" not in out.stdout


@pytest.mark.asyncio
async def test_telegram_bridge_calls_set_non_dumpable_at_startup():
    """The Telegram bridge hardens itself before it starts serving."""
    import channels.telegram as tg

    order: list[str] = []

    def _fake_load_config() -> None:
        tg.TOKEN = "test-token"

    async def _fake_start_outbound_server():
        order.append("outbound")
        runner = MagicMock()

        async def _cleanup() -> None:
            return None

        runner.cleanup = _cleanup
        return runner

    async def _fake_poll_loop() -> None:
        order.append("poll")

    def _mark() -> bool:
        order.append("non_dumpable")
        return True

    with (
        patch.object(tg, "load_config", _fake_load_config),
        patch.object(tg, "set_non_dumpable", _mark),
        patch.object(tg, "_start_outbound_server", _fake_start_outbound_server),
        patch.object(tg, "poll_loop", _fake_poll_loop),
    ):
        await tg.main()

    assert order and order[0] == "non_dumpable", (
        f"expected hardening first, got {order}"
    )


def test_daemon_run_hardens_before_touching_state():
    """LucydDaemon.run() calls set_non_dumpable before any state/DB work.

    We make the mocked helper raise a sentinel; run() must reach it right after
    logging, so the sentinel proves the call fires before pid-file / DB setup.
    """
    import asyncio

    import lucyd
    from tests.test_daemon_integration import _make_config

    class _Sentinel(RuntimeError):
        pass

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        from pathlib import Path

        config = _make_config(Path(tmp))
        daemon = lucyd.LucydDaemon(config)

        called: list[bool] = []

        def _raise() -> bool:
            called.append(True)
            raise _Sentinel

        with (
            patch.object(lucyd.LucydDaemon, "_setup_logging", lambda self: None),
            patch.object(lucyd, "set_non_dumpable", _raise),
        ):
            with pytest.raises(_Sentinel):
                asyncio.run(daemon.run())

    assert called == [True]
