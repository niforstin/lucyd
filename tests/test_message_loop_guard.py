"""An item that raises fails alone: the message loop reports it and goes on.

``process_message`` catches only around the agentic loop, so a Postgres blip in
session setup, a context-building error or a non-``PluginError`` preprocessor
failure leaves it as an exception; so can a reset or the nightly compact. The
loop's per-item guard logs and counts such a failure, answers whoever waits on
the item (future, SSE stream) in its endpoint's failure shape, and takes the
next item. Cancellation is not a failure and still ends the loop.

The daemon's turns are a stub, as in ``tests/test_shutdown_drain.py``; resets
and the compact run for real against a session manager whose storage fails.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest

from lucyd import LucydDaemon
from tests.test_daemon_integration import _make_config

_WAIT_S = (
    5.0  # generous bound on steps that take milliseconds; a hang fails, not blocks
)
_BLIP = "connection was closed in the middle of operation"


class _Turns:
    """Stub for ``LucydDaemon._process_message``: raises for chosen texts, records the rest."""

    def __init__(self, raise_for: dict[str, BaseException]) -> None:
        self.done: list[str] = []
        self.trace_ids: dict[str, str] = {}
        self._raise_for = raise_for

    async def __call__(self, *, text: str, trace_id: str, **_: object) -> bool:
        self.trace_ids[text] = trace_id
        if text in self._raise_for:
            raise self._raise_for[text]
        self.done.append(text)
        return True


def _daemon(tmp_path: Path, turns: _Turns) -> LucydDaemon:
    daemon = LucydDaemon(_make_config(tmp_path))
    daemon.pipeline = (
        MagicMock()
    )  # the loop takes session locks and error_counts from it
    daemon.pipeline.get_session_lock.return_value = asyncio.Lock()
    daemon.pipeline.error_counts = {}
    daemon._process_message = turns
    return daemon


def _failing_storage() -> MagicMock:
    """A session manager whose every Postgres read fails."""
    session_mgr = MagicMock()
    blip = asyncpg.ConnectionDoesNotExistError(_BLIP)
    session_mgr.has_session = AsyncMock(side_effect=blip)
    session_mgr.list_contacts = AsyncMock(side_effect=blip)
    return session_mgr


def _future() -> asyncio.Future[dict[str, Any]]:
    return asyncio.get_running_loop().create_future()


async def _run_until_sentinel(daemon: LucydDaemon) -> None:
    await daemon.queue.put(None)
    await asyncio.wait_for(daemon._message_loop(), timeout=_WAIT_S)


@pytest.mark.asyncio
async def test_a_sync_user_turn_that_raises_gets_the_error_reply_and_the_loop_runs_the_next_item(
    tmp_path: Path,
) -> None:
    turns = _Turns(raise_for={"first": RuntimeError("db blip")})
    daemon = _daemon(tmp_path, turns)
    future = _future()
    await daemon.queue.put(
        {
            "talker": "user",
            "sender": "testuser",
            "text": "first",
            "response_future": future,
        }
    )
    await daemon.queue.put(
        {"talker": "system", "sender": "automation", "text": "second"}
    )

    await _run_until_sentinel(daemon)

    assert future.result() == {
        "error": "RuntimeError: db blip",
        "reply": daemon.config.error_message,
    }
    assert turns.done == ["second"]
    assert daemon.pipeline.error_counts == {"message_loop_item": 1}


@pytest.mark.asyncio
async def test_a_queued_item_that_raises_is_dropped_and_the_loop_runs_the_next_item(
    tmp_path: Path,
) -> None:
    turns = _Turns(raise_for={"first": RuntimeError("db blip")})
    daemon = _daemon(tmp_path, turns)
    await daemon.queue.put(
        {"talker": "system", "sender": "automation", "text": "first"}
    )
    await daemon.queue.put(
        {"talker": "system", "sender": "automation", "text": "second"}
    )

    await _run_until_sentinel(daemon)

    assert turns.done == ["second"]
    assert daemon.pipeline.error_counts == {"message_loop_item": 1}


@pytest.mark.asyncio
async def test_a_stream_turn_that_raises_ends_its_stream_with_the_error_event(
    tmp_path: Path,
) -> None:
    daemon = _daemon(
        tmp_path, _Turns(raise_for={"hi": RuntimeError("context build failed")})
    )
    future = _future()
    stream: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    await daemon.queue.put(
        {
            "talker": "operator",
            "sender": "agentctl",
            "text": "hi",
            "response_future": future,
            "stream_queue": stream,
        }
    )

    await _run_until_sentinel(daemon)

    assert stream.get_nowait() == {
        "error": "RuntimeError: context build failed",
        "done": True,
    }
    assert stream.get_nowait() is None
    assert future.result() == {
        "error": "RuntimeError: context build failed"
    }  # no reply: operator


@pytest.mark.asyncio
async def test_a_compact_that_raises_answers_status_failed_and_the_loop_runs_the_next_item(
    tmp_path: Path,
) -> None:
    turns = _Turns(raise_for={})
    daemon = _daemon(tmp_path, turns)
    daemon.session_mgr = _failing_storage()
    future = _future()
    await daemon.queue.put({"type": "compact", "response_future": future})
    await daemon.queue.put(
        {"talker": "system", "sender": "automation", "text": "after"}
    )

    await _run_until_sentinel(daemon)

    assert future.result() == {
        "status": "failed",
        "error": f"ConnectionDoesNotExistError: {_BLIP}",
    }
    assert turns.done == ["after"]


@pytest.mark.asyncio
async def test_a_control_queue_reset_that_raises_answers_reset_false_and_the_loop_goes_on(
    tmp_path: Path,
) -> None:
    turns = _Turns(raise_for={})
    daemon = _daemon(tmp_path, turns)
    daemon.session_mgr = _failing_storage()
    future = _future()
    await daemon._control_queue.put(
        {"type": "reset", "sender": "all", "all": True, "response_future": future}
    )
    await daemon.queue.put(
        {"talker": "system", "sender": "automation", "text": "after"}
    )

    await _run_until_sentinel(daemon)

    assert future.result() == {
        "reset": False,
        "error": f"ConnectionDoesNotExistError: {_BLIP}",
    }
    assert turns.done == ["after"]


@pytest.mark.asyncio
async def test_cancellation_inside_a_turn_still_ends_the_loop(tmp_path: Path) -> None:
    turns = _Turns(raise_for={"first": asyncio.CancelledError()})
    daemon = _daemon(tmp_path, turns)
    future = _future()
    await daemon.queue.put(
        {
            "talker": "user",
            "sender": "testuser",
            "text": "first",
            "response_future": future,
        }
    )
    await daemon.queue.put(
        {"talker": "system", "sender": "automation", "text": "second"}
    )
    await daemon.queue.put(None)

    loop_task = asyncio.create_task(daemon._message_loop())
    await asyncio.wait({loop_task}, timeout=_WAIT_S)

    assert loop_task.cancelled()
    assert turns.done == []
    assert not future.done()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "talker", "sender"),
    [
        ("sync", "user", "testuser"),
        ("queued", "system", "automation"),
    ],
)
async def test_the_failure_is_logged_at_error_with_its_trace_id_kind_and_session(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    talker: str,
    sender: str,
) -> None:
    turns = _Turns(raise_for={"boom": RuntimeError("db blip")})
    daemon = _daemon(tmp_path, turns)
    item: dict[str, Any] = {"talker": talker, "sender": sender, "text": "boom"}
    if kind == "sync":
        item["response_future"] = _future()
    await daemon.queue.put(item)

    with caplog.at_level(logging.ERROR, logger="lucyd"):
        await _run_until_sentinel(daemon)

    [record] = [r for r in caplog.records if r.levelno == logging.ERROR]
    message = record.getMessage()
    assert turns.trace_ids["boom"][:8] in message
    assert f"{kind} item" in message
    assert f"{talker}:{sender}" in message
    assert record.exc_info is not None and record.exc_info[0] is RuntimeError
