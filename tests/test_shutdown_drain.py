"""A stop signal drains the work the daemon already acknowledged.

The first SIGTERM/SIGINT switches the HTTP API to answering 503 on every route
that would start new work, then queues the shutdown sentinel behind every
accepted item, so the message loop runs them all before it returns. A second
signal stops the loop after the item in progress. Reads, ``run_script``'s
``/tool/invoke`` and ``/outbound/send`` keep answering throughout.

The API runs on its production route table (``HTTPApi.start()``); the daemon's
turns are a stub, so these tests see only the queue and the loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from aiohttp import ClientSession

from api import HTTPApi
from lucyd import LucydDaemon, PriorityMessageQueue
from tests.test_api import _HTTP_DEFAULTS, _echo_registry
from tests.test_daemon_integration import _make_config
from tool_rpc import CapabilityStore

_TOKEN = "drain-test-token"
_AUTH = {"Authorization": f"Bearer {_TOKEN}"}
_WAIT_S = (
    5.0  # generous bound on steps that take milliseconds; a hang fails, not blocks
)


def _api(queue: PriorityMessageQueue, tmp_path: Path, **overrides: object) -> HTTPApi:
    settings: dict[str, object] = {
        **_HTTP_DEFAULTS,
        "download_dir": str(tmp_path / "downloads"),
    }
    settings.update(overrides)
    return HTTPApi(
        queue=queue,
        host="127.0.0.1",
        port=0,
        auth_token=_TOKEN,
        agent_timeout=_WAIT_S,
        **settings,
    )


@contextlib.asynccontextmanager
async def _serving(api: HTTPApi) -> AsyncIterator[str]:
    """Run the API as the daemon does (``start()``) and yield its base URL."""
    await api.start()
    try:
        host, port = api._runner.addresses[0][:2]
        yield f"http://{host}:{port}"
    finally:
        await api.stop()


class _SignalRecorder:
    """Stands in for the event loop: keeps what ``_setup_signals`` registers."""

    def __init__(self) -> None:
        self._handlers: dict[int, tuple[Callable[..., object], tuple[object, ...]]] = {}

    def add_signal_handler(
        self, sig: int, callback: Callable[..., object], *args: object
    ) -> None:
        self._handlers[sig] = (callback, args)

    def deliver(self, sig: int) -> None:
        callback, args = self._handlers[sig]
        callback(*args)


class _Turns:
    """Stub for ``LucydDaemon._process_message``: records each turn, holds some open."""

    def __init__(self, hold: set[str]) -> None:
        self.done: list[str] = []
        self._hold = hold
        self._started: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self._released: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)

    async def __call__(self, *, text: str, **_: object) -> bool:
        self._started[text].set()
        if text in self._hold:
            await self._released[text].wait()
        self.done.append(text)
        return True

    async def started(self, text: str) -> None:
        await asyncio.wait_for(self._started[text].wait(), timeout=_WAIT_S)

    def release(self, text: str) -> None:
        self._released[text].set()


def _daemon(
    tmp_path: Path, turns: _Turns
) -> tuple[LucydDaemon, HTTPApi, _SignalRecorder]:
    """A daemon whose loop runs ``turns``, with its API and registered signal handlers."""
    daemon = LucydDaemon(_make_config(tmp_path))
    daemon.pipeline = MagicMock()  # the loop takes only session locks from it
    daemon.pipeline.get_session_lock.return_value = asyncio.Lock()
    daemon._process_message = turns
    api = _api(daemon.queue, tmp_path, control_queue=daemon._control_queue)
    daemon._http_api = api
    signals = _SignalRecorder()
    daemon._setup_signals(signals)
    return daemon, api, signals


async def _post_event(http: ClientSession, url: str, text: str) -> int:
    async with http.post(
        f"{url}/api/v1/system/event",
        headers=_AUTH,
        json={"message": text, "sender": "automation"},
    ) as resp:
        return resp.status


# ─── The daemon: first signal drains, second stops ────────────────


@pytest.mark.asyncio
async def test_events_accepted_during_a_turn_all_run_before_the_loop_returns_on_sigterm(
    tmp_path: Path,
) -> None:
    turns = _Turns(hold={"in flight"})
    daemon, api, signals = _daemon(tmp_path, turns)
    async with _serving(api) as url, ClientSession() as http:
        loop_task = asyncio.create_task(daemon._message_loop())
        assert await _post_event(http, url, "in flight") == 202
        await turns.started("in flight")
        assert await _post_event(http, url, "first") == 202
        assert await _post_event(http, url, "second") == 202

        signals.deliver(signal.SIGTERM)
        turns.release("in flight")
        await asyncio.wait_for(loop_task, timeout=_WAIT_S)

    assert turns.done == ["in flight", "first", "second"]


@pytest.mark.asyncio
async def test_after_sigterm_a_new_event_gets_503_and_is_never_queued(
    tmp_path: Path,
) -> None:
    daemon, api, signals = _daemon(tmp_path, _Turns(hold=set()))
    async with _serving(api) as url, ClientSession() as http:
        signals.deliver(signal.SIGTERM)
        queued = daemon.queue.qsize()  # the shutdown sentinel

        async with http.post(
            f"{url}/api/v1/system/event",
            headers=_AUTH,
            json={"message": "too late", "sender": "automation"},
        ) as resp:
            assert resp.status == 503
            assert (await resp.json())["error"] == "shutting down"
        async with http.get(f"{url}/api/v1/status") as resp:
            assert resp.status == 200

    assert daemon.queue.qsize() == queued


@pytest.mark.asyncio
async def test_a_second_sigterm_stops_after_the_current_item_and_drops_the_rest(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    turns = _Turns(hold={"in flight", "first"})
    daemon, api, signals = _daemon(tmp_path, turns)
    async with _serving(api) as url, ClientSession() as http:
        loop_task = asyncio.create_task(daemon._message_loop())
        assert await _post_event(http, url, "in flight") == 202
        await turns.started("in flight")
        assert await _post_event(http, url, "first") == 202
        assert await _post_event(http, url, "second") == 202

        signals.deliver(signal.SIGTERM)
        turns.release("in flight")
        await turns.started("first")
        with caplog.at_level(logging.WARNING, logger="lucyd"):
            signals.deliver(signal.SIGTERM)
        turns.release("first")
        await asyncio.wait_for(loop_task, timeout=_WAIT_S)

    assert turns.done == ["in flight", "first"]
    assert "1 queued item(s) dropped" in caplog.text


@pytest.mark.asyncio
async def test_sigterm_with_a_full_queue_stops_after_the_current_item_and_counts_the_drop(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    daemon, api, signals = _daemon(tmp_path, _Turns(hold=set()))
    daemon.queue = PriorityMessageQueue(maxsize=2)
    api.queue = daemon.queue
    for text in ("a", "b"):
        daemon.queue.put_nowait(
            {"talker": "system", "sender": "automation", "text": text}
        )

    with caplog.at_level(logging.WARNING, logger="lucyd"):
        signals.deliver(signal.SIGTERM)

    assert daemon.running is False
    assert "2 queued item(s) dropped" in caplog.text
    async with _serving(api) as url, ClientSession() as http:
        assert await _post_event(http, url, "too late") == 503


# ─── The API: which routes the draining switch refuses ────────────


# Every route in HTTPApi.start() that queues work or starts an operation,
# with a body it would otherwise accept.
_WORK_ROUTES = [
    ("/api/v1/chat", {"message": "hi"}),
    ("/api/v1/chat/stream", {"message": "hi"}),
    ("/api/v1/inbound/telegram", {"message": "hi"}),
    ("/api/v1/inbound/email", {"message": "hi"}),
    ("/api/v1/system/event", {"message": "hi", "sender": "automation"}),
    ("/api/v1/agent/action", {"message": "[Reminder] hi", "sender": "self"}),
    ("/api/v1/sessions/reset", {"target": "all"}),
    ("/api/v1/compact", {}),
    ("/api/v1/index", {"full": False}),
    ("/api/v1/maintain", {}),
    ("/api/v1/sessions/auto-reset", {}),
    ("/api/v1/keys/probe", {}),
]


# POST routes that start no work of their own: the in-flight turn's run_script
# calls, delivery without a turn, and the reserved stub (always 501).
_OPEN_POST_ROUTES = {
    "/api/v1/tool/invoke",
    "/api/v1/outbound/send",
    "/api/v1/inbound/whatsapp",
}


@pytest.mark.asyncio
async def test_the_refused_routes_are_every_post_route_but_the_open_ones(
    tmp_path: Path,
) -> None:
    api = _api(PriorityMessageQueue(), tmp_path)
    async with _serving(api):
        posts = {
            route.resource.canonical
            for route in api._runner.app.router.routes()
            if route.method == "POST"
        }
    assert posts == {path for path, _ in _WORK_ROUTES} | _OPEN_POST_ROUTES


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "body"), _WORK_ROUTES, ids=[p for p, _ in _WORK_ROUTES]
)
async def test_while_draining_every_work_route_answers_503_and_starts_nothing(
    tmp_path: Path,
    path: str,
    body: dict[str, object],
) -> None:
    queue = PriorityMessageQueue()
    control: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    operations = {
        name: AsyncMock(return_value={"outcome": "ran"})
        for name in (
            "handle_index",
            "handle_maintain",
            "handle_session_reset",
            "handle_key_probe",
        )
    }
    api = _api(queue, tmp_path, control_queue=control, **operations)
    api.begin_shutdown()

    async with _serving(api) as url, ClientSession() as http:
        async with http.post(f"{url}{path}", headers=_AUTH, json=body) as resp:
            assert resp.status == 503
            assert await resp.json() == {"error": "shutting down"}

    assert queue.qsize() == 0
    assert control.empty()
    for operation in operations.values():
        operation.assert_not_awaited()


@pytest.mark.asyncio
async def test_reads_tool_invoke_and_outbound_send_keep_answering_while_draining(
    tmp_path: Path,
) -> None:
    delivered: list[httpx.Request] = []

    def bridge(request: httpx.Request) -> httpx.Response:
        delivered.append(request)
        return httpx.Response(200, json={"ok": True})

    store = CapabilityStore()
    nonce = store.mint(
        frozenset({"echo"}), ttl_seconds=60, session_id="s", talker="user"
    )
    api = _api(
        PriorityMessageQueue(),
        tmp_path,
        tool_registry=_echo_registry(),
        capability_store=store,
        bridges_primary="telegram",
        outbound_http_client=httpx.AsyncClient(transport=httpx.MockTransport(bridge)),
    )
    api.begin_shutdown()

    async with _serving(api) as url, ClientSession() as http:
        for read in (
            "/api/v1/status",
            "/api/v1/sessions",
            "/api/v1/monitor",
            "/api/v1/plugins",
        ):
            async with http.get(f"{url}{read}", headers=_AUTH) as resp:
                assert resp.status == 200, read
        async with http.post(
            f"{url}/api/v1/tool/invoke",
            headers={"X-Tool-Cap": nonce},
            json={"name": "echo", "arguments": {"text": "hi"}},
        ) as resp:
            assert resp.status == 200
            assert (await resp.json())["text"] == "echo: hi"
        async with http.post(
            f"{url}/api/v1/outbound/send", headers=_AUTH, json={"text": "your reminder"}
        ) as resp:
            assert resp.status == 200
            assert (await resp.json())["delivered"] is True

    assert len(delivered) == 1
