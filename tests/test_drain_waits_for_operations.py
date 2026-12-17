"""A stop signal waits for a maintenance pass the API already started.

``POST /api/v1/maintain`` runs its pass inside the HTTP handler, outside the
message queue, so the queue's shutdown sentinel does not sort behind it. The
drain must still not end while that pass runs: a pass cut short has written
facts and files but not advanced its watermark, and the next fire harvests the
same span again.
"""

from __future__ import annotations

import asyncio
import signal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import ClientSession

from tests.test_daemon_integration import _attach_metering
from tests.test_shutdown_drain import _AUTH, _api, _daemon, _serving, _Turns, _WAIT_S


@pytest.mark.asyncio
async def test_sigterm_drain_does_not_end_while_a_maintenance_pass_runs(
    tmp_path: Path,
) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def held_maintain() -> dict[str, Any]:
        started.set()
        await release.wait()
        return {"outcome": "ran"}

    daemon, _, signals = _daemon(tmp_path, _Turns(hold=set()))
    api = _api(
        daemon.queue,
        tmp_path,
        control_queue=daemon._control_queue,
        handle_maintain=held_maintain,
    )
    daemon._http_api = api
    async with _serving(api) as url, ClientSession() as http:
        loop_task = asyncio.create_task(daemon._message_loop())
        post = asyncio.create_task(http.post(f"{url}/api/v1/maintain", headers=_AUTH))
        await asyncio.wait_for(started.wait(), timeout=_WAIT_S)

        signals.deliver(signal.SIGTERM)
        await asyncio.sleep(1.5)  # the loop polls its queue every second
        drained_early = loop_task.done()

        release.set()
        resp = await asyncio.wait_for(post, timeout=_WAIT_S)
        assert resp.status == 200
        await asyncio.wait_for(loop_task, timeout=_WAIT_S)

    assert not drained_early, (
        "the message loop returned while the maintenance pass still ran"
    )


@pytest.mark.asyncio
async def test_a_second_signal_stops_waiting_for_the_pass(tmp_path: Path) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def held_maintain() -> dict[str, Any]:
        started.set()
        await release.wait()
        return {"outcome": "ran"}

    daemon, _, signals = _daemon(tmp_path, _Turns(hold=set()))
    api = _api(
        daemon.queue,
        tmp_path,
        control_queue=daemon._control_queue,
        handle_maintain=held_maintain,
    )
    daemon._http_api = api
    async with _serving(api) as url, ClientSession() as http:
        loop_task = asyncio.create_task(daemon._message_loop())
        post = asyncio.create_task(http.post(f"{url}/api/v1/maintain", headers=_AUTH))
        await asyncio.wait_for(started.wait(), timeout=_WAIT_S)

        signals.deliver(signal.SIGTERM)
        await asyncio.sleep(1.5)
        assert not loop_task.done()
        signals.deliver(signal.SIGTERM)
        await asyncio.wait_for(loop_task, timeout=_WAIT_S)
        assert (
            api.operations_in_flight == 1
        )  # the pass still runs; the supervisor ends it

        release.set()
        await asyncio.wait_for(post, timeout=_WAIT_S)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "callback"),
    [
        ("/api/v1/maintain", "handle_maintain"),
        ("/api/v1/sessions/auto-reset", "handle_session_reset"),
        ("/api/v1/index", "handle_index"),
        ("/api/v1/keys/probe", "handle_key_probe"),
    ],
)
async def test_each_out_of_queue_operation_is_counted_while_it_runs(
    tmp_path: Path, route: str, callback: str
) -> None:
    """The count the status endpoint reports and the restart preflight reads."""
    started, release = asyncio.Event(), asyncio.Event()

    async def held(**_: object) -> dict[str, Any]:
        started.set()
        await release.wait()
        return {"outcome": "ran"}

    daemon, _, _signals = _daemon(tmp_path, _Turns(hold=set()))
    api = _api(
        daemon.queue, tmp_path, control_queue=daemon._control_queue, **{callback: held}
    )
    async with _serving(api) as url, ClientSession() as http:
        assert api.operations_in_flight == 0
        post = asyncio.create_task(http.post(f"{url}{route}", headers=_AUTH))
        await asyncio.wait_for(started.wait(), timeout=_WAIT_S)
        assert api.operations_in_flight == 1
        release.set()
        resp = await asyncio.wait_for(post, timeout=_WAIT_S)
        assert resp.status == 200
        assert api.operations_in_flight == 0
        await asyncio.wait_for(api.operations_finished(), timeout=_WAIT_S)


@pytest.mark.asyncio
async def test_status_reports_the_operations_in_flight(
    tmp_path: Path, pool: Any
) -> None:
    daemon, _, _signals = _daemon(tmp_path, _Turns(hold=set()))
    _attach_metering(daemon, pool)
    daemon.provider = MagicMock()
    daemon._providers = {"primary": daemon.provider}
    daemon.session_mgr = MagicMock()
    daemon.session_mgr.session_count = AsyncMock(return_value=0)
    api = _api(daemon.queue, tmp_path, control_queue=daemon._control_queue)
    daemon._http_api = api
    assert (await daemon._build_status())["operations_in_flight"] == 0
    async with api._operation(), api._operation():
        assert (await daemon._build_status())["operations_in_flight"] == 2
    assert (await daemon._build_status())["operations_in_flight"] == 0
