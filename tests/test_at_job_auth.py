"""The at-job credential: a signature over the job's body, never the operator bearer.

An `at` job is spooled as the daemon's uid, so every exec/run_script child can
read it back (`at -c`). The job therefore signs its exact body with a key
derived from the bearer and `POST /api/v1/agent/action` — that route only —
accepts the signature in place of the bearer. `tools.reminder` signs,
`api._auth_middleware` verifies.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import shlex
import shutil
from unittest.mock import AsyncMock, patch

import pytest

aiohttp = pytest.importorskip("aiohttp")
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402 - imported after importorskip for optional dependency

from api import HTTPApi  # noqa: E402 - imported after importorskip for optional dependency
from tests.test_api import _HTTP_DEFAULTS, _make_app  # noqa: E402

_TOKEN = "operator-bearer-token-5f1c"
_SIG_HEADER = "X-Lucyd-Job-Sig"


def _job_signature(token: str, body: bytes) -> str:
    """The specified derivation, written out independently of the code under test."""
    key = hmac.new(token.encode(), b"lucyd at-job v1", hashlib.sha256).digest()
    return hmac.new(key, body, hashlib.sha256).hexdigest()


def _job_request(script: str) -> tuple[dict[str, str], bytes]:
    """Headers and exact body the job's curl line sends, split the way sh splits it."""
    line = next(ln for ln in script.splitlines() if ln.startswith("curl "))
    args = iter(shlex.split(line)[1:])
    headers: dict[str, str] = {}
    body = b""
    for arg in args:
        if arg == "-H":
            name, _, value = next(args).partition(": ")
            headers[name] = value
        elif arg in ("-d", "--data", "--data-binary"):
            body = next(args).encode()
    return headers, body


def _job_script(token: str, framed_message: str, port: int = 8100) -> str:
    from tools.reminder import _at_job_body, configure

    configure(http_auth_token=token, http_port=port)
    return _at_job_body(framed_message)


def _strict_api(queue: asyncio.Queue[dict[str, object]]) -> HTTPApi:
    """The production posture: a token configured, no localhost trust."""
    return HTTPApi(
        queue=queue,
        host="127.0.0.1",
        port=0,
        auth_token=_TOKEN,
        agent_timeout=5.0,
        trust_localhost=False,
        **_HTTP_DEFAULTS,
    )


def _body(message: str) -> bytes:
    return json.dumps({"message": message, "sender": "self"}).encode()


# ─── Signing side: tools.reminder ─────────────────────────────────


def test_at_job_script_carries_no_operator_token() -> None:
    script = _job_script(_TOKEN, "[Reminder] water the plants")
    assert _TOKEN not in script
    assert "Authorization" not in script


def test_at_job_signature_is_the_hmac_of_the_exact_body_it_posts() -> None:
    message = '[Reminder] café\'s "plan"\nline two — ümlaut'
    headers, body = _job_request(_job_script(_TOKEN, message))
    assert headers.get(_SIG_HEADER) == _job_signature(_TOKEN, body)
    # The body is the frozen at-job shape, byte for byte.
    assert body == _body(message)


def test_at_job_from_a_daemon_without_token_carries_no_credential() -> None:
    headers, _ = _job_request(_job_script("", "[Reminder] x"))
    assert _SIG_HEADER not in headers
    assert "Authorization" not in headers


@pytest.mark.asyncio
async def test_list_scheduled_reads_the_intent_of_a_signed_job() -> None:
    from tools.reminder import tool_list_scheduled

    at_c = "#!/bin/sh\n" + _job_script(_TOKEN, "[Reminder] water the plants")

    async def fake_subprocess(cmd: str, **_: object) -> AsyncMock:
        proc = AsyncMock()
        out = (
            "7\tTue May 26 12:01:00 2026 a lucyd\n"
            if cmd.strip() == "TZ=UTC at -l"
            else at_c
        )
        proc.communicate = AsyncMock(return_value=(out.encode(), b""))
        proc.returncode = 0
        return proc

    with (
        patch("shutil.which", return_value="/usr/bin/at"),
        patch("asyncio.create_subprocess_shell", side_effect=fake_subprocess),
    ):
        result = await tool_list_scheduled()
    assert "[7]" in result
    assert "water the plants" in result


# ─── Verifying side: api._auth_middleware ─────────────────────────


@pytest.mark.asyncio
async def test_job_signature_on_agent_action_queues_the_job_message() -> None:
    queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    body = _body("[Reminder] water the plants")
    async with TestClient(TestServer(_make_app(_strict_api(queue)))) as client:
        resp = await client.post(
            "/api/v1/agent/action",
            data=body,
            headers={
                _SIG_HEADER: _job_signature(_TOKEN, body),
                "Content-Type": "application/json",
            },
        )
        assert resp.status == 202
    assert queue.get_nowait() == {
        "talker": "agent",
        "sender": "self",
        "text": "[Reminder] water the plants",
    }


@pytest.mark.asyncio
async def test_job_signature_over_a_different_body_is_rejected() -> None:
    queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    signed = _body("[Reminder] water the plants")
    sent = _body("[Reminder] wire the money")
    async with TestClient(TestServer(_make_app(_strict_api(queue)))) as client:
        resp = await client.post(
            "/api/v1/agent/action",
            data=sent,
            headers={_SIG_HEADER: _job_signature(_TOKEN, signed)},
        )
        assert resp.status == 401
    assert queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "signature",
    [
        _job_signature("some-other-token", _body("[Reminder] x")),
        "",
        "not-hex",
        "é" * 64,
    ],
    ids=["other-token-key", "empty", "not-hex", "non-ascii"],
)
async def test_wrong_job_signature_is_rejected(signature: str) -> None:
    queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    async with TestClient(TestServer(_make_app(_strict_api(queue)))) as client:
        resp = await client.post(
            "/api/v1/agent/action",
            data=_body("[Reminder] x"),
            headers={_SIG_HEADER: signature},
        )
        assert resp.status == 401
    assert queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/system/event",
        "/api/v1/compact",
        "/api/v1/chat",
        "/api/v1/outbound/send",
        "/api/v1/sessions/reset",
    ],
)
async def test_valid_job_signature_is_rejected_on_every_other_route(path: str) -> None:
    queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    body = json.dumps({"message": "x", "sender": "automation", "text": "x"}).encode()
    async with TestClient(TestServer(_make_app(_strict_api(queue)))) as client:
        resp = await client.post(
            path,
            data=body,
            headers={_SIG_HEADER: _job_signature(_TOKEN, body)},
        )
        assert resp.status == 401
    assert queue.empty()


@pytest.mark.asyncio
async def test_operator_bearer_is_still_accepted_on_agent_action() -> None:
    """Jobs spooled before signatures existed carry the bearer and must still fire."""
    queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    async with TestClient(TestServer(_make_app(_strict_api(queue)))) as client:
        resp = await client.post(
            "/api/v1/agent/action",
            data=_body("[Scheduled task] tidy up"),
            headers={"Authorization": f"Bearer {_TOKEN}"},
        )
        assert resp.status == 202
    assert queue.get_nowait()["text"] == "[Scheduled task] tidy up"


# ─── Round trip: the spooled script, run by sh and curl ───────────


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("curl") is None, reason="curl not installed")
async def test_spooled_job_run_by_sh_and_curl_is_accepted_and_queued() -> None:
    """The bytes curl posts are the bytes the job signed, so the API accepts them."""
    queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    message = '[Reminder] it\'s café time — "bring" the $HOME `list`\nand line two'
    server = TestServer(_make_app(_strict_api(queue)), host="127.0.0.1")
    async with TestClient(server):
        script = _job_script(_TOKEN, message, port=server.port or 0)
        assert "Authorization" not in script
        proc = await asyncio.create_subprocess_exec(
            "sh",
            "-c",
            script,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await asyncio.wait_for(proc.communicate(), timeout=20)
    assert proc.returncode == 0, err
    assert json.loads(out)["accepted"] is True
    assert queue.get_nowait() == {"talker": "agent", "sender": "self", "text": message}


# ─── Retry: a job outlasts a draining or not-yet-listening daemon ──


def test_at_job_retries_a_draining_or_down_daemon_without_changing_what_it_signs() -> (
    None
):
    message = "[Reminder] water the plants"
    script = _job_script(_TOKEN, message)
    args = shlex.split(next(ln for ln in script.splitlines() if ln.startswith("curl ")))
    assert args[args.index("--retry") + 1] == "10"
    assert "--retry-connrefused" in args
    assert args[args.index("--retry-max-time") + 1] == "1200"
    # The frozen body and its signature are the bytes the job always sent.
    headers, body = _job_request(script)
    assert body == _body(message)
    assert headers[_SIG_HEADER] == _job_signature(_TOKEN, body)


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("curl") is None, reason="curl not installed")
async def test_job_fired_while_the_daemon_drains_is_retried_until_a_daemon_accepts_it() -> (
    None
):
    """503 from a draining daemon, then (maybe) a refused connection, then a fresh daemon on the port."""
    message = "[Reminder] water the plants"
    draining_queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    draining = _strict_api(draining_queue)
    draining.begin_shutdown()
    refused = asyncio.Event()

    async def _note_refusal(
        _request: object, response: aiohttp.web.StreamResponse
    ) -> None:
        if response.status == 503:
            refused.set()

    draining_app = _make_app(draining)
    draining_app.on_response_prepare.append(_note_refusal)
    old = TestServer(draining_app, host="127.0.0.1")
    await old.start_server()
    port = old.port or 0
    proc = await asyncio.create_subprocess_exec(
        "sh",
        "-c",
        _job_script(_TOKEN, message, port=port),
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    await asyncio.wait_for(refused.wait(), timeout=10)
    await old.close()

    next_queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    new = TestServer(_make_app(_strict_api(next_queue)), host="127.0.0.1", port=port)
    await new.start_server()
    try:
        _, err = await asyncio.wait_for(proc.communicate(), timeout=30)
    finally:
        await new.close()

    assert proc.returncode == 0, err
    assert draining_queue.empty()
    assert next_queue.get_nowait() == {
        "talker": "agent",
        "sender": "self",
        "text": message,
    }
    assert next_queue.empty()
