"""Tests for the inbound-reply bridge fallback path.

When a user-channel bridge (Telegram, email) POSTs to ``/api/v1/inbound/...``
but disconnects before the daemon writes the reply (e.g. the bridge's
client-side request timeout fired during a long agentic turn), the daemon
falls back to ``bridge_client.send_to_user`` so the user still receives
the message.

Regression: a bridge's request timeout that fires during a long thinking
turn must not drop the reply text and ``send_file`` artefacts that follow
(no channel delivery, no system:error).
"""

from __future__ import annotations

import asyncio
import base64
from typing import Any
from unittest.mock import AsyncMock

import pytest

aiohttp = pytest.importorskip("aiohttp")

import bridge_client  # noqa: E402
from api import HTTPApi  # noqa: E402
from tests.test_api import _HTTP_DEFAULTS, _async_val  # noqa: E402


def _build_api(*, bridges_primary: str = "telegram") -> HTTPApi:
    return HTTPApi(
        queue=asyncio.Queue(),
        host="127.0.0.1",
        port=0,
        auth_token="t",
        agent_timeout=5.0,
        get_status=_async_val({"status": "ok"}),
        trust_localhost=True,
        bridges_primary=bridges_primary,
        outbound_http_client=AsyncMock(),
        **_HTTP_DEFAULTS,
    )


@pytest.mark.asyncio
async def test_fallback_delivers_text_via_bridge(monkeypatch):
    """A reply with text gets posted via bridge_client.send_to_user."""
    sent: dict[str, Any] = {}

    async def fake_send_to_user(text, attachments, primary, token, http_client):
        sent["text"] = text
        sent["attachments"] = attachments
        sent["primary"] = primary

    monkeypatch.setattr(bridge_client, "send_to_user", fake_send_to_user)

    api = _build_api()
    result: dict[str, Any] = {
        "reply": "hello after long think",
        "session_id": "s1",
        "tokens": {"input": 1, "output": 1},
        "attachments": [],
    }
    await api._fallback_to_bridge("telegram", result, [])

    assert sent["text"] == "hello after long think"
    assert sent["attachments"] == []
    assert sent["primary"] == "telegram"


@pytest.mark.asyncio
async def test_fallback_delivers_attachments_with_data_b64(monkeypatch, tmp_path):
    """Attachment paths get re-read and encoded as data_b64 for the bridge."""
    sent: dict[str, Any] = {}

    async def fake_send_to_user(text, attachments, primary, token, http_client):
        sent["text"] = text
        sent["attachments"] = list(attachments)

    monkeypatch.setattr(bridge_client, "send_to_user", fake_send_to_user)

    p = tmp_path / "voice.mp3"
    p.write_bytes(b"\x00\x01\x02\x03fake-mp3-bytes")

    api = _build_api()
    # _encode_outbound_attachments has already mutated result["attachments"]
    # to its HTTP shape; the fallback re-reads from the original on-disk paths.
    result: dict[str, Any] = {
        "reply": "see attached",
        "session_id": "s1",
        "tokens": {"input": 1, "output": 1},
        "attachments": [
            {
                "filename": "voice.mp3",
                "content_type": "audio/mpeg",
                "data": "aWdub3JlZA==",
            }
        ],
    }
    await api._fallback_to_bridge("telegram", result, [str(p)])

    assert sent["text"] == "see attached"
    assert len(sent["attachments"]) == 1
    att = sent["attachments"][0]
    assert att["filename"] == "voice.mp3"
    assert att["content_type"] == "audio/mpeg"
    assert base64.b64decode(att["data_b64"]) == b"\x00\x01\x02\x03fake-mp3-bytes"


@pytest.mark.asyncio
async def test_fallback_skips_an_error_result_without_a_reply(monkeypatch):
    """An error result with no reply (an operator, system or agent turn's shape) delivers nothing."""
    called = False

    async def fake_send_to_user(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(bridge_client, "send_to_user", fake_send_to_user)

    api = _build_api()
    await api._fallback_to_bridge(
        "telegram",
        {"error": "consecutive user messages — upstream bug"},
        [],
    )
    assert called is False


@pytest.mark.asyncio
async def test_fallback_delivers_a_failed_turns_error_reply(monkeypatch):
    """A failed user turn resolves {"error", "reply": [behavior] error_message}; a bridge
    sends that reply on the 200 path, so the fallback sends it too (the write-failure
    path and the late path after a 202)."""
    sent: list[str] = []

    async def fake_send_to_user(text, attachments, primary, token, http_client):
        sent.append(text)

    monkeypatch.setattr(bridge_client, "send_to_user", fake_send_to_user)

    api = _build_api()
    await api._fallback_to_bridge(
        "telegram",
        {"error": "ReadTimeout", "reply": "something went wrong", "session_id": "s1"},
        [],
    )
    assert sent == ["something went wrong"]


@pytest.mark.asyncio
async def test_fallback_sends_the_text_when_an_attachment_cannot_be_read(
    monkeypatch, tmp_path, caplog
):
    """An attachment that exists but cannot be read is logged and left out; the text still goes."""
    sent: dict[str, Any] = {}

    async def fake_send_to_user(text, attachments, primary, token, http_client):
        sent["text"] = text
        sent["attachments"] = attachments

    monkeypatch.setattr(bridge_client, "send_to_user", fake_send_to_user)

    api = _build_api()
    with caplog.at_level("ERROR", logger="api"):
        await api._fallback_to_bridge(
            "telegram",
            {"reply": "the text", "session_id": "s1"},
            [str(tmp_path)],
        )
    assert sent == {"text": "the text", "attachments": []}
    assert any("cannot read attachment" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_fallback_skips_silent_replies(monkeypatch):
    """Silent replies are framework-internal and never fall back to user."""
    called = False

    async def fake_send_to_user(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(bridge_client, "send_to_user", fake_send_to_user)

    api = _build_api()
    await api._fallback_to_bridge(
        "telegram",
        {
            "reply": "thinking out loud",
            "silent": True,
            "session_id": "s",
            "tokens": {"input": 1, "output": 1},
            "attachments": [],
        },
        [],
    )
    assert called is False


@pytest.mark.asyncio
async def test_fallback_skips_empty_replies(monkeypatch):
    """No text + no attachments = nothing to deliver, no fallback call."""
    called = False

    async def fake_send_to_user(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(bridge_client, "send_to_user", fake_send_to_user)

    api = _build_api()
    await api._fallback_to_bridge(
        "telegram",
        {
            "reply": "  ",
            "session_id": "s",
            "tokens": {"input": 1, "output": 1},
            "attachments": [],
        },
        [],
    )
    assert called is False


@pytest.mark.asyncio
async def test_fallback_skips_when_no_primary_bridge(monkeypatch):
    """If no bridge is configured, fallback no-ops rather than raising."""
    called = False

    async def fake_send_to_user(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(bridge_client, "send_to_user", fake_send_to_user)

    api = _build_api(bridges_primary="")
    await api._fallback_to_bridge(
        "telegram",
        {
            "reply": "hi",
            "session_id": "s",
            "tokens": {"input": 1, "output": 1},
            "attachments": [],
        },
        [],
    )
    assert called is False


@pytest.mark.asyncio
async def test_fallback_swallows_bridge_delivery_failure(monkeypatch):
    """Bridge delivery failure is logged, not re-raised — caller path is dead."""

    async def fake_send_to_user(*args, **kwargs):
        raise bridge_client.BridgeDeliveryError("boom")

    monkeypatch.setattr(bridge_client, "send_to_user", fake_send_to_user)

    api = _build_api()
    # Must not raise.
    await api._fallback_to_bridge(
        "telegram",
        {
            "reply": "important",
            "session_id": "s",
            "tokens": {"input": 1, "output": 1},
            "attachments": [],
        },
        [],
    )


@pytest.mark.asyncio
async def test_inbound_disconnect_triggers_fallback(monkeypatch):
    """If the response write raises ConnectionResetError, the fallback fires.

    Simulates the original bug: bridge POST connection has been closed by
    the time the daemon writes the reply. ``_write_inbound_response`` catches
    the connection error and re-routes via the bridge.
    """
    sent: dict[str, Any] = {}

    async def fake_send_to_user(text, attachments, primary, token, http_client):
        sent["text"] = text
        sent["attachments"] = list(attachments)

    monkeypatch.setattr(bridge_client, "send_to_user", fake_send_to_user)

    api = _build_api()

    # Build a fake StreamResponse whose .prepare() succeeds but .write()
    # raises ConnectionResetError, mimicking aiohttp behaviour when the
    # client has already closed the connection.
    class FakeRequest:
        pass

    request = FakeRequest()  # type: ignore[assignment]

    # Patch StreamResponse to raise on write.
    from aiohttp import web

    class DisconnectingResponse(web.StreamResponse):
        async def prepare(self, request):  # type: ignore[override]
            return None

        async def write(self, data):  # type: ignore[override]
            raise ConnectionResetError("client gone")

        async def write_eof(self, data=b""):  # type: ignore[override]
            return None

    monkeypatch.setattr("api.web.StreamResponse", DisconnectingResponse)

    result: dict[str, Any] = {
        "reply": "delayed reply",
        "session_id": "s1",
        "tokens": {"input": 1, "output": 1},
        "attachments": [],
    }
    await api._write_inbound_response(request, "telegram", result, [])

    assert sent.get("text") == "delayed reply"
    assert sent.get("attachments") == []


@pytest.mark.asyncio
async def test_turn_past_agent_timeout_answers_202_and_its_reply_goes_through_the_bridge_once(
    monkeypatch,
):
    """A 408 at agent_timeout while the turn runs on would leave the reply it finishes
    later going nowhere, and a bridge reads a 408 as "never received" and asks the user
    to send the message again."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    sent: list[str] = []

    async def fake_send_to_user(text, attachments, primary, token, http_client):
        sent.append(text)

    monkeypatch.setattr(bridge_client, "send_to_user", fake_send_to_user)

    api = _build_api()
    api.agent_timeout = 0.2
    app = web.Application(middlewares=[api._auth_middleware, api._rate_middleware])
    app.router.add_post("/api/v1/inbound/telegram", api._handle_inbound_telegram)

    async def slow_turn() -> None:
        item = await api.queue.get()
        await asyncio.sleep(0.5)
        item["response_future"].set_result(
            {"reply": "late reply", "session_id": "s1", "attachments": []}
        )

    turn = asyncio.create_task(slow_turn())
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/api/v1/inbound/telegram",
            json={"message": "hi"},
            headers={"Authorization": "Bearer t"},
        )
        assert resp.status == 202
        assert sent == []
        await turn
        for _ in range(50):
            if sent:
                break
            await asyncio.sleep(0.02)
    await api.stop()
    assert sent == ["late reply"]


@pytest.mark.asyncio
async def test_stop_cancels_a_late_reply_whose_turn_never_ended(monkeypatch):
    """A delivery still waiting for its turn at shutdown is cancelled, not leaked."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    monkeypatch.setattr(bridge_client, "send_to_user", AsyncMock())
    api = _build_api()
    api.agent_timeout = 0.1
    app = web.Application(middlewares=[api._auth_middleware, api._rate_middleware])
    app.router.add_post("/api/v1/inbound/telegram", api._handle_inbound_telegram)

    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/api/v1/inbound/telegram",
            json={"message": "hi"},
            headers={"Authorization": "Bearer t"},
        )
        assert resp.status == 202
    await asyncio.wait_for(api.stop(), timeout=2.0)
    assert not api._late_replies


@pytest.mark.asyncio
async def test_turn_past_agent_timeout_that_fails_sends_its_error_reply_through_the_bridge(
    monkeypatch,
):
    """A failed user turn resolves {"error", "reply": [behavior] error_message}; a bridge reads only
    reply. On the 200 path the bridge sends that reply; after a 202 the late path must send it too,
    or a user turn past agent_timeout that fails leaves the user with no answer at all."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    sent: list[str] = []

    async def fake_send_to_user(text, attachments, primary, token, http_client):
        sent.append(text)

    monkeypatch.setattr(bridge_client, "send_to_user", fake_send_to_user)

    api = _build_api()
    api.agent_timeout = 0.2
    app = web.Application(middlewares=[api._auth_middleware, api._rate_middleware])
    app.router.add_post("/api/v1/inbound/telegram", api._handle_inbound_telegram)

    async def slow_failing_turn() -> None:
        item = await api.queue.get()
        await asyncio.sleep(0.5)
        item["response_future"].set_result(
            {
                "error": "ReadTimeout",
                "reply": "something went wrong",
                "session_id": "s1",
            }
        )

    turn = asyncio.create_task(slow_failing_turn())
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/api/v1/inbound/telegram",
            json={"message": "hi"},
            headers={"Authorization": "Bearer t"},
        )
        assert resp.status == 202
        await turn
        for _ in range(50):
            if sent:
                break
            await asyncio.sleep(0.02)
    await api.stop()
    assert sent == ["something went wrong"]


@pytest.mark.asyncio
async def test_deliver_bridge_answers_202_at_once_and_sends_the_reply_through_the_bridge_once(
    monkeypatch,
):
    """A caller that passes a message on for the user (a relay of a voice note sent to the wrong bot, say)
    asks the daemon to deliver the reply itself: a relay that takes the sync reply and sends it again through
    /api/v1/outbound/send, which stores every text it delivers, leaves the reply twice in the agent's session, and
    the agent apologizes for a double paste the user never saw. With ``"deliver": "bridge"`` the turn's own reply is
    the one record and goes out once, the way a late reply does."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    sent: list[str] = []

    async def fake_send_to_user(text, attachments, primary, token, http_client):
        sent.append(text)

    monkeypatch.setattr(bridge_client, "send_to_user", fake_send_to_user)
    api = _build_api()
    api.agent_timeout = 30.0
    app = web.Application(middlewares=[api._auth_middleware, api._rate_middleware])
    app.router.add_post("/api/v1/inbound/telegram", api._handle_inbound_telegram)
    release = asyncio.Event()

    async def turn() -> None:
        item = await api.queue.get()
        await release.wait()
        item["response_future"].set_result(
            {"reply": "the reply", "session_id": "s1", "attachments": []}
        )

    running = asyncio.create_task(turn())
    async with TestClient(TestServer(app)) as client:
        resp = await asyncio.wait_for(
            client.post(
                "/api/v1/inbound/telegram",
                json={"message": "hi", "deliver": "bridge"},
                headers={"Authorization": "Bearer t"},
            ),
            timeout=2.0,
        )
        assert resp.status == 202, "answered before the turn ends, not at agent_timeout"
        assert await resp.json() == {"accepted": True, "reply_follows": True}
        release.set()
        await running
        for _ in range(50):
            if sent:
                break
            await asyncio.sleep(0.02)
    await api.stop()
    assert sent == ["the reply"]


@pytest.mark.asyncio
@pytest.mark.parametrize("deliver", ["caller", "", 1])
async def test_deliver_takes_only_bridge(deliver: object) -> None:
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    api = _build_api()
    app = web.Application(middlewares=[api._auth_middleware, api._rate_middleware])
    app.router.add_post("/api/v1/inbound/telegram", api._handle_inbound_telegram)
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/api/v1/inbound/telegram",
            json={"message": "hi", "deliver": deliver},
            headers={"Authorization": "Bearer t"},
        )
        assert resp.status == 400
        assert "deliver" in (await resp.json())["error"]
    assert api.queue.empty(), "a refused request queues no turn"
