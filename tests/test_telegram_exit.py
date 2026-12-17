"""The exit filter between the agent and Telegram (``[bridges] exit_socket``; ``exit_filter``).

Telegram may not carry some of what the agent writes (for example a third party's name, address or mail subject,
where Telegram is a third-country importer without a transfer basis). When ``[bridges]
exit_socket`` names a host-side filter, every text, caption and file name the bridge sends passes it, a text
document is scanned whole, and a filter that gives no usable answer holds the message back: the user gets a fixed
notice, never the unchecked text. Unset, nothing is asked and every text goes out as written.

The filter is ``conftest.FakeExitFilter`` on a real Unix socket; Telegram and the daemon are an
``httpx.MockTransport``. Daemon side (a voice script is opaque to the bridge): ``test_interim_messages.py``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import pytest
from aiohttp.test_utils import TestClient, TestServer

import bridge_client
import channels.telegram as tg
import exit_filter
from bridge_client import BridgeDeliveryError
from channels.bridge_outbound_server import Undeliverable, build_outbound_app
from tests.conftest import FakeExitFilter

_CHAT = 9999
_NAMED = "Frau Huber called about the offer"
_REWRITTEN = "[a name] called about the offer"


@pytest.fixture
async def wire(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[list[httpx.Request]]:
    """The bridge's real client over a mock wire: Telegram answers ``ok``, the daemon a reply naming Huber."""
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host != "api.telegram.org":
            return httpx.Response(200, json={"reply": _NAMED})
        return httpx.Response(200, json={"ok": True, "result": {}})

    real_client = httpx.AsyncClient

    def client_on_mock_wire(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client_on_mock_wire)
    monkeypatch.setenv("LUCYD_HTTP_TOKEN", "probe-secret")
    monkeypatch.setattr(tg, "API_BASE", "https://api.telegram.org/botXYZ")
    monkeypatch.setattr(tg, "DAEMON_URL", "http://daemon:8100")
    monkeypatch.setattr(tg, "ERROR_CHAT_ID", 0)
    monkeypatch.setattr(tg, "_client", None)
    yield requests
    await tg._reset_client()


@pytest.fixture
def exit_on(
    exit_server: FakeExitFilter, monkeypatch: pytest.MonkeyPatch
) -> FakeExitFilter:
    """The bridge configured with the fake filter's socket."""
    monkeypatch.setattr(tg, "EXIT_SOCKET", exit_server.path, raising=False)
    return exit_server


def _telegram(requests: list[httpx.Request]) -> list[httpx.Request]:
    return [r for r in requests if r.url.host == "api.telegram.org"]


def _json_sent(requests: list[httpx.Request]) -> list[dict[str, Any]]:
    """The JSON body of every sendMessage, in order."""
    return [
        json.loads(r.content) for r in requests if r.url.path.endswith("/sendMessage")
    ]


def _anywhere(requests: list[httpx.Request], needle: str) -> bool:
    """Whether *needle* went out in any request at all, in any case (multipart bodies included)."""
    return any(needle.lower().encode() in r.read().lower() for r in requests)


# ─── Texts ───────────────────────────────────────────────────────


async def test_a_text_naming_a_third_party_goes_out_rewritten_with_the_button_to_the_whole_text(
    wire: list[httpx.Request],
    exit_on: FakeExitFilter,
) -> None:
    await tg.send_text(_CHAT, _NAMED)

    [sent] = _json_sent(wire)
    assert sent["text"] == _REWRITTEN
    assert sent["reply_markup"] == {
        "inline_keyboard": [[{"text": FakeExitFilter.LABEL, "url": FakeExitFilter.URL}]]
    }
    assert not _anywhere(wire, "huber")
    assert exit_on.requests == [{"text": _NAMED, "via": "reply", "mode": "exit"}]


async def test_a_markdown_link_keeps_its_numbered_button_and_the_details_button_comes_under_it(
    wire: list[httpx.Request],
    exit_on: FakeExitFilter,
) -> None:
    await tg.send_text(_CHAT, "Frau Huber sent [the plan](https://example.com/plan)")

    [sent] = _json_sent(wire)
    assert sent["reply_markup"]["inline_keyboard"] == [
        [{"text": "1", "url": "https://example.com/plan"}],
        [{"text": FakeExitFilter.LABEL, "url": FakeExitFilter.URL}],
    ]
    assert "[a name] sent the plan [1]" in sent["text"]


async def test_a_text_the_filter_leaves_alone_goes_out_without_a_button(
    wire: list[httpx.Request],
    exit_on: FakeExitFilter,
) -> None:
    await tg.send_text(_CHAT, "see you at seven")

    [sent] = _json_sent(wire)
    assert sent["text"] == "see you at seven"
    assert "reply_markup" not in sent
    assert len(exit_on.requests) == 1


async def test_without_an_exit_socket_the_text_goes_out_as_written_and_no_filter_is_asked(
    wire: list[httpx.Request],
    exit_server: FakeExitFilter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tg, "EXIT_SOCKET", "", raising=False)

    await tg.send_text(_CHAT, _NAMED)

    assert [s["text"] for s in _json_sent(wire)] == [_NAMED]
    assert exit_server.requests == []


def _no_socket(fake: FakeExitFilter, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tg, "EXIT_SOCKET", fake.path + ".gone", raising=False)


def _error_answer(fake: FakeExitFilter, _mp: pytest.MonkeyPatch) -> None:
    fake.answer = lambda _r: {"error": "OperationalError: unable to open database file"}


def _closed_without_a_word(fake: FakeExitFilter, _mp: pytest.MonkeyPatch) -> None:
    fake.answer = lambda _r: None


def _not_json(fake: FakeExitFilter, _mp: pytest.MonkeyPatch) -> None:
    fake.answer = lambda _r: b"Traceback (most recent call last):\n"


def _no_text_in_the_answer(fake: FakeExitFilter, _mp: pytest.MonkeyPatch) -> None:
    fake.answer = lambda _r: {"url": None}


def _too_slow(fake: FakeExitFilter, monkeypatch: pytest.MonkeyPatch) -> None:
    fake.hold_s = 1.0
    monkeypatch.setattr(exit_filter, "EXIT_TIMEOUT_S", 0.1)


_DEAD_FILTERS: list[Callable[[FakeExitFilter, pytest.MonkeyPatch], None]] = [
    _no_socket,
    _error_answer,
    _closed_without_a_word,
    _not_json,
    _no_text_in_the_answer,
    _too_slow,
]


@pytest.mark.parametrize("dead", _DEAD_FILTERS, ids=lambda f: f.__name__.strip("_"))
async def test_a_filter_without_a_usable_answer_holds_the_text_back_and_sends_only_the_notice(
    wire: list[httpx.Request],
    exit_on: FakeExitFilter,
    monkeypatch: pytest.MonkeyPatch,
    dead: Callable[[FakeExitFilter, pytest.MonkeyPatch], None],
) -> None:
    dead(exit_on, monkeypatch)

    with pytest.raises(
        Undeliverable, match="held back: the privacy filter did not answer"
    ):
        await tg.send_text(_CHAT, _NAMED)

    assert [s["text"] for s in _json_sent(wire)] == [tg.HELD_NOTICE]
    assert not _anywhere(wire, "huber")


async def test_a_held_back_reply_is_not_retried_and_the_daemon_hears_why(
    wire: list[httpx.Request],
    exit_on: FakeExitFilter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _error_answer(exit_on, monkeypatch)
    monkeypatch.setattr(tg, "ALLOWED_SENDERS", {1001})
    message = {
        "message_id": 1,
        "from": {"id": 1001, "first_name": "Nicolas"},
        "chat": {"id": _CHAT},
        "text": "what did she say?",
    }

    await tg.process_message(message, tmp_path)

    assert [s["text"] for s in _json_sent(wire)] == [tg.HELD_NOTICE]
    assert not _anywhere(_telegram(wire), "huber")
    [event] = [
        json.loads(r.content) for r in wire if r.url.path == "/api/v1/system/event"
    ]
    assert event["sender"] == "error"
    assert "reply held back: the privacy filter did not answer" in event["message"]
    assert len(exit_on.requests) == 1


# ─── Attachments ─────────────────────────────────────────────────


def _multipart(request: httpx.Request) -> bytes:
    return request.read()


async def test_a_caption_and_a_file_name_pass_the_exit_and_carry_the_buttons(
    wire: list[httpx.Request],
    exit_on: FakeExitFilter,
    tmp_path: Path,
) -> None:
    pdf = tmp_path / "offer_Huber.pdf"
    pdf.write_bytes(b"%PDF-1.7")

    await tg.send_attachment(_CHAT, str(pdf), caption="for Frau Huber, as asked")

    [doc] = [r for r in wire if r.url.path.endswith("/sendDocument")]
    body = _multipart(doc)
    assert b'filename="offer_[a name].pdf"' in body
    assert b"for [a name], as asked" in body
    assert b"huber" not in body.lower()
    markup = body.split(b'name="reply_markup"\r\n\r\n', 1)[1].split(b"\r\n", 1)[0]
    assert json.loads(markup) == {
        "inline_keyboard": [
            [{"text": FakeExitFilter.LABEL, "url": FakeExitFilter.URL}],
            [{"text": FakeExitFilter.LABEL, "url": FakeExitFilter.URL}],
        ]
    }
    assert [(r["via"], r["mode"]) for r in exit_on.requests] == [
        ("file", "exit"),
        ("caption", "exit"),
    ]


async def test_a_voice_note_caption_is_rewritten(
    wire: list[httpx.Request],
    exit_on: FakeExitFilter,
    tmp_path: Path,
) -> None:
    note = tmp_path / "lucyd-tts-1.mp3"
    note.write_bytes(b"ID3")

    await tg.send_attachment(_CHAT, str(note), caption=_NAMED)

    [voice] = [r for r in wire if r.url.path.endswith("/sendVoice")]
    assert _REWRITTEN.encode() in _multipart(voice)
    assert b"huber" not in _multipart(voice).lower()


async def test_a_caption_the_filter_lengthened_past_the_limit_goes_out_first_as_a_message(
    wire: list[httpx.Request],
    exit_on: FakeExitFilter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tg, "CAPTION_LIMIT", len(_REWRITTEN) - 1)
    note = tmp_path / "lucyd-tts-2.mp3"
    note.write_bytes(b"ID3")

    await tg.send_attachment(_CHAT, str(note), caption=_NAMED)

    assert [r.url.path.rsplit("/", 1)[1] for r in _telegram(wire)] == [
        "sendMessage",
        "sendVoice",
    ]
    assert _json_sent(wire)[0]["text"] == _REWRITTEN
    assert b'name="caption"' not in _multipart(_telegram(wire)[1])


async def test_a_text_document_with_third_party_data_is_not_sent_and_the_user_is_told(
    wire: list[httpx.Request],
    exit_on: FakeExitFilter,
    tmp_path: Path,
) -> None:
    doc = tmp_path / "call-notes.md"
    doc.write_text("# Call\nFrau Huber wants the offer by Friday.\n")

    with pytest.raises(
        Undeliverable,
        match="call-notes.md not sent: the privacy filter found third-party data",
    ):
        await tg.send_attachment(_CHAT, str(doc), caption="the notes")

    assert [r.url.path.rsplit("/", 1)[1] for r in _telegram(wire)] == ["sendMessage"]
    assert _json_sent(wire)[0]["text"] == tg.DOCUMENT_HELD_NOTICE.format(
        name="call-notes.md"
    )
    assert not _anywhere(wire, "huber")
    assert [(r["via"], r["mode"]) for r in exit_on.requests] == [
        ("file", "exit"),
        ("document", "scan"),
        ("file", "exit"),
    ]


async def test_a_clean_text_document_is_scanned_and_sent(
    wire: list[httpx.Request],
    exit_on: FakeExitFilter,
    tmp_path: Path,
) -> None:
    doc = tmp_path / "groceries.txt"
    doc.write_text("milk, bread\n")

    await tg.send_attachment(_CHAT, str(doc))

    assert [r.url.path.rsplit("/", 1)[1] for r in _telegram(wire)] == ["sendDocument"]
    assert ("document", "scan") in [(r["via"], r["mode"]) for r in exit_on.requests]


async def test_a_binary_document_is_not_read_only_its_name_and_caption_pass(
    wire: list[httpx.Request],
    exit_on: FakeExitFilter,
    tmp_path: Path,
) -> None:
    pdf = tmp_path / "scan.pdf"
    pdf.write_bytes(b"%PDF Huber")

    await tg.send_attachment(_CHAT, str(pdf))

    assert [r["via"] for r in exit_on.requests] == ["file"]


# ─── The /send listener and the daemon's view ─────────────────────


async def _listener(token: str = "t") -> TestClient[Any, Any]:
    app = build_outbound_app(
        token=token,
        recipient=_CHAT,
        send_text=partial(tg.send_text, via="send"),
        send_attachment=tg.send_attachment,
        max_attachment_bytes=1024,
        caption_limit=tg.CAPTION_LIMIT,
    )
    client: TestClient[Any, Any] = TestClient(TestServer(app))
    await client.start_server()
    return client


async def test_the_send_listener_passes_texts_as_send_and_answers_422_with_the_reason_when_held_back(
    wire: list[httpx.Request],
    exit_on: FakeExitFilter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = await _listener()
    try:
        ok = await client.post(
            "/send", json={"text": _NAMED}, headers={"Authorization": "Bearer t"}
        )
        _error_answer(exit_on, monkeypatch)
        held = await client.post(
            "/send", json={"text": _NAMED}, headers={"Authorization": "Bearer t"}
        )
        assert ok.status == 200
        assert held.status == 422
        assert await held.json() == {
            "error": "send held back: the privacy filter did not answer"
        }
    finally:
        await client.close()
    assert [r["via"] for r in exit_on.requests] == ["send", "send"]
    assert [s["text"] for s in _json_sent(wire)] == [_REWRITTEN, tg.HELD_NOTICE]


async def test_the_daemon_is_told_the_bridges_reason_for_a_refused_message() -> None:
    def refuse(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422, json={"error": "send held back: the privacy filter did not answer"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as client:
        with pytest.raises(BridgeDeliveryError) as raised:
            await bridge_client.send_to_user(
                text="x",
                attachments=[],
                primary="telegram",
                token="t",
                http_client=client,
            )

    assert str(raised.value) == (
        "telegram delivery failed: 422: send held back: the privacy filter "
        "did not answer"
    )


# ─── Config and the client's contract ─────────────────────────────


def test_the_bridge_reads_the_exit_socket_from_the_daemons_bridges_section(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = tmp_path / "lucyd.toml"
    cfg.write_text(
        '[bridges]\nprimary = "telegram"\nexit_socket = "/run/exit/exit.sock"\n\n'
        "[telegram]\nallowed_senders = [1]\n"
    )
    monkeypatch.setenv("LUCYD_CONFIG", str(cfg))
    for name in (
        "TOKEN",
        "TOKEN_ENV",
        "DAEMON_URL",
        "HTTP_TOKEN_ENV",
        "DOWNLOAD_DIR",
        "API_BASE",
        "CHUNK_LIMIT",
        "POLL_TIMEOUT",
        "HTTP_TIMEOUT",
        "CONNECT_TIMEOUT",
        "INBOUND_TIMEOUT",
        "RECONNECT_INITIAL",
        "RECONNECT_MAX",
        "RECONNECT_FACTOR",
        "RECONNECT_JITTER",
        "MEDIA_GROUP_DELAY",
        "MAX_ATTACHMENT_BYTES",
        "ALLOWED_SENDERS",
        "ALLOW_ALL",
        "ERROR_CHAT_ID",
    ):
        monkeypatch.setattr(
            tg, name, getattr(tg, name)
        )  # load_config sets them all: restored after
    monkeypatch.setattr(tg, "EXIT_SOCKET", "", raising=False)

    tg.load_config()

    assert tg.EXIT_SOCKET == "/run/exit/exit.sock"


async def test_a_scan_answers_only_whether_something_was_found(
    exit_server: FakeExitFilter,
) -> None:
    assert (
        await exit_filter.names_third_party(exit_server.path, _NAMED, "voice") is True
    )
    assert (
        await exit_filter.names_third_party(exit_server.path, "hello", "voice") is False
    )


@pytest.mark.parametrize("answer", [{"hit": "yes"}, {"hits": {"name": 1}}, [True]])
async def test_a_scan_answer_without_a_boolean_hit_is_no_answer(
    exit_server: FakeExitFilter,
    answer: object,
) -> None:
    exit_server.answer = lambda _r: json.dumps(answer).encode() + b"\n"

    with pytest.raises(exit_filter.ExitUnavailable):
        await exit_filter.names_third_party(exit_server.path, _NAMED, "voice")


async def test_an_exit_answer_without_a_label_gets_the_plain_one(
    exit_server: FakeExitFilter,
) -> None:
    exit_server.answer = lambda r: {"text": "[a name]", "url": FakeExitFilter.URL}

    cleared = await exit_filter.clear(exit_server.path, "Huber", "reply")

    assert cleared == exit_filter.Cleared(
        "[a name]", FakeExitFilter.URL, exit_filter.DEFAULT_LABEL
    )


async def test_one_processs_parallel_scans_each_wait_their_turn_at_the_filter(
    exit_server: FakeExitFilter,
) -> None:
    """The tools of one model reply run at once, and the reference filter runs a process per connection and turns
    away connections past 16 at once: one process asks at most ``exit_filter.CONCURRENT_REQUESTS`` at a time, and
    every scan is answered."""
    exit_server.hold_s = 0.02
    scans = 3 * exit_filter.CONCURRENT_REQUESTS

    hits = await asyncio.gather(
        *(
            exit_filter.names_third_party(exit_server.path, f"script {i}", "voice")
            for i in range(scans)
        )
    )

    assert hits == [False] * scans
    assert len(exit_server.requests) == scans
    assert exit_server.most_at_once == exit_filter.CONCURRENT_REQUESTS
