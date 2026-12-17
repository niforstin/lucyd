"""Comprehensive tests for channels/telegram.py.

Covers: pure functions, config loading, API/HTTP calls, attachment handling,
send helpers, message processing, and the poll loop.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any, NoReturn
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import httpx
import pytest
from aiohttp.test_utils import TestClient, TestServer

import channels.telegram as tg
from bridge_client import BRIDGE_LIMITS
from channels.bridge_outbound_server import build_outbound_app

# ─── Globals snapshot / restore ──────────────────────────────────

_GLOBALS_KEYS = [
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
    "RECONNECT_INITIAL",
    "RECONNECT_MAX",
    "RECONNECT_FACTOR",
    "RECONNECT_JITTER",
    "MEDIA_GROUP_DELAY",
    "MAX_ATTACHMENT_BYTES",
    "ID_TO_NAME",
    "ALLOWED_SENDERS",
    "ALLOW_ALL",
    "_client",
    "_bot_id",
    "_offset",
]


@pytest.fixture(autouse=True)
def _restore_globals() -> Any:
    """Save every module-level global before each test and restore after."""
    saved: dict[str, Any] = {}
    for k in _GLOBALS_KEYS:
        val = getattr(tg, k)
        # copy mutable containers so the snapshot is isolated
        if isinstance(val, dict):
            saved[k] = dict(val)
        elif isinstance(val, set):
            saved[k] = set(val)
        else:
            saved[k] = val
    yield
    for k, v in saved.items():
        setattr(tg, k, v)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. Pure functions
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestExtractLinks:
    def test_extracts_single_markdown_link(self) -> None:
        text = "See [Google](https://google.com) for info"
        cleaned, links = tg.extract_links(text)
        assert links == [("Google", "https://google.com")]
        assert "Google [1]" in cleaned
        assert "(https://google.com)" not in cleaned

    def test_extracts_multiple_links_numbered_sequentially(self) -> None:
        text = "[A](https://a.com) and [B](http://b.com)"
        cleaned, links = tg.extract_links(text)
        assert links == [("A", "https://a.com"), ("B", "http://b.com")]
        assert "A [1]" in cleaned
        assert "B [2]" in cleaned

    def test_no_links_returns_unchanged_text(self) -> None:
        text = "Nothing to see here"
        cleaned, links = tg.extract_links(text)
        assert cleaned == text
        assert links == []


class TestBuildKeyboard:
    def test_empty_links_returns_none(self) -> None:
        assert tg.build_keyboard([]) is None

    def test_builds_rows_of_four(self) -> None:
        links = [(f"L{i}", f"https://x.com/{i}") for i in range(5)]
        kb = tg.build_keyboard(links)
        assert kb is not None
        rows = kb["inline_keyboard"]
        assert len(rows) == 2
        assert len(rows[0]) == 4
        assert len(rows[1]) == 1
        assert rows[0][0] == {"text": "1", "url": "https://x.com/0"}

    def test_single_link_single_row(self) -> None:
        kb = tg.build_keyboard([("Foo", "https://foo.com")])
        assert kb is not None
        assert len(kb["inline_keyboard"]) == 1
        assert kb["inline_keyboard"][0][0]["url"] == "https://foo.com"


class TestChunkText:
    def test_short_text_returned_as_single_chunk(self) -> None:
        tg.CHUNK_LIMIT = 100
        assert tg.chunk_text("hello") == ["hello"]

    def test_splits_at_newline_boundary(self) -> None:
        tg.CHUNK_LIMIT = 10
        text = "aaa\nbbb\ncccc"
        chunks = tg.chunk_text(text)
        assert all(len(c) <= 10 for c in chunks)
        assert "\n".join(chunks) == text

    def test_line_longer_than_limit_is_force_split(self) -> None:
        tg.CHUNK_LIMIT = 5
        text = "abcdefghij"  # 10 chars, limit 5
        chunks = tg.chunk_text(text)
        assert chunks == ["abcde", "fghij"]

    def test_exact_limit_stays_single_chunk(self) -> None:
        tg.CHUNK_LIMIT = 5
        assert tg.chunk_text("abcde") == ["abcde"]


class TestMarkdownToPlaintext:
    def test_strips_bold_markers(self) -> None:
        assert tg.markdown_to_plaintext("**German titles**") == "German titles"

    def test_strips_italic_markers(self) -> None:
        assert (
            tg.markdown_to_plaintext("read *Briefe an einen jungen Dichter* first")
            == "read Briefe an einen jungen Dichter first"
        )

    def test_drops_horizontal_rule(self) -> None:
        assert tg.markdown_to_plaintext("a\n\n---\n\nb") == "a\n\nb"

    def test_flattens_header_to_plain_line(self) -> None:
        assert tg.markdown_to_plaintext("## Start here") == "Start here"

    def test_table_rows_become_middot_joined_and_separator_dropped(self) -> None:
        table = (
            "| English | German | Publisher |\n"
            "|---|---|---|\n"
            "| The Trial | Der Proceß | Suhrkamp |"
        )
        out = tg.markdown_to_plaintext(table)
        assert "|" not in out
        assert "---" not in out
        assert "English  ·  German  ·  Publisher" in out
        assert "The Trial  ·  Der Proceß  ·  Suhrkamp" in out

    def test_bullets_normalized(self) -> None:
        assert tg.markdown_to_plaintext("- one\n- two") == "• one\n• two"

    def test_inline_code_backticks_stripped(self) -> None:
        assert (
            tg.markdown_to_plaintext("use `memory_search` now")
            == "use memory_search now"
        )

    def test_plain_text_unchanged(self) -> None:
        assert tg.markdown_to_plaintext("goodnight babe 🦇") == "goodnight babe 🦇"

    def test_casual_punctuation_and_emoji_untouched(self) -> None:
        s = 'logged that one. "never cite whisper" is now a rule. 😂'
        assert tg.markdown_to_plaintext(s) == s

    def test_snake_case_and_lone_asterisk_survive(self) -> None:
        # double-underscore identifiers and a spaced lone * must not be mangled
        assert (
            tg.markdown_to_plaintext("call __init__ then a * b")
            == "call __init__ then a * b"
        )


class TestMarkdownToTelegramHtml:
    def test_bold_to_b_tag(self) -> None:
        assert tg.markdown_to_telegram_html("**hi**") == "<b>hi</b>"

    def test_italic_to_i_tag(self) -> None:
        assert (
            tg.markdown_to_telegram_html("read *Faust* now") == "read <i>Faust</i> now"
        )

    def test_inline_code_to_code_tag(self) -> None:
        assert tg.markdown_to_telegram_html("use `x` now") == "use <code>x</code> now"

    def test_header_to_bold(self) -> None:
        assert tg.markdown_to_telegram_html("## Start here") == "<b>Start here</b>"

    def test_hrule_dropped(self) -> None:
        assert tg.markdown_to_telegram_html("a\n\n---\n\nb") == "a\n\nb"

    def test_escapes_html_special_chars(self) -> None:
        assert (
            tg.markdown_to_telegram_html("a < b & c > d") == "a &lt; b &amp; c &gt; d"
        )

    def test_bold_inner_is_escaped(self) -> None:
        assert tg.markdown_to_telegram_html("**a<b**") == "<b>a&lt;b</b>"

    def test_table_rendered_as_bulleted_list_not_pre(self) -> None:
        out = tg.markdown_to_telegram_html(
            "| English | German | Publisher |\n|---|---|---|\n| The Trial | Der Proceß | Suhrkamp |"
        )
        assert "<pre>" not in out
        assert "|" not in out
        assert "<b>English — German — Publisher</b>" in out
        assert "• The Trial — Der Proceß — Suhrkamp" in out

    def test_table_cell_italics_preserved(self) -> None:
        out = tg.markdown_to_telegram_html(
            "| Title | Original |\n|---|---|\n| The Trial | *Der Proceß* |"
        )
        assert "• The Trial — <i>Der Proceß</i>" in out

    def test_code_fence_to_pre(self) -> None:
        assert (
            tg.markdown_to_telegram_html("```\nx = 1\ny = 2\n```")
            == "<pre>x = 1\ny = 2</pre>"
        )

    def test_bullets_to_middot(self) -> None:
        assert tg.markdown_to_telegram_html("- one\n- two") == "• one\n• two"

    def test_plain_text_unchanged(self) -> None:
        assert tg.markdown_to_telegram_html("goodnight babe 🦇") == "goodnight babe 🦇"

    def test_snake_case_and_lone_asterisk_survive(self) -> None:
        assert (
            tg.markdown_to_telegram_html("call __init__ then a * b")
            == "call __init__ then a * b"
        )

    def test_interleaved_emphasis_never_overlaps_tags(self) -> None:
        # Interleaved/malformed Markdown must yield balanced, non-overlapping tags,
        # else Telegram 400s ("Unmatched end tag, expected </i>, found </b>").
        for s in (
            "**foo *bar** baz*",
            "*a **b* c**",
            "**x** and *y* and `z`",
            "**a** *b* ~~c~~",
        ):
            out = tg.markdown_to_telegram_html(s)
            assert out.count("<b>") == out.count("</b>"), s
            assert out.count("<i>") == out.count("</i>"), s
            assert out.count("<code>") == out.count("</code>"), s
            assert out.count("<s>") == out.count("</s>"), s


class TestExtractQuote:
    def test_returns_none_when_no_reply(self) -> None:
        assert tg.extract_quote({"text": "hi"}) is None

    def test_prefers_native_telegram_quote(self) -> None:
        msg: dict[str, Any] = {
            "reply_to_message": {"text": "full reply"},
            "quote": {"text": "selected portion"},
        }
        assert tg.extract_quote(msg) == "selected portion"

    def test_falls_back_to_reply_text(self) -> None:
        msg: dict[str, Any] = {"reply_to_message": {"text": "full reply"}}
        assert tg.extract_quote(msg) == "full reply"

    def test_falls_back_to_caption(self) -> None:
        msg: dict[str, Any] = {"reply_to_message": {"caption": "caption text"}}
        assert tg.extract_quote(msg) == "caption text"

    def test_returns_none_when_reply_has_no_text_or_caption(self) -> None:
        msg: dict[str, Any] = {"reply_to_message": {}}
        assert tg.extract_quote(msg) is None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. Config loading
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestLoadConfig:
    def test_reads_telegram_section(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = tmp_path / "lucyd.toml"
        cfg.write_text(
            "[telegram]\n"
            'token_env = "MY_TG_TOKEN"\n'
            "allowed_senders = [111]\n"
            "text_chunk_limit = 2000\n"
            "poll_timeout = 15\n"
        )
        monkeypatch.setenv("LUCYD_CONFIG", str(cfg))
        monkeypatch.setenv("MY_TG_TOKEN", "tok123")
        tg.load_config()
        assert tg.TOKEN == "tok123"
        assert tg.CHUNK_LIMIT == 2000
        assert tg.POLL_TIMEOUT == 15

    def test_contacts_section_populates_id_to_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = tmp_path / "lucyd.toml"
        cfg.write_text(
            "[telegram]\n"
            'token_env = "TG_TOK"\n'
            "allowed_senders = [111]\n"
            "\n"
            "[telegram.contacts]\n"
            "Alice = 111\n"
            "Bob = 222\n"
        )
        monkeypatch.setenv("LUCYD_CONFIG", str(cfg))
        monkeypatch.setenv("TG_TOK", "x")
        tg.ID_TO_NAME = {}
        tg.load_config()
        assert tg.ID_TO_NAME == {111: "Alice", 222: "Bob"}

    def test_allowed_senders_populates_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = tmp_path / "lucyd.toml"
        cfg.write_text(
            '[telegram]\ntoken_env = "TG_TOK"\nallowed_senders = [111, 222]\n'
        )
        monkeypatch.setenv("LUCYD_CONFIG", str(cfg))
        monkeypatch.setenv("TG_TOK", "x")
        tg.ALLOWED_SENDERS = set()
        tg.load_config()
        assert tg.ALLOWED_SENDERS == {111, 222}

    def test_empty_allowed_senders_without_allow_all_refuses_to_start(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        cfg = tmp_path / "lucyd.toml"
        cfg.write_text('[telegram]\ntoken_env = "TG_TOK"\n')
        monkeypatch.setenv("LUCYD_CONFIG", str(cfg))
        monkeypatch.setenv("TG_TOK", "x")

        with (
            caplog.at_level(logging.ERROR, logger="bridge.telegram"),
            pytest.raises(SystemExit) as exc,
        ):
            tg.load_config()

        assert exc.value.code not in (0, None)
        errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
        assert len(errors) == 1
        assert "allowed_senders = [" in errors[0]
        assert "allow_all = true" in errors[0]

    def test_allow_all_with_empty_list_starts_and_warns(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        cfg = tmp_path / "lucyd.toml"
        cfg.write_text('[telegram]\ntoken_env = "TG_TOK"\nallow_all = true\n')
        monkeypatch.setenv("LUCYD_CONFIG", str(cfg))
        monkeypatch.setenv("TG_TOK", "x")

        with caplog.at_level(logging.WARNING, logger="bridge.telegram"):
            tg.load_config()

        assert tg.ALLOW_ALL is True
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any("every Telegram user" in w for w in warnings)

    def test_allowed_senders_win_over_allow_all_with_warning(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        cfg = tmp_path / "lucyd.toml"
        cfg.write_text(
            '[telegram]\ntoken_env = "TG_TOK"\nallowed_senders = [111]\nallow_all = true\n'
        )
        monkeypatch.setenv("LUCYD_CONFIG", str(cfg))
        monkeypatch.setenv("TG_TOK", "x")

        with caplog.at_level(logging.WARNING, logger="bridge.telegram"):
            tg.load_config()

        assert tg.ALLOWED_SENDERS == {111}
        assert tg.ALLOW_ALL is False
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any("allow_all is ignored" in w for w in warnings)

    def test_exits_when_lucyd_config_not_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LUCYD_CONFIG", raising=False)
        with pytest.raises(SystemExit):
            tg.load_config()

    def test_exits_when_config_file_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LUCYD_CONFIG", "/nonexistent/lucyd.toml")
        with pytest.raises(SystemExit):
            tg.load_config()

    def test_exits_when_no_telegram_section(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = tmp_path / "lucyd.toml"
        cfg.write_text('[agent]\nname = "Test"\n')
        monkeypatch.setenv("LUCYD_CONFIG", str(cfg))
        with pytest.raises(SystemExit):
            tg.load_config()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. API and HTTP
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestTgApi:
    @pytest.mark.asyncio
    async def test_successful_call_returns_result(self) -> None:
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"ok": True, "result": {"id": 42}}
        mock_client.post.return_value = mock_resp

        tg.API_BASE = "https://api.telegram.org/botTOK"
        with patch.object(tg, "_get_client", return_value=mock_client):
            result = await tg.tg_api("getMe")
        assert result == {"id": 42}

    @pytest.mark.asyncio
    async def test_error_response_raises_runtime_error(self) -> None:
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"ok": False, "description": "Bad Request"}
        mock_resp.status_code = 400
        mock_client.post.return_value = mock_resp

        tg.API_BASE = "https://api.telegram.org/botTOK"
        with patch.object(tg, "_get_client", return_value=mock_client):
            with pytest.raises(RuntimeError, match="Bad Request"):
                await tg.tg_api("sendMessage", chat_id=1, text="hi")

    @pytest.mark.asyncio
    async def test_files_param_uses_data_form_post(self) -> None:
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"ok": True, "result": {}}
        mock_client.post.return_value = mock_resp

        tg.API_BASE = "https://api.telegram.org/botTOK"
        with patch.object(tg, "_get_client", return_value=mock_client):
            await tg.tg_api(
                "sendPhoto",
                chat_id=1,
                _files={"photo": ("f.jpg", b"data", "image/jpeg")},
            )
        # When _files is provided, it should use data= not json=
        call_kwargs = mock_client.post.call_args
        assert "files" in call_kwargs.kwargs
        assert "data" in call_kwargs.kwargs

    @pytest.mark.asyncio
    async def test_a_non_json_body_raises_the_api_error_naming_the_method_and_status(
        self,
        wire: list[httpx.Request],
        wire_answers: dict[str, WireAnswer],
    ) -> None:
        """Telegram's gateway answers an outage with an HTML 502 page: tg_api
        raises the RuntimeError an ``ok: false`` answer raises, so a caller
        catching ``(httpx.HTTPError, RuntimeError)`` has caught everything."""
        wire_answers[_ACTION_PATH] = _telegram_bad_gateway
        with pytest.raises(
            RuntimeError,
            match=r"^Telegram API error \(sendChatAction\): non-JSON body, HTTP 502$",
        ):
            await tg.tg_api("sendChatAction", chat_id=1, action="typing")


class TestDaemonAuthHeaders:
    def test_with_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LUCYD_HTTP_TOKEN", "secret123")
        assert tg._daemon_auth_headers() == {"Authorization": "Bearer secret123"}

    def test_without_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("LUCYD_HTTP_TOKEN", raising=False)
        assert tg._daemon_auth_headers() == {}


_PROBE_TOKEN = "probe-secret"


WireAnswer = Callable[[httpx.Request], Awaitable[httpx.Response]]


@pytest.fixture
def wire_answers() -> dict[str, WireAnswer]:
    """Answers the ``wire`` handler serves in place of its defaults, keyed by
    URL path. A test installs one before the call to have Telegram refuse a
    method or the daemon hold its reply."""
    return {}


@pytest.fixture
async def wire(
    monkeypatch: pytest.MonkeyPatch,
    wire_answers: dict[str, WireAnswer],
) -> AsyncIterator[list[httpx.Request]]:
    """Run the bridge's real shared client over an ``httpx.MockTransport``.

    Yields the list every request lands in, so a test reads the headers each
    request actually carried. Telegram answers ``ok`` (``getFile`` names a file,
    the file URL serves bytes); any other host is the daemon and answers a reply;
    a path with an entry in ``wire_answers`` gets that answer instead.
    """
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        answer = wire_answers.get(request.url.path)
        if answer is not None:
            return await answer(request)
        if request.url.host != "api.telegram.org":
            return httpx.Response(200, json={"reply": "Reply text"})
        if request.url.path.startswith("/file/"):
            return httpx.Response(200, content=b"JPEGDATA")
        if request.url.path.endswith("/getFile"):
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "result": {"file_path": "photos/file_1.jpg", "file_size": 8},
                },
            )
        return httpx.Response(200, json={"ok": True, "result": {}})

    transport = httpx.MockTransport(handler)
    real_client = httpx.AsyncClient

    def client_on_mock_wire(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client_on_mock_wire)
    monkeypatch.setenv("LUCYD_HTTP_TOKEN", _PROBE_TOKEN)
    tg.TOKEN = "XYZ"
    tg.API_BASE = "https://api.telegram.org/botXYZ"
    tg.DAEMON_URL = "http://daemon:8100"
    tg._client = None
    yield requests
    await tg._reset_client()


def _sent(requests: list[httpx.Request]) -> list[tuple[str, str, str | None]]:
    """(host, path, Authorization header) of every request, in order."""
    return [(r.url.host, r.url.path, r.headers.get("Authorization")) for r in requests]


class TestDaemonBearerScope:
    """``LUCYD_HTTP_TOKEN`` is the operator bearer for the daemon's API: every
    daemon request carries it and no request to Telegram does."""

    @pytest.mark.asyncio
    async def test_telegram_json_call_carries_no_daemon_bearer(
        self,
        wire: list[httpx.Request],
    ) -> None:
        await tg.tg_api("sendChatAction", chat_id=1, action="typing")

        assert _sent(wire) == [("api.telegram.org", "/botXYZ/sendChatAction", None)]

    @pytest.mark.asyncio
    async def test_telegram_multipart_call_carries_no_daemon_bearer(
        self,
        wire: list[httpx.Request],
    ) -> None:
        await tg.tg_api(
            "sendPhoto", chat_id=1, _files={"photo": ("f.jpg", b"data", "image/jpeg")}
        )

        assert _sent(wire) == [("api.telegram.org", "/botXYZ/sendPhoto", None)]

    @pytest.mark.asyncio
    async def test_telegram_file_download_carries_no_daemon_bearer(
        self,
        wire: list[httpx.Request],
        tmp_path: Path,
    ) -> None:
        tg.MAX_ATTACHMENT_BYTES = 0

        result = await tg.download_file("file123", tmp_path)

        assert result is not None
        assert _sent(wire) == [
            ("api.telegram.org", "/botXYZ/getFile", None),
            ("api.telegram.org", "/file/botXYZ/photos/file_1.jpg", None),
        ]

    @pytest.mark.asyncio
    async def test_inbound_message_sends_bearer_to_daemon_only(
        self,
        wire: list[httpx.Request],
        tmp_path: Path,
    ) -> None:
        tg.ALLOWED_SENDERS = {1001}
        tg._bot_id = 0

        await tg.process_message(_msg(), tmp_path)

        assert _sent(wire) == [
            ("api.telegram.org", "/botXYZ/sendChatAction", None),
            ("daemon", "/api/v1/inbound/telegram", f"Bearer {_PROBE_TOKEN}"),
            ("api.telegram.org", "/botXYZ/sendMessage", None),
        ]

    @pytest.mark.asyncio
    async def test_delivery_failure_report_carries_daemon_bearer(
        self,
        wire: list[httpx.Request],
    ) -> None:
        await tg._notify_delivery_failure("Alice", "text: ConnectError")

        assert _sent(wire) == [
            ("daemon", "/api/v1/system/event", f"Bearer {_PROBE_TOKEN}"),
        ]


_ACTION_PATH = "/botXYZ/sendChatAction"
_INBOUND_PATH = "/api/v1/inbound/telegram"
_SEND_PATH = "/botXYZ/sendMessage"
# Seconds between keepalive ticks under test: a held turn ticks a few times in
# tens of milliseconds instead of the bridge's seconds.
_TEST_ACTION_INTERVAL = 0.01
_VOICE_NOTE = {"file_id": "voice1", "mime_type": "audio/ogg", "duration": 2}


def _paths(requests: list[httpx.Request]) -> list[str]:
    return [r.url.path for r in requests]


def _actions(requests: list[httpx.Request]) -> list[str]:
    """The ``action`` of every sendChatAction on the wire, in order."""
    return [
        json.loads(r.content)["action"] for r in requests if r.url.path == _ACTION_PATH
    ]


def _daemon_held_until(gate: asyncio.Event) -> WireAnswer:
    """A daemon that answers the inbound POST once ``gate`` is set."""

    async def answer(_request: httpx.Request) -> httpx.Response:
        await gate.wait()
        return httpx.Response(200, json={"reply": "Reply text"})

    return answer


async def _telegram_refuses(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200, json={"ok": False, "description": "Bad Request: chat not found"}
    )


async def _telegram_bad_gateway(_request: httpx.Request) -> httpx.Response:
    """Telegram's front proxy during an outage: a 502 carrying its HTML page."""
    return httpx.Response(
        502,
        headers={"content-type": "text/html"},
        content=b"<html><body><h1>502 Bad Gateway</h1></body></html>",
    )


async def _telegram_unreachable(request: httpx.Request) -> NoReturn:
    raise httpx.ConnectError("connection refused", request=request)


async def _settle(condition: Callable[[], bool]) -> None:
    """Yield to the loop until ``condition`` holds; fail after a second."""
    async with asyncio.timeout(1.0):
        while not condition():
            await asyncio.sleep(_TEST_ACTION_INTERVAL / 4)


class TestChatActionKeepalive:
    """While the daemon works on a turn the bridge repeats the chat action —
    ``typing``, or ``record_voice`` for a voice note — so the indicator stays
    on; the keepalive ends with the POST, and a refused action costs nothing."""

    @pytest.fixture(autouse=True)
    def _fast_ticks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # raising=False: without the constant the tests fail on their timing
        # (one action, then the one-second settle), not on the patch.
        monkeypatch.setattr(
            tg, "CHAT_ACTION_INTERVAL", _TEST_ACTION_INTERVAL, raising=False
        )

    @pytest.mark.asyncio
    async def test_a_turn_outlasting_the_interval_gets_the_action_repeated_until_the_reply(
        self,
        wire: list[httpx.Request],
        wire_answers: dict[str, WireAnswer],
        tmp_path: Path,
    ) -> None:
        gate = asyncio.Event()
        wire_answers[_INBOUND_PATH] = _daemon_held_until(gate)

        turn = asyncio.create_task(tg.process_message(_msg(), tmp_path))
        await _settle(lambda: _paths(wire).count(_ACTION_PATH) >= 3)
        gate.set()
        await turn

        paths = _paths(wire)
        assert paths[:2] == [_ACTION_PATH, _INBOUND_PATH]
        assert paths[-1] == _SEND_PATH
        assert paths[2:-1] and set(paths[2:-1]) == {_ACTION_PATH}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("fields", "action"),
        [
            pytest.param({}, "typing", id="text"),
            pytest.param(
                {"text": "", "voice": _VOICE_NOTE}, "record_voice", id="voice"
            ),
        ],
    )
    async def test_the_action_names_the_inbound_modality(
        self,
        wire: list[httpx.Request],
        wire_answers: dict[str, WireAnswer],
        tmp_path: Path,
        fields: dict[str, Any],
        action: str,
    ) -> None:
        gate = asyncio.Event()
        wire_answers[_INBOUND_PATH] = _daemon_held_until(gate)

        turn = asyncio.create_task(tg.process_message(_msg(**fields), tmp_path))
        await _settle(lambda: len(_actions(wire)) >= 2)
        gate.set()
        await turn

        assert set(_actions(wire)) == {action}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "fault",
        [
            pytest.param(_telegram_refuses, id="ok-false"),
            pytest.param(_telegram_unreachable, id="transport-error"),
            pytest.param(_telegram_bad_gateway, id="non-json-body"),
        ],
    )
    async def test_a_failing_action_stops_neither_the_inbound_post_nor_the_reply(
        self,
        wire: list[httpx.Request],
        wire_answers: dict[str, WireAnswer],
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        fault: WireAnswer,
    ) -> None:
        wire_answers[_ACTION_PATH] = fault
        gate = asyncio.Event()
        wire_answers[_INBOUND_PATH] = _daemon_held_until(gate)

        with caplog.at_level(logging.DEBUG, logger="bridge.telegram"):
            turn = asyncio.create_task(tg.process_message(_msg(), tmp_path))
            await _settle(lambda: _paths(wire).count(_ACTION_PATH) >= 3)
            gate.set()
            await turn

        paths = _paths(wire)
        assert paths[:2] == [_ACTION_PATH, _INBOUND_PATH]
        assert paths[-1] == _SEND_PATH
        failures = [
            r
            for r in caplog.records
            if r.name == "bridge.telegram" and "sendChatAction" in r.message
        ]
        assert failures and {r.levelno for r in failures} == {logging.DEBUG}

    @pytest.mark.asyncio
    async def test_the_keepalive_is_gone_once_the_turn_returns(
        self,
        wire: list[httpx.Request],
        wire_answers: dict[str, WireAnswer],
        tmp_path: Path,
    ) -> None:
        gate = asyncio.Event()
        wire_answers[_INBOUND_PATH] = _daemon_held_until(gate)

        turn = asyncio.create_task(tg.process_message(_msg(), tmp_path))
        await _settle(lambda: _paths(wire).count(_ACTION_PATH) >= 3)
        gate.set()
        await turn

        ticks_at_return = _paths(wire).count(_ACTION_PATH)
        await asyncio.sleep(_TEST_ACTION_INTERVAL * 5)
        assert _paths(wire).count(_ACTION_PATH) == ticks_at_return
        assert [t for t in asyncio.all_tasks() if t is not asyncio.current_task()] == []


_VOICE_PATH = "/botXYZ/sendVoice"
_INTERIM_VOICE = {
    "filename": "ack.ogg",
    "content_type": "audio/ogg",
    "data_b64": base64.b64encode(b"OggS").decode("ascii"),
}


def _tick_after(paths: list[str], path: str) -> bool:
    """Whether a chat action is on the wire after the first *path*."""
    return path in paths and _ACTION_PATH in paths[paths.index(path) + 1 :]


class _InterimDaemon:
    """The daemon as the interim path needs it: before it answers the inbound
    POST it delivers one message through the bridge's own ``/send`` listener,
    with the bearer it was given, and keeps what the wire held at the two
    moments the test asks about — as ``/send`` answered, and as it answered
    the inbound itself (once ``answer_when`` holds)."""

    def __init__(
        self,
        listener: TestClient,
        wire: list[httpx.Request],
        body: dict[str, Any],
        *,
        bearer: str = _PROBE_TOKEN,
        answer_when: Callable[[], bool] = lambda: True,
    ) -> None:
        self._listener = listener
        self._wire = wire
        self._body = body
        self._bearer = bearer
        self._answer_when = answer_when
        self.send_status = 0
        self.wire_at_send: list[str] = []
        self.wire_at_answer: list[str] = []

    async def __call__(self, _request: httpx.Request) -> httpx.Response:
        async with self._listener.post(
            "/send",
            json=self._body,
            headers={"Authorization": f"Bearer {self._bearer}"},
        ) as resp:
            self.send_status = resp.status
        self.wire_at_send = _paths(self._wire)
        await _settle(self._answer_when)
        self.wire_at_answer = _paths(self._wire)
        return httpx.Response(200, json={"reply": "Reply text"})


class TestInterimDeliveryWhileTheInboundIsOpen:
    """The interim path needs the bridge to serve its ``/send`` listener while
    its own inbound POST to the daemon is open: the real listener
    (``build_outbound_app`` on the bridge's send functions, the daemon's bearer)
    on the same loop as the real ``process_message``, Telegram and the daemon
    on the mock wire, the daemon calling ``/send`` before it answers."""

    @pytest.fixture(autouse=True)
    def _fast_ticks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            tg, "CHAT_ACTION_INTERVAL", _TEST_ACTION_INTERVAL, raising=False
        )

    @pytest.fixture
    async def listener(self, wire: list[httpx.Request]) -> AsyncIterator[TestClient]:
        app = build_outbound_app(
            token=tg._daemon_token(),
            recipient=9999,
            send_text=tg.send_text,
            send_attachment=tg.send_attachment,
            max_attachment_bytes=BRIDGE_LIMITS["telegram"]["max_attachment_bytes"],
            caption_limit=tg.CAPTION_LIMIT,
        )
        async with TestClient(TestServer(app)) as client:
            yield client

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("body", "path", "payload"),
        [
            pytest.param({"text": "on it"}, _SEND_PATH, b"on it", id="text"),
            pytest.param(
                {"attachments": [_INTERIM_VOICE]}, _VOICE_PATH, b"OggS", id="voice"
            ),
        ],
    )
    async def test_an_interim_reaches_telegram_before_the_inbound_post_is_answered(
        self,
        wire: list[httpx.Request],
        wire_answers: dict[str, WireAnswer],
        listener: TestClient,
        tmp_path: Path,
        body: dict[str, Any],
        path: str,
        payload: bytes,
    ) -> None:
        daemon = _InterimDaemon(listener, wire, body)
        wire_answers[_INBOUND_PATH] = daemon

        await tg.process_message(_msg(), tmp_path)

        assert daemon.send_status == 200
        assert daemon.wire_at_send[:2] == [_ACTION_PATH, _INBOUND_PATH]
        assert (
            daemon.wire_at_send.count(path) == 1
        )  # the interim, before the inbound was answered
        paths = _paths(wire)
        assert paths[: len(daemon.wire_at_answer)] == daemon.wire_at_answer
        assert paths[-1] == _SEND_PATH  # the final reply, after
        assert set(paths[len(daemon.wire_at_answer) : -1]) <= {_ACTION_PATH}
        interim = wire[daemon.wire_at_send.index(path)]
        assert b"9999" in interim.content and payload in interim.content
        assert json.loads(wire[-1].content) == {
            "chat_id": 9999,
            "text": "Reply text",
            "parse_mode": "HTML",
        }

    @pytest.mark.asyncio
    async def test_the_listener_takes_the_daemons_bearer_and_refuses_another_while_the_inbound_is_open(
        self,
        wire: list[httpx.Request],
        wire_answers: dict[str, WireAnswer],
        listener: TestClient,
        tmp_path: Path,
    ) -> None:
        daemon = _InterimDaemon(
            listener, wire, {"text": "on it"}, bearer="not-the-daemons"
        )
        wire_answers[_INBOUND_PATH] = daemon

        await tg.process_message(_msg(), tmp_path)

        inbound = next(r for r in wire if r.url.path == _INBOUND_PATH)
        assert (
            inbound.headers["Authorization"] == f"Bearer {_PROBE_TOKEN}"
        )  # the bearer /send wants
        assert daemon.send_status == 401
        assert _SEND_PATH not in daemon.wire_at_answer
        assert (
            _paths(wire).count(_SEND_PATH) == 1
        )  # only the final reply reached Telegram

    @pytest.mark.asyncio
    async def test_the_keepalive_ticks_on_after_the_interim_while_the_inbound_is_open(
        self,
        wire: list[httpx.Request],
        wire_answers: dict[str, WireAnswer],
        listener: TestClient,
        tmp_path: Path,
    ) -> None:
        daemon = _InterimDaemon(
            listener,
            wire,
            {"text": "on it"},
            answer_when=lambda: _tick_after(_paths(wire), _SEND_PATH),
        )
        wire_answers[_INBOUND_PATH] = daemon

        await tg.process_message(_msg(), tmp_path)

        assert daemon.wire_at_answer[:2] == [_ACTION_PATH, _INBOUND_PATH]
        assert _tick_after(daemon.wire_at_answer, _SEND_PATH)
        assert _paths(wire)[-1] == _SEND_PATH
        ticks_at_return = _paths(wire).count(_ACTION_PATH)
        await asyncio.sleep(_TEST_ACTION_INTERVAL * 5)
        assert (
            _paths(wire).count(_ACTION_PATH) == ticks_at_return
        )  # the keepalive ended with the answer


_CONFIGURED_PORT = 8123
_CONFIGURED_TOKEN_ENV = "MY_TOKEN"
_CONFIGURED_TOKEN = "configured-bearer"


class TestHttpSectionDrivesTheDaemonCalls:
    """`[http] port`, `[http] token_env` and `[paths] data_dir` are the daemon's
    own settings, so the bridge beside it has to read the same three: a bridge
    pinned to 8100, to `LUCYD_HTTP_TOKEN` and to `/data` is unreachable,
    unauthorized and unable to save a download on any deployment that moves one.
    """

    def _load(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        data_dir: Path,
    ) -> None:
        cfg = tmp_path / "lucyd.toml"
        cfg.write_text(
            f"[http]\n"
            f"port = {_CONFIGURED_PORT}\n"
            f'token_env = "{_CONFIGURED_TOKEN_ENV}"\n'
            f"\n[paths]\n"
            f'data_dir = "{data_dir}"\n'
            f"\n[telegram]\n"
            f'token_env = "TG_TOK"\n'
            f"allowed_senders = [{_OWNER}]\n"
            f"\n[telegram.contacts]\n"
            f"Alice = {_OWNER}\n"
        )
        monkeypatch.setenv("LUCYD_CONFIG", str(cfg))
        monkeypatch.setenv("TG_TOK", "XYZ")
        monkeypatch.setenv(_CONFIGURED_TOKEN_ENV, _CONFIGURED_TOKEN)
        monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)
        monkeypatch.delenv("LUCYD_TELEGRAM_DOWNLOAD_DIR", raising=False)
        tg.load_config()

    @pytest.mark.asyncio
    async def test_inbound_post_reaches_the_configured_port_with_the_configured_bearer(
        self,
        wire: list[httpx.Request],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._load(tmp_path, monkeypatch, tmp_path / "state")

        await tg.process_message(_msg(user_id=_OWNER), tmp_path)

        inbound = next(r for r in wire if r.url.path == "/api/v1/inbound/telegram")
        assert (inbound.url.host, inbound.url.port) == ("127.0.0.1", _CONFIGURED_PORT)
        assert inbound.headers["Authorization"] == f"Bearer {_CONFIGURED_TOKEN}"

    @pytest.mark.asyncio
    async def test_inbound_attachment_is_saved_under_the_configured_data_dir(
        self,
        wire: list[httpx.Request],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Without a writable download dir `extract_attachments` raises after the
        offset advanced, so the message is dropped and never retried."""
        data_dir = tmp_path / "state"
        self._load(tmp_path, monkeypatch, data_dir)
        tg._offset = 0
        tg.MAX_ATTACHMENT_BYTES = 0

        await _poll_once(
            [
                {
                    "update_id": 1,
                    "message": {
                        "message_id": 1,
                        "from": {"id": _OWNER},
                        "chat": {"id": _OWNER},
                        "photo": [{"file_id": "p1", "width": 100}],
                    },
                }
            ]
        )

        assert (data_dir / "downloads" / "telegram").is_dir()
        inbound = next(r for r in wire if r.url.path == "/api/v1/inbound/telegram")
        assert (
            json.loads(inbound.content)["attachments"][0]["content_type"]
            == "image/jpeg"
        )

    def test_a_relative_data_dir_resolves_against_the_config_dir_as_in_the_daemon(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        (tmp_path / "elsewhere").mkdir()
        monkeypatch.chdir(tmp_path / "elsewhere")
        self._load(tmp_path, monkeypatch, Path("state"))
        assert (
            tg.DOWNLOAD_DIR == tmp_path.resolve() / "state" / "downloads" / "telegram"
        )

    def test_data_dir_expands_the_home_directory_as_in_the_daemon(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        self._load(tmp_path, monkeypatch, Path("~/lucyd"))
        assert tg.DOWNLOAD_DIR == tmp_path / "home" / "lucyd" / "downloads" / "telegram"

    @pytest.mark.asyncio
    async def test_send_listener_takes_the_configured_token_and_refuses_the_conventional_one(
        self,
        wire: list[httpx.Request],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The daemon sends the value of whatever `[http] token_env` names, so a
        listener that expects `LUCYD_HTTP_TOKEN` 401s every proactive delivery."""
        self._load(tmp_path, monkeypatch, tmp_path / "state")
        monkeypatch.setitem(
            BRIDGE_LIMITS, "telegram", {**BRIDGE_LIMITS["telegram"], "port": 0}
        )
        runner = await tg._start_outbound_server()
        host, port = runner.addresses[0][:2]
        url = f"http://{host}:{port}/send"

        async def _post(bearer: str) -> int:
            async with (
                aiohttp.ClientSession() as session,
                session.post(
                    url,
                    json={"text": "hi"},
                    headers={"Authorization": f"Bearer {bearer}"},
                ) as resp,
            ):
                return resp.status

        try:
            assert await _post(_CONFIGURED_TOKEN) == 200
            assert await _post(_PROBE_TOKEN) == 401
        finally:
            await runner.cleanup()

    @pytest.mark.asyncio
    async def test_missing_bot_token_names_the_variable_the_config_pointed_at(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg = tmp_path / "lucyd.toml"
        cfg.write_text(
            f'[telegram]\ntoken_env = "MY_TG_TOKEN"\nallowed_senders = [{_OWNER}]\n'
        )
        monkeypatch.setenv("LUCYD_CONFIG", str(cfg))
        monkeypatch.delenv("MY_TG_TOKEN", raising=False)

        with patch.object(tg, "set_non_dumpable"), pytest.raises(SystemExit) as exc:
            await tg.main()

        assert "MY_TG_TOKEN not set" == str(exc.value)


class TestDownloadFile:
    @pytest.mark.asyncio
    async def test_successful_download(self, tmp_path: Path) -> None:
        tg.TOKEN = "TESTTOKEN"
        tg.MAX_ATTACHMENT_BYTES = 0

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        # tg_api("getFile") response
        mock_tg_resp = MagicMock()
        mock_tg_resp.json.return_value = {
            "ok": True,
            "result": {"file_path": "photos/file_1.jpg", "file_size": 100},
        }
        # file download response
        mock_dl_resp = MagicMock()
        mock_dl_resp.content = b"JPEGDATA"
        mock_dl_resp.raise_for_status = MagicMock()

        mock_client.post.return_value = mock_tg_resp
        mock_client.get.return_value = mock_dl_resp

        with patch.object(tg, "_get_client", return_value=mock_client):
            result = await tg.download_file("file123", tmp_path)

        assert result is not None
        local_path, ct, size = result
        assert ct == "image/jpeg"
        assert size == 8
        assert Path(local_path).exists()

    @pytest.mark.asyncio
    async def test_file_size_limit_exceeded_returns_none(self, tmp_path: Path) -> None:
        tg.TOKEN = "TESTTOKEN"
        tg.MAX_ATTACHMENT_BYTES = 50

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_tg_resp = MagicMock()
        mock_tg_resp.json.return_value = {
            "ok": True,
            "result": {"file_path": "photos/big.jpg", "file_size": 100},
        }
        mock_client.post.return_value = mock_tg_resp

        with patch.object(tg, "_get_client", return_value=mock_client):
            result = await tg.download_file("file123", tmp_path)

        assert result is None

    @pytest.mark.asyncio
    async def test_content_size_exceeds_limit_returns_none(
        self, tmp_path: Path
    ) -> None:
        tg.TOKEN = "TESTTOKEN"
        tg.MAX_ATTACHMENT_BYTES = 5

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_tg_resp = MagicMock()
        mock_tg_resp.json.return_value = {
            "ok": True,
            "result": {"file_path": "photos/big.jpg", "file_size": 3},
        }
        mock_dl_resp = MagicMock()
        mock_dl_resp.content = b"TOOLARGE!"  # 9 bytes > limit of 5
        mock_dl_resp.raise_for_status = MagicMock()

        mock_client.post.return_value = mock_tg_resp
        mock_client.get.return_value = mock_dl_resp

        with patch.object(tg, "_get_client", return_value=mock_client):
            result = await tg.download_file("file123", tmp_path)

        assert result is None

    @pytest.mark.asyncio
    async def test_download_failure_returns_none(self, tmp_path: Path) -> None:
        tg.TOKEN = "TESTTOKEN"
        tg.MAX_ATTACHMENT_BYTES = 0

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_tg_resp = MagicMock()
        mock_tg_resp.json.return_value = {
            "ok": True,
            "result": {"file_path": "photos/file_1.jpg", "file_size": 100},
        }
        mock_dl_resp = MagicMock()
        mock_dl_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "404",
            request=MagicMock(),
            response=MagicMock(),
        )

        mock_client.post.return_value = mock_tg_resp
        mock_client.get.return_value = mock_dl_resp

        with patch.object(tg, "_get_client", return_value=mock_client):
            result = await tg.download_file("file123", tmp_path)

        assert result is None

    @pytest.mark.asyncio
    async def test_empty_file_path_returns_none(self, tmp_path: Path) -> None:
        """When Telegram API returns no file_path, download_file returns None."""
        tg.TOKEN = "TESTTOKEN"
        tg.MAX_ATTACHMENT_BYTES = 0

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_tg_resp = MagicMock()
        mock_tg_resp.json.return_value = {
            "ok": True,
            "result": {"file_size": 100},  # no file_path key
        }
        mock_client.post.return_value = mock_tg_resp

        with patch.object(tg, "_get_client", return_value=mock_client):
            result = await tg.download_file("file123", tmp_path)

        assert result is None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4. Attachment handling
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def _make_download_result(
    tmp_path: Path, content: bytes = b"binary"
) -> tuple[str, str, int]:
    """Helper: write a temp file and return a download_file-shaped tuple."""
    fpath = tmp_path / "dl_file"
    fpath.write_bytes(content)
    return str(fpath), "application/octet-stream", len(content)


class TestExtractAttachments:
    @pytest.mark.asyncio
    async def test_photo_picks_highest_res(self, tmp_path: Path) -> None:
        content = b"photodata"
        dl = _make_download_result(tmp_path, content)

        msg: dict[str, Any] = {
            "photo": [
                {"file_id": "low", "width": 90},
                {"file_id": "mid", "width": 320},
                {"file_id": "high", "width": 800},
            ],
        }
        with patch.object(
            tg, "download_file", new_callable=AsyncMock, return_value=dl
        ) as mock_dl:
            atts = await tg.extract_attachments(msg, tmp_path)
        assert len(atts) == 1
        # Should have called download_file with "high" (last element)
        mock_dl.assert_called_once_with("high", tmp_path)

    @pytest.mark.asyncio
    async def test_voice_sets_is_voice(self, tmp_path: Path) -> None:
        content = b"voicedata"
        dl = _make_download_result(tmp_path, content)

        msg: dict[str, Any] = {"voice": {"file_id": "v1", "mime_type": "audio/ogg"}}
        with patch.object(tg, "download_file", new_callable=AsyncMock, return_value=dl):
            atts = await tg.extract_attachments(msg, tmp_path)
        assert len(atts) == 1
        assert atts[0]["is_voice"] is True

    @pytest.mark.asyncio
    async def test_document_attachment(self, tmp_path: Path) -> None:
        content = b"docdata"
        dl = _make_download_result(tmp_path, content)

        msg: dict[str, Any] = {
            "document": {
                "file_id": "d1",
                "file_name": "report.pdf",
                "mime_type": "application/pdf",
            },
        }
        with patch.object(tg, "download_file", new_callable=AsyncMock, return_value=dl):
            atts = await tg.extract_attachments(msg, tmp_path)
        assert len(atts) == 1
        assert atts[0]["filename"] == "report.pdf"
        assert atts[0]["content_type"] == "application/pdf"
        assert "is_voice" not in atts[0]

    @pytest.mark.asyncio
    async def test_video_attachment(self, tmp_path: Path) -> None:
        content = b"videodata"
        dl = _make_download_result(tmp_path, content)

        msg: dict[str, Any] = {"video": {"file_id": "vid1", "mime_type": "video/mp4"}}
        with patch.object(tg, "download_file", new_callable=AsyncMock, return_value=dl):
            atts = await tg.extract_attachments(msg, tmp_path)
        assert len(atts) == 1
        assert atts[0]["content_type"] == "video/mp4"

    @pytest.mark.asyncio
    async def test_sticker_attachment(self, tmp_path: Path) -> None:
        content = b"stickerdata"
        # download_file returns ct from extension map; sticker default_ct is
        # "image/webp" but only used when download_file ct is falsy. With our
        # helper returning "application/octet-stream" (truthy), the fallback
        # chain `ct or default_ct` keeps it.  Provide mime_type on the message
        # to exercise the mime_type-override path (what real stickers do).
        dl = _make_download_result(tmp_path, content)

        msg: dict[str, Any] = {"sticker": {"file_id": "st1", "mime_type": "image/webp"}}
        with patch.object(tg, "download_file", new_callable=AsyncMock, return_value=dl):
            atts = await tg.extract_attachments(msg, tmp_path)
        assert len(atts) == 1
        assert atts[0]["content_type"] == "image/webp"

    @pytest.mark.asyncio
    async def test_no_media_returns_empty(self, tmp_path: Path) -> None:
        msg: dict[str, Any] = {"text": "just text"}
        with patch.object(tg, "download_file", new_callable=AsyncMock):
            atts = await tg.extract_attachments(msg, tmp_path)
        assert atts == []

    @pytest.mark.asyncio
    async def test_download_failure_skips_attachment(self, tmp_path: Path) -> None:
        msg: dict[str, Any] = {"voice": {"file_id": "v1"}}
        with patch.object(
            tg, "download_file", new_callable=AsyncMock, return_value=None
        ):
            atts = await tg.extract_attachments(msg, tmp_path)
        assert atts == []

    @pytest.mark.asyncio
    async def test_media_with_no_file_id_is_skipped(self, tmp_path: Path) -> None:
        """Media object present but missing file_id is skipped."""
        msg: dict[str, Any] = {"document": {"file_name": "test.pdf"}}  # no file_id
        with patch.object(tg, "download_file", new_callable=AsyncMock) as mock_dl:
            atts = await tg.extract_attachments(msg, tmp_path)
        assert atts == []
        mock_dl.assert_not_called()

    @pytest.mark.asyncio
    async def test_data_is_base64_encoded(self, tmp_path: Path) -> None:
        content = b"rawbytes"
        dl = _make_download_result(tmp_path, content)

        msg: dict[str, Any] = {"document": {"file_id": "d1"}}
        with patch.object(tg, "download_file", new_callable=AsyncMock, return_value=dl):
            atts = await tg.extract_attachments(msg, tmp_path)
        assert base64.b64decode(atts[0]["data"]) == content


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5. Send helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestSendText:
    @pytest.mark.asyncio
    async def test_single_chunk_no_links(self) -> None:
        tg.CHUNK_LIMIT = 4000
        with patch.object(tg, "tg_api", new_callable=AsyncMock) as mock_api:
            await tg.send_text(123, "Hello world")
        mock_api.assert_called_once_with(
            "sendMessage", chat_id=123, text="Hello world", parse_mode="HTML"
        )

    @pytest.mark.asyncio
    async def test_multiple_chunks(self) -> None:
        tg.CHUNK_LIMIT = 10
        text = "aaaa\nbbbb\ncccc"
        with patch.object(tg, "tg_api", new_callable=AsyncMock) as mock_api:
            await tg.send_text(123, text)
        assert mock_api.call_count >= 2

    @pytest.mark.asyncio
    async def test_links_keyboard_attached_to_last_chunk(self) -> None:
        tg.CHUNK_LIMIT = 4000
        text = (
            "Check [Docs](https://docs.example.com) and [API](https://api.example.com)"
        )
        with patch.object(tg, "tg_api", new_callable=AsyncMock) as mock_api:
            await tg.send_text(123, text)
        call_kwargs = mock_api.call_args.kwargs
        assert "reply_markup" in call_kwargs
        kb = call_kwargs["reply_markup"]
        assert len(kb["inline_keyboard"]) == 1
        assert len(kb["inline_keyboard"][0]) == 2


class TestSendAttachment:
    @pytest.mark.asyncio
    async def test_audio_sends_voice(self, tmp_path: Path) -> None:
        f = tmp_path / "audio.ogg"
        f.write_bytes(b"oggdata")
        with patch.object(tg, "tg_api", new_callable=AsyncMock) as mock_api:
            await tg.send_attachment(123, str(f))
        mock_api.assert_called_once()
        assert mock_api.call_args.args[0] == "sendVoice"

    @pytest.mark.asyncio
    async def test_image_sends_photo(self, tmp_path: Path) -> None:
        f = tmp_path / "pic.jpg"
        f.write_bytes(b"jpgdata")
        with patch.object(tg, "tg_api", new_callable=AsyncMock) as mock_api:
            await tg.send_attachment(123, str(f))
        mock_api.assert_called_once()
        assert mock_api.call_args.args[0] == "sendPhoto"

    @pytest.mark.asyncio
    async def test_unknown_ext_sends_document(self, tmp_path: Path) -> None:
        f = tmp_path / "data.xyz"
        f.write_bytes(b"somedata")
        with patch.object(tg, "tg_api", new_callable=AsyncMock) as mock_api:
            await tg.send_attachment(123, str(f))
        mock_api.assert_called_once()
        assert mock_api.call_args.args[0] == "sendDocument"

    @pytest.mark.asyncio
    async def test_missing_file_raises(self) -> None:
        with pytest.raises(FileNotFoundError, match="Attachment not found"):
            await tg.send_attachment(123, "/no/such/file.txt")

    @pytest.mark.asyncio
    async def test_mp3_sends_voice(self, tmp_path: Path) -> None:
        f = tmp_path / "song.mp3"
        f.write_bytes(b"mp3data")
        with patch.object(tg, "tg_api", new_callable=AsyncMock) as mock_api:
            await tg.send_attachment(123, str(f))
        assert mock_api.call_args.args[0] == "sendVoice"

    @pytest.mark.asyncio
    async def test_png_sends_photo(self, tmp_path: Path) -> None:
        f = tmp_path / "img.png"
        f.write_bytes(b"pngdata")
        with patch.object(tg, "tg_api", new_callable=AsyncMock) as mock_api:
            await tg.send_attachment(123, str(f))
        assert mock_api.call_args.args[0] == "sendPhoto"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 6. Message processing
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def _msg(
    text: str = "hello",
    user_id: int = 1001,
    chat_id: int = 9999,
    username: str = "testuser",
    **extra: Any,
) -> dict[str, Any]:
    """Helper to build a minimal Telegram message dict."""
    m: dict[str, Any] = {
        "from": {"id": user_id, "username": username},
        "chat": {"id": chat_id},
        "text": text,
    }
    m.update(extra)
    return m


def _daemon_response(
    reply: str = "OK",
    attachments: list[dict[str, str]] | None = None,
    status_code: int = 200,
) -> MagicMock:
    """Build a mock httpx response for the daemon POST.

    Attachments are base64-encoded dicts (as returned by the API after encoding).
    """
    resp = MagicMock()
    resp.status_code = status_code
    body: dict[str, Any] = {"reply": reply}
    if attachments is not None:
        body["attachments"] = attachments
    resp.json.return_value = body
    resp.text = json.dumps(body)
    return resp


def _b64_attachment(
    filename: str = "audio.mp3",
    content: bytes = b"audiodata",
    content_type: str = "audio/mpeg",
) -> dict[str, str]:
    """Build a base64-encoded outbound attachment dict."""
    return {
        "filename": filename,
        "content_type": content_type,
        "data": base64.b64encode(content).decode(),
    }


class TestProcessMessage:
    @pytest.mark.asyncio
    async def test_text_message_forwarded_and_reply_sent(self, tmp_path: Path) -> None:
        tg.ALLOWED_SENDERS = {1001}
        tg._bot_id = 0
        tg.DAEMON_URL = "http://daemon:8100"

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response("Reply text")

        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "send_text", new_callable=AsyncMock) as mock_send,
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
        ):
            await tg.process_message(_msg(), tmp_path)

        mock_send.assert_called_once_with(9999, "Reply text")
        # daemon was called with correct URL
        mock_client.post.assert_called_once()
        call_args = mock_client.post.call_args
        assert call_args.args[0] == "http://daemon:8100/api/v1/inbound/telegram"

    @pytest.mark.asyncio
    async def test_quote_prepended_to_text(self, tmp_path: Path) -> None:
        tg._bot_id = 0
        tg.ALLOWED_SENDERS = {1001}
        tg.DAEMON_URL = "http://daemon:8100"

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response("answer")

        msg = _msg(text="my reply", reply_to_message={"text": "original"})
        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "send_text", new_callable=AsyncMock),
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
        ):
            await tg.process_message(msg, tmp_path)

        posted_body = mock_client.post.call_args.kwargs["json"]
        assert "[replying to: original]" in posted_body["message"]
        assert "my reply" in posted_body["message"]

    @pytest.mark.asyncio
    async def test_pre_attachments_used_instead_of_extracting(
        self, tmp_path: Path
    ) -> None:
        tg._bot_id = 0
        tg.ALLOWED_SENDERS = {1001}
        tg.DAEMON_URL = "http://daemon:8100"

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response("ok")

        pre_atts = [{"content_type": "image/png", "data": "abc", "filename": "x.png"}]
        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "send_text", new_callable=AsyncMock),
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock
            ) as mock_extract,
        ):
            await tg.process_message(_msg(), tmp_path, pre_attachments=pre_atts)

        mock_extract.assert_not_called()
        posted_body = mock_client.post.call_args.kwargs["json"]
        assert posted_body["attachments"] == pre_atts

    @pytest.mark.asyncio
    async def test_empty_text_and_no_attachments_skipped(self, tmp_path: Path) -> None:
        tg._bot_id = 0
        tg.ALLOWED_SENDERS = {1001}

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "send_text", new_callable=AsyncMock) as mock_send,
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
        ):
            await tg.process_message(_msg(text=""), tmp_path)

        mock_send.assert_not_called()
        mock_client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_daemon_returns_attachments_decoded_and_sent(
        self, tmp_path: Path
    ) -> None:
        """Outbound base64 attachments are decoded to temp files and sent."""
        tg._bot_id = 0
        tg.ALLOWED_SENDERS = {1001}
        tg.DAEMON_URL = "http://daemon:8100"

        atts = [
            _b64_attachment("a.png", b"pngdata", "image/png"),
            _b64_attachment("b.ogg", b"oggdata", "audio/ogg"),
        ]
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response("reply", attachments=atts)

        sent_paths: list[str] = []

        async def capture_send(_chat_id: int, path: str, **kwargs: object) -> None:
            sent_paths.append(path)

        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "send_text", new_callable=AsyncMock),
            patch.object(tg, "send_attachment", side_effect=capture_send) as mock_sa,
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
        ):
            await tg.process_message(_msg(), tmp_path)

        assert mock_sa.call_count == 2
        # Verify files were decoded with correct content
        for path_str in sent_paths:
            assert "a.png" in path_str or "b.ogg" in path_str

    @pytest.mark.asyncio
    async def test_reply_over_the_caption_limit_in_utf16_units_is_not_bundled(
        self, tmp_path: Path
    ) -> None:
        """Telegram measures a caption in UTF-16 code units, where an emoji is two
        (core.telegram.org/api/entities): 513 emoji are 513 to len() and 1,026 on
        the wire — over CAPTION_LIMIT, so the text goes out on its own."""
        tg._bot_id = 0
        tg.ALLOWED_SENDERS = {1001}
        tg.DAEMON_URL = "http://daemon:8100"
        reply = "\U0001f600" * (tg.CAPTION_LIMIT // 2 + 1)
        assert len(reply) <= tg.CAPTION_LIMIT
        atts = [_b64_attachment("v.ogg", b"oggdata", "audio/ogg")]
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response(reply, attachments=atts)
        captions: list[str] = []

        async def capture_send(_chat_id: int, path: str, **kwargs: object) -> None:
            captions.append(str(kwargs.get("caption", "")))

        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "send_text", new_callable=AsyncMock) as mock_st,
            patch.object(tg, "send_attachment", side_effect=capture_send),
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
        ):
            await tg.process_message(_msg(), tmp_path)
        mock_st.assert_called_once()
        assert mock_st.call_args.args[1] == reply
        assert captions == [""]

    @pytest.mark.asyncio
    async def test_short_reply_bundled_into_caption(self, tmp_path: Path) -> None:
        """reply <= CAPTION_LIMIT + 1 attachment → bundled as caption, no text send."""
        tg._bot_id = 0
        tg.ALLOWED_SENDERS = {1001}
        tg.DAEMON_URL = "http://daemon:8100"

        reply = "x" * 100
        atts = [_b64_attachment("v.ogg", b"oggdata", "audio/ogg")]
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response(reply, attachments=atts)

        captions: list[str] = []

        async def capture_send(_chat_id: int, path: str, **kwargs: object) -> None:
            captions.append(str(kwargs.get("caption", "")))

        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "send_text", new_callable=AsyncMock) as mock_st,
            patch.object(tg, "send_attachment", side_effect=capture_send),
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
        ):
            await tg.process_message(_msg(), tmp_path)

        mock_st.assert_not_called()
        assert captions == [reply]

    @pytest.mark.asyncio
    async def test_oversized_reply_not_bundled_into_caption(
        self, tmp_path: Path
    ) -> None:
        """reply > CAPTION_LIMIT + 1 attachment → text sent separately, empty caption.

        Regression for sendVoice's 'caption is too long' error:
        an oversized reply must NOT be consumed into the attachment caption.
        """
        tg._bot_id = 0
        tg.ALLOWED_SENDERS = {1001}
        tg.DAEMON_URL = "http://daemon:8100"

        reply = "x" * (tg.CAPTION_LIMIT + 500)
        atts = [_b64_attachment("v.ogg", b"oggdata", "audio/ogg")]
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response(reply, attachments=atts)

        captions: list[str] = []

        async def capture_send(_chat_id: int, path: str, **kwargs: object) -> None:
            captions.append(str(kwargs.get("caption", "")))

        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "send_text", new_callable=AsyncMock) as mock_st,
            patch.object(tg, "send_attachment", side_effect=capture_send),
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
        ):
            await tg.process_message(_msg(), tmp_path)

        # Full text delivered via the chunked text path (send_text chunks it)...
        mock_st.assert_called_once()
        assert mock_st.call_args.args[1] == reply
        # ...and the attachment carried no caption (so no oversized-caption 400).
        assert captions == [""]
        for cap in captions:
            assert len(cap) <= tg.CAPTION_LIMIT

    @pytest.mark.asyncio
    async def test_sender_resolved_from_id_to_name(self, tmp_path: Path) -> None:
        tg._bot_id = 0
        tg.ALLOWED_SENDERS = {1001}
        tg.DAEMON_URL = "http://daemon:8100"
        tg.ID_TO_NAME = {1001: "Alice"}

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response("ok")

        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "send_text", new_callable=AsyncMock),
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
        ):
            await tg.process_message(_msg(user_id=1001), tmp_path)

        # Bridge no longer includes sender in body — daemon injects config.user.name
        # on the /inbound/telegram endpoint. Verify the correct endpoint was called.
        assert mock_client.post.call_args.args[0].endswith("/api/v1/inbound/telegram")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 6b. Send retry + client lifecycle
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestSendWithRetry:
    @pytest.mark.asyncio
    async def test_succeeds_first_attempt(self) -> None:
        """No retry needed — send_fn called once."""
        mock_fn = AsyncMock()
        await tg._send_with_retry(mock_fn, 123, "hello", retries=2, delay=0.0)
        mock_fn.assert_called_once_with(123, "hello")

    @pytest.mark.asyncio
    async def test_retries_on_connect_error(self) -> None:
        """ConnectError → client reset + retry → success on second attempt."""
        mock_fn = AsyncMock(side_effect=[httpx.ConnectError("stale"), None])
        with patch.object(tg, "_reset_client", new_callable=AsyncMock) as mock_reset:
            await tg._send_with_retry(mock_fn, 123, "hello", retries=2, delay=0.0)
        assert mock_fn.call_count == 2
        mock_reset.assert_called_once()

    @pytest.mark.asyncio
    async def test_exhausts_retries_and_raises(self) -> None:
        """All attempts fail → error logged, last exception re-raised."""
        mock_fn = AsyncMock(side_effect=httpx.ConnectError("down"))
        with patch.object(tg, "_reset_client", new_callable=AsyncMock):
            with pytest.raises(httpx.ConnectError, match="down"):
                await tg._send_with_retry(mock_fn, 123, "hello", retries=2, delay=0.0)
        assert mock_fn.call_count == 3  # 1 + 2 retries

    @pytest.mark.asyncio
    async def test_exhausts_retries_generic_exception(self) -> None:
        """Non-ConnectError exceptions also re-raised after retries."""
        mock_fn = AsyncMock(side_effect=RuntimeError("api error"))
        with pytest.raises(RuntimeError, match="api error"):
            await tg._send_with_retry(mock_fn, 123, "hello", retries=1, delay=0.0)
        assert mock_fn.call_count == 2

    @pytest.mark.asyncio
    async def test_daemon_non_200_notifies_user(self, tmp_path: Path) -> None:
        """Daemon returns 500 → user is told it didn't get through (not silently dropped)."""
        tg.ALLOWED_SENDERS = {1001}
        tg._bot_id = 0
        tg.DAEMON_URL = "http://daemon:8100"

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response("error", status_code=500)

        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "_deliver_text", new_callable=AsyncMock) as mock_send,
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
        ):
            await tg.process_message(_msg(), tmp_path)

        mock_send.assert_called_once()
        assert mock_send.call_args.args[0] == 9999  # notice sent to the chat

    @pytest.mark.asyncio
    async def test_daemon_202_sends_no_notice_and_nothing_to_deliver(
        self, tmp_path: Path
    ) -> None:
        """202: the turn outlasted the daemon's wait and runs on; its reply comes
        through the /send listener. A notice here would tell the user "that didn't
        get through ... please try sending it again" about a message the agent has."""
        tg.ALLOWED_SENDERS = {1001}
        tg._bot_id = 0
        tg.DAEMON_URL = "http://daemon:8100"

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response("", status_code=202)

        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "_deliver_text", new_callable=AsyncMock) as mock_send,
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
        ):
            await tg.process_message(_msg(), tmp_path)

        mock_send.assert_not_called()

    @pytest.mark.asyncio
    async def test_daemon_413_notifies_user_with_size_hint(
        self, tmp_path: Path
    ) -> None:
        """Daemon returns 413 (body too large) → user gets a size-specific hint,
        so an oversized image batch reads as 'too big', not as a crash."""
        tg.ALLOWED_SENDERS = {1001}
        tg._bot_id = 0
        tg.DAEMON_URL = "http://daemon:8100"

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response("", status_code=413)

        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "_deliver_text", new_callable=AsyncMock) as mock_send,
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
        ):
            await tg.process_message(_msg(), tmp_path)

        mock_send.assert_called_once()
        notice = mock_send.call_args.args[1].lower()
        assert "large" in notice or "size" in notice

    @pytest.mark.asyncio
    async def test_inbound_notify_failure_does_not_propagate(
        self, tmp_path: Path
    ) -> None:
        """A failure while notifying the user of a rejection is logged, not raised —
        the poll loop must survive it."""
        tg.ALLOWED_SENDERS = {1001}
        tg._bot_id = 0
        tg.DAEMON_URL = "http://daemon:8100"

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response("error", status_code=500)

        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(
                tg,
                "_deliver_text",
                new_callable=AsyncMock,
                side_effect=RuntimeError("telegram down"),
            ),
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
        ):
            await tg.process_message(_msg(), tmp_path)  # must not raise

    @pytest.mark.asyncio
    async def test_inbound_rejection_honors_error_chat_id(self, tmp_path: Path) -> None:
        """When ERROR_CHAT_ID is set, the rejection notice routes there, not to the
        originating chat (the operator≠user knob; 0 = user's own chat)."""
        tg.ALLOWED_SENDERS = {1001}
        tg._bot_id = 0
        tg.DAEMON_URL = "http://daemon:8100"

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response("", status_code=413)

        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "_deliver_text", new_callable=AsyncMock) as mock_send,
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
            patch.object(tg, "ERROR_CHAT_ID", 12345),
        ):
            await tg.process_message(_msg(), tmp_path)  # _msg() chat_id = 9999

        mock_send.assert_called_once()
        assert mock_send.call_args.args[0] == 12345  # notice routed to error_chat_id


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 7. Poll loop (poll_loop)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestInboundLoop:
    @pytest.mark.asyncio
    async def test_media_group_buffered_and_processed_together(self) -> None:
        tg._offset = 0
        tg.ALLOWED_SENDERS = {1}
        tg.POLL_TIMEOUT = 30
        tg.MEDIA_GROUP_DELAY = 0.0  # flush immediately
        tg.RECONNECT_INITIAL = 0.01

        call_count = 0

        async def mock_tg_api(method: str, **kwargs: Any) -> Any:
            nonlocal call_count
            if method == "getMe":
                return {"id": 999, "username": "bot"}
            if method == "getUpdates":
                call_count += 1
                if call_count == 1:
                    return [
                        {
                            "update_id": 1,
                            "message": {
                                "message_id": 10,
                                "media_group_id": "grp1",
                                "from": {"id": 1},
                                "chat": {"id": 100},
                                "caption": "first",
                                "photo": [{"file_id": "p1", "width": 100}],
                            },
                        },
                        {
                            "update_id": 2,
                            "message": {
                                "message_id": 11,
                                "media_group_id": "grp1",
                                "from": {"id": 1},
                                "chat": {"id": 100},
                                "caption": "second",
                                "photo": [{"file_id": "p2", "width": 100}],
                            },
                        },
                    ]
                # Second poll: cancel the loop
                raise asyncio.CancelledError

            return {}

        with (
            patch.object(tg, "tg_api", side_effect=mock_tg_api),
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
            patch.object(tg, "process_message", new_callable=AsyncMock) as mock_pm,
        ):
            await tg.poll_loop()

        # Should have been called once with combined text from both messages
        mock_pm.assert_called_once()
        call_kwargs = mock_pm.call_args.kwargs
        assert "pre_attachments" in call_kwargs

    @pytest.mark.asyncio
    async def test_offset_advances_past_each_update_id(self) -> None:
        tg._offset = 0
        tg.POLL_TIMEOUT = 30
        tg.RECONNECT_INITIAL = 0.01

        call_count = 0

        async def mock_tg_api(method: str, **kwargs: Any) -> Any:
            nonlocal call_count
            if method == "getMe":
                return {"id": 999, "username": "bot"}
            if method == "getUpdates":
                call_count += 1
                if call_count == 1:
                    return [
                        {
                            "update_id": 100,
                            "message": {
                                "message_id": 1,
                                "from": {"id": 1},
                                "chat": {"id": 1},
                                "text": "hi",
                            },
                        },
                        {
                            "update_id": 101,
                            "message": {
                                "message_id": 2,
                                "from": {"id": 1},
                                "chat": {"id": 1},
                                "text": "there",
                            },
                        },
                    ]
                raise asyncio.CancelledError
            return {}

        with (
            patch.object(tg, "tg_api", side_effect=mock_tg_api),
            patch.object(tg, "process_message", new_callable=AsyncMock),
        ):
            await tg.poll_loop()

        assert tg._offset == 102

    @pytest.mark.asyncio
    async def test_poll_error_triggers_backoff_then_retry(self) -> None:
        tg._offset = 0
        tg.RECONNECT_INITIAL = 0.01
        tg.RECONNECT_MAX = 0.05
        tg.RECONNECT_JITTER = 0.0
        tg.RECONNECT_FACTOR = 2.0

        call_count = 0

        async def mock_tg_api(method: str, **kwargs: Any) -> Any:
            nonlocal call_count
            if method == "getMe":
                return {"id": 999, "username": "bot"}
            if method == "getUpdates":
                call_count += 1
                if call_count == 1:
                    raise ConnectionError("network down")
                raise asyncio.CancelledError
            return {}

        with (
            patch.object(tg, "tg_api", side_effect=mock_tg_api),
            patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
        ):
            await tg.poll_loop()

        mock_sleep.assert_called_once()
        slept = mock_sleep.call_args.args[0]
        assert slept >= 0.0

    @staticmethod
    async def _poll_error_line(
        error: Exception, caplog: pytest.LogCaptureFixture
    ) -> str:
        """The WARNING line one failed getUpdates that raised ``error`` logs."""
        tg._offset = 0
        calls = 0

        async def mock_tg_api(method: str, **kwargs: Any) -> Any:
            nonlocal calls
            if method == "getMe":
                return {"id": 999, "username": "bot"}
            calls += 1
            if calls == 1:
                raise error
            raise asyncio.CancelledError

        with (
            patch.object(tg, "tg_api", side_effect=mock_tg_api),
            patch("asyncio.sleep", new_callable=AsyncMock),
            caplog.at_level(logging.WARNING, logger="bridge.telegram"),
        ):
            await tg.poll_loop()

        (line,) = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        return line

    @pytest.mark.asyncio
    async def test_poll_error_names_the_exception_type_when_its_message_is_empty(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        line = await self._poll_error_line(httpx.ReadTimeout(""), caplog)

        assert line.startswith("Poll error (ReadTimeout), reconnecting in ")

    @pytest.mark.asyncio
    async def test_poll_error_names_the_exception_type_before_its_message(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        error = RuntimeError("Telegram API error (getUpdates): Bad Gateway")

        line = await self._poll_error_line(error, caplog)

        assert line.startswith(
            "Poll error (RuntimeError: Telegram API error (getUpdates): Bad Gateway),"
        )

    @pytest.mark.asyncio
    async def test_update_without_message_is_skipped(self) -> None:
        """Updates with no 'message' key (e.g. edited_message) are skipped."""
        tg._offset = 0
        tg.POLL_TIMEOUT = 30

        call_count = 0

        async def mock_tg_api(method: str, **kwargs: Any) -> Any:
            nonlocal call_count
            if method == "getMe":
                return {"id": 999, "username": "bot"}
            if method == "getUpdates":
                call_count += 1
                if call_count == 1:
                    return [{"update_id": 50, "edited_message": {"text": "edited"}}]
                raise asyncio.CancelledError
            return {}

        with (
            patch.object(tg, "tg_api", side_effect=mock_tg_api),
            patch.object(tg, "process_message", new_callable=AsyncMock) as mock_pm,
        ):
            await tg.poll_loop()

        mock_pm.assert_not_called()
        assert tg._offset == 51  # offset still advances

    @pytest.mark.asyncio
    async def test_cancelled_error_exits_cleanly(self) -> None:
        tg._offset = 0

        async def mock_tg_api(method: str, **kwargs: Any) -> Any:
            if method == "getMe":
                return {"id": 999, "username": "bot"}
            if method == "getUpdates":
                raise asyncio.CancelledError
            return {}

        with patch.object(tg, "tg_api", side_effect=mock_tg_api):
            # Should return without error
            await tg.poll_loop()

    @pytest.mark.asyncio
    async def test_telegram_unreachable_at_startup_is_waited_out(self) -> None:
        """A host booting after a power cut starts the bridge before the WAN is up."""
        tg._offset = 0
        get_me_calls = 0

        async def mock_tg_api(method: str, **kwargs: Any) -> Any:
            nonlocal get_me_calls
            if method == "getMe":
                get_me_calls += 1
                if get_me_calls < 3:
                    raise httpx.ConnectTimeout("no route yet")
                return {"id": 999, "username": "bot"}
            if method == "getUpdates":
                raise asyncio.CancelledError
            return {}

        with (
            patch.object(tg, "tg_api", side_effect=mock_tg_api),
            patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
        ):
            await tg.poll_loop()

        assert get_me_calls == 3
        assert mock_sleep.call_count == 2
        assert tg._bot_id == 999

    @pytest.mark.asyncio
    async def test_token_rejected_at_startup_is_not_retried(self) -> None:
        get_me_calls = 0

        async def mock_tg_api(method: str, **kwargs: Any) -> Any:
            nonlocal get_me_calls
            if method == "getMe":
                get_me_calls += 1
                raise RuntimeError("Telegram API error (getMe): Unauthorized")
            return {}

        with (
            patch.object(tg, "tg_api", side_effect=mock_tg_api),
            patch("asyncio.sleep", new_callable=AsyncMock),
            pytest.raises(RuntimeError, match="Unauthorized"),
        ):
            await tg.poll_loop()

        assert get_me_calls == 1


_BOT_ID = 999
_OWNER = 1001
_STRANGER = 4242


async def _poll_once(updates: list[dict[str, Any]]) -> None:
    """Run ``poll_loop`` over one ``getUpdates`` batch; the next poll stops it.

    Only ``getMe`` and ``getUpdates`` are answered here. Every other Telegram
    call and the daemon POST go through the real ``tg_api`` and client, so
    ``wire`` records exactly what the batch made the bridge send.
    """
    real_tg_api = tg.tg_api
    batches = [updates]

    async def tg_api(method: str, **params: Any) -> Any:
        if method == "getMe":
            return {"id": _BOT_ID, "username": "bot"}
        if method == "getUpdates":
            if batches:
                return batches.pop()
            raise asyncio.CancelledError
        return await real_tg_api(method, **params)

    with patch.object(tg, "tg_api", new=tg_api):
        await tg.poll_loop()


def _text_update(update_id: int, user_id: int) -> dict[str, Any]:
    return {
        "update_id": update_id,
        "message": {
            "message_id": update_id,
            "from": {"id": user_id},
            "chat": {"id": user_id},
            "text": "hello",
        },
    }


def _album_update(update_id: int, user_id: int, file_id: str) -> dict[str, Any]:
    """One photo of the album ``album1``; the first carries the caption."""
    message: dict[str, Any] = {
        "message_id": update_id,
        "media_group_id": "album1",
        "from": {"id": user_id},
        "chat": {"id": user_id},
        "photo": [{"file_id": file_id, "width": 100}],
    }
    if update_id == 1:
        message["caption"] = "first"
    return {"update_id": update_id, "message": message}


def _drop_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "bridge.telegram" and r.getMessage().startswith("Dropped message")
    ]


class TestInboundSenderFilter:
    """``poll_loop`` judges every update's sender before it collects an album or
    downloads a file: what it does not accept never reaches the wire."""

    @pytest.fixture(autouse=True)
    def _accepts_the_owner(self, tmp_path: Path) -> None:
        tg.DOWNLOAD_DIR = tmp_path
        tg.MEDIA_GROUP_DELAY = 0.0  # flush an album in the poll that brought it
        tg._offset = 0
        tg.ALLOWED_SENDERS = {_OWNER}
        tg.ALLOW_ALL = False

    @pytest.mark.asyncio
    async def test_album_from_unlisted_sender_is_dropped_before_any_download(
        self,
        wire: list[httpx.Request],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """With ``max_attachment_bytes = 0`` no cap bounds a download, so a
        stranger's album must not reach ``getFile`` at all."""
        tg.MAX_ATTACHMENT_BYTES = 0

        with caplog.at_level(logging.INFO, logger="bridge.telegram"):
            await _poll_once(
                [_album_update(1, _STRANGER, "p1"), _album_update(2, _STRANGER, "p2")]
            )

        assert wire == []
        assert (
            _drop_lines(caplog)
            == [
                f"Dropped message from non-allowlisted sender: user_id={_STRANGER}",
            ]
            * 2
        )

    @pytest.mark.asyncio
    async def test_album_from_listed_sender_is_downloaded_and_forwarded(
        self,
        wire: list[httpx.Request],
    ) -> None:
        await _poll_once(
            [_album_update(1, _OWNER, "p1"), _album_update(2, _OWNER, "p2")]
        )

        assert [r.url.path for r in wire] == [
            "/botXYZ/getFile",
            "/file/botXYZ/photos/file_1.jpg",
            "/botXYZ/getFile",
            "/file/botXYZ/photos/file_1.jpg",
            "/botXYZ/sendChatAction",
            "/api/v1/inbound/telegram",
            "/botXYZ/sendMessage",
        ]
        assert [json.loads(wire[i].content)["file_id"] for i in (0, 2)] == ["p1", "p2"]
        body = json.loads(wire[5].content)
        assert body["message"] == "first"
        assert len(body["attachments"]) == 2

    @pytest.mark.asyncio
    async def test_message_from_unlisted_sender_is_dropped(
        self,
        wire: list[httpx.Request],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.INFO, logger="bridge.telegram"):
            await _poll_once([_text_update(1, _STRANGER)])

        assert wire == []
        assert _drop_lines(caplog) == [
            f"Dropped message from non-allowlisted sender: user_id={_STRANGER}",
        ]

    @pytest.mark.asyncio
    async def test_bot_own_message_is_ignored_without_a_drop_line(
        self,
        wire: list[httpx.Request],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        tg.ALLOWED_SENDERS = {_BOT_ID}

        with caplog.at_level(logging.INFO, logger="bridge.telegram"):
            await _poll_once([_text_update(1, _BOT_ID)])

        assert wire == []
        assert _drop_lines(caplog) == []

    @pytest.mark.asyncio
    async def test_empty_allow_list_without_allow_all_drops_every_sender(
        self,
        wire: list[httpx.Request],
    ) -> None:
        tg.ALLOWED_SENDERS = set()

        await _poll_once([_text_update(1, _OWNER), _text_update(2, _STRANGER)])

        assert wire == []

    @pytest.mark.asyncio
    async def test_allow_all_forwards_an_unlisted_sender(
        self,
        wire: list[httpx.Request],
    ) -> None:
        tg.ALLOWED_SENDERS = set()
        tg.ALLOW_ALL = True

        await _poll_once([_text_update(1, _STRANGER)])

        assert [r.url.path for r in wire] == [
            "/botXYZ/sendChatAction",
            "/api/v1/inbound/telegram",
            "/botXYZ/sendMessage",
        ]

    @pytest.mark.asyncio
    async def test_message_without_from_is_judged_as_user_id_0(
        self,
        wire: list[httpx.Request],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        update = _text_update(1, _OWNER)
        del update["message"]["from"]

        with caplog.at_level(logging.INFO, logger="bridge.telegram"):
            await _poll_once([update])

        assert wire == []
        assert _drop_lines(caplog) == [
            "Dropped message from non-allowlisted sender: user_id=0"
        ]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 9. Outbound attachment decoding & delivery failure notification
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestDecodeOutboundAttachment:
    def test_decodes_base64_to_file(self, tmp_path: Path) -> None:
        att = _b64_attachment("voice.mp3", b"mp3content", "audio/mpeg")
        local = tg._decode_outbound_attachment(att, tmp_path)
        assert Path(local).exists()
        assert Path(local).read_bytes() == b"mp3content"
        assert "voice.mp3" in local

    def test_missing_data_raises(self, tmp_path: Path) -> None:
        att = {"filename": "bad.mp3", "content_type": "audio/mpeg"}
        with pytest.raises(ValueError, match="missing 'data'"):
            tg._decode_outbound_attachment(att, tmp_path)

    def test_creates_download_dir(self, tmp_path: Path) -> None:
        subdir = tmp_path / "new" / "deep"
        att = _b64_attachment()
        local = tg._decode_outbound_attachment(att, subdir)
        assert subdir.exists()
        assert Path(local).exists()


class TestDeliveryFailureNotification:
    @pytest.mark.asyncio
    async def test_delivery_failure_notifies_daemon(self) -> None:
        """Failed delivery POSTs to /api/v1/system/event."""
        tg.DAEMON_URL = "http://daemon:8100"
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = MagicMock(status_code=202)

        with patch.object(tg, "_get_client", return_value=mock_client):
            await tg._notify_delivery_failure("Alice", "text: ConnectError")

        mock_client.post.assert_called_once()
        call_args = mock_client.post.call_args
        assert "/api/v1/system/event" in call_args.args[0]
        body = call_args.kwargs["json"]
        assert "Alice" in body["message"]
        assert body["sender"] == "error"

    @pytest.mark.asyncio
    async def test_notify_failure_does_not_raise(self) -> None:
        """If the notify POST itself fails, it logs but doesn't raise."""
        tg.DAEMON_URL = "http://daemon:8100"
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.side_effect = httpx.ConnectError("daemon down")

        with patch.object(tg, "_get_client", return_value=mock_client):
            # Must not raise
            await tg._notify_delivery_failure("Alice", "text: error")

    @pytest.mark.asyncio
    async def test_partial_delivery_notifies_for_attachment_only(
        self, tmp_path: Path
    ) -> None:
        """Text succeeds but attachment fails → notify includes only attachment."""
        tg._bot_id = 0
        tg.ALLOWED_SENDERS = {1001}
        tg.DAEMON_URL = "http://daemon:8100"

        att = _b64_attachment("voice.mp3", b"data", "audio/mpeg")
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response("hello", attachments=[att])

        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "send_text", new_callable=AsyncMock),
            patch.object(
                tg,
                "send_attachment",
                new_callable=AsyncMock,
                side_effect=RuntimeError("Telegram API error"),
            ),
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
            patch.object(
                tg, "_notify_delivery_failure", new_callable=AsyncMock
            ) as mock_notify,
        ):
            await tg.process_message(_msg(), tmp_path)

        mock_notify.assert_called_once()
        detail = mock_notify.call_args.args[1]
        assert "voice.mp3" in detail

    @pytest.mark.asyncio
    async def test_all_deliveries_succeed_no_notification(self, tmp_path: Path) -> None:
        """Successful delivery → no notify POST."""
        tg._bot_id = 0
        tg.ALLOWED_SENDERS = {1001}
        tg.DAEMON_URL = "http://daemon:8100"

        att = _b64_attachment("voice.mp3", b"data", "audio/mpeg")
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response("hello", attachments=[att])

        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "send_text", new_callable=AsyncMock),
            patch.object(tg, "send_attachment", new_callable=AsyncMock),
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
            patch.object(
                tg, "_notify_delivery_failure", new_callable=AsyncMock
            ) as mock_notify,
        ):
            await tg.process_message(_msg(), tmp_path)

        mock_notify.assert_not_called()

    @pytest.mark.asyncio
    async def test_temp_files_cleaned_up_after_send(self, tmp_path: Path) -> None:
        """Decoded temp files are deleted after sending."""
        tg._bot_id = 0
        tg.ALLOWED_SENDERS = {1001}
        tg.DAEMON_URL = "http://daemon:8100"

        att = _b64_attachment("voice.mp3", b"audiodata", "audio/mpeg")
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = _daemon_response("", attachments=[att])

        decoded_paths: list[str] = []

        async def capture_and_check_send(
            _chat_id: int, path: str, **kwargs: object
        ) -> None:
            decoded_paths.append(path)
            assert Path(path).exists(), "File should exist during send"

        with (
            patch.object(tg, "_get_client", return_value=mock_client),
            patch.object(tg, "tg_api", new_callable=AsyncMock),
            patch.object(tg, "send_text", new_callable=AsyncMock),
            patch.object(tg, "send_attachment", side_effect=capture_and_check_send),
            patch.object(
                tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
            ),
        ):
            await tg.process_message(_msg(), tmp_path)

        # After process_message returns, temp files should be cleaned up
        assert len(decoded_paths) == 1
        assert not Path(decoded_paths[0]).exists(), (
            "Temp file should be deleted after send"
        )


class TestOutboundSendListener:
    """``_start_outbound_server`` served on an ephemeral port, Telegram answered by
    ``wire``: what reaches the Bot API for a ``/send`` of text beside a voice note."""

    @pytest.fixture
    async def listener_url(
        self,
        wire: list[httpx.Request],
        monkeypatch: pytest.MonkeyPatch,
    ) -> AsyncIterator[str]:
        monkeypatch.setitem(
            BRIDGE_LIMITS, "telegram", {**BRIDGE_LIMITS["telegram"], "port": 0}
        )
        tg.ID_TO_NAME = {1001: "Alice"}
        runner = await tg._start_outbound_server()
        host, port = runner.addresses[0][:2]
        yield f"http://{host}:{port}/send"
        await runner.cleanup()

    async def _send_voice_note(self, url: str, text: str) -> int:
        body = {
            "text": text,
            "attachments": [
                {
                    "filename": "voice.ogg",
                    "content_type": "audio/ogg",
                    "data_b64": base64.b64encode(b"OggS").decode("ascii"),
                }
            ],
        }
        async with (
            aiohttp.ClientSession() as session,
            session.post(
                url,
                json=body,
                headers={"Authorization": f"Bearer {_PROBE_TOKEN}"},
            ) as resp,
        ):
            return resp.status

    @pytest.mark.asyncio
    async def test_text_over_caption_limit_goes_out_before_an_uncaptioned_voice_note(
        self,
        wire: list[httpx.Request],
        listener_url: str,
    ) -> None:
        """Telegram refuses a caption over CAPTION_LIMIT, so a sendVoice carrying
        the text would deliver neither the text nor the voice note."""
        text = "x" * (tg.CAPTION_LIMIT + 1)

        assert await self._send_voice_note(listener_url, text) == 200

        assert [r.url.path for r in wire] == [
            "/botXYZ/sendMessage",
            "/botXYZ/sendVoice",
        ]
        assert json.loads(wire[0].content)["text"] == text
        assert b'name="caption"' not in wire[1].content

    @pytest.mark.asyncio
    async def test_text_at_caption_limit_captions_the_voice_note(
        self,
        wire: list[httpx.Request],
        listener_url: str,
    ) -> None:
        text = "x" * tg.CAPTION_LIMIT

        assert await self._send_voice_note(listener_url, text) == 200

        assert [r.url.path for r in wire] == ["/botXYZ/sendVoice"]
        assert b'name="caption"' in wire[0].content
        assert text.encode() in wire[0].content

    @pytest.mark.asyncio
    async def test_caption_limit_is_measured_in_utf16_code_units(
        self,
        wire: list[httpx.Request],
        listener_url: str,
    ) -> None:
        """An emoji is one code point and two UTF-16 units, Telegram's unit
        (core.telegram.org/api/entities): 513 of them pass len() and would be
        refused as a caption, so the text goes out first and the voice note bare."""
        text = "\U0001f600" * (tg.CAPTION_LIMIT // 2 + 1)
        assert len(text) <= tg.CAPTION_LIMIT

        assert await self._send_voice_note(listener_url, text) == 200

        assert [r.url.path for r in wire] == [
            "/botXYZ/sendMessage",
            "/botXYZ/sendVoice",
        ]
        assert b'name="caption"' not in wire[1].content


class TestRedactBotToken:
    """The bot token must never reach the log stream — a log store may be unauthenticated and keep it for months."""

    def _record(self, name: str, msg: str, args: tuple[Any, ...]) -> logging.LogRecord:
        return logging.LogRecord(
            name=name,
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg=msg,
            args=args,
            exc_info=None,
        )

    def test_redacts_token_from_httpx_request_record(self) -> None:
        """httpx puts the full URL in args, not in msg — the filter must resolve the record."""
        record = self._record(
            "httpx",
            'HTTP Request: %s %s "%s %d %s"',
            (
                "POST",
                "https://api.telegram.org/bot8582512345:AAH-notARealToken_123/sendVoice",
                "HTTP/1.1",
                200,
                "OK",
            ),
        )
        assert tg.RedactBotToken().filter(record) is True
        message = record.getMessage()
        assert "AAH-notARealToken_123" not in message
        assert "8582512345" not in message
        assert "bot<redacted>/sendVoice" in message
        assert '"HTTP/1.1 200 OK"' in message  # forensic value preserved

    def test_leaves_unrelated_records_untouched(self) -> None:
        record = self._record(
            "bridge.telegram", "Delivered %s to %s", ("voice.mp3", "Nicolas")
        )
        assert tg.RedactBotToken().filter(record) is True
        assert record.args == ("voice.mp3", "Nicolas")
        assert record.getMessage() == "Delivered voice.mp3 to Nicolas"
