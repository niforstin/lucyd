"""Tests for channels/email_bridge.py — IMAP/SMTP email bridge.

This bridge is named for what it is rather than for its channel because a
module under ``channels/`` is imported by its bare stem: a bridge started as a
script puts that directory first on ``sys.path``, and an ``email.py`` there
answers every ``import email`` in the process — the bridge's own, and the one
``urllib.request`` makes, which is how the Telegram bridge inherited the same
crash. ``test_no_channel_module_shadows_a_stdlib_module`` keeps it so.
"""

from __future__ import annotations

import asyncio
import base64
import imaplib
import logging
import smtplib
import sys
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email import encoders
from email.parser import BytesParser
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

import channels.email_bridge as email_mod

_CHANNELS = Path(__file__).resolve().parent.parent / "channels"


# ─── The package's own names ─────────────────────────────────────


def test_no_channel_module_shadows_a_stdlib_module() -> None:
    """A bridge runs as a script, so its directory is first on ``sys.path`` and
    a module here takes the name over from the stdlib for the whole process —
    every import of it, in the bridge and in every library the bridge loads."""
    shadowing = sorted(
        path.name
        for path in _CHANNELS.glob("*.py")
        if path.stem in sys.stdlib_module_names
    )
    assert shadowing == []


# ─── Helpers ──────────────────────────────────────────────────────


def _build_plain_email(
    from_addr: str = "sender@example.com",
    subject: str = "Test Subject",
    body: str = "Hello world",
) -> bytes:
    """Build a simple text/plain email and return raw bytes."""
    msg = MIMEText(body, "plain", "utf-8")
    msg["From"] = from_addr
    msg["To"] = "me@example.com"
    msg["Subject"] = subject
    return msg.as_bytes()


def _build_multipart_email(
    from_addr: str = "sender@example.com",
    subject: str = "Multipart Subject",
    text_body: str = "Plain text body",
    html_body: str = "<p>HTML body</p>",
) -> bytes:
    """Build a multipart/alternative email and return raw bytes."""
    msg = MIMEMultipart("alternative")
    msg["From"] = from_addr
    msg["To"] = "me@example.com"
    msg["Subject"] = subject
    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))
    return msg.as_bytes()


def _build_email_with_attachment(
    from_addr: str = "sender@example.com",
    subject: str = "With Attachment",
    text_body: str = "See attached",
    att_filename: str = "test.pdf",
    att_content_type: str = "application/pdf",
    att_data: bytes = b"%PDF-fake-content",
) -> bytes:
    """Build a multipart/mixed email with a text body and one attachment."""
    msg = MIMEMultipart("mixed")
    msg["From"] = from_addr
    msg["To"] = "me@example.com"
    msg["Subject"] = subject
    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    maintype, _, subtype = att_content_type.partition("/")
    part = MIMEBase(maintype, subtype or "octet-stream")
    part.set_payload(att_data)
    encoders.encode_base64(part)
    part.add_header("Content-Disposition", "attachment", filename=att_filename)
    msg.attach(part)
    return msg.as_bytes()


def _header_only(raw: bytes, field: str = "From") -> bytes:
    """What ``BODY.PEEK[HEADER.FIELDS (<field>)]`` returns: the field, then a blank line."""
    value = BytesParser().parsebytes(raw).get(field, "")
    return f"{field}: {value}\r\n\r\n".encode()


def _fetch_lines(seq: int, uid: str, item: str, payload: bytes) -> list[Any]:
    """The untagged lines imaplib builds for a one-message ``UID FETCH``.

    Verified against a loopback IMAP server: the literal arrives as a
    ``(prefix, payload)`` tuple and the closing paren as bare bytes, and the
    prefix opens with the *sequence* number — the UID is inside it, because
    RFC 3501 §6.4.8 adds ``UID`` to every UID FETCH response.
    """
    body_item = item.removeprefix("(BODY.PEEK").removesuffix(")")
    prefix = f"{seq} (UID {uid} BODY{body_item} {{{len(payload)}}}".encode()
    return [(prefix, payload), b")"]


def _mock_imap(
    search_uids: bytes = b"1 2",
    messages: dict[str, bytes] | None = None,
    seq_of: dict[str, int] | None = None,
    store_error: Exception | None = None,
) -> MagicMock:
    """A mock IMAP4_SSL that answers both the UID commands and the sequence ones.

    It speaks both dialects on purpose: a test can then assert *which* commands
    the bridge chose (UID vs sequence, ``BODY.PEEK[]`` vs ``RFC822``) instead of
    only observing that some code path produced a message.
    """
    if messages is None:
        raw = _build_plain_email()
        messages = {"1": raw, "2": raw}
    seqs = seq_of or {}

    def _payload(uid: str, item: str) -> bytes | None:
        raw = messages.get(uid)
        if raw is None:
            return None
        return _header_only(raw) if "HEADER.FIELDS" in item else raw

    def _uid(command: str, *args: str) -> tuple[str, list[Any]]:
        if command == "SEARCH":
            return ("OK", [search_uids])
        if command == "STORE":
            if store_error is not None:
                raise store_error
            return ("OK", [f"1 (UID {args[0]} FLAGS (\\Seen))".encode()])
        if command == "FETCH":
            uid, item = args[0], args[1]
            payload = _payload(uid, item)
            if payload is None:
                return ("OK", [None])
            return ("OK", _fetch_lines(seqs.get(uid, 1), uid, item, payload))
        raise AssertionError(f"unexpected UID command: {command}")

    def _fetch(uid: Any, item: str) -> tuple[str, list[Any]]:
        key = uid.decode() if isinstance(uid, bytes) else str(uid)
        payload = _payload(key, item)
        if payload is None:
            return ("OK", [(None,)])
        return ("OK", [(b"1 (RFC822 {%d}" % len(payload), payload), b")"])

    imap = MagicMock(spec=imaplib.IMAP4_SSL)
    imap.uid.side_effect = _uid
    imap.search.return_value = ("OK", [search_uids])
    imap.fetch.side_effect = _fetch
    imap.store.return_value = ("OK", [])
    imap.close.return_value = None
    imap.logout.return_value = None
    return imap


def _fetch_items(imap: MagicMock) -> list[str]:
    """Every body item the bridge asked for, in order, from either dialect."""
    items = [c.args[1] for c in imap.fetch.call_args_list]
    items += [c.args[2] for c in imap.uid.call_args_list if c.args[0] == "FETCH"]
    return items


def _seen_uids(imap: MagicMock) -> list[str]:
    """Every UID the bridge flagged ``\\Seen``, from either dialect."""
    seen = [str(c.args[0]) for c in imap.store.call_args_list]
    seen += [c.args[1] for c in imap.uid.call_args_list if c.args[0] == "STORE"]
    return seen


# ─── Fixture: save/restore module globals ────────────────────────

_GLOBALS = (
    "URL",
    "HTTP_TOKEN_ENV",
    "IMAP_HOST",
    "SMTP_HOST",
    "USER",
    "PASSWORD",
    "USER_ENV",
    "PASSWORD_ENV",
    "FOLDER",
    "POLL_INTERVAL",
    "FROM_ADDR",
    "IMAP_PORT",
    "SMTP_PORT",
    "SECURITY",
    "ALLOWED_SENDERS",
    "ALLOW_ALL",
    "USER_ADDRESS",
)


@pytest.fixture(autouse=True)
def _restore_globals() -> Any:
    """Save and restore email module globals around every test."""
    saved = {name: getattr(email_mod, name) for name in _GLOBALS}
    yield
    for name, value in saved.items():
        setattr(email_mod, name, value)


# ─── 1. Config loading ───────────────────────────────────────────


class TestLoadConfig:
    def test_load_config_reads_email_section(
        self, tmp_path: Any, monkeypatch: Any
    ) -> None:
        """load_config() reads [email] section from lucyd.toml via LUCYD_CONFIG."""
        toml = tmp_path / "lucyd.toml"
        toml.write_text(
            "[email]\n"
            'imap_host = "imap.test.com"\n'
            'smtp_host = "smtp.test.com"\n'
            'folder = "Archive"\n'
            "poll_interval = 30\n"
            'from_address = "bot@test.com"\n'
            'user_env = "MY_USER"\n'
            'password_env = "MY_PASS"\n'
            'allowed_senders = ["you@example.com"]\n'
        )
        monkeypatch.setenv("LUCYD_CONFIG", str(toml))
        monkeypatch.setenv("MY_USER", "alice")
        monkeypatch.setenv("MY_PASS", "secret")

        email_mod.load_config()

        assert email_mod.IMAP_HOST == "imap.test.com"
        assert email_mod.SMTP_HOST == "smtp.test.com"
        assert email_mod.FOLDER == "Archive"
        assert email_mod.POLL_INTERVAL == 30
        assert email_mod.FROM_ADDR == "bot@test.com"
        assert email_mod.USER == "alice"
        assert email_mod.PASSWORD == "secret"

    def test_load_config_from_address_overrides(
        self,
        tmp_path: Any,
        monkeypatch: Any,
    ) -> None:
        """from_address in TOML overrides the USER-based FROM_ADDR."""
        toml = tmp_path / "lucyd.toml"
        toml.write_text(
            "[email]\n"
            'imap_host = "imap.test.com"\n'
            'smtp_host = "smtp.test.com"\n'
            'from_address = "noreply@example.com"\n'
            'allowed_senders = ["you@example.com"]\n'
        )
        monkeypatch.setenv("LUCYD_CONFIG", str(toml))
        email_mod.load_config()
        assert email_mod.FROM_ADDR == "noreply@example.com"

    def test_load_config_poll_interval_read(
        self,
        tmp_path: Any,
        monkeypatch: Any,
    ) -> None:
        """poll_interval in TOML is read correctly."""
        toml = tmp_path / "lucyd.toml"
        toml.write_text(
            "[email]\n"
            'imap_host = "x"\n'
            'smtp_host = "x"\n'
            "poll_interval = 120\n"
            'allowed_senders = ["you@example.com"]\n'
        )
        monkeypatch.setenv("LUCYD_CONFIG", str(toml))
        email_mod.load_config()
        assert email_mod.POLL_INTERVAL == 120

    def test_load_config_starttls_and_ports(
        self,
        tmp_path: Any,
        monkeypatch: Any,
    ) -> None:
        """load_config() reads imap_port, smtp_port, and security from TOML."""
        toml = tmp_path / "lucyd.toml"
        toml.write_text(
            "[email]\n"
            'imap_host = "imap.test.com"\n'
            'smtp_host = "smtp.test.com"\n'
            "imap_port = 1143\n"
            "smtp_port = 1025\n"
            'security = "starttls"\n'
            'allowed_senders = ["you@example.com"]\n'
        )
        monkeypatch.setenv("LUCYD_CONFIG", str(toml))
        email_mod.load_config()
        assert email_mod.IMAP_PORT == 1143
        assert email_mod.SMTP_PORT == 1025
        assert email_mod.SECURITY == "starttls"

    def test_load_config_allowed_senders_lowercased(
        self,
        tmp_path: Any,
        monkeypatch: Any,
    ) -> None:
        """load_config() reads allowed_senders from TOML and lowercases them."""
        toml = tmp_path / "lucyd.toml"
        toml.write_text(
            "[email]\n"
            'imap_host = "imap.test.com"\n'
            'smtp_host = "smtp.test.com"\n'
            'allowed_senders = ["Alice@Example.COM", "bob@test.com"]\n'
        )
        monkeypatch.setenv("LUCYD_CONFIG", str(toml))
        email_mod.load_config()
        assert email_mod.ALLOWED_SENDERS == ["alice@example.com", "bob@test.com"]

    def test_empty_allowed_senders_without_allow_all_refuses_to_start(
        self,
        tmp_path: Any,
        monkeypatch: Any,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        toml = tmp_path / "lucyd.toml"
        toml.write_text('[email]\nimap_host = "x"\nsmtp_host = "x"\n')
        monkeypatch.setenv("LUCYD_CONFIG", str(toml))

        with (
            caplog.at_level(logging.ERROR, logger="bridge.email"),
            pytest.raises(SystemExit) as exc,
        ):
            email_mod.load_config()

        assert exc.value.code not in (0, None)
        errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
        assert len(errors) == 1
        assert "allowed_senders = [" in errors[0]
        assert "allow_all = true" in errors[0]

    def test_allow_all_with_empty_list_starts_and_warns(
        self,
        tmp_path: Any,
        monkeypatch: Any,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        toml = tmp_path / "lucyd.toml"
        toml.write_text('[email]\nimap_host = "x"\nsmtp_host = "x"\nallow_all = true\n')
        monkeypatch.setenv("LUCYD_CONFIG", str(toml))

        with caplog.at_level(logging.WARNING, logger="bridge.email"):
            email_mod.load_config()

        assert email_mod.ALLOW_ALL is True
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any("every sender" in w for w in warnings)

    def test_allowed_senders_win_over_allow_all_with_warning(
        self,
        tmp_path: Any,
        monkeypatch: Any,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        toml = tmp_path / "lucyd.toml"
        toml.write_text(
            '[email]\nimap_host = "x"\nsmtp_host = "x"\n'
            'allowed_senders = ["you@example.com"]\nallow_all = true\n'
        )
        monkeypatch.setenv("LUCYD_CONFIG", str(toml))

        with caplog.at_level(logging.WARNING, logger="bridge.email"):
            email_mod.load_config()

        assert email_mod.ALLOWED_SENDERS == ["you@example.com"]
        assert email_mod.ALLOW_ALL is False
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any("allow_all is ignored" in w for w in warnings)

    def test_allowed_senders_warns_that_from_header_is_unauthenticated(
        self,
        tmp_path: Any,
        monkeypatch: Any,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        toml = tmp_path / "lucyd.toml"
        toml.write_text(
            '[email]\nimap_host = "x"\nsmtp_host = "x"\nallowed_senders = ["you@example.com"]\n'
        )
        monkeypatch.setenv("LUCYD_CONFIG", str(toml))

        with caplog.at_level(logging.WARNING, logger="bridge.email"):
            email_mod.load_config()

        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any("From:" in w and "not authenticate" in w for w in warnings)

    def test_exits_when_lucyd_config_not_set(self, monkeypatch: Any) -> None:
        """load_config() exits when LUCYD_CONFIG is not set."""
        monkeypatch.delenv("LUCYD_CONFIG", raising=False)
        with pytest.raises(SystemExit):
            email_mod.load_config()

    def test_exits_when_config_file_missing(self, monkeypatch: Any) -> None:
        """load_config() exits when LUCYD_CONFIG points to a non-existent file."""
        monkeypatch.setenv("LUCYD_CONFIG", "/nonexistent/lucyd.toml")
        with pytest.raises(SystemExit):
            email_mod.load_config()

    def test_exits_when_no_email_section(self, tmp_path: Any, monkeypatch: Any) -> None:
        """load_config() exits when lucyd.toml has no [email] section."""
        toml = tmp_path / "lucyd.toml"
        toml.write_text('[agent]\nname = "Test"\n')
        monkeypatch.setenv("LUCYD_CONFIG", str(toml))
        with pytest.raises(SystemExit):
            email_mod.load_config()


_CONFIGURED_PORT = 8123
_CONFIGURED_TOKEN_ENV = "MY_TOKEN"
_CONFIGURED_TOKEN = "configured-bearer"
_CONVENTIONAL_TOKEN = "lucyd-http-token-value"


class TestHttpSectionDrivesTheDaemonCalls:
    """`[http] port` and `token_env` are the daemon's own settings, so the bridge
    beside it has to read the same two: a bridge pinned to 8100 and to
    `LUCYD_HTTP_TOKEN` is unreachable and unauthorized on any deployment that
    moves either."""

    def _load(self, tmp_path: Any, monkeypatch: Any) -> None:
        toml = tmp_path / "lucyd.toml"
        toml.write_text(
            f"[http]\n"
            f"port = {_CONFIGURED_PORT}\n"
            f'token_env = "{_CONFIGURED_TOKEN_ENV}"\n'
            f"\n[email]\n"
            f'imap_host = "imap.test.com"\n'
            f'smtp_host = "smtp.test.com"\n'
            f'user_env = "MY_USER"\n'
            f'password_env = "MY_PASS"\n'
            f'allowed_senders = ["you@example.com"]\n'
        )
        monkeypatch.setenv("LUCYD_CONFIG", str(toml))
        monkeypatch.setenv("MY_USER", "alice")
        monkeypatch.setenv("MY_PASS", "secret")
        monkeypatch.setenv(_CONFIGURED_TOKEN_ENV, _CONFIGURED_TOKEN)
        monkeypatch.setenv("LUCYD_HTTP_TOKEN", _CONVENTIONAL_TOKEN)
        email_mod.load_config()

    async def test_inbound_post_reaches_the_configured_port_with_the_configured_bearer(
        self,
        tmp_path: Any,
        monkeypatch: Any,
    ) -> None:
        self._load(tmp_path, monkeypatch)
        mock_client = AsyncMock()
        mock_client.post.return_value = MagicMock(
            status_code=200,
            json=MagicMock(return_value={"reply": "hi"}),
        )
        fetched = [
            {"uid": "1", "from": "you@example.com", "subject": "Hi", "body": "hello"}
        ]

        with (
            patch.object(email_mod, "fetch_and_mark", side_effect=[fetched, []]),
            patch.object(email_mod, "send_reply"),
            patch("channels.email_bridge.httpx.AsyncClient") as mock_ac,
            patch(
                "channels.email_bridge.asyncio.sleep",
                side_effect=[None, asyncio.CancelledError()],
            ),
            patch("channels.email_bridge.asyncio.get_event_loop") as mock_loop,
        ):
            mock_ac.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_ac.return_value.__aexit__ = AsyncMock(return_value=False)

            async def _run_in_executor(_pool: Any, fn: Any, *args: Any) -> Any:
                return fn(*args)

            mock_loop.return_value.run_in_executor = AsyncMock(
                side_effect=_run_in_executor
            )

            with pytest.raises(asyncio.CancelledError):
                await email_mod.poll_loop()

        assert mock_client.post.call_args.args[0] == (
            f"http://127.0.0.1:{_CONFIGURED_PORT}/api/v1/inbound/email"
        )
        assert mock_ac.call_args.kwargs["headers"] == {
            "Authorization": f"Bearer {_CONFIGURED_TOKEN}",
        }

    async def test_send_listener_takes_the_configured_token_and_refuses_the_conventional_one(
        self,
        tmp_path: Any,
        monkeypatch: Any,
    ) -> None:
        """The daemon sends the value of whatever `[http] token_env` names, so a
        listener that expects `LUCYD_HTTP_TOKEN` 401s every proactive delivery."""
        aiohttp = pytest.importorskip("aiohttp")
        from bridge_client import BRIDGE_LIMITS

        self._load(tmp_path, monkeypatch)
        monkeypatch.setitem(
            BRIDGE_LIMITS, "email", {**BRIDGE_LIMITS["email"], "port": 0}
        )

        with patch.object(email_mod, "send_reply"):
            runner = await email_mod._start_outbound_server()
            host, port = runner.addresses[0][:2]

            async def _post(bearer: str) -> int:
                async with (
                    aiohttp.ClientSession() as session,
                    session.post(
                        f"http://{host}:{port}/send",
                        json={"text": "hi"},
                        headers={"Authorization": f"Bearer {bearer}"},
                    ) as resp,
                ):
                    return resp.status

            try:
                assert await _post(_CONFIGURED_TOKEN) == 200
                assert await _post(_CONVENTIONAL_TOKEN) == 401
            finally:
                await runner.cleanup()


# ─── 2. IMAP fetch and mark ──────────────────────────────────────


class TestFetchAndMark:
    """The allow-list lives in fetch_and_mark, so these tests open it first."""

    @pytest.fixture(autouse=True)
    def _accept_every_sender(self) -> None:
        email_mod.ALLOW_ALL = True
        email_mod.ALLOWED_SENDERS = []

    def test_fetches_unread_emails(self) -> None:
        """fetch_and_mark() returns a list of dicts with uid/from/subject/body."""
        imap = _mock_imap(
            search_uids=b"10",
            messages={"10": _build_plain_email(body="Hi there")},
        )
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])

        assert len(result) == 1
        assert result[0]["uid"] == "10"
        assert result[0]["from"] == "sender@example.com"
        assert result[0]["subject"] == "Test Subject"
        assert result[0]["body"] == "Hi there"

    def test_marks_previously_processed_uids_as_read(self) -> None:
        """Previously processed UIDs are flagged \\Seen, by UID STORE."""
        imap = _mock_imap(search_uids=b"")
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            email_mod.fetch_and_mark(["5", "6"])

        imap.uid.assert_any_call("STORE", "5", "+FLAGS", "\\Seen")
        imap.uid.assert_any_call("STORE", "6", "+FLAGS", "\\Seen")
        imap.store.assert_not_called()

    def test_multipart_email_extracts_text_plain_body(self) -> None:
        """For multipart emails, fetch_and_mark extracts text/plain."""
        raw = _build_multipart_email(text_body="Plain content")
        imap = _mock_imap(search_uids=b"7", messages={"7": raw})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])

        assert result[0]["body"] == "Plain content"

    def test_html_only_multipart_returns_empty_body(self) -> None:
        """Multipart email with no text/plain part returns empty body."""
        msg = MIMEMultipart("alternative")
        msg["From"] = "sender@example.com"
        msg["To"] = "me@example.com"
        msg["Subject"] = "HTML Only"
        msg.attach(MIMEText("<p>Only HTML</p>", "html", "utf-8"))
        raw = msg.as_bytes()
        imap = _mock_imap(search_uids=b"20", messages={"20": raw})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])
        assert result[0]["body"] == ""

    def test_multipart_mixed_finds_text_plain_among_attachments(self) -> None:
        """multipart/mixed with text/plain + binary attachment extracts text."""
        from email.mime.base import MIMEBase
        from email import encoders

        msg = MIMEMultipart("mixed")
        msg["From"] = "sender@example.com"
        msg["To"] = "me@example.com"
        msg["Subject"] = "With Attachment"
        msg.attach(MIMEText("Body text here", "plain", "utf-8"))
        att = MIMEBase("application", "octet-stream")
        att.set_payload(b"\x00\x01\x02")
        encoders.encode_base64(att)
        att.add_header("Content-Disposition", "attachment", filename="data.bin")
        msg.attach(att)
        raw = msg.as_bytes()
        imap = _mock_imap(search_uids=b"21", messages={"21": raw})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])
        assert result[0]["body"] == "Body text here"

    def test_extracts_attachments_from_multipart_email(self) -> None:
        """fetch_and_mark() extracts MIME attachments as base64-encoded dicts."""
        raw = _build_email_with_attachment(
            text_body="Check this",
            att_filename="report.pdf",
            att_data=b"fake-pdf-bytes",
        )
        imap = _mock_imap(search_uids=b"30", messages={"30": raw})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])

        assert len(result) == 1
        assert result[0]["body"] == "Check this"
        atts = result[0]["attachments"]
        assert len(atts) == 1
        assert atts[0]["filename"] == "report.pdf"
        assert atts[0]["content_type"] == "application/pdf"
        assert base64.b64decode(atts[0]["data"]) == b"fake-pdf-bytes"

    def test_plain_email_has_empty_attachments_list(self) -> None:
        """Non-multipart emails have an empty attachments list."""
        raw = _build_plain_email(body="No attachments here")
        imap = _mock_imap(search_uids=b"31", messages={"31": raw})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])

        assert result[0]["attachments"] == []

    def test_text_body_parts_not_extracted_as_attachments(self) -> None:
        """text/plain and text/html body parts are not treated as attachments."""
        raw = _build_multipart_email(
            text_body="Plain text",
            html_body="<p>HTML</p>",
        )
        imap = _mock_imap(search_uids=b"32", messages={"32": raw})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])

        assert result[0]["attachments"] == []

    def test_non_utf8_body_decoded_with_replacement(self) -> None:
        """Non-UTF8 bytes in body are decoded with errors='replace'."""
        # Build raw email with Latin-1 encoded body but claim UTF-8
        raw_body = "Caf\xe9 na\xefve".encode("latin-1")
        # Hand-craft a minimal RFC822 message with raw bytes
        raw = (
            b"From: sender@example.com\r\n"
            b"To: me@example.com\r\n"
            b"Subject: Encoding Test\r\n"
            b"Content-Type: text/plain; charset=utf-8\r\n"
            b"Content-Transfer-Encoding: 8bit\r\n"
            b"\r\n"
        ) + raw_body
        imap = _mock_imap(search_uids=b"22", messages={"22": raw})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])
        # Should not crash; replacement chars appear for invalid UTF-8 bytes
        assert len(result) == 1
        assert "\ufffd" in result[0]["body"] or "Caf" in result[0]["body"]

    def test_non_multipart_email_extracts_body(self) -> None:
        """Non-multipart emails have their body extracted directly."""
        raw = _build_plain_email(body="Simple body")
        imap = _mock_imap(search_uids=b"8", messages={"8": raw})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])

        assert result[0]["body"] == "Simple body"

    def test_empty_body_is_returned(self) -> None:
        """An email with empty body is returned (poll_loop decides to skip)."""
        raw = _build_plain_email(body="")
        imap = _mock_imap(search_uids=b"9", messages={"9": raw})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])

        assert len(result) == 1
        assert result[0]["body"] == ""

    def test_imap_error_returns_empty_list(self) -> None:
        """IMAP connection error returns an empty list."""
        with patch.object(
            email_mod,
            "_imap_connect",
            side_effect=imaplib.IMAP4.error("connection refused"),
        ):
            result = email_mod.fetch_and_mark([])

        assert result == []

    def test_empty_fetch_result_is_skipped(self) -> None:
        """Emails with empty msg_data from IMAP fetch are skipped."""
        imap = _mock_imap(search_uids=b"1", messages={})  # no data for this UID
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])
        assert result == []

    def test_imap_connect_starttls_mode(self) -> None:
        """_imap_connect() uses IMAP4 + starttls() when SECURITY is 'starttls'."""
        email_mod.IMAP_HOST = "127.0.0.1"
        email_mod.IMAP_PORT = 1143
        email_mod.SECURITY = "starttls"
        email_mod.USER = "user"
        email_mod.PASSWORD = "pass"
        email_mod.FOLDER = "INBOX"

        mock_imap = MagicMock(spec=imaplib.IMAP4)
        with patch(
            "channels.email_bridge.imaplib.IMAP4", return_value=mock_imap
        ) as mock_cls:
            result = email_mod._imap_connect()

        mock_cls.assert_called_once_with("127.0.0.1", 1143)
        mock_imap.starttls.assert_called_once()
        mock_imap.login.assert_called_once_with("user", "pass")
        mock_imap.select.assert_called_once_with("INBOX")
        assert result is mock_imap

    def test_imap_connect_ssl_mode(self) -> None:
        """_imap_connect() uses IMAP4_SSL when SECURITY is 'ssl' (default)."""
        email_mod.IMAP_HOST = "imap.example.com"
        email_mod.IMAP_PORT = 0
        email_mod.SECURITY = "ssl"
        email_mod.USER = "user"
        email_mod.PASSWORD = "pass"
        email_mod.FOLDER = "INBOX"

        mock_imap = MagicMock(spec=imaplib.IMAP4_SSL)
        with patch(
            "channels.email_bridge.imaplib.IMAP4_SSL", return_value=mock_imap
        ) as mock_cls:
            result = email_mod._imap_connect()

        mock_cls.assert_called_once_with("imap.example.com")
        mock_imap.login.assert_called_once_with("user", "pass")
        assert result is mock_imap

    def test_failed_mark_as_read_logs_warning_but_continues(self) -> None:
        """If marking a UID as read fails, processing continues."""
        raw = _build_plain_email(body="After mark error")
        imap = _mock_imap(
            search_uids=b"11",
            messages={"11": raw},
            store_error=imaplib.IMAP4.error("store failed"),
        )
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark(["99"])

        # Despite the store error, new messages are still fetched
        assert len(result) == 1
        assert result[0]["body"] == "After mark error"


# ─── 2b. IMAP command choice ─────────────────────────────────────


class TestImapCommandChoice:
    """Which IMAP commands fetch_and_mark issues, and in which order."""

    @pytest.fixture(autouse=True)
    def _accept_every_sender(self) -> None:
        email_mod.ALLOW_ALL = True
        email_mod.ALLOWED_SENDERS = []

    def test_body_is_fetched_with_body_peek_so_the_server_sets_no_flag(self) -> None:
        """Every body item is a BODY.PEEK; RFC 3501 §6.4.5 exempts it from setting \\Seen.

        A plain ``FETCH (RFC822)`` flags the message read at fetch time, which
        makes the "leave it unmarked and retry next poll" path unreachable.
        """
        imap = _mock_imap(search_uids=b"40", messages={"40": _build_plain_email()})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])

        assert len(result) == 1
        items = _fetch_items(imap)
        assert items, "no body item was fetched at all"
        assert all("BODY.PEEK[" in item for item in items), items
        assert not any("RFC822" in item for item in items), items
        assert _seen_uids(imap) == [], "a fetched message must not be flagged yet"

    def test_search_fetch_and_store_all_address_messages_by_uid(self) -> None:
        """No sequence-number command is used: they are renumbered by an EXPUNGE.

        RFC 3501 §2.3.1.1 — a sequence number means something only inside the
        session that learned it, and this bridge reconnects every poll.
        """
        imap = _mock_imap(search_uids=b"41", messages={"41": _build_plain_email()})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            email_mod.fetch_and_mark(["9"])

        imap.search.assert_not_called()
        imap.fetch.assert_not_called()
        imap.store.assert_not_called()
        commands = [c.args[0] for c in imap.uid.call_args_list]
        assert commands[0] == "STORE"  # the batch handed back last poll
        assert "SEARCH" in commands
        assert "FETCH" in commands

    def test_the_uid_returned_is_the_one_searched_not_the_sequence_number(self) -> None:
        """The response prefix opens with the sequence number, so it is never parsed.

        The stub answers UID 205 as sequence 7 — the shape a real server sends
        (``* 7 FETCH (UID 205 BODY[] {n}``) — and the body must come out of the
        literal, not out of that prefix.
        """
        raw = _build_plain_email(subject="Real subject", body="Real body")
        imap = _mock_imap(search_uids=b"205", messages={"205": raw}, seq_of={"205": 7})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])

        assert result[0]["uid"] == "205"
        assert result[0]["subject"] == "Real subject"
        assert result[0]["body"] == "Real body"

    def test_the_from_header_is_fetched_before_the_body(self) -> None:
        """The allow-list decides on a header fetch, then the body follows."""
        email_mod.ALLOW_ALL = False
        email_mod.ALLOWED_SENDERS = ["sender@example.com"]
        imap = _mock_imap(search_uids=b"42", messages={"42": _build_plain_email()})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])

        assert len(result) == 1
        assert _fetch_items(imap) == [
            "(BODY.PEEK[HEADER.FIELDS (FROM)])",
            "(BODY.PEEK[])",
        ]

    def test_an_unlisted_sender_costs_no_body_fetch(self) -> None:
        """Mail the allow-list rejects is never downloaded, and is flagged read."""
        raw = _build_email_with_attachment(
            from_addr="stranger@evil.com",
            att_data=b"x" * 4096,
        )
        email_mod.ALLOW_ALL = False
        email_mod.ALLOWED_SENDERS = ["trusted@example.com"]
        imap = _mock_imap(search_uids=b"43", messages={"43": raw})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])

        assert result == []
        assert _fetch_items(imap) == ["(BODY.PEEK[HEADER.FIELDS (FROM)])"]
        assert _seen_uids(imap) == ["43"]

    def test_allow_all_takes_an_unlisted_sender_in(self) -> None:
        """With allow_all the filter passes everyone, and the body is fetched."""
        email_mod.ALLOW_ALL = True
        email_mod.ALLOWED_SENDERS = []
        raw = _build_plain_email(from_addr="stranger@evil.com", body="hello")
        imap = _mock_imap(search_uids=b"44", messages={"44": raw})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])

        assert [m["from"] for m in result] == ["stranger@evil.com"]
        assert "(BODY.PEEK[])" in _fetch_items(imap)

    def test_an_empty_allow_list_without_allow_all_drops_every_sender(self) -> None:
        email_mod.ALLOW_ALL = False
        email_mod.ALLOWED_SENDERS = []
        imap = _mock_imap(search_uids=b"45", messages={"45": _build_plain_email()})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            assert email_mod.fetch_and_mark([]) == []
        assert _seen_uids(imap) == ["45"]

    def test_a_non_numeric_search_token_is_not_sent_back_as_an_argument(self) -> None:
        """RFC 3501 §7.2.5 makes every SEARCH item an nz-number; anything else is junk."""
        raw = _build_plain_email()
        imap = _mock_imap(search_uids=b"junk 46", messages={"46": raw})
        with patch.object(email_mod, "_imap_connect", return_value=imap):
            result = email_mod.fetch_and_mark([])

        assert [m["uid"] for m in result] == ["46"]
        fetched_uids = [
            c.args[1] for c in imap.uid.call_args_list if c.args[0] == "FETCH"
        ]
        assert "junk" not in fetched_uids


# ─── 3. SMTP send ────────────────────────────────────────────────


class TestSendReply:
    def test_sends_email_via_smtp_ssl(self) -> None:
        """send_reply() sends via SMTP_SSL with correct headers."""
        email_mod.FROM_ADDR = "bot@example.com"
        email_mod.USER = "bot@example.com"
        email_mod.PASSWORD = "pass"
        email_mod.SMTP_HOST = "smtp.example.com"

        mock_smtp = MagicMock(spec=smtplib.SMTP_SSL)
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)

        with patch("channels.email_bridge.smtplib.SMTP_SSL", return_value=mock_smtp):
            email_mod.send_reply("user@example.com", "Re: Hello", "Reply body")

        mock_smtp.login.assert_called_once_with("bot@example.com", "pass")
        mock_smtp.send_message.assert_called_once()
        sent_msg = mock_smtp.send_message.call_args[0][0]
        assert sent_msg["From"] == "bot@example.com"
        assert sent_msg["To"] == "user@example.com"
        assert sent_msg["Subject"] == "Re: Hello"

    def test_sends_email_via_smtp_starttls(self) -> None:
        """send_reply() uses SMTP + starttls() when SECURITY is 'starttls'."""
        email_mod.FROM_ADDR = "bot@example.com"
        email_mod.USER = "bot@example.com"
        email_mod.PASSWORD = "pass"
        email_mod.SMTP_HOST = "127.0.0.1"
        email_mod.SMTP_PORT = 1025
        email_mod.SECURITY = "starttls"

        mock_smtp = MagicMock(spec=smtplib.SMTP)
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)

        with patch(
            "channels.email_bridge.smtplib.SMTP", return_value=mock_smtp
        ) as mock_cls:
            email_mod.send_reply("user@example.com", "Re: Hello", "Reply body")

        mock_cls.assert_called_once_with("127.0.0.1", 1025)
        mock_smtp.starttls.assert_called_once()
        mock_smtp.login.assert_called_once_with("bot@example.com", "pass")
        mock_smtp.send_message.assert_called_once()

    def test_sends_reply_with_attachments_as_multipart(self) -> None:
        """send_reply() builds multipart/mixed when attachments are provided."""
        email_mod.FROM_ADDR = "bot@example.com"
        email_mod.USER = "bot@example.com"
        email_mod.PASSWORD = "pass"
        email_mod.SMTP_HOST = "smtp.example.com"
        email_mod.SECURITY = "ssl"

        mock_smtp = MagicMock(spec=smtplib.SMTP_SSL)
        mock_smtp.__enter__ = MagicMock(return_value=mock_smtp)
        mock_smtp.__exit__ = MagicMock(return_value=False)

        attachments = [
            {
                "content_type": "application/pdf",
                "data": base64.b64encode(b"pdf-bytes").decode(),
                "filename": "report.pdf",
            }
        ]

        with patch("channels.email_bridge.smtplib.SMTP_SSL", return_value=mock_smtp):
            email_mod.send_reply(
                "user@example.com", "Re: Report", "Here you go", attachments
            )

        mock_smtp.send_message.assert_called_once()
        sent_msg = mock_smtp.send_message.call_args[0][0]
        assert sent_msg.get_content_type() == "multipart/mixed"
        parts = list(sent_msg.walk())
        # multipart/mixed container, text/plain body, application/pdf attachment
        content_types = [p.get_content_type() for p in parts]
        assert "text/plain" in content_types
        assert "application/pdf" in content_types

    def test_smtp_error_is_logged_and_reraised(self) -> None:
        """SMTP errors are logged and re-raised so callers can handle them."""
        email_mod.SMTP_HOST = "smtp.example.com"
        email_mod.USER = "bot@example.com"
        email_mod.PASSWORD = "pass"
        email_mod.FROM_ADDR = "bot@example.com"

        with patch(
            "channels.email_bridge.smtplib.SMTP_SSL",
            side_effect=smtplib.SMTPException("connection failed"),
        ):
            with pytest.raises(smtplib.SMTPException, match="connection failed"):
                email_mod.send_reply("user@example.com", "Re: Hi", "Body")


# ─── 4. Poll loop ────────────────────────────────────────────────


class TestPollLoop:
    """Tests for poll_loop — one iteration, then break via CancelledError."""

    def _setup_globals(self) -> None:
        email_mod.URL = "http://test-daemon:8100"
        email_mod.USER = "bot@example.com"
        email_mod.IMAP_HOST = "imap.example.com"
        email_mod.SMTP_HOST = "smtp.example.com"
        email_mod.PASSWORD = "pass"
        email_mod.POLL_INTERVAL = 10
        email_mod.FROM_ADDR = "bot@example.com"
        email_mod.ALLOWED_SENDERS = ["sender@example.com", "a@b.com"]

    async def _poll_once(
        self,
        fetched: list[dict[str, Any]],
        status_code: int = 200,
    ) -> tuple[AsyncMock, MagicMock, MagicMock]:
        """Run poll_loop for one fetch, then cancel it in the second sleep.

        Returns the daemon client, the ``send_reply`` mock and the
        ``fetch_and_mark`` mock (its second call carries the UIDs marked read).
        """
        mock_client = AsyncMock()
        mock_client.post.return_value = MagicMock(
            status_code=status_code,
            json=MagicMock(return_value={"reply": "hi"}),
        )

        with (
            patch.object(
                email_mod, "fetch_and_mark", side_effect=[fetched, []]
            ) as mock_fetch,
            patch.object(email_mod, "send_reply") as mock_send,
            patch("channels.email_bridge.httpx.AsyncClient") as mock_ac,
            patch(
                "channels.email_bridge.asyncio.sleep",
                side_effect=[None, asyncio.CancelledError()],
            ),
            patch("channels.email_bridge.asyncio.get_event_loop") as mock_loop,
        ):
            mock_ac.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_ac.return_value.__aexit__ = AsyncMock(return_value=False)

            async def _run_in_executor(_pool: Any, fn: Any, *args: Any) -> Any:
                return fn(*args)

            mock_loop.return_value.run_in_executor = AsyncMock(
                side_effect=_run_in_executor
            )

            with pytest.raises(asyncio.CancelledError):
                await email_mod.poll_loop()

        return mock_client, mock_send, mock_fetch

    async def test_non_200_from_the_daemon_leaves_the_mail_unread(self) -> None:
        """A rejected POST never reached the agent, so the UID is not handed back.

        Same shape as the SMTP-failure path: the body fetch is a BODY.PEEK, so a
        UID left out of ``processed_uids`` is still UNSEEN at the next poll.
        """
        self._setup_globals()

        mock_client, mock_send, mock_fetch = await self._poll_once(
            [
                {
                    "uid": "70",
                    "from": "sender@example.com",
                    "subject": "Hi",
                    "body": "q",
                }
            ],
            status_code=503,
        )

        mock_client.post.assert_called_once()
        mock_send.assert_not_called()
        assert mock_fetch.call_args_list[1] == call([])

    async def test_a_202_marks_the_mail_read_and_sends_no_reply(self) -> None:
        """202: the agent has the message and its turn runs on past the daemon's wait;
        the reply follows through the primary bridge's /send. Left unread, the mail
        would be posted again at the next poll and start a second turn."""
        self._setup_globals()

        _client, mock_send, mock_fetch = await self._poll_once(
            [
                {
                    "uid": "72",
                    "from": "sender@example.com",
                    "subject": "Hi",
                    "body": "q",
                }
            ],
            status_code=202,
        )

        mock_send.assert_not_called()
        assert mock_fetch.call_args_list[1] == call(["72"])

    async def test_a_200_hands_the_uid_back_to_be_flagged_read(self) -> None:
        self._setup_globals()

        _client, mock_send, mock_fetch = await self._poll_once(
            [
                {
                    "uid": "71",
                    "from": "sender@example.com",
                    "subject": "Hi",
                    "body": "q",
                }
            ]
        )

        mock_send.assert_called_once()
        assert mock_fetch.call_args_list[1] == call(["71"])

    async def test_normal_flow_fetches_posts_and_replies(self) -> None:
        """Normal flow: fetch email, POST to daemon, send reply via SMTP."""
        self._setup_globals()

        fetched: list[dict[str, Any]] = [
            {
                "uid": "1",
                "from": "sender@example.com",
                "subject": "Hello",
                "body": "Question?",
            }
        ]

        mock_response = MagicMock(status_code=200)
        mock_response.json.return_value = {"reply": "Answer!"}

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        with (
            patch.object(
                email_mod,
                "fetch_and_mark",
                side_effect=[fetched, []],  # second call after sleep raises
            ),
            patch.object(email_mod, "send_reply") as mock_send,
            patch("channels.email_bridge.httpx.AsyncClient") as mock_ac,
            patch(
                "channels.email_bridge.asyncio.sleep",
                side_effect=asyncio.CancelledError,
            ),
            patch(
                "channels.email_bridge.asyncio.get_event_loop",
            ) as mock_loop,
        ):
            mock_ac.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_ac.return_value.__aexit__ = AsyncMock(return_value=False)

            # run_in_executor calls the sync functions directly
            async def _run_in_executor(
                _pool: Any,
                fn: Any,
                *args: Any,
            ) -> Any:
                return fn(*args)

            mock_loop.return_value.run_in_executor = AsyncMock(
                side_effect=_run_in_executor,
            )

            with pytest.raises(asyncio.CancelledError):
                await email_mod.poll_loop()

        mock_client.post.assert_called_once()
        post_kwargs = mock_client.post.call_args
        assert post_kwargs[0][0].endswith("/api/v1/inbound/email")
        assert post_kwargs[1]["json"]["message"] == "Question?"

        mock_send.assert_called_once_with(
            "sender@example.com", "Re: Hello", "Answer!", None
        )

    async def test_empty_body_email_marked_read_without_posting(self) -> None:
        """Emails with empty body are marked as read, but not posted to daemon."""
        self._setup_globals()

        fetched: list[dict[str, Any]] = [
            {
                "uid": "2",
                "from": "sender@example.com",
                "subject": "Empty",
                "body": "",
            }
        ]

        mock_client = AsyncMock()

        # Let two iterations run: first sleep succeeds, second raises
        sleep_effects: list[Any] = [None, asyncio.CancelledError()]

        with (
            patch.object(
                email_mod,
                "fetch_and_mark",
                side_effect=[fetched, []],
            ) as mock_fetch,
            patch.object(email_mod, "send_reply") as mock_send,
            patch("channels.email_bridge.httpx.AsyncClient") as mock_ac,
            patch("channels.email_bridge.asyncio.sleep", side_effect=sleep_effects),
            patch("channels.email_bridge.asyncio.get_event_loop") as mock_loop,
        ):
            mock_ac.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_ac.return_value.__aexit__ = AsyncMock(return_value=False)

            async def _run_in_executor(
                _pool: Any,
                fn: Any,
                *args: Any,
            ) -> Any:
                return fn(*args)

            mock_loop.return_value.run_in_executor = AsyncMock(
                side_effect=_run_in_executor,
            )

            with pytest.raises(asyncio.CancelledError):
                await email_mod.poll_loop()

        mock_client.post.assert_not_called()
        mock_send.assert_not_called()
        # On second iteration, UID b"2" should have been passed as processed
        assert mock_fetch.call_args_list[1] == call(["2"])

    async def test_inbound_attachments_forwarded_to_daemon(self) -> None:
        """Inbound email attachments are included in the POST to daemon."""
        self._setup_globals()

        inbound_att = {
            "content_type": "image/png",
            "data": base64.b64encode(b"png-bytes").decode(),
            "filename": "photo.png",
        }
        fetched: list[dict[str, Any]] = [
            {
                "uid": "60",
                "from": "sender@example.com",
                "subject": "Photo",
                "body": "See attached",
                "attachments": [inbound_att],
            }
        ]

        mock_response = MagicMock(status_code=200)
        mock_response.json.return_value = {"reply": "Got it!", "attachments": []}

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        with (
            patch.object(email_mod, "fetch_and_mark", side_effect=[fetched, []]),
            patch.object(email_mod, "send_reply") as mock_send,
            patch("channels.email_bridge.httpx.AsyncClient") as mock_ac,
            patch(
                "channels.email_bridge.asyncio.sleep",
                side_effect=asyncio.CancelledError,
            ),
            patch("channels.email_bridge.asyncio.get_event_loop") as mock_loop,
        ):
            mock_ac.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_ac.return_value.__aexit__ = AsyncMock(return_value=False)

            async def _run_in_executor(
                _pool: Any,
                fn: Any,
                *args: Any,
            ) -> Any:
                return fn(*args)

            mock_loop.return_value.run_in_executor = AsyncMock(
                side_effect=_run_in_executor,
            )

            with pytest.raises(asyncio.CancelledError):
                await email_mod.poll_loop()

        # Verify attachments were included in POST
        post_kwargs = mock_client.post.call_args
        assert post_kwargs[1]["json"]["attachments"] == [inbound_att]

        # Verify reply was sent (no outbound attachments)
        mock_send.assert_called_once_with(
            "sender@example.com",
            "Re: Photo",
            "Got it!",
            None,
        )

    async def test_outbound_attachments_passed_to_send_reply(self) -> None:
        """Outbound attachments from daemon are passed to send_reply."""
        self._setup_globals()

        fetched: list[dict[str, Any]] = [
            {
                "uid": "61",
                "from": "sender@example.com",
                "subject": "Generate PDF",
                "body": "Make me a report",
                "attachments": [],
            }
        ]

        outbound_att = {
            "content_type": "application/pdf",
            "data": base64.b64encode(b"pdf-content").decode(),
            "filename": "report.pdf",
        }
        mock_response = MagicMock(status_code=200)
        mock_response.json.return_value = {
            "reply": "Here's your report",
            "attachments": [outbound_att],
        }

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        with (
            patch.object(email_mod, "fetch_and_mark", side_effect=[fetched, []]),
            patch.object(email_mod, "send_reply") as mock_send,
            patch("channels.email_bridge.httpx.AsyncClient") as mock_ac,
            patch(
                "channels.email_bridge.asyncio.sleep",
                side_effect=asyncio.CancelledError,
            ),
            patch("channels.email_bridge.asyncio.get_event_loop") as mock_loop,
        ):
            mock_ac.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_ac.return_value.__aexit__ = AsyncMock(return_value=False)

            async def _run_in_executor(
                _pool: Any,
                fn: Any,
                *args: Any,
            ) -> Any:
                return fn(*args)

            mock_loop.return_value.run_in_executor = AsyncMock(
                side_effect=_run_in_executor,
            )

            with pytest.raises(asyncio.CancelledError):
                await email_mod.poll_loop()

        mock_send.assert_called_once_with(
            "sender@example.com",
            "Re: Generate PDF",
            "Here's your report",
            [outbound_att],
        )

    async def test_reply_subject_gets_re_prefix(self) -> None:
        """Reply subject gets 'Re: ' prepended when not already present."""
        self._setup_globals()

        fetched: list[dict[str, Any]] = [
            {
                "uid": "3",
                "from": "a@b.com",
                "subject": "Hello",
                "body": "Hi",
            }
        ]

        mock_response = MagicMock(status_code=200)
        mock_response.json.return_value = {"reply": "World"}

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        with (
            patch.object(email_mod, "fetch_and_mark", side_effect=[fetched, []]),
            patch.object(email_mod, "send_reply") as mock_send,
            patch("channels.email_bridge.httpx.AsyncClient") as mock_ac,
            patch(
                "channels.email_bridge.asyncio.sleep",
                side_effect=asyncio.CancelledError,
            ),
            patch("channels.email_bridge.asyncio.get_event_loop") as mock_loop,
        ):
            mock_ac.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_ac.return_value.__aexit__ = AsyncMock(return_value=False)

            async def _run_in_executor(
                _pool: Any,
                fn: Any,
                *args: Any,
            ) -> Any:
                return fn(*args)

            mock_loop.return_value.run_in_executor = AsyncMock(
                side_effect=_run_in_executor,
            )

            with pytest.raises(asyncio.CancelledError):
                await email_mod.poll_loop()

        assert mock_send.call_args[0][1] == "Re: Hello"

    async def test_reply_subject_keeps_existing_re_prefix(self) -> None:
        """Subject already starting with 'Re:' is not double-prefixed."""
        self._setup_globals()

        fetched: list[dict[str, Any]] = [
            {
                "uid": "4",
                "from": "a@b.com",
                "subject": "RE: Already replied",
                "body": "Again",
            }
        ]

        mock_response = MagicMock(status_code=200)
        mock_response.json.return_value = {"reply": "Ack"}

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        with (
            patch.object(email_mod, "fetch_and_mark", side_effect=[fetched, []]),
            patch.object(email_mod, "send_reply") as mock_send,
            patch("channels.email_bridge.httpx.AsyncClient") as mock_ac,
            patch(
                "channels.email_bridge.asyncio.sleep",
                side_effect=asyncio.CancelledError,
            ),
            patch("channels.email_bridge.asyncio.get_event_loop") as mock_loop,
        ):
            mock_ac.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_ac.return_value.__aexit__ = AsyncMock(return_value=False)

            async def _run_in_executor(
                _pool: Any,
                fn: Any,
                *args: Any,
            ) -> Any:
                return fn(*args)

            mock_loop.return_value.run_in_executor = AsyncMock(
                side_effect=_run_in_executor,
            )

            with pytest.raises(asyncio.CancelledError):
                await email_mod.poll_loop()

        assert mock_send.call_args[0][1] == "RE: Already replied"

    async def test_daemon_error_uid_not_marked_as_read(self) -> None:
        """When daemon POST fails, the UID is NOT added to processed list."""
        self._setup_globals()

        fetched: list[dict[str, Any]] = [
            {
                "uid": "5",
                "from": "a@b.com",
                "subject": "Boom",
                "body": "Crash",
            }
        ]

        mock_client = AsyncMock()
        mock_client.post.side_effect = Exception("daemon down")

        # Let two iterations run so we can inspect the second fetch_and_mark call
        sleep_effects: list[Any] = [None, asyncio.CancelledError()]

        with (
            patch.object(
                email_mod,
                "fetch_and_mark",
                side_effect=[fetched, []],
            ) as mock_fetch,
            patch.object(email_mod, "send_reply") as mock_send,
            patch("channels.email_bridge.httpx.AsyncClient") as mock_ac,
            patch("channels.email_bridge.asyncio.sleep", side_effect=sleep_effects),
            patch("channels.email_bridge.asyncio.get_event_loop") as mock_loop,
        ):
            mock_ac.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_ac.return_value.__aexit__ = AsyncMock(return_value=False)

            async def _run_in_executor(
                _pool: Any,
                fn: Any,
                *args: Any,
            ) -> Any:
                return fn(*args)

            mock_loop.return_value.run_in_executor = AsyncMock(
                side_effect=_run_in_executor,
            )

            with pytest.raises(asyncio.CancelledError):
                await email_mod.poll_loop()

        mock_send.assert_not_called()
        # Second call to fetch_and_mark should get empty processed list
        assert mock_fetch.call_args_list[1] == call([])

    async def test_daemon_returns_empty_reply_no_smtp_send(self) -> None:
        """When daemon reply is empty, no SMTP send occurs."""
        self._setup_globals()

        fetched: list[dict[str, Any]] = [
            {
                "uid": "6",
                "from": "a@b.com",
                "subject": "NoReply",
                "body": "Ping",
            }
        ]

        mock_response = MagicMock(status_code=200)
        mock_response.json.return_value = {"reply": ""}

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        with (
            patch.object(email_mod, "fetch_and_mark", side_effect=[fetched, []]),
            patch.object(email_mod, "send_reply") as mock_send,
            patch("channels.email_bridge.httpx.AsyncClient") as mock_ac,
            patch(
                "channels.email_bridge.asyncio.sleep",
                side_effect=asyncio.CancelledError,
            ),
            patch("channels.email_bridge.asyncio.get_event_loop") as mock_loop,
        ):
            mock_ac.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_ac.return_value.__aexit__ = AsyncMock(return_value=False)

            async def _run_in_executor(
                _pool: Any,
                fn: Any,
                *args: Any,
            ) -> Any:
                return fn(*args)

            mock_loop.return_value.run_in_executor = AsyncMock(
                side_effect=_run_in_executor,
            )

            with pytest.raises(asyncio.CancelledError):
                await email_mod.poll_loop()

        mock_send.assert_not_called()


# ─── 5. Main function ────────────────────────────────────────────


class TestMain:
    async def test_exits_with_error_when_config_missing(self) -> None:
        """main() exits when required config (imap/smtp/user/password) is missing."""
        email_mod.IMAP_HOST = ""
        email_mod.SMTP_HOST = ""
        email_mod.USER = ""
        email_mod.PASSWORD = ""

        with (
            patch.object(email_mod, "load_config"),  # no-op, globals stay empty
            pytest.raises(SystemExit),
        ):
            await email_mod.main()

    async def test_exit_message_names_the_env_vars_not_a_toml_key(self) -> None:
        """The login is not in lucyd.toml: user_env/password_env name env vars."""
        email_mod.IMAP_HOST = "imap.example.com"
        email_mod.SMTP_HOST = "smtp.example.com"
        email_mod.USER = ""
        email_mod.PASSWORD = ""
        email_mod.USER_ENV = "MY_MAIL_USER"
        email_mod.PASSWORD_ENV = "MY_MAIL_PASSWORD"

        with (
            patch.object(email_mod, "load_config"),
            pytest.raises(SystemExit) as exc,
        ):
            await email_mod.main()

        message = str(exc.value)
        assert "$MY_MAIL_USER" in message
        assert "$MY_MAIL_PASSWORD" in message
        assert "user_env" in message and "password_env" in message
        assert "password in [email] section" not in message

    async def test_exit_message_names_only_what_is_missing(self) -> None:
        email_mod.IMAP_HOST = ""
        email_mod.SMTP_HOST = "smtp.example.com"
        email_mod.USER = "user@example.com"
        email_mod.PASSWORD = "pass"

        with (
            patch.object(email_mod, "load_config"),
            pytest.raises(SystemExit) as exc,
        ):
            await email_mod.main()

        message = str(exc.value)
        assert "imap_host" in message
        assert "smtp_host" not in message
        assert "password" not in message

    async def test_calls_load_config_then_poll_loop(self) -> None:
        """main() calls load_config(), checks config, then calls poll_loop()."""
        email_mod.IMAP_HOST = "imap.example.com"
        email_mod.SMTP_HOST = "smtp.example.com"
        email_mod.USER = "user@example.com"
        email_mod.PASSWORD = "pass"

        runner = AsyncMock()
        with (
            patch.object(email_mod, "load_config") as mock_load,
            patch.object(
                email_mod,
                "_start_outbound_server",
                new_callable=AsyncMock,
                return_value=runner,
            ) as mock_start,
            patch.object(email_mod, "poll_loop", new_callable=AsyncMock) as mock_poll,
        ):
            await email_mod.main()

        mock_load.assert_called_once()
        mock_start.assert_awaited_once()
        mock_poll.assert_called_once()
        runner.cleanup.assert_awaited_once()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 6. Delivery failure notification
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestDeliveryFailureNotification:
    @pytest.mark.asyncio
    async def test_smtp_failure_notifies_daemon(self) -> None:
        """SMTP failure POSTs to /api/v1/system/event with sender=error."""
        email_mod.URL = "http://daemon:8100"
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client.post.return_value = MagicMock(status_code=202)

        with patch("httpx.AsyncClient", return_value=mock_client):
            await email_mod._notify_delivery_failure("user@x.com", "relay denied")

        mock_client.post.assert_called_once()
        call_args = mock_client.post.call_args
        assert "/api/v1/system/event" in call_args.args[0]
        body = call_args.kwargs["json"]
        assert "user@x.com" in body["message"]
        assert body["sender"] == "error"

    @pytest.mark.asyncio
    async def test_notify_failure_does_not_raise(self) -> None:
        """If notify POST fails, it logs but doesn't raise."""
        email_mod.URL = "http://daemon:8100"
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client.post.side_effect = Exception("daemon down")

        with patch("httpx.AsyncClient", return_value=mock_client):
            # Must not raise
            await email_mod._notify_delivery_failure("user@x.com", "smtp fail")

    @pytest.mark.asyncio
    async def test_smtp_failure_uid_not_marked_processed(self) -> None:
        """When SMTP send fails, UID is not marked as processed for retry."""
        email_mod.URL = "http://test-daemon:8100"
        email_mod.USER = "bot@example.com"
        email_mod.IMAP_HOST = "imap.example.com"
        email_mod.SMTP_HOST = "smtp.example.com"
        email_mod.PASSWORD = "pass"
        email_mod.POLL_INTERVAL = 10
        email_mod.FROM_ADDR = "bot@example.com"
        email_mod.ALLOWED_SENDERS = ["sender@x.com"]

        fetched: list[dict[str, Any]] = [
            {
                "uid": "7",
                "from": "sender@x.com",
                "subject": "Fail",
                "body": "test",
            }
        ]

        mock_client = AsyncMock()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"reply": "hi"}
        mock_client.post.return_value = mock_resp

        sleep_effects: list[Any] = [None, asyncio.CancelledError()]

        def _smtp_fail(*_args: Any, **_kw: Any) -> None:
            raise smtplib.SMTPException("relay denied")

        with (
            patch.object(
                email_mod,
                "fetch_and_mark",
                side_effect=[fetched, []],
            ) as mock_fetch,
            patch.object(email_mod, "send_reply", side_effect=_smtp_fail),
            patch("channels.email_bridge.httpx.AsyncClient") as mock_ac,
            patch("channels.email_bridge.asyncio.sleep", side_effect=sleep_effects),
            patch("channels.email_bridge.asyncio.get_event_loop") as mock_loop,
            patch.object(email_mod, "_notify_delivery_failure", new_callable=AsyncMock),
        ):
            mock_ac.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_ac.return_value.__aexit__ = AsyncMock(return_value=False)

            async def _run_in_executor(
                _pool: Any,
                fn: Any,
                *args: Any,
            ) -> Any:
                return fn(*args)

            mock_loop.return_value.run_in_executor = AsyncMock(
                side_effect=_run_in_executor,
            )

            with pytest.raises(asyncio.CancelledError):
                await email_mod.poll_loop()

        # UID 7 should NOT be in the processed list on the second fetch call
        assert mock_fetch.call_args_list[1] == call([])


# ─── Outbound (proactive /send listener) ─────────────────────────


class TestOutboundAdapters:
    """send_text / send_attachment adapt the /send contract onto SMTP send_reply."""

    def test_subject_from_first_line(self) -> None:
        assert email_mod._subject_for("Hello there\nmore body") == "Hello there"

    def test_subject_clipped(self) -> None:
        assert len(email_mod._subject_for("x" * 200)) == email_mod._SUBJECT_MAX

    def test_subject_fallback_when_empty(self) -> None:
        assert email_mod._subject_for("   ") == "Message from your assistant"

    @pytest.mark.asyncio
    async def test_send_text_calls_send_reply(self) -> None:
        with patch.object(email_mod, "send_reply") as mock_reply:
            await email_mod.send_text("you@example.com", "Reminder: standup\nat 10am")
        mock_reply.assert_called_once()
        to, subject, body, atts = mock_reply.call_args[0]
        assert to == "you@example.com"
        assert subject == "Reminder: standup"
        assert body == "Reminder: standup\nat 10am"
        assert atts is None

    @pytest.mark.asyncio
    async def test_send_attachment_encodes_and_calls_send_reply(self, tmp_path) -> None:
        f = tmp_path / "report.pdf"
        f.write_bytes(b"PDF-BYTES")
        with patch.object(email_mod, "send_reply") as mock_reply:
            await email_mod.send_attachment(
                "you@example.com", str(f), caption="Your report"
            )
        to, subject, body, atts = mock_reply.call_args[0]
        assert to == "you@example.com"
        assert subject == "Your report"
        assert body == "Your report"
        assert len(atts) == 1
        assert atts[0]["filename"] == "report.pdf"
        assert base64.b64decode(atts[0]["data"]) == b"PDF-BYTES"
        assert atts[0]["content_type"] == "application/pdf"


class TestOutboundServerWiring:
    """The shared /send app wires onto email's str recipient + adapters."""

    @pytest.mark.asyncio
    async def test_refuses_without_user_address(self, monkeypatch) -> None:
        monkeypatch.setenv("LUCYD_HTTP_TOKEN", "tok")
        monkeypatch.setattr(email_mod, "USER_ADDRESS", "")
        with pytest.raises(RuntimeError, match="user_address"):
            await email_mod._start_outbound_server()

    @pytest.mark.asyncio
    async def test_refuses_without_token(self, monkeypatch) -> None:
        monkeypatch.delenv("LUCYD_HTTP_TOKEN", raising=False)
        monkeypatch.setattr(email_mod, "USER_ADDRESS", "you@example.com")
        with pytest.raises(RuntimeError, match="LUCYD_HTTP_TOKEN"):
            await email_mod._start_outbound_server()
