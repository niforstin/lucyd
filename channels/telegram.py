#!/usr/bin/env python3
"""Telegram bridge — standalone process that connects Telegram to Lucyd.

Polls Telegram getUpdates → POSTs to daemon HTTP API → sends reply back.
While the daemon works on a turn the bridge keeps a chat action ticking
(``typing``, or ``record_voice`` for a voice note): Telegram shows one for at
most five seconds, and a message delivered mid-turn through the ``/send``
listener clears it, so a repeated action is what keeps the indicator on.

Run:  python3 channels/telegram.py
Config: [telegram] section in lucyd.toml (path from LUCYD_CONFIG env var).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import random
import re
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, NoReturn

import httpx
from aiohttp import web

# Ensure the parent dir (/app in container) is on sys.path so the
# channels package is importable. Running this file as a script puts its own
# directory there, never the parent — and the launchers add ``-P``, which drops
# even that; without this, ``channels.bridge_outbound_server`` cannot be
# resolved.
_app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _app_dir not in sys.path:
    sys.path.insert(0, _app_dir)

import exit_filter  # noqa: E402
from channels.bridge_outbound_server import Undeliverable, build_outbound_app, utf16_len  # noqa: E402
from hardening import set_non_dumpable  # noqa: E402

log = logging.getLogger("bridge.telegram")

BOT_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]+")


class RedactBotToken(logging.Filter):
    """Keep the bot token out of the log stream.

    ``httpx`` logs every request at INFO with the full URL, and the Telegram
    API carries the token in the path — so an unredacted line publishes the
    token to container stdout, and from there to Loki, which is unauthenticated
    and keeps 90 days.  Redacting rather than silencing httpx keeps the request
    log usable for delivery forensics.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = BOT_TOKEN_RE.sub("bot<redacted>", message)
        if redacted != message:
            record.msg = redacted
            record.args = None
        return True


# ─── Config (defaults — overridden by load_config) ──────────────

# The framework's own defaults for the three daemon-side keys this bridge
# shares with it ([http] port, [http] token_env, [paths] data_dir), so a
# section that names none of them lands the bridge where the daemon is.
DEFAULT_HTTP_PORT = 8100
DEFAULT_DATA_DIR = "/data"

TOKEN = ""
TOKEN_ENV = "LUCYD_TELEGRAM_TOKEN"
# The daemon runs beside this process (same container in the reference image),
# so the bridge dials loopback whatever address [http] host binds.
DAEMON_URL = f"http://127.0.0.1:{DEFAULT_HTTP_PORT}"
# Name of the env var holding the daemon's bearer — [http] token_env, the same
# variable the daemon reads, so inbound calls and the /send listener agree with it.
HTTP_TOKEN_ENV = "LUCYD_HTTP_TOKEN"
DOWNLOAD_DIR = Path(DEFAULT_DATA_DIR) / "downloads" / "telegram"
API_BASE = ""
CHUNK_LIMIT = 4000
CAPTION_LIMIT = 1024  # Telegram media-caption max, in UTF-16 code units (utf16_len); a text message allows 4096
POLL_TIMEOUT = 30
HTTP_TIMEOUT = 45.0
CONNECT_TIMEOUT = 10.0
# Inbound (user msg -> daemon) wait. MUST be > daemon agent_timeout_seconds: at that bound the
# daemon answers 202 for a turn still running and sends its reply through /send when it ends.
# A bridge that gives up first loses the reply (the daemon's disconnect-fallback can't
# reliably detect a closed localhost socket on a small write).
INBOUND_TIMEOUT = 960.0
# Seconds between the chat actions repeated while the inbound POST is open. The Bot API
# shows an action for "5 seconds or less", so 4 s keeps the indicator continuous — and
# brings it back after a message delivered mid-turn (the /send listener) has cleared it.
CHAT_ACTION_INTERVAL = 4.0
RECONNECT_INITIAL = 1.0
RECONNECT_MAX = 10.0
RECONNECT_FACTOR = 2.0
RECONNECT_JITTER = 0.2
MEDIA_GROUP_DELAY = 0.5
MAX_ATTACHMENT_BYTES = 0  # 0 = no limit
# Where bridge-side error notices go. 0 = the originating user's own chat
# ([telegram] error_chat_id). Lets operator≠user deployments point errors elsewhere;
# for a single-tenant deployment (operator==user) the default sends on the user's channel.
ERROR_CHAT_ID = 0
# The Unix socket of the host-side exit filter every text, caption and file name passes before Telegram gets it
# ([bridges] exit_socket; exit_filter). "" = none: every text goes out as written.
EXIT_SOCKET = ""
# What the user gets in place of a message the exit filter could not judge. It names nothing of the message, so it
# goes out without the filter, like the bridge's other notices: they must reach the user while the filter is down.
HELD_NOTICE = (
    "LUCYD [Info] - a message was held back: the privacy filter did not answer."
)
# A text document the filter found third-party data in stays where it was written; the user gets this instead
# (through the filter: the file name may need rewriting itself).
DOCUMENT_HELD_NOTICE = (
    "LUCYD [Info] - {name} was not sent: the privacy filter found third-party data in it that "
    "this channel may not carry. It stays where it was written."
)
# Documents the bridge reads whole before sending: what a filter can judge as text. Any other file (PDF, office
# formats, images, audio) passes by its name and caption only.
TEXT_DOCUMENT_SUFFIXES = frozenset({".md", ".txt", ".csv", ".html", ".htm", ".json"})

# Contact resolution
ID_TO_NAME: dict[int, str] = {}  # user_id → name
ALLOWED_SENDERS: set[int] = set()
# True only for [telegram] allow_all = true with an empty allowed_senders; the
# per-message filter then forwards every Telegram user into the owner's session.
ALLOW_ALL = False

# ─── Telegram API ────────────────────────────────────────────────

_client: httpx.AsyncClient | None = None
_bot_id: int = 0
_offset: int = 0


def _daemon_token() -> str:
    """The daemon's bearer, from the variable ``[http] token_env`` names.

    Read at each use rather than cached: the value is a secret, and a second
    copy in a module global is a second thing to keep out of a traceback.
    """
    return os.environ.get(HTTP_TOKEN_ENV, "") if HTTP_TOKEN_ENV else ""


def _daemon_auth_headers() -> dict[str, str]:
    """Bearer for the daemon's HTTP API — pass it per request, on daemon calls only."""
    token = _daemon_token()
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


async def _get_client() -> httpx.AsyncClient:
    """The bridge's one client, shared by the Telegram and the daemon calls.

    It carries no default headers: a default ``Authorization`` would hand the
    daemon's operator bearer to api.telegram.org on every poll.
    """
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(HTTP_TIMEOUT, connect=CONNECT_TIMEOUT),
        )
    return _client


async def _reset_client() -> None:
    """Close and recreate the httpx client on connection failure."""
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


async def tg_api(method: str, **params: Any) -> Any:
    """Call Bot API *method* and return its ``result``.

    Two failure shapes, by contract: transport raises ``httpx.HTTPError``;
    an answer Telegram refused (``ok: false``) or one that is not JSON at
    all (its front proxy's HTML error page during an outage) raises
    ``RuntimeError``. A caller catching ``(httpx.HTTPError, RuntimeError)``
    has caught everything this raises.
    """
    client = await _get_client()
    files = params.pop("_files", None)
    if files:
        resp = await client.post(f"{API_BASE}/{method}", data=params, files=files)
    else:
        resp = await client.post(f"{API_BASE}/{method}", json=params)
    try:
        data = resp.json()
    except ValueError as exc:
        # Every way a body can fail to parse: not JSON (``JSONDecodeError``)
        # and not decodable at all (``UnicodeDecodeError``), both ``ValueError``.
        raise RuntimeError(
            f"Telegram API error ({method}): non-JSON body, HTTP {resp.status_code}"
        ) from exc
    if not data.get("ok"):
        desc = data.get("description", f"HTTP {resp.status_code}")
        raise RuntimeError(f"Telegram API error ({method}): {desc}")
    return data.get("result", {})


# ─── Text Processing ─────────────────────────────────────────────

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\)]+)\)")


def extract_links(text: str) -> tuple[str, list[tuple[str, str]]]:
    links: list[tuple[str, str]] = []
    counter = 0

    def _replace(m: re.Match[str]) -> str:
        nonlocal counter
        counter += 1
        links.append((m.group(1), m.group(2)))
        return f"{m.group(1)} [{counter}]"

    return _MD_LINK_RE.sub(_replace, text), links


def build_keyboard(links: list[tuple[str, str]]) -> dict[str, Any] | None:
    if not links:
        return None
    rows: list[list[dict[str, str]]] = []
    row: list[dict[str, str]] = []
    for i, (_label, url) in enumerate(links, 1):
        row.append({"text": str(i), "url": url})
        if len(row) == 4:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    return {"inline_keyboard": rows}


def chunk_text(text: str) -> list[str]:
    if len(text) <= CHUNK_LIMIT:
        return [text]
    chunks = []
    current = ""
    for line in text.split("\n"):
        if current and len(current) + len(line) + 1 > CHUNK_LIMIT:
            chunks.append(current)
            current = line
        else:
            current = current + "\n" + line if current else line
    if current:
        while len(current) > CHUNK_LIMIT:
            chunks.append(current[:CHUNK_LIMIT])
            current = current[CHUNK_LIMIT:]
        if current:
            chunks.append(current)
    return chunks


# ─── Markdown rendering ──────────────────────────────────────────
# The model formats reference content with Markdown (**bold**, ## headers,
# --- rules, | pipe | tables |). Telegram shows none of that as plain text and
# has no native tables/headers/rules, so messages would arrive as literal noise.
# markdown_to_telegram_html renders it to Telegram's HTML subset (bold/italic/
# code; headers -> bold; tables -> bulleted list; rules dropped) so the agent's
# intended shape survives. send_text uses it with parse_mode=HTML and falls back
# to markdown_to_plaintext (clean plain text) if Telegram rejects the HTML, so a
# converter edge case can never drop or garble a message. Markdown links are
# handled separately by extract_links, which runs first. Conservative by design:
# only unambiguous Markdown is rewritten, so prose, snake_case, and lone * survive.

_MD_HRULE_RE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s|:-]*-[\s|:-]*\|?\s*$")
_MD_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_MD_HEADER_RE = re.compile(r"^\s*#{1,6}\s+(.*?)\s*#*\s*$")
_MD_BULLET_RE = re.compile(r"^(\s*)[-*+]\s+")
# Emphasis content excludes < and > so an inline replacement can't span an
# already-inserted HTML tag — that would emit overlapping tags (e.g.
# "<b>..<i>..</b>..</i>") which Telegram rejects ("Unmatched end tag"). Real
# angle brackets in text are HTML-escaped to entities before these run, so
# excluding <> never blocks legitimate emphasis.
_MD_BOLD_RE = re.compile(r"\*\*([^\n<>]+?)\*\*")
_MD_ITALIC_RE = re.compile(r"(?<!\w)\*(?!\s)([^*\n<>]+?)(?<!\s)\*(?!\w)")
_MD_CODE_RE = re.compile(r"`([^`\n<>]+?)`")
_MD_STRIKE_RE = re.compile(r"~~([^\n<>]+?)~~")
_MD_MULTI_BLANK_RE = re.compile(r"\n{3,}")

# Telegram's hard per-message text limit (chars). HTML longer than this is sent
# as plain text instead (always shorter than the HTML it renders from).
TELEGRAM_TEXT_LIMIT = 4096


def _esc(s: str) -> str:
    """Escape the three characters Telegram's HTML parser treats as markup."""
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _strip_inline_md(s: str) -> str:
    """Remove inline Markdown emphasis markers, keeping the inner text."""
    s = _MD_BOLD_RE.sub(r"\1", s)
    s = _MD_ITALIC_RE.sub(r"\1", s)
    s = _MD_STRIKE_RE.sub(r"\1", s)
    s = _MD_CODE_RE.sub(r"\1", s)
    return s


def markdown_to_plaintext(text: str) -> str:
    """Normalize model-emitted Markdown into clean plain text for Telegram.

    Telegram (sent without parse_mode) shows Markdown literally and renders no
    tables/headers/rules at all, so reference content arrives as noise. Strip
    emphasis markers, flatten headers, drop rules, and render pipe-table rows as
    middot-joined lines. Only unambiguous Markdown is rewritten — prose,
    snake_case identifiers, and lone asterisks are left untouched.
    """
    out: list[str] = []
    in_fence = False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):  # fenced code block: drop the ``` marker
            in_fence = not in_fence
            continue
        if in_fence:
            out.append(line)  # keep code contents verbatim
            continue
        if _MD_HRULE_RE.match(line) or _MD_TABLE_SEP_RE.match(line):
            continue  # drop horizontal rules + table separator rows
        header = _MD_HEADER_RE.match(line)
        if header:
            out.append(header.group(1) or "")
            continue
        if _MD_TABLE_ROW_RE.match(line):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            out.append("  ·  ".join(c for c in cells if c))
            continue
        out.append(_MD_BULLET_RE.sub(r"\1• ", line))
    joined = _strip_inline_md("\n".join(out))
    joined = _MD_MULTI_BLANK_RE.sub("\n\n", joined)
    return joined.strip()


def _inline_md_to_html(escaped: str) -> str:
    """Inline Markdown -> Telegram HTML, on text that is ALREADY HTML-escaped."""
    escaped = _MD_BOLD_RE.sub(r"<b>\1</b>", escaped)
    escaped = _MD_ITALIC_RE.sub(r"<i>\1</i>", escaped)
    escaped = _MD_STRIKE_RE.sub(r"<s>\1</s>", escaped)
    escaped = _MD_CODE_RE.sub(r"<code>\1</code>", escaped)
    return escaped


def _render_table_html(rows: list[str]) -> str:
    """Render a Markdown table (header + data rows, separator already excluded)
    as a Telegram-friendly bulleted list.

    Telegram has no native tables, and a monospace <pre> grid wraps into an
    unreadable column salad on mobile (wide rows break across lines). So the
    header row becomes a bold legend and each data row a single bulleted,
    ' — '-joined line that wraps naturally and keeps inline emphasis.
    """
    parsed = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    parsed = [r for r in parsed if any(c for c in r)]
    if not parsed:
        return ""
    out: list[str] = []
    legend = " — ".join(c for c in parsed[0] if c)
    if legend:
        out.append("<b>" + _inline_md_to_html(_esc(legend)) + "</b>")
    for row in parsed[1:]:
        cells = [_inline_md_to_html(_esc(c)) for c in row if c]
        if cells:
            out.append("• " + " — ".join(cells))
    return "\n".join(out)


def markdown_to_telegram_html(text: str) -> str:
    """Render model-emitted Markdown into Telegram's HTML subset.

    Bold/italic/strikethrough/inline-code -> matching tags; ``# headers`` -> bold;
    fenced code -> <pre>; pipe tables -> a bulleted list (Telegram has no native
    tables); horizontal rules dropped. All non-tag text is HTML-escaped, so the
    result is valid Telegram HTML.
    """
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.lstrip().startswith("```"):  # fenced code block -> <pre>
            i += 1
            buf: list[str] = []
            while i < n and not lines[i].lstrip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1  # skip the closing fence (or run past the end)
            out.append("<pre>" + _esc("\n".join(buf)) + "</pre>")
            continue
        if (
            _MD_TABLE_ROW_RE.match(line)
            and i + 1 < n
            and _MD_TABLE_SEP_RE.match(lines[i + 1])
        ):
            block = [line]
            i += 2  # skip the header row's separator
            while i < n and _MD_TABLE_ROW_RE.match(lines[i]):
                block.append(lines[i])
                i += 1
            out.append(_render_table_html(block))
            continue
        if _MD_HRULE_RE.match(line):  # horizontal rule -> drop (Telegram has none)
            i += 1
            continue
        header = _MD_HEADER_RE.match(line)
        if header:
            out.append("<b>" + _inline_md_to_html(_esc(header.group(1) or "")) + "</b>")
            i += 1
            continue
        bullet = _MD_BULLET_RE.match(line)
        if bullet:
            out.append(
                bullet.group(1) + "• " + _inline_md_to_html(_esc(line[bullet.end() :]))
            )
            i += 1
            continue
        out.append(_inline_md_to_html(_esc(line)))
        i += 1
    html = _MD_MULTI_BLANK_RE.sub("\n\n", "\n".join(out))
    return html.strip()


# ─── Send Helpers ─────────────────────────────────────────────────


async def _send_formatted(
    chat_id: int,
    md_chunk: str,
    reply_markup: dict[str, Any] | None,
) -> None:
    """Send one message chunk as Telegram HTML, falling back to clean plain text
    if Telegram rejects the HTML — so a converter edge case never drops a message."""
    params: dict[str, Any] = {"chat_id": chat_id}
    if reply_markup:
        params["reply_markup"] = reply_markup
    html = markdown_to_telegram_html(md_chunk)
    if html and len(html) <= TELEGRAM_TEXT_LIMIT:
        try:
            await tg_api("sendMessage", **params, text=html, parse_mode="HTML")
            return
        except RuntimeError as e:
            log.warning("Telegram HTML send failed, falling back to plain text: %s", e)
    plain = markdown_to_plaintext(md_chunk)
    if plain:
        await tg_api("sendMessage", **params, text=plain)


ButtonRows = list[list[dict[str, str]]]


def _details_rows(cleared: exit_filter.Cleared) -> ButtonRows:
    """The button to the whole text, when the exit filter rewrote it; else none."""
    if cleared.details_url is None:
        return []
    return [[{"text": cleared.details_label, "url": cleared.details_url}]]


async def _hold_back(
    chat_id: int, via: str, why: exit_filter.ExitUnavailable
) -> NoReturn:
    """Send the held-back notice in place of a message the exit filter could not judge, and refuse the message."""
    log.error(
        "Held back a %s: the exit filter gave no answer to send it by: %s", via, why
    )
    try:
        await _deliver_text(ERROR_CHAT_ID or chat_id, HELD_NOTICE)
    except (httpx.HTTPError, RuntimeError) as e:
        log.error("Failed to send the held-back notice: %s", e)
    raise Undeliverable(f"{via} held back: the privacy filter did not answer") from why


async def _through_exit(chat_id: int, text: str, via: str) -> exit_filter.Cleared:
    """*text* as Telegram may get it: through the exit filter when ``EXIT_SOCKET`` names one, else as written.

    A filter that gives no usable answer holds the message back (``_hold_back``): the user gets the notice, never
    the unchecked text.
    """
    if not EXIT_SOCKET or not text.strip():
        return exit_filter.Cleared(text, None)
    try:
        return await exit_filter.clear(EXIT_SOCKET, text, via)
    except exit_filter.ExitUnavailable as e:
        await _hold_back(chat_id, via, e)


async def _deliver_text(
    chat_id: int, text: str, rows: ButtonRows | None = None
) -> None:
    """Send *text* as it stands, chunked, its Markdown links as numbered buttons on the last chunk and *rows* under
    them. Only the bridge's own notices and texts the exit filter already cleared come here."""
    cleaned, links = extract_links(text)
    keyboard = build_keyboard(links)
    if rows:
        keyboard = {
            "inline_keyboard": [*(keyboard or {}).get("inline_keyboard", []), *rows]
        }
    chunks = chunk_text(cleaned)
    for i, chunk in enumerate(chunks):
        markup = keyboard if keyboard and i == len(chunks) - 1 else None
        await _send_formatted(chat_id, chunk, markup)


async def send_text(chat_id: int, text: str, via: str = "reply") -> None:
    """Send a text of the agent's: through the exit filter (``_through_exit``), then ``_deliver_text`` with the
    button to the whole text when the filter rewrote it. *via* names the path for the filter's log (``reply``,
    ``send`` for the ``/send`` listener). A retry of a failed Telegram call asks the filter again."""
    cleared = await _through_exit(chat_id, text, via)
    await _deliver_text(chat_id, cleared.text, _details_rows(cleared))


@dataclass
class _Outgoing:
    """An attachment as Telegram may get it: the file name it shows, its caption and the buttons under it."""

    name: str
    caption: str
    rows: ButtonRows


async def _clear_attachment(chat_id: int, p: Path, caption: str) -> _Outgoing:
    """The file name and caption through the exit filter, and a text document's whole text; a caption the filter
    lengthened past ``CAPTION_LIMIT`` goes out first as its own message. Raises ``Undeliverable`` for a text
    document the filter found third-party data in (the user gets ``DOCUMENT_HELD_NOTICE``)."""
    name = await _through_exit(chat_id, p.name, "file")
    if EXIT_SOCKET and p.suffix.lower() in TEXT_DOCUMENT_SUFFIXES:
        content = p.read_text(encoding="utf-8", errors="replace")
        try:
            named = await exit_filter.names_third_party(
                EXIT_SOCKET, content, "document"
            )
        except exit_filter.ExitUnavailable as e:
            await _hold_back(chat_id, "document", e)
        if named:
            log.warning(
                "Held back a %d-byte text document: the exit filter found third-party data in it",
                len(content.encode()),
            )
            await send_text(
                chat_id, DOCUMENT_HELD_NOTICE.format(name=p.name), via="file"
            )
            raise Undeliverable(
                f"{name.text} not sent: the privacy filter found third-party data in it"
            )
    cap = await _through_exit(chat_id, caption, "caption")
    if utf16_len(cap.text) > CAPTION_LIMIT:
        await _deliver_text(chat_id, cap.text, _details_rows(cap))
        return _Outgoing(name.text, "", _details_rows(name))
    return _Outgoing(name.text, cap.text, _details_rows(name) + _details_rows(cap))


async def send_attachment(chat_id: int, path: str, *, caption: str = "") -> None:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Attachment not found: {path}")
    out = await _clear_attachment(chat_id, p, caption)
    ext = p.suffix.lower()
    params: dict[str, Any] = {"chat_id": chat_id}
    if out.caption:
        params["caption"] = out.caption
    if out.rows:
        params["reply_markup"] = json.dumps({"inline_keyboard": out.rows})
    if ext in (".ogg", ".mp3", ".m4a") or ext.startswith(".audio"):
        with p.open("rb") as f:
            await tg_api(
                "sendVoice", **params, _files={"voice": (out.name, f, "audio/ogg")}
            )
    elif ext in (".jpg", ".jpeg", ".png", ".gif", ".webp"):
        with p.open("rb") as f:
            await tg_api(
                "sendPhoto", **params, _files={"photo": (out.name, f, "image/jpeg")}
            )
    else:
        with p.open("rb") as f:
            await tg_api(
                "sendDocument",
                **params,
                _files={"document": (out.name, f, "application/octet-stream")},
            )


async def _send_with_retry(
    send_fn: Callable[..., Awaitable[None]],
    chat_id: int,
    payload: str,
    *,
    retries: int = 2,
    delay: float = 1.0,
    **kwargs: Any,
) -> None:
    """Call a Telegram send function with retry on transient failures.

    Raises the last exception if all attempts fail. ``Undeliverable`` is not
    retried: the bridge refused the message and the user already has the notice.
    """
    last_exc: Exception | None = None
    for attempt in range(1 + retries):
        try:
            await send_fn(chat_id, payload, **kwargs)
            return
        except Undeliverable:
            raise
        except httpx.ConnectError as e:
            last_exc = e
            await _reset_client()
            if attempt < retries:
                log.warning(
                    "Telegram send ConnectError (attempt %d/%d), client reset",
                    attempt + 1,
                    1 + retries,
                )
                await asyncio.sleep(delay * (attempt + 1))
            else:
                log.error(
                    "Telegram send failed after %d attempts (ConnectError)",
                    1 + retries,
                    exc_info=True,
                )
        except Exception as e:
            last_exc = e
            if attempt < retries:
                log.warning(
                    "Telegram send failed (attempt %d/%d)",
                    attempt + 1,
                    1 + retries,
                    exc_info=True,
                )
                await asyncio.sleep(delay * (attempt + 1))
            else:
                log.error(
                    "Telegram send failed after %d attempts", 1 + retries, exc_info=True
                )
    assert last_exc is not None  # guaranteed: loop only exits here on failure
    raise last_exc


# ─── Inbound: Parse Messages ─────────────────────────────────────


def extract_quote(message: dict[str, Any]) -> str | None:
    reply = message.get("reply_to_message")
    if not reply:
        return None
    tg_quote = message.get("quote")
    if tg_quote and tg_quote.get("text"):
        return str(tg_quote["text"])
    return str(reply.get("text", "") or reply.get("caption", "")) or None


async def download_file(
    file_id: str, download_dir: Path
) -> tuple[str, str, int] | None:
    """Download a Telegram file. Returns (local_path, content_type, size) or None."""
    try:
        info = await tg_api("getFile", file_id=file_id)
        file_path = info.get("file_path", "")
        if not file_path:
            return None
        size = info.get("file_size", 0)
        if MAX_ATTACHMENT_BYTES and size > MAX_ATTACHMENT_BYTES:
            return None
        url = f"https://api.telegram.org/file/bot{TOKEN}/{file_path}"
        client = await _get_client()
        resp = await client.get(url)
        resp.raise_for_status()
        if MAX_ATTACHMENT_BYTES and len(resp.content) > MAX_ATTACHMENT_BYTES:
            return None
        local = download_dir / f"{int(time.time() * 1000)}_{Path(file_path).name}"
        local.write_bytes(resp.content)
        # Guess content type from extension
        ext = Path(file_path).suffix.lower()
        ct_map = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp",
            ".ogg": "audio/ogg",
            ".mp3": "audio/mpeg",
            ".mp4": "video/mp4",
            ".pdf": "application/pdf",
        }
        ct = ct_map.get(ext, "application/octet-stream")
        return str(local), ct, len(resp.content)
    except Exception as e:
        log.warning("Download failed for %s: %s", file_id, e, exc_info=True)
        return None


async def extract_attachments(
    message: dict[str, Any], download_dir: Path
) -> list[dict[str, Any]]:
    """Extract and download attachments. Returns list of base64-encoded dicts for HTTP API."""
    attachments: list[dict[str, Any]] = []
    download_dir.mkdir(parents=True, exist_ok=True)

    Extractor = Callable[[dict[str, Any]], Any]
    media_types: list[tuple[str, Extractor, str | None]] = [
        (
            "photo",
            lambda m: m.get("photo", [])[-1] if m.get("photo") else None,
            "image/jpeg",
        ),
        ("voice", lambda m: m.get("voice"), None),
        ("document", lambda m: m.get("document"), None),
        ("video", lambda m: m.get("video"), "video/mp4"),
        ("audio", lambda m: m.get("audio"), "audio/mpeg"),
        ("sticker", lambda m: m.get("sticker"), "image/webp"),
    ]

    for _name, extractor, default_ct in media_types:
        media = extractor(message)
        if not media:
            continue
        file_id = media.get("file_id", "")
        if not file_id:
            continue
        result = await download_file(file_id, download_dir)
        if result:
            local_path, ct, size = result
            ct = media.get("mime_type", ct or default_ct or "application/octet-stream")
            data = base64.b64encode(Path(local_path).read_bytes()).decode("ascii")
            att = {
                "content_type": ct,
                "filename": media.get("file_name", Path(local_path).name),
                "data": data,
            }
            if _name == "voice":
                att["is_voice"] = True
            attachments.append(att)
            # Clean up local file after encoding
            Path(local_path).unlink(missing_ok=True)

    return attachments


# ─── Inbound: Poll Loop ──────────────────────────────────────────


def _reconnect_wait(backoff: float) -> float:
    """``backoff`` seconds ± RECONNECT_JITTER, so retries never run in lockstep."""
    return backoff + backoff * RECONNECT_JITTER * (random.random() * 2 - 1)  # noqa: S311


async def _get_me() -> dict[str, Any]:
    """Verify the token with getMe, waiting as long as Telegram is unreachable.

    A container's entrypoint may start the bridge seconds after the host boots; after a
    power cut the router may not have a WAN link yet, and exiting here would
    leave the agent without its channel until someone restarted it.
    A transport error is transient and retried on the poll loop's backoff;
    Telegram refusing the token is permanent and raises.
    """
    backoff = RECONNECT_INITIAL
    while True:
        try:
            me: dict[str, Any] = await tg_api("getMe")
            return me
        except httpx.TransportError as e:
            wait = _reconnect_wait(backoff)
            log.warning(
                "Telegram unreachable at startup (%r), retrying in %.1fs", e, wait
            )
            await asyncio.sleep(wait)
            backoff = min(backoff * RECONNECT_FACTOR, RECONNECT_MAX)


def _accepts_sender(message: dict[str, Any]) -> bool:
    """Whether the bridge takes ``message`` in: not the bot's own, and from a
    listed sender or under ``ALLOW_ALL``. Logs the drop of a non-accepted sender.

    ``poll_loop`` asks before it collects an album or downloads a file, so a
    sender the bridge does not accept costs no ``getFile`` and no download.
    """
    user_id = message.get("from", {}).get("id", 0)
    if user_id == _bot_id:
        return False
    if not ALLOW_ALL and user_id not in ALLOWED_SENDERS:
        log.info("Dropped message from non-allowlisted sender: user_id=%d", user_id)
        return False
    return True


async def poll_loop() -> None:
    """Poll Telegram → POST to daemon → deliver response."""
    global _bot_id, _offset

    me = await _get_me()
    _bot_id = me.get("id", 0)
    log.info("Telegram bridge connected: @%s (id=%d)", me.get("username", ""), _bot_id)

    backoff = RECONNECT_INITIAL

    # Media group buffering
    pending_groups: dict[str, list[dict[str, Any]]] = {}
    pending_since: dict[str, float] = {}

    while True:
        try:
            poll_timeout = 1 if pending_groups else POLL_TIMEOUT
            updates = await tg_api(
                "getUpdates",
                offset=_offset,
                timeout=poll_timeout,
                allowed_updates=["message"],
            )

            for update in updates:
                uid = update.get("update_id", 0)
                if uid >= _offset:
                    _offset = uid + 1

                message = update.get("message")
                if not message or not _accepts_sender(message):
                    continue

                mg_id = message.get("media_group_id")
                if mg_id:
                    pending_groups.setdefault(mg_id, []).append(message)
                    pending_since.setdefault(mg_id, time.monotonic())
                else:
                    await process_message(message, DOWNLOAD_DIR)

            # Flush media groups
            now = time.monotonic()
            for gid in [
                g for g, t in pending_since.items() if now - t >= MEDIA_GROUP_DELAY
            ]:
                messages = pending_groups.pop(gid)
                pending_since.pop(gid)
                messages.sort(key=lambda m: m.get("message_id", 0))
                # Merge: combine captions + attachments from all messages
                combined_text = "\n".join(
                    m.get("caption", "") for m in messages if m.get("caption")
                )
                first = messages[0]
                first_with_text = dict(first)
                if combined_text:
                    first_with_text["text"] = combined_text
                    first_with_text["caption"] = combined_text
                # Collect all attachments from all messages in group
                all_atts = []
                for m in messages:
                    all_atts.extend(await extract_attachments(m, DOWNLOAD_DIR))
                await process_message(
                    first_with_text, DOWNLOAD_DIR, pre_attachments=all_atts
                )

            backoff = RECONNECT_INITIAL

        except asyncio.CancelledError:
            return
        except Exception as e:
            wait = _reconnect_wait(backoff)
            cause = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            log.warning(
                "Poll error (%s), reconnecting in %.1fs", cause, wait, exc_info=True
            )
            await asyncio.sleep(wait)
            backoff = min(backoff * RECONNECT_FACTOR, RECONNECT_MAX)


async def _send_chat_action(chat_id: int, action: str) -> None:
    """Show ``action`` in the chat. Cosmetic: a refused or failed action is
    logged and never fails the turn."""
    try:
        await tg_api("sendChatAction", chat_id=chat_id, action=action)
    except (httpx.HTTPError, RuntimeError) as exc:
        log.debug("sendChatAction failed: %s", exc)


async def _repeat_chat_action(chat_id: int, action: str) -> None:
    """Repeat ``action`` every ``CHAT_ACTION_INTERVAL`` until cancelled."""
    while True:
        await asyncio.sleep(CHAT_ACTION_INTERVAL)
        await _send_chat_action(chat_id, action)


async def process_message(
    message: dict[str, Any],
    download_dir: Path,
    pre_attachments: list[dict[str, Any]] | None = None,
) -> None:
    """Process a message ``_accepts_sender`` let in → POST to daemon → deliver reply."""
    from_user = message.get("from", {})
    user_id = from_user.get("id", 0)
    chat_id = message.get("chat", {}).get("id", user_id)

    # Resolve sender
    sender = ID_TO_NAME.get(user_id, "")
    if not sender:
        sender = (
            from_user.get("username") or from_user.get("first_name") or str(user_id)
        )

    # Extract text
    text = message.get("text", "") or message.get("caption", "") or ""

    # Extract quote context
    quote = extract_quote(message)
    if quote:
        text = f"[replying to: {quote}]\n{text}"

    # Extract attachments
    attachments = pre_attachments or await extract_attachments(message, download_dir)

    if not text and not attachments:
        return

    # The first chat action goes out before the POST; the keepalive repeats it
    # until the daemon answers.
    action = "record_voice" if message.get("voice") else "typing"
    await _send_chat_action(chat_id, action)

    # POST to daemon — /inbound/telegram forces talker=user, sender injected server-side
    body: dict[str, Any] = {"message": text}
    if attachments:
        body["attachments"] = attachments

    keepalive = asyncio.create_task(_repeat_chat_action(chat_id, action))
    try:
        client = await _get_client()
        resp = await client.post(
            f"{DAEMON_URL}/api/v1/inbound/telegram",
            json=body,
            headers=_daemon_auth_headers(),
            timeout=INBOUND_TIMEOUT,
        )
    except (httpx.ConnectError, httpx.ConnectTimeout) as e:
        # The daemon never got it, and the poll loop has already moved the update
        # offset past it: without a notice the message is gone in silence.
        log.error("Daemon unreachable, message from %s not delivered: %s", sender, e)
        await _notify_inbound_rejected(chat_id, 0)
        return
    except httpx.HTTPError as e:
        # It reached the daemon (a read timeout, say): the turn still runs and its
        # reply arrives through the inbound-reply fallback, so no notice.
        log.error("Daemon POST failed for %s: %s", sender, e, exc_info=True)
        return
    finally:
        keepalive.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await keepalive

    if resp.status_code == 202:
        # The turn outlasted the daemon's wait and runs on: its reply comes
        # through the /send listener when it ends.
        log.info(
            "Daemon accepted the message from %s; its reply follows through /send",
            sender,
        )
        return
    if resp.status_code != 200:
        log.error(
            "Daemon returned %d for %s: %s", resp.status_code, sender, resp.text[:200]
        )
        await _notify_inbound_rejected(chat_id, resp.status_code)
        return

    data = resp.json()
    reply = data.get("reply", "")

    # Deliver to Telegram (with retry + client reset on ConnectError)
    failures: list[str] = []
    outbound_atts = data.get("attachments", [])

    # When there's text + exactly one attachment, send as caption to avoid
    # two separate notifications.  Caption is used up by the attachment.
    # Skip bundling when the reply exceeds Telegram's caption limit —
    # an oversized caption is rejected with 400, so leave the reply for
    # the chunked text path and send the attachment with no caption.
    caption_text = ""
    if reply and len(outbound_atts) == 1 and utf16_len(reply) <= CAPTION_LIMIT:
        caption_text = reply
        reply = ""  # consumed — don't send as separate message

    if reply:
        try:
            await _send_with_retry(send_text, chat_id, reply)
        except Exception as e:
            log.error("Text delivery failed for %s: %s", sender, e)
            failures.append(f"text: {e}")

    for att in outbound_atts:
        local_path: str | None = None
        try:
            local_path = _decode_outbound_attachment(att, download_dir)
            await _send_with_retry(
                send_attachment, chat_id, local_path, caption=caption_text
            )
            caption_text = ""  # only on first attachment
        except Exception as e:
            fname = att.get("filename", "?") if isinstance(att, dict) else att
            log.error("Attachment delivery failed for %s (%s): %s", sender, fname, e)
            failures.append(f"attachment {fname}: {e}")
        finally:
            # Clean up temp file after send (success or failure)
            if local_path:
                Path(local_path).unlink(missing_ok=True)

    if failures:
        await _notify_delivery_failure(sender, "; ".join(failures))


def _decode_outbound_attachment(att: dict[str, str], download_dir: Path) -> str:
    """Decode a base64-encoded outbound attachment to a local temp file.

    Returns the local file path.
    """
    data_b64 = att.get("data", "")
    if not data_b64:
        raise ValueError("Attachment missing 'data' field")
    data = base64.b64decode(data_b64)
    filename = att.get("filename", "attachment")
    ts = int(time.time() * 1000)
    local_path = download_dir / f"{ts}_{filename}"
    download_dir.mkdir(parents=True, exist_ok=True)
    local_path.write_bytes(data)
    return str(local_path)


async def _notify_inbound_rejected(chat_id: int, status_code: int) -> None:
    """Tell the user their message was rejected by the daemon before it was processed.

    A non-200 from /inbound (notably 413 when an image batch exceeds the body
    limit), or no connection at all (``status_code`` 0), means the message never
    reached the agent. Without a notice the user
    sees only silence — indistinguishable from a crash. This is a transport-level
    notice from the bridge, not an agent reply, so it stays impersonal. Routed to
    ERROR_CHAT_ID when set (operator≠user), else back to the originating chat.
    """
    if status_code == 413:
        notice = (
            "LUCYD [Info] - that batch was too large to receive — it exceeded the "
            "inbound size limit and didn't get through. try sending fewer at once, "
            "or smaller versions."
        )
    else:
        notice = (
            "LUCYD [Info] - that didn't get through — something went wrong receiving "
            "it. please try sending it again."
        )
    try:
        await _deliver_text(ERROR_CHAT_ID or chat_id, notice)
    except (httpx.HTTPError, RuntimeError) as e:
        # Best-effort notice: a Telegram failure here must not crash the poll loop.
        log.error(
            "Failed to notify user of inbound rejection (status %d): %s", status_code, e
        )


async def _notify_delivery_failure(recipient: str, detail: str) -> None:
    """POST delivery failure to daemon's /system/event endpoint (talker=system, sender=error)."""
    message = f"Telegram delivery to {recipient} failed: {detail}"
    try:
        client = await _get_client()
        await client.post(
            f"{DAEMON_URL}/api/v1/system/event",
            json={"message": message, "sender": "error"},
            headers=_daemon_auth_headers(),
            timeout=10,
        )
    except Exception as e:
        log.error("Failed to notify daemon of delivery failure: %s", e)


# ─── Config Loading ──────────────────────────────────────────────


def load_config() -> None:
    """Load bridge config from the [telegram], [http], [paths] and [bridges] sections of lucyd.toml.

    [http], [paths] and [bridges] are the daemon's own sections: the bridge reads them so
    it dials the port the daemon binds, sends the bearer the daemon compares
    against, saves downloads where the daemon's data dir is, and passes what it
    sends through the exit filter the daemon asks before it renders a voice.
    """
    global TOKEN, TOKEN_ENV, DAEMON_URL, HTTP_TOKEN_ENV, DOWNLOAD_DIR
    global API_BASE, CHUNK_LIMIT, POLL_TIMEOUT
    global \
        HTTP_TIMEOUT, \
        CONNECT_TIMEOUT, \
        INBOUND_TIMEOUT, \
        RECONNECT_INITIAL, \
        RECONNECT_MAX
    global RECONNECT_FACTOR, RECONNECT_JITTER, MEDIA_GROUP_DELAY
    global \
        MAX_ATTACHMENT_BYTES, \
        ID_TO_NAME, \
        ALLOWED_SENDERS, \
        ALLOW_ALL, \
        ERROR_CHAT_ID, \
        EXIT_SOCKET

    import tomllib

    config_path = os.environ.get("LUCYD_CONFIG", "")
    if not config_path:
        sys.exit("LUCYD_CONFIG environment variable is not set.")

    path = Path(config_path)
    if not path.exists():
        sys.exit(f"Config file not found: {config_path}")

    with path.open("rb") as f:
        data = tomllib.load(f)

    tg = data.get("telegram")
    if not tg:
        sys.exit(f"No [telegram] section in {config_path}")

    http = data.get("http", {})
    DAEMON_URL = f"http://127.0.0.1:{http.get('port', DEFAULT_HTTP_PORT)}"
    HTTP_TOKEN_ENV = http.get("token_env", "")
    # data_dir resolution matches the daemon's (config.Config._resolve_data_dir_paths):
    # LUCYD_DATA_DIR wins over [paths] data_dir, which wins over /data; ~ is
    # expanded, and a relative [paths] data_dir is relative to the directory of
    # the config file (a relative LUCYD_DATA_DIR to the working directory). The
    # whole download dir is overridable on its own with LUCYD_TELEGRAM_DOWNLOAD_DIR.
    env_data_dir = os.environ.get("LUCYD_DATA_DIR", "")
    toml_data_dir = data.get("paths", {}).get("data_dir", "") or DEFAULT_DATA_DIR
    data_dir = (
        Path(env_data_dir).expanduser()
        if env_data_dir
        else path.resolve().parent / Path(toml_data_dir).expanduser()
    )
    DOWNLOAD_DIR = Path(
        os.environ.get("LUCYD_TELEGRAM_DOWNLOAD_DIR")
        or data_dir / "downloads" / "telegram"
    )

    TOKEN_ENV = tg.get("token_env", TOKEN_ENV)
    TOKEN = os.environ.get(TOKEN_ENV, "")
    API_BASE = f"https://api.telegram.org/bot{TOKEN}"

    # The daemon files every inbound message under the owner's user session, so
    # a sender the bridge forwards gets the owner's memory and tools: accepting
    # everyone has to be asked for by name.
    ALLOWED_SENDERS = set(tg.get("allowed_senders", []))
    allow_all = tg.get("allow_all") is True
    ALLOW_ALL = allow_all and not ALLOWED_SENDERS
    if ALLOWED_SENDERS:
        if allow_all:
            log.warning(
                "[telegram] allow_all is ignored: allowed_senders is set, so only its "
                "%d user id(s) are accepted",
                len(ALLOWED_SENDERS),
            )
    elif ALLOW_ALL:
        log.warning(
            "[telegram] allow_all = true: every Telegram user who messages the bot is "
            "accepted and lands in the owner's session, with its memory and tools"
        )
    else:
        log.error(
            "Refusing to start: [telegram] allowed_senders is empty and allow_all is not "
            "true in %s. Set allowed_senders = [<your Telegram user id>], or allow_all = "
            "true to accept every Telegram user into the owner's session",
            config_path,
        )
        sys.exit(1)

    CHUNK_LIMIT = tg.get("text_chunk_limit", CHUNK_LIMIT)
    POLL_TIMEOUT = tg.get("poll_timeout", POLL_TIMEOUT)
    HTTP_TIMEOUT = tg.get("http_timeout", HTTP_TIMEOUT)
    CONNECT_TIMEOUT = tg.get("http_connect_timeout", CONNECT_TIMEOUT)
    INBOUND_TIMEOUT = tg.get("inbound_timeout", INBOUND_TIMEOUT)
    RECONNECT_INITIAL = tg.get("reconnect_initial", RECONNECT_INITIAL)
    RECONNECT_MAX = tg.get("reconnect_max", RECONNECT_MAX)
    RECONNECT_FACTOR = tg.get("reconnect_factor", RECONNECT_FACTOR)
    RECONNECT_JITTER = tg.get("reconnect_jitter", RECONNECT_JITTER)
    MEDIA_GROUP_DELAY = tg.get("media_group_delay", MEDIA_GROUP_DELAY)
    MAX_ATTACHMENT_BYTES = tg.get("max_attachment_bytes", MAX_ATTACHMENT_BYTES)
    ERROR_CHAT_ID = tg.get("error_chat_id", ERROR_CHAT_ID)
    EXIT_SOCKET = data.get("bridges", {}).get("exit_socket", "")
    if EXIT_SOCKET:
        log.info(
            "Every text, caption and file name passes the exit filter at %s",
            EXIT_SOCKET,
        )

    # [telegram.contacts] section
    contacts = tg.get("contacts", {})
    for name, uid in contacts.items():
        ID_TO_NAME[uid] = name

    log.info("Loaded telegram config from %s (%d contacts)", config_path, len(contacts))


# ─── Main ─────────────────────────────────────────────────────────


async def _start_outbound_server() -> web.AppRunner:
    """Bind the outbound /send server on the conventional telegram port.

    Port and attachment cap come from the daemon-side
    ``bridge_client.BRIDGE_LIMITS`` row — the single source of truth for
    the bridge contract. The bearer callers must present is the daemon's own,
    from the variable ``[http] token_env`` names, because that is the one
    ``bridge_client.send_to_user`` sends. chat_id is resolved from the
    [telegram.contacts] section already parsed by load_config() into
    ID_TO_NAME. Single-tenant single-user assumption: exactly one contact.
    """
    token = _daemon_token()
    if not token:
        named = HTTP_TOKEN_ENV or "[http] token_env"
        log.error("%s not set; outbound server refusing to start", named)
        raise RuntimeError(f"{named} required for outbound server")
    if not ID_TO_NAME:
        log.error(
            "No [telegram.contacts] configured; outbound server refusing to start"
        )
        raise RuntimeError("No telegram contact configured for proactive outbound")
    if len(ID_TO_NAME) > 1:
        log.warning(
            "Multiple telegram contacts configured (%d); outbound will use first key",
            len(ID_TO_NAME),
        )
    chat_id = next(iter(ID_TO_NAME.keys()))
    from bridge_client import BRIDGE_LIMITS

    limits = BRIDGE_LIMITS["telegram"]
    app = build_outbound_app(
        token=token,
        recipient=chat_id,
        send_text=partial(send_text, via="send"),
        send_attachment=send_attachment,
        max_attachment_bytes=limits["max_attachment_bytes"],
        caption_limit=CAPTION_LIMIT,
    )
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", limits["port"])
    await site.start()
    log.info(
        "Telegram outbound server listening on 127.0.0.1:%d (chat_id=%d)",
        limits["port"],
        chat_id,
    )
    return runner


async def main() -> None:
    # This process holds the daemon bearer and the Telegram bot token in its
    # environment; deny same-uid /proc/environ + ptrace reads before serving.
    set_non_dumpable()

    load_config()

    if not TOKEN:
        sys.exit(f"{TOKEN_ENV} not set")

    runner = await _start_outbound_server()
    try:
        await poll_loop()
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    for _handler in logging.getLogger().handlers:
        _handler.addFilter(RedactBotToken())
    asyncio.run(main())
