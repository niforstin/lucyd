"""Shared aiohttp app builder for the bridge ``POST /send`` outbound contract.

Every channel bridge (telegram, email, future whatsapp) starts an
aiohttp listener on its conventional localhost port. The listener
exposes one route — ``POST /send`` — that the daemon calls to
deliver outbound messages.

Bridges customize delivery by passing in their own ``send_text`` /
``send_attachment`` async callables.
"""

from __future__ import annotations

import base64
import hmac
import logging
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypeVar

from aiohttp import web

log = logging.getLogger(__name__)

# The recipient the bridge addresses: a telegram chat_id (int) or an email
# address (str). Opaque to this module — passed straight to the send callables.
_Recipient = TypeVar("_Recipient", int, str)


class Undeliverable(Exception):
    """A message the bridge refuses to deliver, raised by its ``send_text`` /
    ``send_attachment``; the listener answers ``422`` with the reason, which
    names nothing the channel may not carry.

    The Telegram bridge raises it for a text its exit filter held back
    (``[bridges] exit_socket``): the user got a notice instead, and the daemon's
    caller learns why nothing was delivered.
    """


def utf16_len(text: str) -> int:
    """Text length as Telegram counts it: UTF-16 code units.

    Its entity arithmetic (core.telegram.org/api/entities) counts a code point
    in the BMP as one unit and any other — an emoji — as two; ``len()`` counts
    code points, so an emoji-heavy text it puts under a limit can be over it
    on the wire.
    """
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _decode_attachments(
    raw: list[object],
) -> list[tuple[str, bytes]] | web.Response:
    """Decode every ``{filename, data_b64}`` item, or answer 400 naming one.

    The listener's ``{"delivered": true}`` is taken at face value by the
    daemon — ``/api/v1/outbound/send`` records the message and its
    attachments in the user's session on a 200 — so an item that cannot be
    sent has to fail the request instead of being skipped. Returns the
    (filename, bytes) pairs in request order.
    """
    decoded: list[tuple[str, bytes]] = []
    for i, item in enumerate(raw):
        where = f"attachments[{i}]"
        if not isinstance(item, dict):
            return web.json_response(
                {
                    "error": f'{where} must be an object with "data_b64", got '
                    f"{type(item).__name__}"
                },
                status=400,
            )
        filename = item.get("filename", "attachment")
        if not isinstance(filename, str) or not filename:
            return web.json_response(
                {
                    "error": f'{where} "filename" must be a non-empty string, got '
                    f"{type(filename).__name__}"
                },
                status=400,
            )
        where = f"{where} ({filename})"
        data_b64 = item.get("data_b64")
        if not isinstance(data_b64, str) or not data_b64:
            hint = (
                ' — this request carries the bytes in "data", which is the '
                "inbound endpoints' key"
                if "data" in item
                else ""
            )
            return web.json_response(
                {"error": f'{where} needs "data_b64", a non-empty base64 string{hint}'},
                status=400,
            )
        try:
            data = base64.b64decode(data_b64, validate=True)
        except (ValueError, TypeError):
            return web.json_response(
                {"error": f"invalid base64 in {where}"},
                status=400,
            )
        decoded.append((filename, data))
    return decoded


def build_outbound_app(
    *,
    token: str,
    recipient: _Recipient,
    send_text: Callable[[_Recipient, str], Awaitable[None]],
    send_attachment: Callable[
        ..., Awaitable[None]
    ],  # (recipient, path, *, caption="") -> None
    max_attachment_bytes: int,
    caption_limit: int | None = None,
) -> web.Application:
    """Build the aiohttp app implementing POST /send for a bridge.

    ``token`` is the bearer credential the daemon must present
    (typically LUCYD_HTTP_TOKEN). ``recipient`` is the user's channel id
    or address derived from config — single-tenant single-user means it's
    static.

    ``caption_limit`` is the longest text, in UTF-16 code units (``utf16_len``),
    the channel accepts as an attachment caption (Telegram: ``CAPTION_LIMIT``); ``None`` means no
    limit (email, whose caption is the mail body). A longer text is sent
    through ``send_text`` first and the attachments go out uncaptioned.

    ``max_attachment_bytes`` is the bridge's published attachment cap
    (from ``bridge_client.BRIDGE_LIMITS``). The aiohttp app's
    ``client_max_size`` is set to that cap × 4/3 (base64 expansion)
    plus 64 KB JSON-envelope headroom, so a request that fits the
    bridge's advertised limit doesn't get 413'd by aiohttp's 1 MB
    default body cap.
    """

    async def _handle_send(request: web.Request) -> web.Response:
        auth = request.headers.get("Authorization", "")
        expected = f"Bearer {token}"
        if not token or not hmac.compare_digest(auth, expected):
            return web.json_response({"error": "unauthorized"}, status=401)

        try:
            body = await request.json()
        except ValueError:
            return web.json_response({"error": "invalid json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response(
                {
                    "error": 'body must be a JSON object with "text" and/or '
                    f'"attachments", got {type(body).__name__}'
                },
                status=400,
            )

        raw_text = body.get("text", "")
        if not isinstance(raw_text, str):
            return web.json_response(
                {"error": f'"text" must be a string, got {type(raw_text).__name__}'},
                status=400,
            )
        text = raw_text.strip()
        attachments = body.get("attachments", [])
        if not isinstance(attachments, list):
            return web.json_response(
                {
                    "error": '"attachments" must be a list of '
                    "{filename, content_type, data_b64} items, got "
                    f"{type(attachments).__name__}"
                },
                status=400,
            )
        if not text and not attachments:
            return web.json_response(
                {"error": "text or attachments required"},
                status=400,
            )
        decoded = _decode_attachments(attachments)
        if isinstance(decoded, web.Response):
            return decoded

        # Write the decoded attachments to tempfiles and dispatch.
        tmpfiles: list[Path] = []
        try:
            for filename, data in decoded:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    prefix="lucyd-outbound-",
                    suffix=f"-{Path(filename).name}",
                ) as f:
                    f.write(data)
                    tmpfiles.append(Path(f.name))

            if tmpfiles:
                # The text captions the first attachment, the others go
                # uncaptioned. A text over the channel's caption limit, which
                # the channel would refuse, goes out on its own first instead.
                caption = text
                if caption_limit is not None and utf16_len(text) > caption_limit:
                    await send_text(recipient, text)
                    caption = ""
                for p in tmpfiles:
                    await send_attachment(recipient, str(p), caption=caption)
                    caption = ""
            elif text:
                await send_text(recipient, text)

            return web.json_response({"delivered": True}, status=200)
        except Undeliverable as e:
            log.warning("Outbound message not delivered: %s", e)
            return web.json_response({"error": str(e)}, status=422)
        finally:
            for p in tmpfiles:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    log.warning("Failed to delete tempfile %s", p)

    client_max_size = (max_attachment_bytes * 4 // 3) + 65_536
    app = web.Application(client_max_size=client_max_size)
    app.router.add_post("/send", _handle_send)
    return app
