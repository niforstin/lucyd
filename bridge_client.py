"""Channel-agnostic outbound delivery to the user's primary bridge.

Tools and HTTP endpoints call ``send_to_user`` to deliver a message to
whatever bridge is configured as primary. Each bridge implements the
same ``POST /send`` contract on a conventional localhost port; this
module is the single source of truth for that contract on the daemon
side.
"""

from __future__ import annotations

import logging
from typing import TypedDict

import httpx

from plugins import strip_audio_tags

log = logging.getLogger(__name__)


class OutboundAttachment(TypedDict):
    """Outbound attachment payload shape — matches what bridges accept."""

    filename: str
    content_type: str
    data_b64: str


# Bridge → conventional outbound port + max attachment size in bytes.
# Adding a bridge: add a row here, implement the /send contract on the
# bridge side, and configure [bridges] primary = "<name>" in lucyd.toml.
BRIDGE_LIMITS: dict[str, dict[str, int]] = {
    "telegram": {"port": 8101, "max_attachment_bytes": 52_428_800},  # 50 MB Bot API cap
    "email": {"port": 8102, "max_attachment_bytes": 20_971_520},  # 20 MB Proton cap
}


class BridgeDeliveryError(Exception):
    """Raised when delivery to the primary bridge fails."""


class BridgeDeliveryTimeout(BridgeDeliveryError):
    """The bridge took the request but did not answer within the client timeout.

    A bridge answers only once its channel accepted the message, and that
    can outlast the timeout on a large upload, so the message may still
    reach the user. Only a read or write timeout is this: a connect or pool
    timeout means the request never reached the bridge, and that is a plain
    failure. A caller that must word the difference (the in-turn
    ``send_message`` sink says "unconfirmed", not "failed") catches this;
    every other caller keeps catching the base class.
    """


async def send_to_user(
    text: str,
    attachments: list[OutboundAttachment],
    primary: str,
    token: str,
    http_client: httpx.AsyncClient,
) -> None:
    """Deliver text + attachments to the user's primary bridge.

    Audio tags belong to the voice (``plugins.AUDIO_TAGS``) and are
    stripped from ``text`` here, so no proactive path — the
    ``send_message`` tool, a literal message posted to
    ``/api/v1/outbound/send`` — can show one on the user's screen.

    Raises ``BridgeDeliveryError`` if the primary is unconfigured,
    unknown, or the HTTP call fails (naming the bridge's own reason when it
    refused the message, e.g. a text its exit filter held back); its subclass
    ``BridgeDeliveryTimeout`` when the bridge took the request but did not
    answer in time.
    """
    readable = strip_audio_tags(text)
    if readable != text:
        log.info(
            "Stripped audio tags from an outbound text (%d → %d chars)",
            len(text),
            len(readable),
        )
        text = readable
    if not primary:
        raise BridgeDeliveryError("no primary bridge configured")
    info = BRIDGE_LIMITS.get(primary)
    if info is None:
        raise BridgeDeliveryError(f"unknown bridge: {primary}")

    url = f"http://127.0.0.1:{info['port']}/send"
    payload = {"text": text, "attachments": attachments}
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    try:
        response = await http_client.post(
            url, json=payload, headers=headers, timeout=15.0
        )
        response.raise_for_status()
    except (httpx.ReadTimeout, httpx.WriteTimeout) as e:
        raise BridgeDeliveryTimeout(f"{primary} delivery unconfirmed: {e}") from e
    except httpx.HTTPStatusError as e:
        raise BridgeDeliveryError(
            f"{primary} delivery failed: {_refusal(e.response) or e}"
        ) from e
    except httpx.RequestError as e:
        raise BridgeDeliveryError(f"{primary} delivery failed: {e}") from e


def _refusal(response: httpx.Response) -> str:
    """The bridge's own reason for a refused message (its JSON ``error``), with the status; "" when it gave none."""
    try:
        body = response.json()
    except ValueError:
        return ""
    reason = body.get("error") if isinstance(body, dict) else None
    return (
        f"{response.status_code}: {reason}"
        if isinstance(reason, str) and reason
        else ""
    )
