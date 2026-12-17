"""send_message — the agent's way to reach the user outside the final reply.

Offered to ``user`` and ``agent`` turns (``ToolSpec.talkers``), with a
delivery path per turn:

- A live user turn on the chat bridge has an interim sink
  (``tools.interim_sink``, bound by ``MessagePipeline``): the message goes
  out through it as the call is made, ahead of the final reply. Nothing is
  mirrored into the session — the tool call is already a row of the running
  turn.
- An agent turn (``agent:self``, typically following ``schedule_self_task``)
  has no sink and takes the proactive path: bridge delivery, then the
  outbound appended to the user's session via
  ``SessionManager.append_outbound_to_user`` so the user's follow-up reply
  has full context. For generated voice attachments the mirrored text also
  carries the spoken script (``mirror_text``). The cross-session lock is
  acquired via the pipeline's ``get_session_lock`` to serialize against any
  in-flight user turn.
- Anything else — a user turn without a sink (a sub-agent, a silent turn, a
  turn that did not come in over the chat bridge), a system or operator
  turn, a call outside a turn — is refused and nothing is sent. A user turn
  already holds the session lock the proactive path would take, so that
  path would wedge the message loop.

Path and size validation runs before either path.
"""

from __future__ import annotations

import base64
import logging
import mimetypes
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

import bridge_client
from bridge_client import BRIDGE_LIMITS, BridgeDeliveryError, OutboundAttachment
from config import DEFAULT_PRONOUNS, Pronouns
from . import (
    INTERIM_CAP,
    ToolSpec,
    attachment_source_text,
    dispatching_talker,
    interim_sink,
)

if TYPE_CHECKING:
    import asyncio

    import httpx

    from config import Config
    from session import SessionManager

log = logging.getLogger(__name__)


# DI-injected at daemon startup via configure(). Module-level state
# matches the existing tool DI convention (see tools/reminder.py).
_bridges_primary: str = ""
_http_auth_token: str = ""
_user_session_key: str = ""
_allowed_paths: list[str] = []
_http_client: httpx.AsyncClient | None = None
_session_mgr: SessionManager | None = None
_pipeline_lock_factory: Callable[[str], asyncio.Lock] | None = None

# The talker whose turn takes the proactive path: its reply is silent and
# nobody is waiting on it, so the tool delivers and mirrors on its own.
_PROACTIVE_TALKER = "agent"

# The refusal for a turn with neither a sink nor the proactive path: a
# system turn's reply is silent and a sub-agent's goes to the parent, so
# on both the result is the one place the text can still go.
_NO_DELIVERY_PATH = (
    "Error: not sent: send_message has no delivery path on this turn. It delivers "
    "on a live user turn over the chat bridge and on a scheduled agent turn; here "
    "nothing reaches the user — put it in your result."
)


class AttachmentRef(TypedDict):
    """A delivered attachment as the session keeps it: name, size, type and
    path — never the bytes (``AssistantMessage.attachments``)."""

    filename: str
    size: int
    content_type: str
    path: str


def configure(
    config: Config | None = None,
    *,
    bridges_primary: str = "",
    http_auth_token: str = "",
    user_session_key: str = "",
    allowed_paths: list[str] | None = None,
    http_client: httpx.AsyncClient | None = None,
    session_mgr: SessionManager | None = None,
    pipeline_lock_factory: Callable[[str], asyncio.Lock] | None = None,
    **_: object,
) -> None:
    """Wire dependencies. Called once at daemon startup.

    With *config* the description is rendered for the deployment's
    ``[user] pronouns``, as the scheduling tools' are.
    """
    global _bridges_primary, _http_auth_token, _user_session_key, _allowed_paths
    global _http_client, _session_mgr, _pipeline_lock_factory
    _bridges_primary = bridges_primary
    _http_auth_token = http_auth_token
    _user_session_key = user_session_key
    _allowed_paths = allowed_paths or []
    _http_client = http_client
    _session_mgr = session_mgr
    _pipeline_lock_factory = pipeline_lock_factory
    if config is not None:
        TOOLS[:] = [
            replace(spec, description=_description(config.user_pronouns))
            for spec in TOOLS
        ]


def _check_path(path: str) -> str | None:
    """Return error string if path is outside allowed_paths, else None."""
    p = Path(path).resolve()
    for allowed in _allowed_paths:
        try:
            p.relative_to(Path(allowed).resolve())
            return None
        except ValueError:
            continue
    return f"Error: Permission denied (path not in allowed_paths): {path}"


def _bytes_for(byte_value: int) -> str:
    """Render '52428800' as '50 MB' for human-readable tool errors."""
    return f"{byte_value // (1024 * 1024)} MB"


def encode_attachments(
    paths: list[str],
) -> tuple[list[OutboundAttachment], list[AttachmentRef]]:
    """Read the files at *paths* into the bridge's payload shape and the
    session's reference shape (name, size, type and path — never the bytes).

    Shared by both delivery paths; the in-turn sink (``pipeline._InterimSink``)
    imports it, so the same bytes reach the bridge whichever path sends them.
    """
    outbound: list[OutboundAttachment] = []
    refs: list[AttachmentRef] = []
    for path in paths:
        p = Path(path)
        ct, _enc = mimetypes.guess_type(p.name)
        ct = ct or "application/octet-stream"
        data = p.read_bytes()
        outbound.append(
            {
                "filename": p.name,
                "content_type": ct,
                "data_b64": base64.b64encode(data).decode("ascii"),
            }
        )
        refs.append(
            {
                "filename": p.name,
                "size": len(data),
                "content_type": ct,
                "path": str(p),
            }
        )
    return outbound, refs


def mirror_text(text: str, refs: list[AttachmentRef]) -> str:
    """The text a session row keeps for a delivery: *text*, then one
    ``[voice]: <script>`` line per generated audio attachment in *refs*.

    For a generated voice attachment the literal ``text`` is often a bare
    sigil while the actual message is the tts script — the script is
    mirrored too (recorded by ``ToolRegistry.execute`` when the producing
    tool ran), or the agent disclaims knowledge of its own voice message on
    the user's next reply. The rollback mirror of an in-turn delivery
    (``MessagePipeline._mirror_interims``) builds its rows with this too.
    """
    scripts: list[str] = []
    for ref in refs:
        if not ref["content_type"].startswith("audio/"):
            continue
        script = attachment_source_text(ref["path"])
        # A reading's parts are the files of one tts call, each recorded with
        # its whole text: the message keeps that text once.
        if script and script != text and script not in scripts:
            scripts.append(script)
    if not scripts:
        return text
    spoken = "\n".join(f"[voice]: {s}" for s in scripts)
    return f"{text}\n{spoken}" if text else spoken


async def tool_send_message(
    text: str = "",
    attachments: list[str] | None = None,
) -> dict[str, Any]:
    """Deliver a message to the user: through the turn's sink, or proactively."""
    text = (text or "").strip()
    paths = list(attachments or [])

    if not text and not paths:
        return {"text": "Error: text or attachments required", "attachments": []}

    if not _bridges_primary:
        return {"text": "Error: no primary bridge configured", "attachments": []}

    if _http_client is None:
        return {"text": "Error: outbound http client not configured", "attachments": []}

    info = BRIDGE_LIMITS.get(_bridges_primary)
    if info is None:
        return {
            "text": f"Error: unknown primary bridge '{_bridges_primary}'",
            "attachments": [],
        }
    cap = info["max_attachment_bytes"]

    # Validate paths and sizes BEFORE encoding, on both paths.
    for path in paths:
        err = _check_path(path)
        if err:
            return {"text": err, "attachments": []}
        p = Path(path)
        if not p.exists() or not p.is_file():
            return {"text": f"Error: file not found: {path}", "attachments": []}
        size = p.stat().st_size
        if size > cap:
            return {
                "text": (
                    f"Error: attachment {path} is {_bytes_for(size)}; "
                    f"{_bridges_primary} limit is {_bytes_for(cap)}. "
                    "Move the file to a shared location in allowed_paths the user can "
                    "reach and call send_message again with the path quoted in your text."
                ),
                "attachments": [],
            }

    sink = interim_sink()
    if sink is not None:
        return {"text": await sink.deliver(text, paths), "attachments": []}
    if dispatching_talker() != _PROACTIVE_TALKER:
        return {"text": _NO_DELIVERY_PATH, "attachments": []}

    outbound, refs = encode_attachments(paths)

    # Deliver to bridge.
    try:
        await bridge_client.send_to_user(
            text=text,
            attachments=outbound,
            primary=_bridges_primary,
            token=_http_auth_token,
            http_client=_http_client,
        )
    except BridgeDeliveryError as e:
        log.warning("send_message bridge delivery failed: %s", e)
        return {"text": f"Error: bridge delivery failed: {e}", "attachments": []}

    # Append to user session for continuity. Hold the user session's
    # lock so we serialize against any in-flight user turn.
    if _session_mgr and _pipeline_lock_factory and _user_session_key:
        meta = {
            "from": "agent_self_send_message",
            "fired_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        try:
            async with _pipeline_lock_factory(_user_session_key):
                await _session_mgr.append_outbound_to_user(
                    target_key=_user_session_key,
                    text=mirror_text(text, refs),
                    attachment_refs=refs,
                    source_metadata=meta,
                )
        except Exception as e:
            log.warning(
                "send_message session append failed (delivery succeeded): %s", e
            )
            return {
                "text": (
                    f"Sent ({len(refs)} attachment(s)) but failed to append to "
                    f"user session for follow-up continuity: {e}. "
                    f"Consider memory_write to record this outbound."
                ),
                "attachments": [],
            }

    return {
        "text": f"Sent: {len(refs)} attachment(s), {len(text)} chars of text",
        "attachments": [],
    }


def _description(pronouns: Pronouns) -> str:
    """The tool description, naming the user by *pronouns* (``[user] pronouns``)."""
    return (
        "Send a message to the user right now, before your turn ends. In a "
        "conversation your final reply is delivered when your turn ends, which can "
        f"be a minute or more after {pronouns.subject} wrote. Use this when a message "
        "belongs earlier: a short acknowledgment before work that takes a while "
        "(search, files, research, several steps), or a first result while you keep "
        "going. It goes out as you call it. "
        f"Write it to {pronouns.object} directly, the way you speak to {pronouns.object} "
        f"in a reply — never about {pronouns.object} in the third person. "
        "On a voice turn it goes out as voice, the "
        "same as your reply. Your final reply follows it, so don't repeat what you "
        f"already sent. At most {INTERIM_CAP} per turn. In a scheduled task, where nobody is "
        "waiting, this is the only way anything reaches the user. If an attachment "
        "exceeds the bridge's size cap, the tool will fail with the cap and direct "
        "you to move the file to a shared location in your allowed paths and link "
        "to it in your text instead."
    )


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="send_message",
        description=_description(DEFAULT_PRONOUNS),
        input_schema={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Message text"},
                "attachments": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "description": "Absolute file path within allowed_paths",
                    },
                    "default": [],
                },
            },
            "required": ["text"],
        },
        function=tool_send_message,
        talkers=frozenset({"agent", "user"}),
    ),
]
