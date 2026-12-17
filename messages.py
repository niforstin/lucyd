"""Message type definitions for the internal message format.

Three roles, discriminated by the ``role`` field:

- **UserMessage**: ``{"role": "user", "content": str}``
- **AssistantMessage**: ``{"role": "agent", "text": ..., "tool_calls": ..., "usage": ...}``
- **ToolResultsMessage**: ``{"role": "tool_result", "results": [...]}``

The union ``Message = UserMessage | AssistantMessage | ToolResultsMessage``
is narrowed by mypy via ``msg["role"] == "user"`` checks.

These are TypedDicts — plain dicts at runtime.  No construction change,
no serialization change, no wire format change.

Any role may additionally carry a transient ``_created_at`` holding the
row's persisted timestamp, so a compaction rewrite can re-insert the
messages it retains without re-stamping them, and ``_turn_opener``
(``mark_turn_opener``).  Like every ``_``-prefixed key they are stripped
before persistence and never reach a provider's wire.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any, Literal, NotRequired, TypedDict, cast


class UserMessage(TypedDict):
    """User message.  Content is always ``str`` at rest.

    During image processing, a transient ``_image_blocks`` key may be
    added by the daemon and stripped before persistence
    (``save_state`` filters ``_``-prefixed keys).

    ``synthetic`` marks a ``role='user'`` row the framework authored
    rather than the user: the daily diary-cron prompt, the compaction
    summary/marker rows, the external-trigger anchor, and the agentic
    loop's in-turn ``[system: …]`` hints.  Persisted with the message so
    readers asking "when did the user actually write" (the ``/maintain``
    brief's idle line) can tell the two apart without matching content
    prefixes, and so the transcript renderers — the harvest serializer and
    the compaction summarizer's transcript — leave the row out instead of
    replaying it as the user's words (the summarizer keeps one: the previous
    summary, which it folds forward).  Absent on rows the user wrote.

    ``system_cue`` holds the framework's own per-turn lines for this row:
    a fired turn's situational brief, the voice-reply cue, and the
    identity-changed / quiet-night cues.  They are
    the framework addressing the model, so they are stored beside the user's
    words instead of inside them — ``provider_text`` folds them back in for
    the request, and every other reader of a user row (the harvest
    serializer, the compaction summarizer's transcript, the situational
    brief's snippets) reads ``content`` and therefore reads only what the
    user wrote.  Absent on a turn that carried no cue.

    ``turn_changes`` holds the lines of the session's workspace files that
    changed since the session last saw them (``MessagePipeline._prompt_changes``):
    the system prompt is rendered once per session and keeps its text, so a
    change is told once, on the row of the turn that first sees it, and stays
    in the history as sent. The Anthropic wire sends it as a ``role: system``
    message after the turn's row; every other wire reads it in the row's text
    (``provider_text``). A compaction renders the prompt again and drops it
    from the rows it keeps. Absent on a turn that saw no change.

    ``turn_note`` holds the note the framework gave the turn this row opened
    (recall, the held lines the user's message touches, the session's helper
    reports, the files changed since the agent saw them, the image note:
    ``ContextBuilder.build_turn_note``), as sent, "" when there was none;
    ``turn_tools`` the fingerprint of the tools its request listed
    (``tools_fingerprint``), ``turn_images`` that the row carried images
    on its turn, and ``turn_compaction`` the session's compaction count when
    it opened. Set by the pipeline before the turn's first call
    (``Session.record_turn``); their presence marks a turn whose requests
    only append. The Anthropic wire sends the note, with the row's cues, as a
    turn-scoped system message before each call of the turn and every later
    request keeps those copies byte for byte, so it sends the turn's agent
    rows back as returned, their thinking included, to every later turn under
    the same tools and compaction count (a turn with images not: its images
    leave the row; a compaction that kept the fields, as an image before this
    form does, put another history in front of the turn);
    every other wire sends the current turn's note as its trailer. A
    compaction drops all three from the rows it keeps. Absent on rows of
    turns written before these fields existed and on every row a loop outside
    the pipeline opens.

    ``turn_effort`` holds the effort level the turn's role runs at (its
    section's ``thinking_effort``) and ``turn_withheld`` the names of the
    tools of the request's one list the turn does not offer (``send_message``
    where nobody listens), both set with the others by ``Session.record_turn``
    and dropped with them by a compaction. Every request of a model sends one
    tool list and one top-level effort; the Anthropic wire renders a level
    that differs from the one in force as a per-message effort before the
    row and the withheld tools as a ``tool_removal`` after its note, on every
    request that carries the row. Absent on rows written before they existed.

    ``notice`` marks a hint the agentic loop wrote behind a step's tool
    results (the truncation note, the ``LoopGuard`` nudge). The Anthropic wire sends such a row as a persistent ``role:
    system`` message after the user turn it follows, never as text after
    the ``tool_result`` blocks (Anthropic's stop-reasons page: text there
    draws empty replies); every other wire reads its text. A hint stored
    before the marker existed lacks it and renders as it was sent; the
    final re-ask, which follows the final reply, never carries it.

    ``compaction`` marks the two rows ``SessionManager.compact_session``
    writes in place of the summarized history — the summary and the
    "this conversation was compacted" marker.  Both are ``synthetic`` too,
    but unlike the diary prompt they open no turn and await no reply, so a
    session compacted down to just these two legitimately ends on one:
    ``Session.add_user_message``'s alternation guard and
    ``Session.repair_trailing_user_orphan`` exempt them.  Absent elsewhere.
    """

    role: Literal["user"]
    content: str
    system_cue: NotRequired[str]
    turn_changes: NotRequired[str]
    turn_note: NotRequired[str]
    turn_tools: NotRequired[str]
    turn_images: NotRequired[bool]
    turn_compaction: NotRequired[int]
    turn_effort: NotRequired[str]
    turn_withheld: NotRequired[list[str]]
    synthetic: NotRequired[bool]
    notice: NotRequired[bool]
    compaction: NotRequired[bool]


class AssistantMessage(TypedDict):
    """LLM response message.

    Created by ``LLMResponse.to_internal_message()``, which writes ``model``:
    the configured model that made it, the one a provider compares before it
    replays ``content_blocks`` or ``output_items`` (a row without it, or with
    another model's, is rebuilt from ``text`` and ``tool_calls``); a row a
    pooled key wrote also carries ``key_env``, and its signed thinking goes
    back only under that key; ``key_switched`` marks a row a key answered on
    a request formatted for another key of the pool: that call carried no
    thinking block in front of it, so no request after it carries the
    thinking of a row before it.
    All other fields except ``role`` are optional: ``text`` is absent for
    tool-only responses, ``tool_calls`` absent for text-only,
    ``usage`` stripped during compaction.

    ``attachments`` and ``source_metadata`` are populated only by
    ``SessionManager.append_outbound_to_user`` for cross-session
    proactive outbounds (e.g. ``send_message`` from agent:self into
    user:yourname).
    """

    role: Literal["agent"]
    model: NotRequired[str]
    key_env: NotRequired[str]
    key_switched: NotRequired[bool]
    message_id: NotRequired[
        str
    ]  # the API's id of the response (Anthropic), named by the next request's diagnostics
    text: NotRequired[str]
    tool_calls: NotRequired[list[dict[str, Any]]]
    thinking: NotRequired[str]
    content_blocks: NotRequired[list[dict[str, Any]]]
    output_items: NotRequired[list[dict[str, Any]]]
    usage: NotRequired[dict[str, Any]]
    attachments: NotRequired[list[dict[str, Any]]]
    source_metadata: NotRequired[dict[str, Any]]


class ToolResultEntry(TypedDict):
    """One tool execution result, answering the tool_use id it pairs with."""

    tool_call_id: str
    tool_name: str
    content: str


class ToolResultsMessage(TypedDict):
    """Tool execution results, paired with a preceding assistant's ``tool_calls``."""

    role: Literal["tool_result"]
    results: list[ToolResultEntry]


Message = UserMessage | AssistantMessage | ToolResultsMessage


def tools_fingerprint(tools: list[dict[str, Any]]) -> str:
    """A short digest of the tool schemas a turn's request lists (``UserMessage.turn_tools``).

    The tools come first in every request's prefix: a thinking block returned
    under one tool list is refused under another, so an earlier turn's blocks
    go back only to a turn with the same fingerprint.
    """
    raw = json.dumps(list(tools), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def in_store_order(value: Any) -> Any:
    """*value* with every object's keys in the order the session store keeps them.

    A row is stored as ``jsonb``, which keeps an object's keys shorter first,
    then by their UTF-8 bytes, so a row the daemon loads at a start holds them
    in that order. A tool call's arguments go out on the wire in their key
    order and its tokens follow it: a row held in the order the model wrote it
    renders other bytes after a restart than before, at the same token count,
    and the request misses the prompt cache from that row on.
    A row built in this order is the row a load returns.
    """
    if isinstance(value, dict):
        return {
            k: in_store_order(value[k])
            for k in sorted(value, key=lambda k: (len(k.encode()), k.encode()))
        }
    if isinstance(value, list):
        return [in_store_order(v) for v in value]
    return value


def with_cue(msg: UserMessage) -> str:
    """The user's words, then the turn's cues (``UserMessage.system_cue``).

    The one place the cues are folded back into the message body. Every other
    renderer of a user row reads ``content`` directly and so cannot replay
    framework text as something the user said.
    """
    cue = msg.get("system_cue", "")
    return f"{msg['content']}\n{cue}" if cue else msg["content"]


def provider_text(msg: UserMessage) -> str:
    """What a wire that sends the row as text sends: ``with_cue``, then the turn's ``turn_changes``."""
    changes = msg.get("turn_changes", "")
    text = with_cue(msg)
    return f"{text}\n{changes}" if changes else text


# Transient mark on the row a run of the agentic loop or a single shot opened
# its turn on (``mark_turn_opener``).
_TURN_OPENER = "_turn_opener"


def mark_turn_opener(messages: list[Message]) -> None:
    """Mark the last row as the one this turn opened on, before the turn's first call.

    A provider that must keep the per-turn trailer at one place for the whole
    turn reads it back (``turn_opener_index``): the loop's own rows, its
    ``[system: …]`` hints among them, come after it. A mark left on an earlier
    turn's opener is harmless: the last marked row wins.
    """
    if messages:
        cast(dict[str, Any], messages[-1])[_TURN_OPENER] = True


def turn_opener_index(messages: Sequence[Message]) -> int:
    """The index of the last row ``mark_turn_opener`` marked; the last row when none is."""
    for i in range(len(messages) - 1, -1, -1):
        if cast(dict[str, Any], messages[i]).get(_TURN_OPENER):
            return i
    return len(messages) - 1
