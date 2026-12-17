"""Message processing pipeline for the Lucyd daemon.

Owns the complete message flow: preprocessing → session setup →
context building → agentic loop dispatch → response finalization.
All runtime dependencies are injected explicitly via the constructor.

Public interface:
    process_message()    — entry point called by the daemon's event loop
    get_session_lock()   — per-sender lock for session mutation safety
    monitor_state        — live agentic loop state (read by /api/v1/monitor)
    error_counts         — error type counters (read by /api/v1/status)
    current_session      — session being processed (read by session_status tool)
"""

from __future__ import annotations

import asyncio
import base64
import datetime as _dt
import difflib
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast

import asyncpg
import bridge_client
import exit_filter
import maintain_state
import metrics
import operations
from agentic import LoopConfig, run_agentic_loop, run_single_shot
from attachments import ImageTooLarge, extract_document_text, fit_image
from bridge_client import BridgeDeliveryError, BridgeDeliveryTimeout
from config import USER_CLOCK_FMT, Config, EPHEMERAL_TALKERS, Pronouns, Talker
from context import ContextBuilder, _estimate_tokens
from log_utils import _log_safe, redact_content, set_log_context
from memory import (
    RECALL_FACT_FORMAT,
    MemoryInterface,
    facts_shown,
    inject_recall,
    listed_fact,
    names_a_gone_path,
    recall,
)
from plugins import PluginError, PreprocessorSpec, is_tldr_line, strip_audio_tags
from messages import (
    Message,
    ToolResultsMessage,
    mark_turn_opener,
    provider_text,
    tools_fingerprint,
)
from providers import (
    CacheScope,
    CostContext,
    LLMProvider,
    LLMResponse,
    ModelRefusal,
    SystemPrompt,
)
from session import (
    COMPACTION_MIN_MESSAGES,
    ConsecutiveRoleError,
    Session,
    SessionManager,
    nothing_appended_since_compaction,
    SummaryContinuation,
    opening_stamp,
)
from skills import SkillLoader
from tools import (
    INTERIM_CAP,
    INTERIM_VOICE_NOTE,
    SEND_MESSAGE_TOOL,
    VOICE_TOOL,
    ToolRegistry,
    set_dispatching_session,
    set_dispatching_talker,
    set_interim_sink,
    voicing_reply,
)
from tools.send_message import AttachmentRef, encode_attachments, mirror_text

if TYPE_CHECKING:
    import httpx

    from lucyd import PriorityMessageQueue

log = logging.getLogger("lucyd")


class EmptyReply(RuntimeError):
    """The model answered a turn with nothing: no text and no tool call, so
    the loop recorded no row after the turn's own. The turn fails like any
    other (``MessagePipeline._handle_agentic_error``)."""


# ─── Helpers ─────────────────────────────────────────────────────


def _classify_agentic_error(error: BaseException, fallback: str) -> str:
    """Map an agentic-loop failure to a user-facing ``LUCYD [Info]/[Error]`` notice.

    Provider-agnostic on purpose: classifies on ``getattr(error, "status_code")``
    (every HTTP-based provider error carries it — anthropic's RateLimitError/
    InternalServerError/OverloadedError are all APIStatusError subclasses), never
    on provider-specific exception classes. The one exception class it names is
    the framework's own ``ModelRefusal``, a declined request that came back as
    a success. Anything without a status code — or an unrecognized one —
    returns the configured last-resort ``fallback`` string.

    These are framework notices, not the agent talking; keep them neutral.
    """
    if isinstance(error, ModelRefusal):
        return (
            "LUCYD [Info] - the model declined to answer that message "
            "(a safety check stopped it) — rephrase it, or tell the operator "
            "if it keeps happening."
        )
    status = getattr(error, "status_code", None)
    if not isinstance(status, int):
        return fallback
    if status == 429:
        return "LUCYD [Info] - i'm being rate-limited right now — give it a moment and try again."
    if status == 529:
        return "LUCYD [Info] - the model's overloaded right now — give it a sec."
    if status >= 500:
        return "LUCYD [Error] - upstream model error — try again shortly."
    if status in (401, 403):
        return (
            "LUCYD [Error] - the model rejected the request "
            "(auth or credit/quota issue) — this needs the operator."
        )
    if 400 <= status < 500:
        return (
            "LUCYD [Error] - that request couldn't be processed — it may be too large, "
            "an unsupported file, or a credit/quota issue."
        )
    return fallback


# Max chars of cleaned semantic text kept per recent-exchange line in the
# situational brief. The budget applies to stripped content, not raw
# JSON + metadata overhead.
_BRIEF_SNIPPET_CHARS = 400
# Leading timestamp header the pipeline prepends to every user turn,
# e.g. "[Thu, 21. May 2026 - 21:33 UTC]\n".
_TS_PREFIX_RE = re.compile(r"^\[[^\]]*\]\n")
# Attachment metadata prefix that precedes real content, e.g.
# "[voice message, saved: /tmp/...oga]: " (see plugins.py transcription wrap).
# The "saved:" + closing "]:" discriminates it from ordinary bracketed text.
_ATTACHMENT_PREFIX_RE = re.compile(r"^\[[^\]]*saved:[^\]]*\]:\s*")
# Inbound-was-voice marker. Two shapes reach here: the transcription wrap
# "[voice message, saved: …]: …" (plugins.transcribe_audio_attachments) and,
# when STT failed, the critical-preprocessor fallback "[voice message
# received — transcription unavailable]" that both STT plugins register and
# _run_preprocessors applies. Matched per line because the wrap is appended
# after any typed caption.
_VOICE_INBOUND_RE = re.compile(r"^\[voice message", re.M)
# Per-turn reply-modality cue for a voice turn. The envelope above already
# reaches the agent's context, but only as attachment metadata — this is the
# line that makes it guidance. Voice in → voice out is the agent's to honour
# first; the framework also enforces it (_voice_backstop speaks a text-only
# reply). The cue says so — the model should know what the system does with
# its output rather than discover it. ``{subject}`` is the user's subject
# pronoun (_voice_reply_cue).
_VOICE_REPLY_CUE = (
    "[system: {subject} sent this as a voice message — reply with voice: call tts "
    "with what you'd say, written for the ear. If you send text only, the "
    "framework speaks it for you as-is (markup and emoji stripped), so make "
    "sure it reads aloud well.]"
)
# A memory_write result lists the live facts nearest the one it stored, each
# line ending "[#id, YYYY-MM-DD…]" (memory._format_fact).
_LISTED_FACT_RE = re.compile(r"\[#(\d+), \d{4}-\d{2}-\d{2}")
# Its first line opens with the rows the write left live and retired
# (memory_write._rows_tag): "Stored [#9315]: …", "Updated [#9400; retired #9315, #9316]: …".
_WRITTEN_ROWS_RE = re.compile(
    r"(?:Stored|Updated|Already known) \[#(\d+)(?:; retired ((?:#\d+, )*#\d+))?\]: "
)
_NEIGHBOURS_CUE = (
    "[system: Your memory_write results {where} listed live facts near what you "
    "wrote, and these are still live: {ids}.{unread}Read each one as a claim against the "
    "conversation and the facts written after it — a fact that says something was "
    "done, resolved, confirmed or decided may have been reopened since. One whose claim "
    "no longer holds — wrong, or a status, plan or date that has moved on — retire now "
    "with memory_forget(ids=[…]). One whose decision still holds but which states a "
    "price, figure, date, name or count that has since changed is recalled whole, the old "
    "detail with it: memory_write it again as it stands now, then retire the old id. "
    "Keep one as it is only when all of it still holds. If every one still holds, close "
    "as you would have.]"
)
# Asked once per fact at a maintenance turn's close (_gone_paths_check): the
# live facts that name a path in the agent's workspace that no longer exists.
_GONE_PATHS_CUE = (
    "[system: These live facts of yours name a path in your workspace that no longer "
    "exists:\n{lines}\nOne whose point still holds with the file moved or renamed: "
    "memory_write it again with the path as it stands now, then retire the old id. One "
    "that no longer holds: retire it with memory_forget(ids=[…]). Keep one as it is only "
    "when its path is meant to exist again.]"
)
# The most such facts one close lists; the rest wait for the next maintenance turn.
_GONE_PATHS_PER_CLOSE = 20
# The workspace file the diary prompt has the nightly turn rewrite. A pass
# earlier in the night can write it first, and the diary turn then reads it as
# done (_diary_refresh_check).
_DIARY_REFRESHED_FILE = "CONTEXT.md"
# ``reason`` the forced nightly path records when it discards its own diary
# turn (Session.truncate_messages → a ``discard`` event), and the key
# _last_diary_turn_at queries for "when did the previous diary turn run".
_DIARY_TURN_REASON = "diary_turn"
# Audio suffixes a tts turn produces; any other attachment (a PDF, an image)
# is not a voice reply.
_AUDIO_SUFFIXES = frozenset({".mp3", ".ogg", ".oga", ".opus", ".wav", ".m4a"})
_MD_MARKUP_RE = re.compile(r"[*_`#>~]+|^\s*[-•]\s+", re.M)
# A markdown link speaks as its label; the tts plugin would otherwise drop
# the bracketed label as an unknown voice-direction tag.
_MD_LINK_RE = re.compile(r"\[([^\[\]\n]+)\]\([^)\s]+\)")
_URL_RE = re.compile(r"https?://\S+")
_EMOJI_RE = re.compile(
    "[\U0001f000-\U0001faff\U00002600-\U000027bf\U0001f900-\U0001f9ff\ufe0f\u200d]",
)
# Collapse runs of whitespace to single spaces (was done in SQL before).
_WS_RE = re.compile(r"\s+")
# What a spoken reply loses and the screen keeps: a list or code, whole, and
# the links out of the prose. The tts tool result gives the agent the same
# test for text beside its own voice note ("a list, a link, a number, a file,
# code"); numbers are heard fine and files travel as attachments.
_SCREEN_BLOCK_RE = re.compile(r"```|^\s*(?:[-•*]|\d+[.)])\s+\S", re.M)
_MD_LINK_URL_RE = re.compile(r"\[[^\[\]\n]+\]\(([^)\s]+)\)")
# Bridges a person reads as a chat: a message sent mid-turn arrives as one
# more line of the conversation. Email is not one — each interim would be a
# separate email — so a turn that came in over email gets no interim sink.
_CHAT_BRIDGES: frozenset[str] = frozenset({"telegram"})
# The anchor row the rollback mirror gives an emptied session: a failed
# first turn leaves no row for the mirrored interim to follow, and the
# proactive path's anchor ("agent acted on a scheduled task") would be false
# for a message sent mid-turn.
_ROLLED_BACK_ANCHOR = (
    "[external trigger: a turn failed after the agent sent the following message "
    "mid-turn; the message that opened the turn was rolled back]"
)
# Tool calls that are not work, for the time-to-first-message metric's
# ``work`` label: the voice rendering of a reply and the interim delivery
# itself. The same split as the metric's baseline — a turn that called
# anything else is a work turn.
_WORKLESS_TOOLS: frozenset[str] = frozenset({VOICE_TOOL, SEND_MESSAGE_TOOL})


def _has_audio(attachments: list[str]) -> bool:
    return any(Path(a).suffix.lower() in _AUDIO_SUFFIXES for a in attachments)


def _blocks(text: str) -> list[str]:
    """Split text at blank lines, keeping a fenced code block whole."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _closing_tldr(text: str) -> tuple[str, str]:
    """Split off a text's last line when it is a tl;dr (``plugins.is_tldr_line``).

    Returns ``(rest, tl;dr line)``; a text that does not close on one comes
    back whole beside ``""``.
    """
    rest, _, last = text.rstrip().rpartition("\n")
    if not is_tldr_line(last):
        return text, ""
    return rest, last


def _split_for_ear(text: str) -> tuple[str, str]:
    """Split a text reply into what a voice note says and what stays on screen.

    Text beside a voice note is meant for what the user scrolls back to,
    never a restatement of what they just heard: text alongside voice is
    intended, the redundancy is the problem (the shape: the reaction spoken,
    a long outline as text). A block holding a list or a code fence goes to
    the screen whole and is not spoken; a prose block is spoken and its links
    go to the screen, one per line. A closing tl;dr line is read, never
    spoken: it goes to the screen last. Returns ``(voice, screen)``; either may be empty.
    """
    body, tldr = _closing_tldr(text)
    voice: list[str] = []
    screen: list[str] = []
    for block in _blocks(body):
        if _SCREEN_BLOCK_RE.search(block):
            screen.append(block)
            continue
        voice.append(block)
        screen.extend(_MD_LINK_URL_RE.findall(block))
        bare = _URL_RE.findall(_MD_LINK_RE.sub("", block))
        screen.extend(u.rstrip(".,;:!?)") for u in bare)
    if tldr:
        screen.append(tldr)
    return "\n\n".join(voice), "\n\n".join(screen)


def _speakable(text: str) -> str:
    """Reduce a text reply to what a voice should say.

    The reply was written for the eye. Markdown links speak as their label,
    markup and emoji are dropped, bare URLs become "link", whitespace
    collapses — the minimum that keeps a spoken rendering from reading
    punctuation aloud. Audio tags stay: the voice performs them.
    """
    out = _MD_LINK_RE.sub(r"\1", text)
    out = _URL_RE.sub("link", out)
    out = _MD_MARKUP_RE.sub("", out)
    out = _EMOJI_RE.sub("", out)
    return _WS_RE.sub(" ", out).strip()


def _brief_snippet(role: str, content_json: str) -> str:
    """Extract a clean, budgeted text snippet from a stored message.

    ``content_json`` is the raw jsonb string as asyncpg returns it (the
    storage layer round-trips message rows with ``json.loads``; jsonb is not
    auto-decoded). User messages keep their spoken/typed text (``content``),
    stripped of the leading ``[timestamp]`` header and any ``[…saved: /path]:``
    attachment prefix so a load-bearing clause isn't crowded out by metadata.
    The turn's framework cues are not in ``content`` at all
    (``UserMessage.system_cue``), so they cannot reach the brief.
    Agent messages prefer ``text``, fall back to a thinking excerpt, then to a
    ``[tool call: …]`` marker for tool-only turns — never an empty line.
    """
    content: dict[str, Any] = json.loads(content_json)
    if role == "user":
        raw = str(content.get("content", ""))
        raw = _ATTACHMENT_PREFIX_RE.sub("", _TS_PREFIX_RE.sub("", raw))
        text = _WS_RE.sub(" ", raw).strip()
        return text[:_BRIEF_SNIPPET_CHARS] or "[attachment]"
    text = str(content.get("text", "")).strip()
    if not text:
        thinking = str(content.get("thinking", "")).strip()
        if thinking:
            text = f"(thinking) {thinking}"
        else:
            names = [
                str(tc.get("name", "?"))
                for tc in content.get("tool_calls", [])
                if isinstance(tc, dict)
            ]
            text = f"[tool call: {', '.join(names)}]" if names else "[no reply]"
    return _WS_RE.sub(" ", text)[:_BRIEF_SNIPPET_CHARS]


def _voice_reply_cue(pronouns: Pronouns) -> str:
    """The reply-modality cue a live voice turn carries, naming the user by *pronouns*."""
    return _VOICE_REPLY_CUE.format(subject=pronouns.subject)


def _changed_files_phrase(
    changed: list[tuple[str, _dt.datetime]],
    user_tz: _dt.tzinfo,
) -> tuple[str, str]:
    """``"AGENTS.md (Sat, 05. Sep 2026 - 14:05 CEST), …"`` and the pronoun the
    sentence needs for it — shared by the per-turn cue and the compaction note
    so a changed file reads the same wherever the agent meets it."""
    names = ", ".join(
        f"{name} ({when.astimezone(user_tz).strftime(USER_CLOCK_FMT)})"
        for name, when in changed
    )
    return names, ("that file" if len(changed) == 1 else "those files")


def _identity_changed_cue(
    changed: list[tuple[str, _dt.datetime]],
    user_tz: _dt.tzinfo,
    *,
    diary_turn: bool,
    maintain_enabled: bool,
) -> str:
    """The line that tells a memory-writing turn an identity file changed.

    An edit someone else makes to a stable-tier file (``[agent.context]
    stable``) reaches the system prompt on the next turn, and nothing in that
    turn says it happened: what the agent said under the old text is still in
    its history, and the nightly diary turn summarizes a day whose
    conversation may be that old-text statement. Without this cue one rule
    change can reach several of its durable registers as the retired rule
    within hours, some of them loaded every turn, while the only writer told
    is the maintenance brief (``maintain_state.externally_changed``), hours
    later. This is the information the other two writers lack, not a nudge on
    a loaded rule; the changelog it points at is the one place the old text is
    written down.
    Each file carries its change instant on the user's clock so the agent can
    place it against the turn headers. The changelog lives at the bottom of the
    maintenance protocol, so without ``[maintain] enabled`` the cue points at
    the current text instead.
    """
    names, files = _changed_files_phrase(changed, user_tz)
    where = (
        "the changelog at the bottom of MAINTAIN.md says what moved"
        if maintain_enabled
        else "the current text is your system prompt with the changes this "
        "conversation was shown since"
    )
    if diary_turn:
        return (
            f"[system: {names} changed after the last diary turn. Conversation from "
            f"before that may follow the old text — {where}; check it before you carry "
            f"a rule from {files} into what you write now.]"
        )
    return (
        f"[system: {names} changed after your last turn. What you said earlier in this "
        f"conversation may follow the old text — {where}; check it before you restate "
        f"a rule from {files}.]"
    )


def _compaction_identity_note(
    changed: list[tuple[str, _dt.datetime]],
    user_tz: _dt.tzinfo,
) -> str:
    """The line that tells the compaction summarizer an identity file changed
    inside the span it is summarizing.

    The summarizer sees the stable tier as it is NOW and the conversation as
    it WAS, and nothing between the two says a rule moved in the middle, so
    it can fold a conversation into a summary row that states a rule retired
    within that span as the agent's current practice — faithful to the rows,
    blind to the change. The per-turn cue cannot reach it: the diary turn
    that carries it is discarded before the forced compaction runs. Same
    information, handed to the last writer of the agent's memory that lacked
    it. Each file carries its change instant on the
    user's clock so the summarizer can place it against the turn headers.
    """
    names, files = _changed_files_phrase(changed, user_tz)
    return (
        f"Note: {names} changed inside the span you are summarizing. What was said "
        f"before that about a rule from {files} describes the rule as it stood then — "
        "write it as the rule as it stood on that day, never as current practice; the "
        "current text is the one in your system prompt."
    )


def _quiet_night_cue(
    since: _dt.datetime,
    user_tz: _dt.tzinfo,
    *,
    pronouns: Pronouns,
) -> str:
    """The line that tells the diary turn nothing happened since the last one.

    The diary prompt orders a full rewrite of CONTEXT.md every night and gives
    the turn no way to know whether anything happened since the previous one,
    so on a quiet night the agent judges quietness itself from the index and
    can fill the vacuum: a silent-day line the prompt forbids, or the user's
    mood re-derived from days earlier with nothing in between.
    Whether anything arrived is a fact the framework can measure
    (``maintain_state.user_silent_since``); stated here with what was
    measured, the rewrite has the carry-forward path the prompt lacks. Not a
    nudge on the loaded rule — the rule says overwrite; this says what the
    system knows about tonight. The anchor is rendered on the user's clock,
    like the turn headers.
    """
    when = since.astimezone(user_tz).strftime(USER_CLOCK_FMT)
    return (
        f"[system: Nothing new since the last diary turn ({when}): no message from "
        f"{pronouns.object}, and no workspace file changed that your own passes did not "
        "write. So carry CONTEXT.md forward unchanged; only its "
        '"Last refreshed" line moves. The rest of this pass runs as usual.]'
    )


# How much of the task handed to a sub-agent names its report in the trailer.
_SPAWN_TASK_LABEL_CHARS = 120


def _spawn_reports_note(messages: list[Message], user_tz: _dt.tzinfo) -> str:
    """Name the sub-agent reports the session's history still holds, one line each.

    Recall searches memory and the notes, never the session's own tool
    results, so a report the agent commissioned is in its history with nothing
    pointing at it, and the agent can half-remember what the report named and
    draft around it. Each line gives when the report arrived and the task the
    agent gave the sub-agent — its own words; the reports
    themselves open with "Done." or "Here's the tight rundown" as often as
    with a heading. Only rows still in the list are named: a report a
    compaction removed is no longer there to read. A spawn that ended in an
    ``Error:`` produced no report. A row not yet persisted has no time.
    """
    tasks: dict[str, str] = {}
    lines: list[str] = []
    for msg in messages:
        if msg["role"] == "agent":
            for tc in msg.get("tool_calls", []):
                if tc.get("name") == "sessions_spawn":
                    tasks[str(tc.get("id"))] = str(
                        tc.get("arguments", {}).get("prompt", "")
                    )
        elif msg["role"] == "tool_result":
            for r in msg["results"]:
                if r["tool_name"] != "sessions_spawn" or str(r["content"]).startswith(
                    "Error:"
                ):
                    continue
                task = " ".join(
                    tasks.get(r["tool_call_id"], "").split("\n", 1)[0].split()
                )
                if len(task) > _SPAWN_TASK_LABEL_CHARS:
                    task = task[:_SPAWN_TASK_LABEL_CHARS].rstrip() + "…"
                stamp = msg.get("_created_at")
                if isinstance(stamp, _dt.datetime):
                    lines.append(
                        f"- {stamp.astimezone(user_tz).strftime(USER_CLOCK_FMT)} — {task}"
                    )
                else:
                    lines.append(f"- {task}")
    if not lines:
        return ""
    return "\n".join(
        [
            "Sub-agent reports in your history this session — you commissioned them; "
            "read the one that fits before re-deriving or researching again:",
            *lines,
        ]
    )


# The tools whose result hands the agent what a file says. A call that names a file
# came back with it, a sub-agent's task included: the report carries what the
# sub-agent read.
_SEEING_TOOLS = (
    "read",
    "memory_get",
    "pdf_read",
    "ocr",
    "exec",
    "run_script",
    "sessions_spawn",
)
# A name in a call's arguments: a path segment, a word of a command or a task.
_NAME_TOKEN_RE = re.compile(r"[\w.-]+")
_CHANGED_SHOWN = 3


async def _last_seen_by_name(
    pool: asyncpg.Pool,
    session_id: str,
) -> dict[str, _dt.datetime]:
    """When a seeing tool call that carried each name last came back, this session.

    Read from ``sessions.events``, not the session's message list: a
    compaction folds the history, and every read in it, while the agent goes
    on talking from what the summary kept — a read folded away before its file
    was rebuilt still left the agent holding the older text. A call whose
    result begins
    ``Error:`` saw nothing. The time is the result's row, written when that
    turn finished, so a file changed between the call and the end of its turn
    reads as seen. A name ends where a path, a word or a sentence does.
    """
    rows = await pool.fetch(
        """SELECT r.created_at AS seen_at,
                  (SELECT string_agg(a.value, ' ')
                     FROM jsonb_each_text(tc->'arguments') AS a) AS args
             FROM sessions.events m
            CROSS JOIN LATERAL jsonb_array_elements(m.payload->'tool_calls') AS tc
             JOIN sessions.events r
               ON r.session_id = m.session_id AND r.event_type = 'tool_result'
              AND r.payload->>'tool_use_id' = tc->>'id'
            WHERE m.session_id = $1 AND m.event_type = 'message'
              AND m.payload->>'role' = 'agent'
              AND tc->>'name' = ANY($2::text[])
              AND NOT starts_with(COALESCE(r.payload->>'content', ''), 'Error:')""",
        session_id,
        list(_SEEING_TOOLS),
    )
    seen: dict[str, _dt.datetime] = {}
    for row in rows:
        at: _dt.datetime = row["seen_at"]
        for token in _NAME_TOKEN_RE.findall(row["args"] or ""):
            name = token.rstrip(".-")
            if name not in seen or at > seen[name]:
                seen[name] = at
    return seen


def _changed_since_seen(
    workspace: Path,
    watched_paths: list[str],
    self_writes: Path,
    seen: dict[str, _dt.datetime],
) -> list[tuple[str, _dt.datetime, _dt.datetime]]:
    """The watched files someone else changed after the agent last saw them.

    *watched_paths* (``[agent.context] watched_paths``) are the files another
    process rebuilds and the agent reads whole — a notes keeper's builds, not
    its filed notes: notes the agent only grepped would crowd the rebuilt
    files out of the three-line cap. Each one whose name a seeing call carried
    (*seen*, ``_last_seen_by_name``) and whose mtime is later is listed as
    (workspace-relative path, change, last seen); a file still exactly as the
    agent's own ``write``/``edit``, or an ``exec``/``run_script`` child of
    its, left it is the agent's, not a change (``maintain_state.own_writes``).
    """
    changed: list[tuple[str, _dt.datetime, _dt.datetime]] = []
    for rel in maintain_state.watched_files(workspace, watched_paths):
        seen_at = seen.get(Path(rel).name)
        if seen_at is None:
            continue
        try:
            mtime = (workspace / rel).stat().st_mtime
        except FileNotFoundError:
            continue
        at = _dt.datetime.fromtimestamp(mtime, _dt.timezone.utc)
        if at > seen_at:
            changed.append((rel, at, seen_at))
    own = maintain_state.own_writes(
        workspace, self_writes, [rel for rel, _, _ in changed]
    )
    return [c for c in changed if c[0] not in own]


def _changed_since_seen_note(
    changed: list[tuple[str, _dt.datetime, _dt.datetime]],
    user_tz: _dt.tzinfo,
) -> str:
    """Name the files someone else changed after the agent last saw them, for the turn trailer.

    The agent cannot know a file changed under it: without this it tells the
    user what a file says from a sub-agent's report on a version that has
    since been rebuilt. The three it saw most recently are named, as the turn
    headers place time.
    """
    if not changed:
        return ""
    shown = sorted(changed, key=lambda c: c[2], reverse=True)[:_CHANGED_SHOWN]
    return "\n".join(
        [
            "Files someone else changed after you last saw them this session (by a tool or a "
            "sub-agent's report), as of this turn's start — what you hold of them is the older "
            "text; read the file again before you say what it contains:",
            *(
                f"- {rel} — changed {at.astimezone(user_tz).strftime(USER_CLOCK_FMT)}, "
                f"last seen {seen_at.astimezone(user_tz).strftime(USER_CLOCK_FMT)}"
                for rel, at, seen_at in shown
            ),
        ]
    )


# One conversation is a run of the user's messages with no gap this long
# between two of them: gaps inside a conversation are mostly under 30 minutes
# and few fall between 30 and 60, so an hour separates conversations.
_SITTING_GAP = _dt.timedelta(minutes=60)
_HELD_PER_TURN = 2
_HELD_LABEL_CHARS = 100
_HELD_DATE_HORIZON = _dt.timedelta(hours=72)
_HELD_TERM_MIN_CHARS = 4
_HELD_MARKUP_RE = re.compile(r"[*`]+")
_HELD_WORD_RE = re.compile(r"\w[\w.\-]*\w|\w")
# Where a capital is orthography, not a name: a sentence start, a new
# (sub-)bullet line, the first word inside quotes.
_HELD_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n|[„“”\"«»]")
# Words English capitalises though they name nothing a held line is about:
# weekdays and months (the date is the other trigger), languages and
# nationalities ("in German" would fire a line about German wording on a
# message about an English intro).
_ORTHOGRAPHIC_CAPITALS = frozenset(
    (
        "monday tuesday wednesday thursday friday saturday sunday "
        "montag dienstag mittwoch donnerstag freitag samstag sonntag "
        "january february march april june july august september october november december sept "
        "januar februar märz juni juli oktober dezember "
        "english german austrian swiss french italian spanish deutsch englisch"
    ).split()
)
_MONTH_NUMBERS = {
    name: n
    for n, name in enumerate(
        (
            "jan",
            "feb",
            "mar",
            "apr",
            "may",
            "jun",
            "jul",
            "aug",
            "sep",
            "oct",
            "nov",
            "dec",
        ),
        1,
    )
}
_HELD_EN_DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|"
    r"December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\.?\s+(\d{1,2})\b"
)
_HELD_DE_DATE_RE = re.compile(r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(?!\d)")
_HELD_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
# A day-and-month date names the coming occurrence unless it lies this far
# back: "Oct 15" read in late December is last October, not next.
_HELD_YEAR_BACK = _dt.timedelta(days=183)


def _held_lines(context_text: str, pronouns: Pronouns) -> list[str]:
    """The bullets under ``## Holding for <object>``, markup stripped.

    The section is the agent's own (the diary prompt and MAINTAIN.md keep it);
    a deployment without it holds nothing. A bullet runs from its ``- `` to
    the next one; its sub-bullets and continuation lines join it, each on
    its own line.
    """
    heading = re.search(
        rf"^## Holding for {re.escape(pronouns.object)}[ \t]*$",
        context_text,
        re.M | re.I,
    )
    if heading is None:
        return []
    lines: list[str] = []
    for raw in context_text[heading.end() :].splitlines():
        if raw.startswith("#"):
            break
        if raw.startswith("- "):
            lines.append(raw[2:])
        elif lines and raw.strip():
            lines[-1] += "\n" + raw.strip()
    return [_HELD_MARKUP_RE.sub("", line) for line in lines]


def _held_terms(line: str) -> dict[str, str]:
    """The words of *line* that can tie it to the user's message: match key → as written.

    A code in capitals (PROMO) is matched in any case — a voice transcript
    writes it lower-case. A capitalised word inside a sentence (a product or
    place name) or a word with a digit is matched only as written, so
    the "Data Act" line does not fire on "the data". Weekday, month and
    language names are left out (``_ORTHOGRAPHIC_CAPITALS``).
    """
    terms: dict[str, str] = {}
    for sentence in _HELD_SENTENCE_RE.split(line):
        for i, word in enumerate(_HELD_WORD_RE.findall(sentence)):
            if (
                len(word) < _HELD_TERM_MIN_CHARS
                or word.lower() in _ORTHOGRAPHIC_CAPITALS
            ):
                continue
            if word.isupper() and word.isalpha():
                terms.setdefault(word.lower(), word)
            elif any(c.isdigit() for c in word) or (i > 0 and word[0].isupper()):
                terms.setdefault(word, word)
    return terms


def _held_dates(line: str, today: _dt.date) -> list[_dt.date]:
    """The calendar dates *line* names: "Oct 15", "15.10.", "2026-10-15"."""
    parts: list[tuple[int | None, int, int]] = [
        (None, _MONTH_NUMBERS[m.group(1)[:3].lower()], int(m.group(2)))
        for m in _HELD_EN_DATE_RE.finditer(line)
    ]
    parts += [
        (None, int(m.group(2)), int(m.group(1)))
        for m in _HELD_DE_DATE_RE.finditer(line)
    ]
    parts += [
        (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        for m in _HELD_ISO_DATE_RE.finditer(line)
    ]
    dates: list[_dt.date] = []
    for year, month, day in parts:
        try:
            date = _dt.date(year or today.year, month, day)
        except ValueError:
            continue
        if year is None and date < today - _HELD_YEAR_BACK:
            date = date.replace(year=date.year + 1)
        dates.append(date)
    return dates


def _held_days_ahead(line: str, at: _dt.datetime, user_tz: _dt.tzinfo) -> int | None:
    """How many days after *at*'s own day the nearest later date *line* names lies; None without one.

    Today's date is left out: in a held line it is nearly always when
    something happened ("drafted Oct 6"), not what is coming.
    """
    today = at.astimezone(user_tz).date()
    ahead = [(date - today).days for date in _held_dates(line, today) if date > today]
    return min(ahead, default=None)


def _held_dated_soon(line: str, at: _dt.datetime, user_tz: _dt.tzinfo) -> bool:
    """Whether *line* names a day after *at*'s own, within the horizon."""
    days = _held_days_ahead(line, at, user_tz)
    return days is not None and days <= _HELD_DATE_HORIZON.days


def _user_words(msg: Message) -> set[str]:
    """The words of a user row as written and lower-cased, its stamp and attachment prefix off."""
    text = _ATTACHMENT_PREFIX_RE.sub(
        "", _TS_PREFIX_RE.sub("", str(msg.get("content", "")))
    )
    words = _HELD_WORD_RE.findall(text)
    return set(words) | {word.lower() for word in words}


def _recall_query(text: str) -> str:
    """What recall searches for a user row's *text*: the user's words alone.

    The leading ``[timestamp]`` header and any ``[..saved: /path]:``
    attachment prefix are stripped (the same things ``_brief_snippet``
    strips), so retrieval isn't polluted by metadata tokens the user never wrote;
    the turn's cues never enter the row's text. The same text gives the same
    query, so the message before reads its embedding from the cache.
    """
    return _ATTACHMENT_PREFIX_RE.sub("", _TS_PREFIX_RE.sub("", text)).strip()


def _user_message_before(messages: list[Message], now: _dt.datetime) -> str:
    """The user's message before the turn's own, as recall searches it, when both are one conversation; else "".

    The turn's own row is the session's last user row; a framework row there
    (the diary prompt) has none. The one before is the last user row the user
    wrote before it (framework rows, ``synthetic``, are skipped), and counts
    when less than ``_SITTING_GAP`` lies between the two, as the held lines
    count a conversation. A row not yet stamped reads as *now*.
    """
    users = [msg for msg in messages if msg["role"] == "user"]
    if not users or users[-1].get("synthetic", False):
        return ""
    prior = [msg for msg in users[:-1] if not msg.get("synthetic", False)]
    if not prior:
        return ""
    own, before = users[-1].get("_created_at"), prior[-1].get("_created_at")
    own_at = own if isinstance(own, _dt.datetime) else now
    before_at = before if isinstance(before, _dt.datetime) else now
    if own_at - before_at >= _SITTING_GAP:
        return ""
    return _recall_query(str(prior[-1].get("content", "")))


def _held_lines_note(
    context_text: str,
    messages: list[Message],
    now: _dt.datetime,
    user_tz: _dt.tzinfo,
    pronouns: Pronouns,
) -> str:
    """Name the held lines this user turn touches, for the turn trailer.

    The agent's CONTEXT.md keeps what it holds for the user under ``## Holding
    for <object>``; it is in the system prompt on every turn and the agent
    leads with it at the top of the user's next opening (AGENTS.md). On a
    focused opener the agent rightly holds back, and then nothing points at a
    held line again: a caveat held for a topic can sit in the file through a
    whole conversation about that topic.

    A line is named when the user's message carries one of its terms
    (``_held_terms``), in the file's order. A line that names a date still
    ahead does not wait for a term the user may never say: the opener names
    it, the nearest date first and before any term match, and the user's
    second message names one dated within the next three days that the opener
    had no slot for. Each line at most once per conversation (a run of the
    user's messages without an ``_SITTING_GAP`` silence), two per turn. Stateless:
    the conversation's earlier turns are replayed from the history, so a
    restart changes nothing; a compaction that folds the conversation's
    start can name a line a second time.
    """
    held = _held_lines(context_text, pronouns)
    if not held:
        return ""
    turns: list[tuple[Message, _dt.datetime]] = []
    for msg in messages:
        if msg["role"] == "user" and not msg.get("synthetic", False):
            stamp = msg.get("_created_at")
            turns.append((msg, stamp if isinstance(stamp, _dt.datetime) else now))
    if not turns:
        return ""
    start = len(turns) - 1
    while start > 0 and turns[start][1] - turns[start - 1][1] < _SITTING_GAP:
        start -= 1
    terms = {line: _held_terms(line) for line in held}
    named: set[str] = set()
    picked: list[tuple[str, str]] = []
    for position, (msg, at) in enumerate(turns[start:]):
        words = _user_words(msg)
        candidates: list[tuple[str, str]] = []
        if position == 0:
            dated = [
                (days, line)
                for line in held
                if (days := _held_days_ahead(line, at, user_tz)) is not None
            ]
            candidates = [
                (line, f"dated {days} day{'' if days == 1 else 's'} ahead")
                for days, line in sorted(dated, key=lambda entry: entry[0])
            ]
        for line in held:
            hits = [shown for key, shown in terms[line].items() if key in words]
            if hits:
                reason = f"{pronouns.possessive} message names {', '.join(hits)}"
            elif position == 1 and _held_dated_soon(line, at, user_tz):
                reason = f"dated within {_HELD_DATE_HORIZON.days} days"
            else:
                continue
            candidates.append((line, reason))
        picked = []
        for line, reason in candidates:
            if line in named or any(line == taken for taken, _ in picked):
                continue
            picked.append((line, reason))
            if len(picked) == _HELD_PER_TURN:
                break
        named.update(line for line, _ in picked)
    if not picked:
        return ""
    rendered: list[str] = []
    for line, reason in picked:
        label = " ".join(line.split())
        if len(label) > _HELD_LABEL_CHARS:
            label = label[:_HELD_LABEL_CHARS].rstrip() + "…"
        rendered.append(f"- {label} — {reason}")
    return "\n".join(
        [
            f"Lines you are holding for {pronouns.object} in {_DIARY_REFRESHED_FILE} that this "
            "turn touches — yours to raise now or to keep holding; each is named once per "
            "conversation:",
            *rendered,
        ]
    )


def _neighbours_left_live(
    rows: list[Message], carried: Sequence[int] = ()
) -> list[int]:
    """The fact ids the turn's memory_write results listed as nearest live
    facts, in order, then the *carried* ids (listed in earlier turns and held
    for this one), less every id a memory_forget call of the turn named and
    every row the turn's own writes left live or retired.

    The call's ``ids`` are read, not its result: a twin-walk forget of a
    hundred facts can outrun the registry's result truncation. A write's
    rows are the ``[#id; retired …]`` its result opens with, so the close
    never asks about a fact the turn itself just wrote.
    """
    listed: dict[int, None] = {}
    settled: set[str] = set()  # forgotten, or written by this turn
    for row in rows:
        if row["role"] == "agent":
            for tc in row.get("tool_calls", []):
                ids = (
                    tc.get("arguments", {}).get("ids")
                    if tc.get("name") == "memory_forget"
                    else None
                )
                if isinstance(ids, list):
                    settled.update(str(i) for i in ids)
        elif row["role"] == "tool_result":
            for result in row["results"]:
                if result["tool_name"] == "memory_write":
                    head, _, neighbours = result["content"].partition("\n")
                    listed.update(
                        dict.fromkeys(
                            int(i) for i in _LISTED_FACT_RE.findall(neighbours)
                        )
                    )
                    written = _WRITTEN_ROWS_RE.match(head)
                    if written is not None:
                        settled.add(written.group(1))
                        settled.update(
                            i.lstrip("#")
                            for i in (written.group(2) or "").split(", ")
                            if i
                        )
    listed.update(dict.fromkeys(carried))
    return [i for i in listed if str(i) not in settled]


def _diary_refresh_cue(written_at: _dt.datetime | None, user_tz: _dt.tzinfo) -> str:
    """What a diary turn closing without having written CONTEXT.md is asked.

    *written_at* is the file's last write, ``None`` when there is no file.
    """
    if written_at is None:
        state = "the file does not exist"
    else:
        state = (
            f"its last write was {written_at.astimezone(user_tz).strftime(USER_CLOCK_FMT)}, "
            "before this pass began"
        )
    return (
        f"[system: This pass is closing without having written {_DIARY_REFRESHED_FILE} — "
        f"{state}. Its refresh runs every night whatever the other steps found, a file "
        "already written earlier tonight included: do it now.]"
    )


async def _last_diary_turn_at(
    pool: asyncpg.Pool,
    user_session_key: str,
) -> _dt.datetime | None:
    """When the previous diary turn finished; ``None`` if none is on record.

    The forced nightly path discards its own turn once it has run
    (``_discard_diary_turn``), and ``Session.truncate_messages`` records that
    as a ``discard`` event — the one durable trace of a diary turn that
    survives both the compaction and the session closing behind it, which is
    why the query goes by contact rather than by the open session.
    """
    last: _dt.datetime | None = await pool.fetchval(
        """SELECT MAX(e.created_at)
             FROM sessions.events e
             JOIN sessions.sessions s ON s.id = e.session_id
            WHERE s.contact = $1 AND e.event_type = 'discard'
              AND e.payload->>'reason' = $2""",
        user_session_key,
        _DIARY_TURN_REASON,
    )
    return last


def _time_of_day_steer(
    now_local: _dt.datetime,
    sleep_window: tuple[_dt.time, _dt.time] | None,
    *,
    pronouns: Pronouns,
    silent_token: str,
) -> str:
    """One line of time-of-day awareness for a fired turn.

    Inside the user's sleeping window (``[user] sleep_window``, local time,
    start inclusive, end exclusive, may wrap past midnight) it adds an explicit
    don't-disturb steer so a scheduled job never blasts the user at 4am the way
    the absolute-time fix alone couldn't prevent (a job set for a bad hour
    still fires). ``None`` (no window) states the time alone. The way out
    names *silent_token* when there is one.
    """
    line = f"It is {now_local:%H:%M %A} the user's local time."
    if sleep_window is None:
        return line
    start, end = sleep_window
    now = now_local.time()
    asleep = start <= now < end if start < end else (now >= start or now < end)
    if asleep:
        or_silent = f" or {silent_token}" if silent_token else ""
        line += (
            f" That is {pronouns.possessive} sleeping window ({start:%H:%M}–{end:%H:%M}) — "
            "do NOT send a proactive message now unless it is genuinely urgent; hold it "
            f"(reschedule for daytime){or_silent}."
        )
    return line


async def _recent_user_context(
    pool: asyncpg.Pool,
    user_session_key: str,
    max_msgs: int = 6,
    *,
    user_tz: _dt.tzinfo,
    sleep_window: tuple[_dt.time, _dt.time] | None,
    pronouns: Pronouns,
    silent_token: str,
) -> str:
    """Situational brief for a fired reminder / scheduled-task turn.

    A fired ``agent:self`` turn runs in its own ephemeral session and is
    blind to the live user conversation. This surfaces the user's local
    time-of-day (so it won't fire at 4am), recency, and a clipped tail of
    the most recent exchange so the turn weaves its delivery into what's
    actually happening instead of firing context-blind.
    """
    time_line = _time_of_day_steer(
        _dt.datetime.now(user_tz),
        sleep_window,
        pronouns=pronouns,
        silent_token=silent_token,
    )

    # Synthetic user rows (the diary prompt, compaction summaries) are the
    # framework's, not the user's — the same filter the idle gate applies.
    # Without it a reminder firing inside a running diary turn would quote the
    # maintenance prompt back to itself as something the user said.
    rows = await pool.fetch(
        """SELECT m.role, m.content,
                  EXTRACT(EPOCH FROM m.created_at) AS ts
             FROM sessions.messages m
             JOIN sessions.sessions s ON s.id = m.session_id
            WHERE s.contact = $1 AND m.role IN ('user', 'agent')
              AND NOT COALESCE((m.content->>'synthetic')::boolean, false)
            ORDER BY m.created_at DESC
            LIMIT $2""",
        user_session_key,
        max_msgs,
    )
    if not rows:
        return (
            f"{time_line}\n"
            "No recent conversation with the user — if you send, a clean "
            "standalone."
        )
    age_min = int((time.time() - float(rows[0]["ts"])) / 60)
    tail = "\n".join(
        f"  {r['role']}: {_brief_snippet(r['role'], r['content'])}"
        for r in reversed(rows)
    )
    return (
        f"{time_line}\n"
        f"Last user activity {age_min} min ago. Recent exchange (oldest→newest):\n"
        f"{tail}\n"
        f"Weave this turn's message into that conversation if it's still live; "
        f"a clean standalone if it's gone quiet. Never send a context-blind "
        f"canned message."
    )


def _history_tokens(messages: list[Message]) -> int:
    """Estimate tokens in the conversation history the provider receives.

    Counts every message body that gets serialized into the request: user
    content and its framework cues (``messages.provider_text``), agent text +
    tool-call arguments, and tool_result content — so a turn carrying large
    tool outputs (web fetches, file reads) counts in full and emergency
    compaction does not fire late. Still a cl100k estimate
    (``context._estimate_tokens``, up to 1.35 times under Anthropic's own
    count): role/format overhead and thinking blocks are not modelled.
    """
    total = 0
    for m in messages:
        if m["role"] == "user":
            total += _estimate_tokens(provider_text(m))
        elif m["role"] == "agent":
            total += _estimate_tokens(m.get("text", ""))
            for tc in m.get("tool_calls", []):
                total += _estimate_tokens(str(tc.get("arguments", "")))
        elif m["role"] == "tool_result":
            for r in m["results"]:
                total += _estimate_tokens(r["content"])
    return total


def _append(text: str, suffix: str) -> str:
    """Append suffix to text with newline separator."""
    return f"{text}\n{suffix}" if text else suffix


def _is_bare_silent(text: str, tokens: list[str]) -> bool:
    """Check if reply is nothing but a silent token (plus punctuation).

    Distinct from ``_is_silent``: a token attached to substantive text
    silences a turn that chose to say that text; a bare token is only a
    close-out and must not erase an earlier undelivered reply.
    """
    if not text or not tokens:
        return False
    text = text.strip()
    return any(re.fullmatch(rf"{re.escape(token)}\W*", text) for token in tokens)


def _is_silent(text: str, tokens: list[str]) -> bool:
    """Check if reply starts or ends with a silent token.

    Tokens should be word-character strings (letters, digits, underscores).
    """
    if not text or not tokens:
        return False
    text = text.strip()
    for token in tokens:
        # Starts with token
        if re.match(rf"^\s*{re.escape(token)}(?=$|\W)", text):
            return True
        # Ends with token
        if re.search(rf"\b{re.escape(token)}\b\W*$", text):
            return True
    return False


def _normalized(text: str) -> str:
    """*text* whitespace-collapsed and case-folded: the exact-repeat key."""
    return _WS_RE.sub(" ", text).strip().casefold()


def _called_work_tool(messages: list[Message]) -> bool:
    """Whether an agent row in *messages* called a tool outside ``_WORKLESS_TOOLS``."""
    for msg in messages:
        if msg["role"] != "agent":
            continue
        for tc in msg.get("tool_calls", []):
            if tc.get("name") not in _WORKLESS_TOOLS:
                return True
    return False


# ─── Monitor Writer ──────────────────────────────────────────────


class _MonitorWriter:
    """In-memory monitor state tracker for the /api/v1/monitor endpoint.

    Updates a shared dict on the pipeline instead of writing JSON to disk.
    """

    __slots__ = (
        "_state",
        "_contact",
        "_session_id",
        "_trace_id",
        "_model",
        "_turn",
        "_turn_started_at",
        "_message_started_at",
        "_turns",
    )

    def __init__(
        self,
        state: dict[str, Any],
        contact: str,
        session_id: str,
        trace_id: str,
        model: str,
    ):
        self._state = state
        self._contact = contact
        self._session_id = session_id
        self._trace_id = trace_id
        self._model = model
        self._turn = 1
        self._turn_started_at = time.time()
        self._message_started_at = self._turn_started_at
        self._turns: list[dict[str, Any]] = []

    def write(self, state: str, tools_in_flight: list[str] | None = None) -> None:
        self._state.update(
            {
                "state": state,
                "contact": self._contact,
                "session_id": self._session_id,
                "trace_id": self._trace_id,
                "model": self._model,
                "turn": self._turn,
                "message_started_at": self._message_started_at,
                "turn_started_at": self._turn_started_at,
                "tools_in_flight": tools_in_flight or [],
                "turns": self._turns,
                "updated_at": time.time(),
            }
        )

    def on_response(self, response: LLMResponse) -> None:
        duration_ms = int((time.time() - self._turn_started_at) * 1000)
        tool_names = (
            [tc.name for tc in response.tool_calls] if response.tool_calls else []
        )
        self._turns.append(
            {
                "duration_ms": duration_ms,
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "cache_read_tokens": response.usage.cache_read_tokens,
                "cache_write_tokens": response.usage.cache_write_tokens,
                "stop_reason": response.stop_reason,
                "tools": tool_names,
            }
        )
        # The loop runs a response's tool calls whatever its stop label.
        if response.tool_calls:
            self.write("tools", tools_in_flight=tool_names)
        else:
            self.write("idle")

    def on_tool_results(self, results_msg: object) -> None:
        """Advance the turn counter; the results payload itself is unused."""
        self._turn += 1
        self._turn_started_at = time.time()
        self.write("thinking")


# The head of a turn's turn_changes (MessagePipeline._turn_changes): the system
# prompt keeps the text the session opened with, and these lines say what is
# current in its place.
_PROMPT_CHANGES_HEAD = (
    "Changed since this conversation last saw them. The system prompt keeps its "
    "earlier text for this conversation; these lines are current (- earlier, + now):"
)
# A section of a system prompt block opens with "--- <name> ---" (a workspace
# file, an always-on skill, the skills index: ContextBuilder.build); the
# dynamic block has none and is named by its tier.
_SECTION_RE = re.compile(r"^--- (.+?) ---$")
_TIER_NAMES = {
    "stable": "persona files",
    "semi_stable": "memory files and skills",
    "dynamic": "session framing",
}


# The share of a cache entry's lifetime left between a keep-warm refresh and the
# entry's end ([behavior] cache_keep_warm_hours), so a refresh that waits on the
# provider still lands inside the entry's life: 4.5 of Anthropic's 5 minutes,
# 54 of its hour.
_KEEP_WARM_MARGIN = 0.1


@dataclass
class _WarmPrefix:
    """What keep-warm sends again after a live user turn: the request the session's next turn begins with.

    A cache read restarts the lifetime of the entry it reads (Anthropic's
    prompt-caching page), and on the append-only wire the next turn extends
    the request the turn's last call sent: resending the history through the
    turn's last user-role message (``_resume_request``) before that call's
    entry ends keeps the history cached while the user is away.
    """

    session: Session
    role: str
    provider: LLMProvider
    system: SystemPrompt
    tools: list[dict[str, Any]]
    # the turn's tools not offered, which ``tools`` was formatted with
    withheld: list[str]
    # ``tools_fingerprint`` of the tools the turn listed (its ``turn_tools``)
    tools_print: str
    every: float  # seconds from one read of the entry to its refresh
    compaction_count: int  # the session's when the turn's first call went out
    messages: list[dict[str, Any]] = field(default_factory=list)
    until: float = 0.0  # time.monotonic() after which no refresh goes out
    # time.monotonic() of the last request that read or wrote the entry
    touched: float = 0.0
    rows: int = 0  # len(session.messages) when the turn ended
    refreshed: bool = False  # a refresh went out: the next one that writes ends it


class _WarmEntry(TypedDict):
    """What keep-warm needs to go on after a restart (``<data_dir>/keep-warm.json``): a ``_WarmPrefix`` in wall-clock seconds."""

    session: str  # the session's id
    role: str
    withheld: list[str]
    tools: str  # the turn's ``turn_tools``: a restart under another tool list does not resume
    rows: int
    compaction_count: int
    touched: float  # time.time() of the last request that read or wrote the entry
    until: float  # time.time() after which no refresh goes out
    refreshed: bool


def _resume_request(
    provider: LLMProvider, rows: Sequence[Message]
) -> list[dict[str, Any]]:
    """The request a session's next turn begins with: its history through its last user-role message.

    Formatted as that turn formats it, whose own row comes after these: the
    turn just ended goes back as an earlier turn does (on the Anthropic wire
    its agent rows as returned, their thinking included, unless its pictures
    left its row: then rebuilt from their text and tool calls). Its reply and
    the system messages after its last user-role message follow the history
    breakpoint and are left out. Through that message the request is the one
    the turn's last call sent, and for a turn that ended on its note (no call
    sent its last row and result) or carried a picture it is longer by what
    the next turn would write first.
    """
    kept = list(rows)
    while kept[-1]["role"] == "agent":
        kept.pop()
    # Marked as the turn's opening row (on a copy): no agent row in front of
    # it is the current turn's, so each goes back as an earlier turn's does.
    kept[-1] = cast(Message, dict(kept[-1]))
    mark_turn_opener(kept)
    messages = list(provider.format_messages(kept, cache_scope="conversation"))
    while messages and messages[-1]["role"] == "system":
        messages.pop()
    return messages


def _section(lines: list[str], end: int, tier: str) -> str:
    """The name of the section ``lines[end - 1]`` belongs to (``CONTEXT.md``, ``skill: x``), else *tier*'s."""
    for line in reversed(lines[:end]):
        match = _SECTION_RE.match(line)
        if match is not None:
            return match.group(1).split(" (", 1)[0]
    return _TIER_NAMES.get(tier, tier)


def _block_changes(seen: str, live: str, tier: str) -> list[str]:
    """The lines of *live* that differ from *seen*, each run under the section it falls in."""
    before, after = seen.splitlines(), live.splitlines()
    out: list[str] = []
    matcher = difflib.SequenceMatcher(None, before, after, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        out.append(f"{_section(after, j1 + 1 if j2 > j1 else j1, tier)}:")
        out.extend(f"- {line}" for line in before[i1:i2])
        out.extend(f"+ {line}" for line in after[j1:j2])
    return out


def _prompt_changes(seen: list[dict[str, str]], live: list[dict[str, str]]) -> str:
    """What changed from the system prompt blocks *seen* to *live*, tier by tier; "" when nothing did."""
    before = {b["tier"]: b["text"] for b in seen}
    after = {b["tier"]: b["text"] for b in live}
    lines = [
        line
        for tier in (*before, *(t for t in after if t not in before))
        for line in _block_changes(before.get(tier, ""), after.get(tier, ""), tier)
    ]
    return "\n".join([_PROMPT_CHANGES_HEAD, *lines]) if lines else ""


# ─── Message State ───────────────────────────────────────────────


@dataclass
class _MessageState:
    """Internal state bag for process_message phases."""

    text: str
    sender: str
    talker: Talker  # Envelope: who is speaking (user/operator/system/agent)
    trace_id: str
    channel: str = ""  # Inbound channel for log/metric metadata only
    reply_to: str = ""  # Envelope: response routing ("" = caller, "silent")
    session_key: str = ""  # f"{talker}:{sender}" — computed in process_message
    image_blocks: list[dict[str, Any]] = field(default_factory=list)
    session: Session | None = None
    user_msg_idx: int = 0
    session_preexisted: bool = False
    # The model role the turn runs on (config.MODEL_ROLES, or "primary") and
    # the configured model of its section, which answers and bills its calls.
    role: str = "primary"
    model_name: str = ""
    fmt_system: SystemPrompt | None = None
    # The request's tool list, the same for every talker, and the names of
    # those the turn does not offer (_build_context).
    tools: list[dict[str, Any]] = field(default_factory=list)
    withheld: frozenset[str] = frozenset()
    msg_count_before: int = 0
    # Set just before add_user_message, which appends the row before it writes
    # it: from then on a failure leaves this turn's row last in the session.
    user_row_added: bool = False
    response: LLMResponse | None = None
    force_compact: bool = False
    call_type: str = "agentic"  # metering.costs.call_type for this message's turns
    inbound_voice: bool = False  # live user turn arrived as a voice message
    # The turn's note (ContextBuilder.build_turn_note), kept on its row, and
    # the same note as the request trailer of a wire that sends it as text.
    note: str = ""
    trailer: str = ""
    # What the turn's row tells of the workspace files changed since the
    # session last saw them (_turn_changes), and the render it told about,
    # taken as seen once the turn's row stays (_finalize_response); None when
    # the turn told nothing.
    turn_changes: str = ""
    prompt_seen: list[dict[str, str]] | None = None
    cache_scope: CacheScope = "loop"  # TTL class of this turn's cache breakpoints
    # The forced nightly path's diary turn, for its summary to continue
    # (_summary_continuation); None on every other turn.
    continuation: SummaryContinuation | None = None
    # The turn's interim delivery, when someone reads the reply as it happens
    # (_interim_sink_for); None on every other turn.
    sink: _InterimSink | None = None
    # When this turn's user row was added: where time-to-first-message starts.
    user_row_at: float = 0.0
    # When _deliver_reply resolved the final reply: where it ends if no
    # interim went out first.
    resolved_at: float = 0.0
    # time.monotonic() of the send of the turn's last answered call
    # (keep-warm's clock: the entry that call left lives from then).
    last_call_at: float = 0.0
    # The turn called a tool outside _WORKLESS_TOOLS (the metric's label).
    work: bool = False
    # The fact ids the user's turns listed and left live that this maintenance
    # turn takes up for its close (_carry_held_neighbours), and those facts'
    # rows by id: the close lists whole the ones no result of the turn showed.
    carried_neighbours: list[int] = field(default_factory=list)
    carried_facts: dict[int, asyncpg.Record] = field(default_factory=dict)
    # The live facts naming a gone workspace path, not yet asked about, that this
    # maintenance turn's close asks about (_carry_gone_paths, _gone_paths_check).
    gone_path_facts: list[asyncpg.Record] = field(default_factory=list)
    # How often the loop consulted _final_nudge; where the round its first
    # re-ask bought begins in the session's rows (-1: it asked nothing); the
    # fact ids that re-ask named (_round_neighbours_check reads both).
    final_nudges: int = 0
    nudge_round_from: int = -1
    neighbours_asked: list[int] = field(default_factory=list)


@dataclass
class _Interim:
    """One in-turn message the bridge accepted."""

    text: str  # what the model passed: the repeat check and the mirror read it
    refs: list[
        AttachmentRef
    ]  # the attachments as they went out, a spoken message's audio included
    at: float  # when the bridge answered 200


class _InterimSink:
    """Delivers a live user turn's ``send_message`` calls as they are made.

    One per turn, bound to the turn's state and the pipeline (the voice
    backstop, the outbound client, the trace). One delivery, in order: a slot
    is taken before the first await, so a call past ``INTERIM_CAP`` is
    refused without a race; the send lock serializes the bridge calls, so
    parallel calls go out in call order (``asyncio.Lock`` hands out FIFO and
    ``gather`` starts its tasks in call order); on a voice turn a message
    without audio is spoken through ``_voice_backstop``, the same function
    and prose/screen split as the final reply; the bridge is awaited; on its
    200 the message is recorded. The record feeds the loop (the paths that
    leave the final reply's attachments), ``_deliver_reply`` (a final reply
    that repeats an interim word for word goes out silent; a bare silent
    token after a handed-out attachment is a legitimate close), the rollback
    mirror and the time-to-first-message metric. Files earlier tool calls
    produced for the final reply (``hold``) go out first, uncaptioned, in the
    order they were produced: a message handed out later must not overtake
    them — an acknowledgment voiced beside a sub-agent would arrive after the
    answer it announced. A message stands where its newest attachment was made
    (``_made_before``): a held file made after all of them stays for the final
    reply.
    """

    def __init__(self, pipeline: MessagePipeline, ctx: _MessageState) -> None:
        assert (
            pipeline._outbound_http_client is not None
        )  # _interim_sink_for requires one
        self._pipeline = pipeline
        self._ctx = ctx
        self._client = pipeline._outbound_http_client
        self._send_lock = asyncio.Lock()
        self._slots = 0
        # Every path the model handed out, confirmed or not: the bridge answers
        # only once its channel accepted the message, so a timed-out upload is
        # still uploading, and the final reply must not carry it a second time.
        # The audio the backstop renders for a spoken text message is not among
        # them: it is the framework's rendering of the text, never an attachment
        # the model produced, so it can never be on the final reply.
        self._handed_paths: list[str] = []
        # The final reply's attachments before the running tool batch
        # (run_agentic_loop's pending_attachments), in production order, and
        # whether that batch makes a voice call.
        self._held: list[str] = []
        self._batch_voices = False
        self.delivered: list[_Interim] = []
        self.first_delivered_at = 0.0

    def hold(self, paths: list[str], batch_voices: bool) -> None:
        """Record the attachments the final reply carries so far and whether
        the batch about to run makes a voice call (``run_agentic_loop``'s
        ``pending_attachments``)."""
        self._held = paths
        self._batch_voices = batch_voices

    def delivered_paths(self) -> list[str]:
        """The attachment paths the model handed out so far, confirmed or not
        (``run_agentic_loop``'s ``delivered_paths``; to ``_deliver_reply`` a
        non-empty list means an attachment carries the reply)."""
        return list(self._handed_paths)

    def is_repeat(self, text: str) -> bool:
        """Whether *text* equals a delivered interim's, audio tags stripped on
        both sides (they are voice direction, not words), whitespace-collapsed
        and case-folded — exact matching, nothing fuzzy."""
        wanted = _normalized(strip_audio_tags(text))
        return bool(wanted) and any(
            _normalized(strip_audio_tags(d.text)) == wanted for d in self.delivered
        )

    async def deliver(self, text: str, paths: list[str]) -> str:
        if self._slots >= INTERIM_CAP:
            return (
                f"Error: not sent — {INTERIM_CAP} send_message calls is the most a turn "
                "gets, and this turn's are used. Put the rest in your final reply."
            )
        self._slots += 1
        slot = self._slots
        ctx = self._ctx
        config = self._pipeline._config
        async with self._send_lock:
            earlier = self._made_before(paths)
            sent_ahead = await self._send_ahead(earlier, slot) if earlier else 0
            send_text, send_paths = text, paths
            # Voice in -> voice out is met by a note of the model's own that is
            # held for the reply (sent ahead of this message just above) or
            # rendered in this batch: the text beside it stays text, as wanted.
            # Spoken anyway, a path or a long list would be read aloud beside
            # the agent's note. A note an
            # earlier message already took out is not on its way: the answer
            # after a voiced acknowledgment is still spoken.
            note_on_its_way = _has_audio(self._held) or self._batch_voices
            if ctx.inbound_voice and not _has_audio(paths) and not note_on_its_way:
                send_text, send_paths = await self._pipeline._voice_backstop(
                    ctx, text, paths
                )
            outbound, refs = encode_attachments(send_paths)
            try:
                await bridge_client.send_to_user(
                    text=send_text,
                    attachments=outbound,
                    primary=config.bridges_primary,
                    token=config.http_auth_token,
                    http_client=self._client,
                )
            except BridgeDeliveryTimeout as e:
                log.warning(
                    "[%s] Interim %d/%d unconfirmed: %s",
                    ctx.trace_id[:8],
                    slot,
                    INTERIM_CAP,
                    e,
                )
                self._handed_paths.extend(paths)
                return "Unconfirmed: it may still arrive. Don't resend it."
            except BridgeDeliveryError as e:
                log.warning(
                    "[%s] Interim %d/%d not delivered: %s",
                    ctx.trace_id[:8],
                    slot,
                    INTERIM_CAP,
                    e,
                )
                return f"Error: not delivered: {e}"
            now = time.time()
            if not self.delivered:
                self.first_delivered_at = now
            self.delivered.append(_Interim(text=text, refs=refs, at=now))
            self._handed_paths.extend(paths)
            voice_count = sum(1 for path in send_paths if _has_audio([path]))
            file_count = len(send_paths) - voice_count
            log.info(
                "[%s] Interim %d/%d delivered +%.1fs (text %d, voice %d)",
                ctx.trace_id[:8],
                slot,
                INTERIM_CAP,
                now - ctx.user_row_at,
                len(send_text),
                voice_count,
            )
            voice = (
                f", {voice_count} {INTERIM_VOICE_NOTE}{'' if voice_count == 1 else 's'}"
                if voice_count
                else ""
            )
            files = (
                f", {file_count} file{'' if file_count == 1 else 's'}"
                if file_count
                else ""
            )
            # Never INTERIM_VOICE_NOTE here: the harvest reads it as "this
            # call's text was spoken", and a file sent ahead is not this call's.
            ahead = (
                f" The {sent_ahead} file{'' if sent_ahead == 1 else 's'} your earlier tool "
                "calls made went out just before it."
                if sent_ahead
                else ""
            )
            # The result is what the agent reads when it writes the close.
            # Unless it names the silent token, a turn whose message already
            # carried the answer tends to close on a second, content-free one;
            # naming the token prevents that.
            return (
                f"Delivered to {config.user_display_name} (text {len(send_text)} chars"
                f"{voice}{files}).{ahead} Your turn continues. If this message carried "
                "your whole answer, end the turn by replying with the single token "
                f"{config.silent_token} and nothing else. Any other final text reaches "
                f"{config.user_pronouns.object} as a second message, so write one only for "
                "what this message did not say."
            )

    def _made_before(self, paths: list[str]) -> list[str]:
        """The held files a message attaching *paths* must not overtake, in
        production order: those made before its newest attachment. A message
        attaching nothing, or a file that is not held, stands after every held
        file; a held file made after all of its attachments stays for the
        final reply (the parts of a reading, one message carrying the first and
        the last left for the reply: sent ahead, the last arrived first)."""
        held_at = [self._held.index(p) for p in paths if p in self._held]
        end = (
            max(held_at) if held_at and len(held_at) == len(paths) else len(self._held)
        )
        return [
            p
            for p in self._held[:end]
            if p not in self._handed_paths and p not in paths
        ]

    async def _send_ahead(self, paths: list[str], slot: int) -> int:
        """Send *paths* — files earlier tool calls produced for the final
        reply — on their own, uncaptioned, ahead of interim *slot*; return how
        many went out. A file the bridge refused, or that can no longer be
        read, stays on the final reply: late, never lost. An unconfirmed
        upload may still arrive, so it leaves the final reply all the same."""
        ctx = self._ctx
        config = self._pipeline._config
        try:
            outbound, refs = encode_attachments(paths)
        except OSError as e:
            log.warning(
                "[%s] Earlier attachments not sent ahead of interim %d/%d, "
                "left for the final reply: %s",
                ctx.trace_id[:8],
                slot,
                INTERIM_CAP,
                e,
            )
            return 0
        try:
            await bridge_client.send_to_user(
                text="",
                attachments=outbound,
                primary=config.bridges_primary,
                token=config.http_auth_token,
                http_client=self._client,
            )
        except BridgeDeliveryTimeout as e:
            log.warning(
                "[%s] Earlier attachments ahead of interim %d/%d unconfirmed: %s",
                ctx.trace_id[:8],
                slot,
                INTERIM_CAP,
                e,
            )
            self._handed_paths.extend(paths)
            return 0
        except BridgeDeliveryError as e:
            log.warning(
                "[%s] Earlier attachments not sent ahead of interim %d/%d, "
                "left for the final reply: %s",
                ctx.trace_id[:8],
                slot,
                INTERIM_CAP,
                e,
            )
            return 0
        now = time.time()
        if not self.delivered:
            self.first_delivered_at = now
        self.delivered.append(_Interim(text="", refs=refs, at=now))
        self._handed_paths.extend(paths)
        log.info(
            "[%s] %d earlier attachment(s) sent ahead of interim %d/%d +%.1fs",
            ctx.trace_id[:8],
            len(paths),
            slot,
            INTERIM_CAP,
            now - ctx.user_row_at,
        )
        return len(paths)


def _cache_scope_for(talker: Talker, force_compact: bool) -> CacheScope:
    """Which TTL this turn's cache breakpoints carry.

    ``conversation`` (the provider's configured long TTL) only where a human
    may come back within the hour: a live user or operator turn. The nightly
    diary runs inside the user session but is a machine-paced loop with no
    reader inside the hour (``force_compact``), as is every system and agent
    turn — they take the 5m default. The 1h premium on automated passes buys
    nothing, so this split costs less than 1h everywhere.
    """
    if talker in ("user", "operator") and not force_compact:
        return "conversation"
    return "loop"


# ─── Pipeline ────────────────────────────────────────────────────


class MessagePipeline:
    """Core message processing: preprocess → session → context → agentic loop → finalize.

    Takes all runtime dependencies explicitly.  Created once after daemon bootstrap.
    Owns monitor state, error counts, and per-sender session locks.
    """

    def __init__(
        self,
        *,
        config: Config,
        get_provider: Callable[[str], LLMProvider],
        cost_context_for: Callable[[str, str, str], CostContext],
        session_mgr: SessionManager,
        context_builder: ContextBuilder,
        tool_registry: ToolRegistry,
        skill_loader: SkillLoader | None,
        pool: asyncpg.Pool,
        memory_interface: MemoryInterface | None,
        preprocessors: list[PreprocessorSpec],
        queue: PriorityMessageQueue,
        outbound_http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._get_provider = get_provider
        self._cost_context_for = cost_context_for
        self._session_mgr = session_mgr
        self._context_builder = context_builder
        self._tool_registry = tool_registry
        self._skill_loader = skill_loader
        self._pool = pool
        self._memory_interface = memory_interface
        self._preprocessors = preprocessors
        self._queue = queue
        # The client the interim sink reaches the primary bridge with — the
        # daemon's one outbound client. None leaves every turn without a sink.
        self._outbound_http_client = outbound_http_client

        # User wall-clock zone for the per-turn timestamp the agent reads (the
        # same zone a sub-agent's preamble states). Infrastructure stays UTC;
        # the agent's user-facing time is localized.
        self._user_tz = config.user_tz

        # Mutable state — daemon reads via properties
        self._monitor_state: dict[str, Any] = {"state": "idle"}
        self._error_counts: dict[str, int] = {}
        self._current_session: Session | None = None
        self._session_locks: dict[str, asyncio.Lock] = {}
        # One keep-warm task per session key, from a live turn's end to the
        # session's next turn or its close (_start_keep_warm,
        # _cancel_keep_warm, _end_keep_warm).
        self._keep_warm_tasks: dict[str, asyncio.Task[None]] = {}
        session_mgr.on_close(self._end_keep_warm)

    # ── Public interface ─────────────────────────────────────────

    @property
    def monitor_state(self) -> dict[str, Any]:
        return self._monitor_state

    @property
    def error_counts(self) -> dict[str, int]:
        return self._error_counts

    @property
    def current_session(self) -> Session | None:
        return self._current_session

    def get_session_lock(self, sender: str) -> asyncio.Lock:
        """Get or create a per-sender lock for session mutation safety."""
        if sender not in self._session_locks:
            self._session_locks[sender] = asyncio.Lock()
        return self._session_locks[sender]

    # ── Preprocessing ────────────────────────────────────────────

    async def _run_preprocessors(
        self, text: str, attachments: list[Any] | None
    ) -> tuple[str, list[Any] | None]:
        """Run registered preprocessors on inbound message.

        Each preprocessor receives (text, attachments, config) and returns
        (text, attachments). Preprocessors run in plugin-file order.
        A preprocessor claims attachments it handles and passes the rest through.

        Critical preprocessors (e.g. voice transcription) produce fallback
        text on failure so the agent sees an explicit input. Optional
        preprocessors log + metric and continue.

        A failure leaves the attachments themselves alone. The raise means
        this preprocessor's return never landed, so the list handed to it is
        still the live one: the rest of the loop is offered it, and whatever
        no preprocessor claims reaches ``_process_attachments``, which labels
        it. Clearing the list instead destroyed every attachment in the
        message — a photo travelling with a voice note whose transcription
        failed was simply gone.
        """
        if not self._preprocessors or not attachments:
            return text, attachments
        for pp in self._preprocessors:
            _pp_start = time.time()
            try:
                text, attachments = await pp.fn(text, attachments, self._config)
                if metrics.ENABLED:
                    metrics.PREPROCESSOR_TOTAL.labels(
                        name=pp.name, status="success"
                    ).inc()
                    metrics.PREPROCESSOR_DURATION.labels(name=pp.name).observe(
                        time.time() - _pp_start
                    )
            except PluginError as e:
                log.warning(
                    "Preprocessor %s plugin error (%s, critical=%s): %s",
                    pp.name,
                    e.code,
                    pp.critical,
                    e,
                )
                if metrics.ENABLED:
                    metrics.PREPROCESSOR_TOTAL.labels(
                        name=pp.name, status="error"
                    ).inc()
                if pp.critical:
                    text = f"{text}\n{pp.failure_text}" if text else pp.failure_text
            except (TimeoutError, RuntimeError, OSError) as e:
                log.error(
                    "Preprocessor %s failed (critical=%s): %s",
                    pp.name,
                    pp.critical,
                    e,
                    exc_info=True,
                )
                if metrics.ENABLED:
                    metrics.PREPROCESSOR_TOTAL.labels(
                        name=pp.name, status="error"
                    ).inc()
                if pp.critical:
                    text = f"{text}\n{pp.failure_text}" if text else pp.failure_text
            if not attachments:
                break
        return text, attachments or None

    async def _process_attachments(
        self, text: str, attachments: list[Any] | None, provider: LLMProvider
    ) -> tuple[str, list[dict[str, Any]]]:
        """Process attachments into text descriptions + image blocks.

        Returns (text, image_blocks).
        Audio is handled by preprocessor plugins before this runs.
        """
        image_blocks: list[dict[str, Any]] = []
        if attachments:
            supports_vision = provider.capabilities.supports_vision
            for att in attachments:
                if att.content_type.startswith("image/"):
                    text, block = self._process_image(text, att, supports_vision)
                    if block:
                        image_blocks.append(block)
                else:
                    text, doc_blocks = self._process_document(
                        text, att, supports_vision
                    )
                    image_blocks.extend(doc_blocks)
        return text, image_blocks

    def _process_image(
        self, text: str, att: Any, supports_vision: bool
    ) -> tuple[str, dict[str, Any] | None]:
        """Process a single image attachment. Returns (text, block_or_None)."""
        too_large_msg = "image too large to display"
        if not supports_vision:
            return _append(
                text, "[image received — vision not available with current provider]"
            ), None
        try:
            img_data = Path(att.local_path).read_bytes()
            try:
                img_data = fit_image(
                    img_data,
                    att.content_type,
                    self._config.vision_max_image_bytes,
                    self._config.vision_max_dimension,
                    self._config.vision_jpeg_quality_steps,
                    att.local_path,
                )
            except ImageTooLarge as exc:
                return _append(text, f"[{too_large_msg} — {exc}]"), None
            block = {
                "type": "image",
                "media_type": att.content_type,
                "data": base64.b64encode(img_data).decode("ascii"),
            }
            prefix = f"[image, saved: {att.local_path}]"
            text = f"{prefix} {text}" if text else prefix
            return text, block
        except Exception as e:
            log.error("Failed to read image %s: %s", att.local_path, e, exc_info=True)
            return _append(text, f"[{too_large_msg} — could not read file]"), None

    def _process_document(
        self, text: str, att: Any, supports_vision: bool
    ) -> tuple[str, list[dict[str, Any]]]:
        """Process a single document/file attachment. Returns (text, image_blocks).

        PDFs get a label only: the saved path plus a hand-off — file contents
        are back-room work, a sub-agent extracts with ``pdf_read``/``ocr`` and
        reports back. The label lands in the user's message, after the persona
        files in the system prompt, where an instruction outweighs a persona
        rule — so it must not tell the agent to read the file inline.
        Non-PDF text documents are auto-extracted as plumbing.
        """
        is_pdf = att.content_type == "application/pdf" or (
            att.filename or ""
        ).lower().endswith(".pdf")
        if is_pdf:
            label = att.filename or "document"
            return _append(
                text,
                (
                    f"[pdf: {label}, saved: {att.local_path} — back-room work: "
                    "a sub-agent reads it with pdf_read or ocr and hands back what matters]"
                ),
            ), []

        # Non-PDF documents: extract text if enabled
        doc_text = None
        if self._config.documents_enabled:
            try:
                doc_text = extract_document_text(
                    att.local_path,
                    att.content_type,
                    att.filename or "",
                    max_chars=self._config.documents_max_chars,
                    max_bytes=self._config.documents_max_file_bytes,
                    text_extensions=self._config.documents_text_extensions,
                )
            except Exception as e:
                log.error(
                    "Document extraction failed for %s: %s",
                    _log_safe(att.filename),
                    e,
                    exc_info=True,
                )

        if doc_text:
            label = att.filename or "document"
            return _append(
                text, f"[document: {label}, saved: {att.local_path}]\n{doc_text}"
            ), []

        return _append(
            text,
            f"[attachment: {att.filename or 'file'}, "
            f"{att.content_type}, saved: {att.local_path}]",
        ), []

    # ── Session Setup ────────────────────────────────────────────

    async def _resolve_session(self, ctx: _MessageState) -> None:
        """Open this turn's session and publish it to the turn's context.

        Split off the rest of the setup because it runs *before* the
        preprocessors: transcription is a paid API call a preprocessor makes,
        and its ``metering.costs`` row can only name the turn if the turn
        already has a session. Everything else ``_setup_session`` does reads
        the preprocessed text, so it stays behind them.
        """
        # Track whether session pre-existed (for auto-close decision).
        # Notifications routed to the primary session must not close it.
        ctx.session_preexisted = await self._session_mgr.has_session(ctx.session_key)

        # Get or create session (keyed by talker:sender)
        session = await self._session_mgr.get_or_create(
            ctx.session_key, model=ctx.model_name
        )
        ctx.session = session
        # Keep session.model current: resumed sessions carry whatever was
        # persisted last (including "" from before this field was populated).
        if ctx.model_name and session.model != ctx.model_name:
            session.model = ctx.model_name

        # Status tool reads session via callback (configured in _init_tools)
        self._current_session = session

        # Publish the session before anything that bills to it runs — the
        # preprocessors first, the loop's tools later. Every turn sets it, so
        # the previous turn's session cannot be the one a caller reads; they
        # all run in the message loop's context.
        set_dispatching_session(session.id)

    async def _setup_session(self, ctx: _MessageState) -> None:
        """Inject this turn's system cues and add the user message.

        Runs on the session ``_resolve_session`` opened, after the
        preprocessors: every cue below reads the text they produced.
        """
        session = ctx.session
        assert session is not None  # set by _resolve_session
        user_key = f"user:{self._config.user_name}"

        # A fired reminder / scheduled-task turn is blind to the live user
        # conversation (own ephemeral session). Detect it from the frozen
        # markers before any text mutation.
        is_scheduled_fire = ctx.talker == "agent" and ctx.text.lstrip().startswith(
            ("[Reminder] ", "[Scheduled task] "),
        )

        # Every framework line this turn carries. They travel beside the
        # user's words, never inside them: the provider is handed both
        # (``messages.provider_text``), the row persists them apart, and no
        # transcript renderer can replay them as something the user said
        # (``UserMessage.system_cue``).
        cues: list[str] = []

        # Give a fired reminder/scheduled-task turn situational awareness so
        # it weaves into the live conversation instead of firing blind.
        if is_scheduled_fire:
            brief = await _recent_user_context(
                self._pool,
                f"user:{self._config.user_name}",
                user_tz=self._user_tz,
                sleep_window=self._config.user_sleep_window,
                pronouns=self._config.user_pronouns,
                silent_token=self._config.silent_token,
            )
            cues.append(f"[system: {brief}]")

        # Carry the inbound-was-voice signal into the turn as reply-modality
        # guidance. Gated on talker because a maintenance brief quotes past
        # conversation verbatim and therefore contains the envelope itself —
        # only a live user turn is actually voice.
        if ctx.talker == "user" and _VOICE_INBOUND_RE.search(ctx.text):
            cues.append(_voice_reply_cue(self._config.user_pronouns))
            ctx.inbound_voice = True

        # Tell the turn when an identity file changed since this writer last
        # ran — a fact it cannot see from inside (the stable tier already shows
        # the new text; the old-text statements are still in history). Only
        # the two turns that write durable memory in the user session get it:
        # the live conversation, anchored on the user's previous message, and the
        # nightly diary turn, anchored on the previous diary turn. A
        # maintenance brief carries its own changed-files list.
        # The diary turn is also told when NOTHING arrived since the previous
        # one — no message from the user, no file they wrote — so a quiet night
        # carries CONTEXT.md forward instead of re-deriving it. A changed
        # identity file is itself something new, hence the two are exclusive.
        if ctx.talker == "user" and ctx.session_key == user_key:
            watermark_path = maintain_state.user_watermark_path(self._config.data_dir)
            since = (
                await _last_diary_turn_at(self._pool, user_key)
                if ctx.force_compact
                else maintain_state.load_user_watermark(watermark_path)
            )
            changed = (
                self._context_builder.stable_changed_since(since)
                if since is not None
                else []
            )
            if changed:
                cue = _identity_changed_cue(
                    changed,
                    self._user_tz,
                    diary_turn=ctx.force_compact,
                    maintain_enabled=self._config.maintain_enabled,
                )
                cues.append(cue)
                log.info(
                    "[%s] Identity files changed since the %s — cue added: %s",
                    ctx.trace_id[:8],
                    "last diary turn" if ctx.force_compact else "user's last message",
                    ", ".join(name for name, _ in changed),
                )
            elif (
                ctx.force_compact
                and since is not None
                and maintain_state.user_silent_since(
                    self._context_builder.workspace,
                    watermark_path,
                    self._context_builder.self_writes,
                    since,
                    diary_dir=self._config.diary_dir,
                )
            ):
                quiet = _quiet_night_cue(
                    since, self._user_tz, pronouns=self._config.user_pronouns
                )
                cues.append(quiet)
                log.info(
                    "[%s] Nothing new since the last diary turn (%s) — "
                    "CONTEXT.md carry-forward cue added",
                    ctx.trace_id[:8],
                    maintain_state.format_iso_utc(since),
                )

        # Inject timestamp so the agent always knows the current time — in the
        # user's wall-clock zone. This stamp is the turn's only clock: a clock
        # in the system prompt would sit ahead of the history cache breakpoint
        # and change every turn, invalidating the cached history each time.
        timestamp = _dt.datetime.now(self._user_tz).strftime(f"[{USER_CLOCK_FMT}]")
        ctx.text = f"{timestamp}\n{ctx.text}"

        session.trace_id = ctx.trace_id
        ctx.user_row_added = True
        # force_compact's only production writer is the diary/compaction cron
        # (operations.handle_compact), whose prompt lands here as role='user'
        # without the user having written anything — mark it so.
        await session.add_user_message(
            ctx.text,
            sender=ctx.sender,
            source=ctx.channel or ctx.talker,
            synthetic=ctx.force_compact,
            system_cue="\n".join(cues),
            turn_changes=ctx.turn_changes,
        )
        ctx.user_row_at = time.time()
        # A real user message in the user session is the instant the idle
        # watermark exists to remember: the row itself is compaction-deleted
        # later, and the maintain brief's "last messaged" line must not
        # inflate when that happens (maintain_state.displayed_idle_minutes).
        if not ctx.force_compact and ctx.session_key == user_key:
            maintain_state.record_user_message(
                maintain_state.user_watermark_path(self._config.data_dir),
                _dt.datetime.now(_dt.timezone.utc),
            )

        # Transiently inject image content blocks for the API call
        ctx.user_msg_idx = len(session.messages) - 1

        if ctx.image_blocks:
            session.messages[ctx.user_msg_idx]["_image_blocks"] = ctx.image_blocks  # type: ignore[typeddict-unknown-key]  # transient key, stripped before persistence

    def _interim_sink_for(self, ctx: _MessageState) -> _InterimSink | None:
        """The turn's interim sink, or ``None`` when nobody reads the reply as it happens.

        A sink exists only while someone is reading this turn's reply as it
        happens: a user turn — not the nightly diary, which runs as
        ``talker="user"`` with ``reply_to="silent"``; not the maintenance
        pass or a scheduled fire, which are ``system`` and ``agent`` (the
        latter keeps its proactive path); not an operator turn, which
        answers the agentctl console — that came in over the primary bridge,
        which must be a chat bridge (``_CHAT_BRIDGES``), with an outbound
        client to reach it.
        """
        if ctx.talker != "user" or ctx.reply_to == "silent":
            return None
        if (
            ctx.channel != self._config.bridges_primary
            or ctx.channel not in _CHAT_BRIDGES
        ):
            return None
        if self._outbound_http_client is None:
            return None
        return _InterimSink(self, ctx)

    # ── Context Building ─────────────────────────────────────────

    async def _build_recall(self, ctx: _MessageState) -> str:
        """Retrieve memory relevant to the current user message, formatted for injection.

        Runs on every user turn, keyed to the message text: structured facts,
        recent episodes, and vector search over the indexed workspace —
        budget-capped by ``recall_max_dynamic_tokens``. The facts are ranked
        by the user's message and their message before it in the same
        conversation (``_user_message_before``). Non-user
        talkers (operator/system/agent) carry their own context and get no
        recall; likewise when consolidation is off or no memory subsystem exists.
        """
        if ctx.talker != "user":
            return ""
        if not self._config.consolidation_enabled:
            return ""
        if self._memory_interface is None:
            return ""
        session = ctx.session
        assert session is not None  # set by _setup_session before any context build
        try:
            blocks = await recall(
                query=_recall_query(ctx.text),
                pool=self._pool,
                memory_interface=self._memory_interface,
                config=self._config,
                before=_user_message_before(
                    session.messages, _dt.datetime.now(_dt.timezone.utc)
                ),
            )
            result = inject_recall(blocks, self._config.recall_max_dynamic_tokens)
            if result and metrics.ENABLED:
                metrics.MEMORY_OPS_TOTAL.labels(operation="recall_triggered").inc()
            return result
        except Exception:
            log.exception("per-turn recall failed")
            return "[Memory recall unavailable — use memory_search to access memory manually.]"

    def _build_held_lines(self, ctx: _MessageState) -> str:
        """The held lines of CONTEXT.md this message of the user's touches.

        Only the user's own turn: the nightly diary turn also runs as
        ``talker="user"`` (``force_compact``) and would be handed the lines
        the user's last message touched. An unreadable file is read the way the
        system prompt reads it (``ContextBuilder._read_files``): skipped with
        a warning, the turn goes on without the note.
        """
        if ctx.talker != "user" or ctx.force_compact:
            return ""
        session = ctx.session
        assert session is not None  # set by _setup_session before any context build
        path = self._config.workspace / _DIARY_REFRESHED_FILE
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""
        except (OSError, UnicodeDecodeError) as e:
            log.warning(
                "[%s] Held lines skipped — cannot read %s: %s",
                ctx.trace_id[:8],
                path,
                e,
            )
            return ""
        note = _held_lines_note(
            text,
            session.messages,
            _dt.datetime.now(_dt.timezone.utc),
            self._user_tz,
            self._config.user_pronouns,
        )
        if note:
            log.info(
                "[%s] Held lines named in the trailer: %s",
                ctx.trace_id[:8],
                " | ".join(line[2:60] for line in note.split("\n")[1:]),
            )
        return note

    async def _build_changed_since_seen(self, ctx: _MessageState) -> str:
        """The watched files someone else changed after the agent last saw them this session.

        Nothing to look for without ``[agent.context] watched_paths``, and
        nothing to compare in a session where no seeing call came back.
        """
        watched = self._config.context_watched_paths
        if not watched:
            return ""
        session = ctx.session
        assert session is not None  # set by _setup_session before any context build
        seen = await _last_seen_by_name(self._pool, session.id)
        if not seen:
            return ""
        note = _changed_since_seen_note(
            _changed_since_seen(
                self._context_builder.workspace,
                watched,
                self._context_builder.self_writes,
                seen,
            ),
            self._user_tz,
        )
        if note:
            log.info(
                "[%s] Files changed since last seen named in the trailer: %s",
                ctx.trace_id[:8],
                " | ".join(
                    line[2:].split(" — ", 1)[0] for line in note.split("\n")[1:]
                ),
            )
        return note

    def _render_prompt(self, ctx: _MessageState) -> list[dict[str, str]]:
        """The system prompt blocks the workspace files give this turn's talker now."""
        always_on = self._config.always_on_skills_for(ctx.talker)
        always_on_skills: list[dict[str, str]] = []
        skill_index = ""
        if self._skill_loader:
            always_on_skills = self._skill_loader.get_skills(always_on)
            # The index offers skills to load_skill; without the tool a call
            # is refused, so there is nothing to offer.
            if "load_skill" in self._tool_registry:
                skill_index = self._skill_loader.build_index(always_on)
        return self._context_builder.build(
            talker=ctx.talker,
            skill_index=skill_index,
            always_on_skills=always_on_skills,
            silent_tokens=self._config.silent_tokens,
            sender=ctx.sender,
        )

    def _turn_changes(self, ctx: _MessageState) -> str:
        """What this turn tells the session of its changed files; renders the session's prompt on its first turn.

        The system prompt sits in front of everything a request carries, and
        one changed byte there changes every later request's prefix: the
        whole cache entry is written again, and on a model that checks the
        prefix of a replayed thinking block (Anthropic's prefix-checks page)
        every earlier block is invalid. So a session sends the prompt it was
        rendered with on every call (``Session.prompt_sent``, kept in the
        store: a restart sends the same bytes), and a file changed since the
        session last saw it (a memory file, an identity file, a skill, the
        skills index) is told once, here, as the lines that changed
        (``_prompt_changes``), on the row of the turn that first sees it
        (``UserMessage.turn_changes``). The render told becomes the one seen,
        and both are stored, when that row stays (``_finalize_response``): a
        turn that fails or is discarded leaves the change to the next one. A
        new session and a compaction (``SessionManager.compact_session``)
        render the prompt again.
        """
        session = ctx.session
        assert session is not None  # set by _resolve_session
        live = self._render_prompt(ctx)
        if session.prompt_sent is None or session.prompt_seen is None:
            session.prompt_sent = ctx.prompt_seen = live
            return ""
        changes = _prompt_changes(session.prompt_seen, live)
        if changes:
            ctx.prompt_seen = live
            log.info(
                "[%s] Prompt files changed since the session last saw them: "
                "%d characters told on the turn's row",
                ctx.trace_id[:8],
                len(changes),
            )
        return changes

    def _warm_prefix(
        self, ctx: _MessageState, provider: LLMProvider
    ) -> _WarmPrefix | None:
        """What keep-warm needs of this turn, taken before its first call; None when it would not run.

        Only a live user turn (``conversation`` scope), with or without
        pictures. Only when ``[behavior] cache_keep_warm_hours`` leaves room
        for a refresh a ``_KEEP_WARM_MARGIN`` share of the entry's lifetime
        (``provider.cache_lifetime``) before it would end: a model whose
        cache outlives the hours (OpenAI's 12h retention) or keeps none never
        gets one. The request itself is formatted once the turn has ended
        (``_start_keep_warm``).
        """
        if ctx.talker != "user" or ctx.cache_scope != "conversation":
            return None
        every = self._keep_warm_every(provider)
        if every is None:
            return None
        session = ctx.session
        assert session is not None and ctx.fmt_system is not None  # _build_context
        return _WarmPrefix(
            session=session,
            role=ctx.role,
            provider=provider,
            system=ctx.fmt_system,
            tools=provider.format_tools(ctx.tools, ctx.withheld) if ctx.tools else [],
            withheld=sorted(ctx.withheld),
            tools_print=tools_fingerprint(ctx.tools),
            every=every,
            compaction_count=session.compaction_count,
        )

    def _keep_warm_every(self, provider: LLMProvider) -> float | None:
        """Seconds from one read of a live turn's entry to its refresh; None when keep-warm would not run on *provider*."""
        hours = self._config.cache_keep_warm_hours
        if hours <= 0:
            return None
        every = provider.cache_lifetime("conversation") * (1 - _KEEP_WARM_MARGIN)
        if every <= 0 or every > hours * 3600:
            return None
        return every

    def _start_keep_warm(
        self, key: str, warm: _WarmPrefix, last_call_at: float
    ) -> None:
        """Keep *key*'s cache warm from the end of its turn on (``_keep_warm``).

        *last_call_at*: the ``time.monotonic()`` the turn's last call went
        out; the entry the refresh reads lives from then.
        """
        session = warm.session
        warm.messages = _resume_request(warm.provider, session.messages)
        warm.rows = len(session.messages)
        warm.touched = last_call_at
        warm.until = time.monotonic() + self._config.cache_keep_warm_hours * 3600
        self._run_keep_warm(key, warm)

    def _run_keep_warm(self, key: str, warm: _WarmPrefix) -> None:
        """Start *key*'s keep-warm task, its entry written for a restart (``_save_warm``)."""
        self._save_warm(key, warm)
        task = asyncio.create_task(self._keep_warm(key, warm), name=f"keep-warm {key}")
        self._keep_warm_tasks[key] = task
        task.add_done_callback(partial(self._keep_warm_done, key))

    def _cancel_keep_warm(self, key: str) -> None:
        task = self._keep_warm_tasks.pop(key, None)
        if task is not None:
            task.cancel()
            self._forget_warm(key)

    @property
    def _warm_path(self) -> Path:
        return self._config.data_dir / "keep-warm.json"

    def _read_warm(self) -> dict[str, _WarmEntry]:
        path = self._warm_path
        entries: dict[str, _WarmEntry] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )
        return entries

    def _write_warm(self, entries: dict[str, _WarmEntry]) -> None:
        path = self._warm_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(entries, sort_keys=True), encoding="utf-8")
        tmp.replace(path)

    def _save_warm(self, key: str, warm: _WarmPrefix) -> None:
        """Write what *key*'s keep-warm needs to go on after a restart (``resume_keep_warm``)."""
        wall = time.time() - time.monotonic()
        entries = self._read_warm()
        entries[key] = _WarmEntry(
            session=warm.session.id,
            role=warm.role,
            withheld=warm.withheld,
            tools=warm.tools_print,
            rows=warm.rows,
            compaction_count=warm.compaction_count,
            touched=warm.touched + wall,
            until=warm.until + wall,
            refreshed=warm.refreshed,
        )
        self._write_warm(entries)

    def _forget_warm(self, key: str) -> None:
        """*key*'s keep-warm ended: a restart does not resume it."""
        entries = self._read_warm()
        if entries.pop(key, None) is not None:
            self._write_warm(entries)

    async def resume_keep_warm(self) -> None:
        """Go on, at the daemon's start, with each keep-warm the last daemon's shutdown stopped (``_save_warm``).

        Only for the same open session, with the rows and compaction count
        its turn left, under the tool list the turn listed (a deploy can change
        it), and only while the entry its last refresh or call read lives
        (``cache_lifetime``): the request is formatted from the session
        as its next turn formats it, so on the append-only wire it is the one
        sent before (each key's signed thinking is kept across a start,
        ``KeyState.load_signed``), and the refreshes go on from that read to
        the end the turn set. Every other entry is forgotten.
        """
        wall = time.time() - time.monotonic()
        for key, entry in self._read_warm().items():
            why = await self._resume_warm(key, entry, wall)
            if why:
                log.info("Keep-warm for %s does not resume: %s", key, why)
                self._forget_warm(key)

    async def _resume_warm(self, key: str, entry: _WarmEntry, wall: float) -> str:
        """Resume *key*'s keep-warm from *entry* (*wall*: ``time.time()`` less ``time.monotonic()``); "" when it did, else why not."""
        session = self._session_mgr.get_loaded(key)
        if session is None and await self._session_mgr.has_session(key):
            session = await self._session_mgr.get_or_create(key)
        if session is None or session.id != entry["session"]:
            return "its session closed"
        if (
            len(session.messages) != entry["rows"]
            or session.compaction_count != entry["compaction_count"]
            or session.prompt_sent is None
        ):
            return "its session changed"
        provider = self._get_provider(entry["role"])
        every = self._keep_warm_every(provider)
        if every is None:
            return "keep-warm is off for its model"
        touched = entry["touched"] - wall
        if time.monotonic() >= touched + provider.cache_lifetime("conversation"):
            return "its cache entry ended"
        tools = [] if self._single_shot(provider) else self._tool_registry.get_schemas()
        if tools_fingerprint(tools) != entry["tools"]:
            # Its thinking was returned under the turn's list and is refused
            # under another; the next turn sends those rows without it.
            return "its tool list changed"
        withheld = entry["withheld"]
        warm = _WarmPrefix(
            session=session,
            role=entry["role"],
            provider=provider,
            system=provider.format_system(
                session.prompt_sent, cache_scope="conversation"
            ),
            tools=provider.format_tools(tools, frozenset(withheld)) if tools else [],
            withheld=withheld,
            tools_print=entry["tools"],
            every=every,
            compaction_count=session.compaction_count,
            messages=_resume_request(provider, session.messages),
            until=entry["until"] - wall,
            touched=touched,
            rows=entry["rows"],
            refreshed=entry["refreshed"],
        )
        self._run_keep_warm(key, warm)
        log.info("Keep-warm for %s resumes after the restart", key)
        return ""

    def _end_keep_warm(self, session: Session) -> None:
        """A closed session sends nothing again: its keep-warm ends (``SessionManager.on_close``).

        The weekly reset and a manual reset close the session object the
        task refreshes for, and it never changes again (the successor is
        another object), so nothing else would end the task before its hours.
        """
        if session.contact in self._keep_warm_tasks:
            log.info("Keep-warm for %s ends: the session closed", session.contact)
            self._cancel_keep_warm(session.contact)

    def _keep_warm_done(self, key: str, task: asyncio.Task[None]) -> None:
        """Forget *task* and, when it ended by itself, its entry; say why it stopped when a refresh raised.

        A task the daemon's shutdown cancelled (``stop_keep_warm``) keeps its
        entry: the next daemon resumes it (``resume_keep_warm``).
        """
        if self._keep_warm_tasks.get(key) is task:
            del self._keep_warm_tasks[key]
            if not task.cancelled():
                self._forget_warm(key)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            log.warning(
                "Keep-warm for %s stopped: the refresh failed: %s: %s",
                key,
                type(exc).__name__,
                str(exc)[:200],
            )

    async def stop_keep_warm(self) -> None:
        """Cancel every keep-warm task and wait for it (the daemon's shutdown)."""
        tasks = list(self._keep_warm_tasks.values())
        self._keep_warm_tasks.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _keep_warm(self, key: str, warm: _WarmPrefix) -> None:
        """Resend *warm*'s request shortly before its cache entry would end, until the session moves on.

        Each refresh is Anthropic's documented pre-warm, ``max_tokens = 0``
        (sent unstreamed by the provider): nothing is generated or billed as
        output, no row is written, nothing is delivered, and the call is
        metered as ``cache_refresh`` in the session. The first refresh may
        write: a turn that ended on its note never sent its last row and
        result, and a picture turn's history goes back without its picture
        (``_resume_request``). It ends at the session's next turn
        (``_cancel_keep_warm``), when the session gained or lost a row, was
        compacted (its own turn's compaction included: the next turn sends
        another history under a new prompt) or closed (``_end_keep_warm``),
        after the configured hours, and when a later refresh had to write:
        the entry was gone, and what nobody kept is not paid for again. Each
        refresh writes its entry again (``_save_warm``), so a restart goes on
        from it.
        """
        while True:
            due = warm.touched + warm.every
            if due > warm.until:
                return
            await asyncio.sleep(max(0.0, due - time.monotonic()))
            session = warm.session
            if (
                len(session.messages) != warm.rows
                or session.compaction_count != warm.compaction_count
            ):
                log.info("Keep-warm for %s ends: the session changed", key)
                return
            sent = time.monotonic()
            response = await asyncio.wait_for(
                warm.provider.complete(
                    warm.system, warm.messages, warm.tools, max_tokens=0
                ),
                timeout=self._config.agent_timeout,
            )
            cost = self._cost_context_for(warm.role, session.id, "cache_refresh")
            if cost.metering is not None and cost.cost_rates:
                await cost.metering.record(
                    session_id=cost.session_id,
                    model=response.model or warm.provider.model,
                    provider=cost.provider_name,
                    usage=response.usage,
                    cost_rates=cost.cost_rates,
                    call_type=cost.call_type,
                    converter=cost.converter,
                    currency=cost.currency,
                    key_env=response.key_env,
                )
            written = response.usage.cache_write_tokens
            if written and warm.refreshed:
                log.info(
                    "Keep-warm for %s ends: the refresh wrote %d tokens, its entry was gone",
                    key,
                    written,
                )
                return
            warm.refreshed = True
            warm.touched = sent
            self._save_warm(key, warm)
            log.info(
                "Keep-warm for %s: the refresh read %d cached tokens and wrote %d",
                key,
                response.usage.cache_read_tokens,
                written,
            )

    async def _build_context(self, ctx: _MessageState, provider: LLMProvider) -> None:
        """Build system prompt, recall, and tools list."""
        session = ctx.session
        assert session is not None  # set by _setup_session before any context build
        if session.prompt_sent is None:
            # A compaction since the turn's row was added (_ensure_context_budget):
            # the prompt is rendered again, and what the row told is in it.
            session.prompt_sent = ctx.prompt_seen = self._render_prompt(ctx)
        system_blocks = session.prompt_sent
        ctx.fmt_system = provider.format_system(
            system_blocks, cache_scope=ctx.cache_scope
        )

        # Per-turn content never enters the system prompt: everything there
        # sits ahead of the history cache breakpoint, and a per-turn byte
        # would invalidate the whole history entry on every user turn. It is
        # the turn's note, kept on the turn's row as
        # sent (Session.record_turn, below), and on the wires that send it as
        # text the request trailer.
        ctx.note = self._context_builder.build_turn_note(
            await self._build_recall(ctx),
            reports=_spawn_reports_note(session.messages, self._user_tz),
            changed=await self._build_changed_since_seen(ctx),
            held=self._build_held_lines(ctx),
            has_images=bool(ctx.image_blocks),
        )
        ctx.trailer = self._context_builder.trailer_for(
            ctx.note, self._config.user_pronouns
        )

        # Runtime context budget report
        max_ctx = provider.capabilities.max_context_tokens
        if max_ctx > 0:
            sys_tokens = sum(_estimate_tokens(b.get("text", "")) for b in system_blocks)
            history_tokens = _history_tokens(session.messages)
            tool_def_tokens = (
                sum(
                    _estimate_tokens(t["description"])
                    for t in self._tool_registry.get_schemas_for_talker(ctx.talker)
                )
                if provider.capabilities.supports_tools
                else 0
            )
            used = sys_tokens + history_tokens + tool_def_tokens
            remaining = max_ctx - used
            log.debug(
                "Context budget estimate [%s]: window=%d model tokens | system=%d "
                "| history=%d (%d msgs) | tools=%d | used=%d | remaining=%d "
                "(cl100k estimates)",
                ctx.trace_id[:8],
                max_ctx,
                sys_tokens,
                history_tokens,
                len(session.messages),
                tool_def_tokens,
                used,
                remaining,
            )
            if metrics.ENABLED:
                metrics.CONTEXT_UTILIZATION.labels(
                    talker=ctx.talker,
                    session_id=session.id if session else "",
                    sender=ctx.sender,
                ).observe(used / max_ctx if max_ctx > 0 else 0)

        # Run agentic loop — it appends to session.messages in place.
        # A single-shot turn sends no tools (_single_shot). Every other turn's
        # request lists every tool, so the tools at the front of the prefix
        # are the same bytes for every talker and a background turn reads the
        # prompt cache the user's turns wrote. Offered by talker: tools with
        # talkers=None are universal; a gated tool (send_message: agent and
        # user turns) is offered only there, and the rest of the list is
        # withheld: the request removes it after the turn's row
        # (UserMessage.turn_withheld) and the loop refuses a call to it.
        if not self._single_shot(provider):
            ctx.tools = self._tool_registry.get_schemas()
            offered = {
                t["name"]
                for t in self._tool_registry.get_schemas_for_talker(ctx.talker)
            }
        else:
            ctx.tools, offered = [], set()
        # send_message is offered to a user turn for its interim sink. A user
        # turn without one (the diary, an email turn) has nowhere for it to
        # deliver: the tool is withheld rather than refused on call, and the
        # loop's dispatch check refuses a call the model makes anyway.
        if ctx.talker == "user" and ctx.sink is None:
            offered.discard(SEND_MESSAGE_TOOL)
        ctx.withheld = frozenset(t["name"] for t in ctx.tools) - offered

        # Snapshot what the loop will append past, and re-point the in-flight
        # user row, which is the last row before it. Both are taken here
        # because _ensure_context_budget calls this again after each of its
        # compactions, and a compaction rewrites the list under them.
        ctx.msg_count_before = len(session.messages)
        ctx.user_msg_idx = ctx.msg_count_before - 1
        await session.record_turn(
            ctx.user_msg_idx,
            note=ctx.note,
            tools=tools_fingerprint(ctx.tools),
            images=bool(ctx.image_blocks),
            effort=self._config.model_config(self._config.model_section(ctx.role)).get(
                "thinking_effort", ""
            ),
            withheld=sorted(ctx.withheld),
        )

    # ── Agentic Loop ─────────────────────────────────────────────

    def _single_shot(self, provider: LLMProvider) -> bool:
        """Whether the turn is one call without tools: by strategy, or for a model of its role that takes none."""
        return (
            self._config.agent_strategy == "single_shot"
            or not provider.capabilities.supports_tools
        )

    def _build_cost_context(self, ctx: _MessageState) -> CostContext:
        """Cost tracking for the turn's own model — its role's, which the loop runs on.

        Resolved through ``_cost_context_for`` like a call the turn routes
        elsewhere (compaction): one place reads a role's rates, and the model
        that answers decides what the row costs. The turn owns only the
        attribution — its session and ``call_type``.
        """
        assert ctx.session is not None  # set by _setup_session
        return self._cost_context_for(ctx.role, ctx.session.id, ctx.call_type)

    async def _run_agentic(
        self,
        ctx: _MessageState,
        provider: LLMProvider,
        on_response: Callable[
            [LLMResponse], Any
        ],  # Any justified: callbacks may be sync or async
        on_tool_results: Callable[
            [ToolResultsMessage], Any
        ],  # Any justified: callbacks may be sync or async
        on_status: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        """Run the agentic loop. Sets ctx.response.

        No message-level retry — API-level retry in _call_provider_with_retry
        handles transient errors. If the loop fails, the error propagates.
        """
        session = ctx.session
        assert (
            session is not None and ctx.fmt_system is not None
        )  # set by _setup_session / _build_context
        cost_ctx = self._build_cost_context(ctx)
        # Publish the talker before either loop runs: a tool whose result
        # depends on whether this turn's reply is delivered (the tts plugins)
        # reads it. Every turn sets it, so the previous turn's talker cannot
        # be the one a tool reads — both run in the message loop's context.
        # The sink beside it, reset when the loop returns — however it
        # returns — so no later call in this context finds this turn's sink.
        set_dispatching_talker(ctx.talker)
        set_interim_sink(ctx.sink)
        loop_cfg = LoopConfig(
            max_turns=self._config.max_turns,
            timeout=self._config.agent_timeout,
            api_retries=self._config.api_retries,
            api_retry_base_delay=self._config.api_retry_base_delay,
            max_cost=float(self._config.max_cost_per_message),
            loop_guard_repeat_limit=self._config.loop_guard_repeat_limit,
            trace_id=ctx.trace_id,
        )
        single_shot = self._single_shot(provider)
        # Its tool results are capped for the window of the turn's model.
        tool_executor = self._tool_registry.sized_for(
            provider.capabilities.max_context_tokens
        )
        try:
            if single_shot:
                ctx.response = await run_single_shot(
                    provider=provider,
                    system=ctx.fmt_system,
                    messages=session.messages,
                    tools=ctx.tools,
                    tool_executor=tool_executor,
                    config=loop_cfg,
                    cost=cost_ctx,
                    on_response=on_response,
                    on_tool_results=on_tool_results,
                    cache_scope=ctx.cache_scope,
                    trailer=ctx.trailer,
                )
            else:
                ctx.response = await run_agentic_loop(
                    provider=provider,
                    system=ctx.fmt_system,
                    messages=session.messages,
                    tools=ctx.tools,
                    withheld=ctx.withheld,
                    tool_executor=tool_executor,
                    config=loop_cfg,
                    cost=cost_ctx,
                    on_response=on_response,
                    on_tool_results=on_tool_results,
                    on_status=on_status,
                    cache_scope=ctx.cache_scope,
                    trailer=ctx.trailer,
                    final_nudge=partial(self._final_nudge, ctx),
                    delivered_paths=ctx.sink.delivered_paths
                    if ctx.sink is not None
                    else None,
                    pending_attachments=ctx.sink.hold if ctx.sink is not None else None,
                    voice_guard=(
                        partial(self._guard_voice, ctx)
                        if self._config.bridges_exit_socket
                        else None
                    ),
                )
        finally:
            set_interim_sink(None)

    async def _guard_voice(self, ctx: _MessageState, script: str) -> str | None:
        """Keep a voice script with third-party data off the channel (``[bridges] exit_socket``).

        A voice note is opaque to the bridge's exit filter, so the script is
        asked before it is rendered: ``None`` renders it. One the filter finds
        third-party data in is not rendered; on a turn with an interim sink it
        goes out at once as text, which the bridge's filter rewrites, and the
        result says so; on any other turn the result asks for it as text. A
        filter that cannot be asked renders nothing either.
        """
        words = strip_audio_tags(script).strip()
        if not words:
            return None
        try:
            named = await exit_filter.names_third_party(
                self._config.bridges_exit_socket, words, "voice"
            )
        except exit_filter.ExitUnavailable as e:
            log.error(
                "[%s] %s not rendered: the exit filter did not answer: %s",
                ctx.trace_id[:8],
                VOICE_TOOL,
                e,
            )
            return (
                "Error: Not rendered: the privacy filter that checks every message before "
                "it leaves did not answer, so this script cannot be checked. Say it as text "
                f"instead; while the filter is down {self._config.user_display_name} gets a "
                "notice in place of each message."
            )
        if not named:
            return None
        log.info(
            "[%s] %s not rendered: the exit filter found third-party data in the script",
            ctx.trace_id[:8],
            VOICE_TOOL,
        )
        why = (
            "this script carries third-party data (a client's, prospect's or correspondent's "
            "name, an address or a mail subject) that may not leave as a voice note."
        )
        if ctx.sink is None:
            return (
                f"Error: Not rendered: {why} Say it as text instead: a text goes out with that "
                "data taken out and the whole text behind a button."
            )
        delivered = await ctx.sink.deliver(words, [])
        if delivered.startswith("Error:"):
            return (
                f"Error: Not rendered: {why} Sending it as text failed too:"
                f"{delivered[len('Error:') :]}"
            )
        return (
            f"Not spoken: {why} It went to {self._config.user_display_name} as text instead, "
            f"with that data taken out and the whole text behind a button. {delivered}"
        )

    def _final_nudge(self, ctx: _MessageState, response: LLMResponse) -> str | None:
        """The loop's re-asks: the diary turn's refresh, a system turn's listed
        fact neighbours and gone paths (one row); every other turn is asked
        nothing. Consulted again after the round one of them bought, a system
        turn asks about the facts that round's own writes listed
        (_round_neighbours_check) and nothing else is asked twice."""
        ctx.final_nudges += 1
        if ctx.final_nudges > 1:
            if (
                ctx.final_nudges == 2
                and ctx.talker == "system"
                and not ctx.force_compact
            ):
                return self._round_neighbours_check(ctx)
            return None
        if ctx.force_compact:
            return self._diary_refresh_check(ctx)
        if ctx.talker == "system":
            asked = [
                cue
                for cue in (
                    self._neighbours_check(ctx),
                    self._gone_paths_check(ctx),
                )
                if cue is not None
            ]
            if not asked:
                return None
            assert ctx.session is not None  # the loop runs only after _setup_session
            ctx.nudge_round_from = len(
                ctx.session.messages
            )  # the loop appends the cue there
            return "\n\n".join(asked)
        return None

    def _neighbours_check(self, ctx: _MessageState) -> str | None:
        """Ask once about the facts a memory pass's writes listed and it left live.

        A ``memory_write`` result names the live facts nearest the new one so
        the agent can retire what it makes untrue; the list alone is read as a
        receipt, and a fact a later order of the user's has falsified stays
        live. Rewording the result or the harvest brief does not fix that
        reliably; a question asked once at the close does. System
        turns only (the pre-compaction harvest, the maintenance pass): their
        reply is silent, so the question can never put text in front of the
        user, and every stretch of conversation passes through the harvest
        before it is compacted.

        Only a forget that names a listed id answers the list. The brief's
        near-twin walk forgets on every pass, and its unlisted ids would
        otherwise close the pass with listed plans the conversation has
        overtaken left unasked. The cue keeps a fact whose decision still
        holds: asked to retire anything "only partly true", the agent also
        retires standing decisions, which the keep sentence prevents. A kept
        decision whose price, figure, date, name or count has changed is
        written again before its old id goes: told to keep one "even if a
        detail has aged", passes keep facts they name as carrying an old detail
        (a price the user has since changed).
        """
        assert ctx.session is not None  # the loop runs only after _setup_session
        rows = ctx.session.messages[ctx.user_msg_idx + 1 :]
        listed = _neighbours_left_live(rows, ctx.carried_neighbours)
        if ctx.carried_neighbours:
            self._save_held_neighbours(
                ctx, lambda held: [i for i in held if i not in ctx.carried_neighbours]
            )
        if not listed:
            return None
        ctx.neighbours_asked = listed
        ids = ", ".join(f"#{i}" for i in listed)
        own = set(_neighbours_left_live(rows))
        where = (
            "this turn"
            if all(i in own for i in listed)
            else "in the conversation since your last pass"
            if not own
            else "this turn and in the conversation since your last pass"
        )
        # A carried fact was shown in the user's session only, and no tool of
        # the agent's reads a fact by id: one this turn did not show whole goes
        # out whole, or the agent hunts for it by guessed topics and keeps it
        # unread.
        shown = facts_shown(rows)
        unread = [
            ctx.carried_facts[i]
            for i in listed
            if i in ctx.carried_facts and i not in shown
        ]
        log.info(
            "[%s] Memory pass closing with %d listed facts still live (%s), %d "
            "listed whole — re-asking once",
            ctx.trace_id[:8],
            len(listed),
            ids,
            len(unread),
        )
        whole = " "
        if unread:
            workspace = self._config.workspace
            lines = "\n".join(
                listed_fact(r, (), RECALL_FACT_FORMAT, workspace) for r in unread
            )
            whole = f" The ones this turn has not shown you:\n{lines}\n"
        return _NEIGHBOURS_CUE.format(ids=ids, where=where, unread=whole)

    def _round_neighbours_check(self, ctx: _MessageState) -> str | None:
        """Ask once more, about the live facts the re-ask round's own writes listed.

        A write the agent makes in the round the close's question bought lists
        neighbours of its own, and without this nothing asks about them: most
        re-ask rounds hold a write, and each such write leaves listed live ids
        no question named, stale ones among them. Asked: the ids the round's writes
        listed that the whole turn left live (less what it forgot or wrote)
        and the first question did not name, with the same cue. The loop
        consults at most twice, so the round this buys gets no third question.
        """
        assert ctx.session is not None  # the loop runs only after _setup_session
        if ctx.nudge_round_from < 0:
            return None
        messages = ctx.session.messages
        in_round = set(_neighbours_left_live(messages[ctx.nudge_round_from :]))
        asked = set(ctx.neighbours_asked)
        listed = [
            i
            for i in _neighbours_left_live(messages[ctx.user_msg_idx + 1 :])
            if i in in_round and i not in asked
        ]
        if not listed:
            return None
        ids = ", ".join(f"#{i}" for i in listed)
        log.info(
            "[%s] Memory pass re-ask round listed %d more facts still live (%s) — asking once more",
            ctx.trace_id[:8],
            len(listed),
            ids,
        )
        return _NEIGHBOURS_CUE.format(ids=ids, where="this turn", unread=" ")

    def _hold_listed_neighbours(self, ctx: _MessageState) -> None:
        """Hold the fact ids a turn of the user's listed and left live for the next
        maintenance turn's close: nothing asks about them in the user's own turn."""
        assert ctx.session is not None  # called after the loop ran
        listed = _neighbours_left_live(ctx.session.messages[ctx.user_msg_idx + 1 :])
        if not listed:
            return
        if self._save_held_neighbours(
            ctx, lambda held: list(dict.fromkeys([*held, *listed]))
        ):
            log.info(
                "[%s] Holding %d listed facts left live for the next pass (%s)",
                ctx.trace_id[:8],
                len(listed),
                ", ".join(f"#{i}" for i in listed),
            )

    async def _carry_held_neighbours(self, ctx: _MessageState) -> None:
        """Take up the held fact ids still live on a maintenance turn (a pass, a
        pre-compaction harvest), for its close; the retired ones leave the hold."""
        if not (ctx.talker == "system" and ctx.sender == "maintenance"):
            return
        path = maintain_state.held_neighbours_path(self._config.data_dir)
        held = maintain_state.load_fact_ids(path)
        if not held:
            return
        live = {
            r["id"]: r
            for r in await self._pool.fetch(
                "SELECT id, entity, attribute, value, confidence, created_at "
                "FROM knowledge.facts WHERE id = ANY($1::int[]) AND invalidated_at IS NULL",
                held,
            )
        }
        ctx.carried_neighbours = [i for i in held if i in live]
        ctx.carried_facts = {i: live[i] for i in ctx.carried_neighbours}
        retired = set(held) - live.keys()
        if (
            retired
        ):  # re-read under the save: a turn of the user's may have held more meanwhile
            self._save_held_neighbours(
                ctx, lambda now: [i for i in now if i not in retired]
            )

    async def _carry_gone_paths(self, ctx: _MessageState) -> None:
        """Take up, on a maintenance turn, the live facts naming a path in the
        workspace that is gone and that no close has asked about yet."""
        if not (ctx.talker == "system" and ctx.sender == "maintenance"):
            return
        workspace = self._config.workspace
        rows = await self._pool.fetch(
            "SELECT id, entity, attribute, value, confidence, created_at "
            "FROM knowledge.facts "
            "WHERE invalidated_at IS NULL AND strpos(value, $1) > 0 ORDER BY id",
            f"{str(workspace).rstrip('/')}/",
        )
        asked = set(
            maintain_state.load_fact_ids(
                maintain_state.gone_paths_asked_path(self._config.data_dir)
            )
        )
        ctx.gone_path_facts = [
            r
            for r in rows
            if r["id"] not in asked and names_a_gone_path(r["value"], workspace)
        ][:_GONE_PATHS_PER_CLOSE]

    def _gone_paths_check(self, ctx: _MessageState) -> str | None:
        """Ask once about the live facts naming a gone workspace path (_carry_gone_paths).

        Recall marks such a fact ``path gone``; a turn that tries the path finds
        nothing and the diary turn cannot retire it, so such facts stand for
        weeks. Each is listed whole and asked about once: one the agent keeps on
        purpose is no question at every pass. One the turn forgot or wrote again
        is not asked. Nothing is retired by code: a rule whose path only moved
        is the agent's to write again.
        """
        assert ctx.session is not None  # the loop runs only after _setup_session
        if not ctx.gone_path_facts:
            return None
        ids = [r["id"] for r in ctx.gone_path_facts]
        rows = ctx.session.messages[ctx.user_msg_idx + 1 :]
        left = set(_neighbours_left_live(rows, ids))
        facts = [r for r in ctx.gone_path_facts if r["id"] in left]
        if not facts:
            return None
        path = maintain_state.gone_paths_asked_path(self._config.data_dir)
        try:
            maintain_state.save_fact_ids(
                path,
                list(
                    dict.fromkeys(
                        [*maintain_state.load_fact_ids(path), *(r["id"] for r in facts)]
                    )
                ),
            )
        except OSError as e:  # bookkeeping: the question still goes out
            log.error(
                "[%s] Asked gone-path facts not saved to %s: %s",
                ctx.trace_id[:8],
                path,
                e,
            )
        log.info(
            "[%s] Memory pass closing with %d live facts naming a gone path (%s) — asking once",
            ctx.trace_id[:8],
            len(facts),
            ", ".join(f"#{r['id']}" for r in facts),
        )
        workspace = self._config.workspace
        lines = "\n".join(
            listed_fact(r, (), RECALL_FACT_FORMAT, workspace) for r in facts
        )
        return _GONE_PATHS_CUE.format(lines=lines)

    def _save_held_neighbours(
        self, ctx: _MessageState, change: Callable[[list[int]], list[int]]
    ) -> bool:
        """Apply *change* to the held fact ids on disk; False when the file cannot be written.

        The hold is bookkeeping beside the turn: a full disk or a broken state
        directory loses the hold (logged) and never the user's reply or the pass.
        """
        path = maintain_state.held_neighbours_path(self._config.data_dir)
        try:
            maintain_state.save_fact_ids(
                path, change(maintain_state.load_fact_ids(path))
            )
        except OSError as e:
            log.error(
                "[%s] Held neighbours not saved to %s: %s", ctx.trace_id[:8], path, e
            )
            return False
        return True

    def _diary_refresh_check(self, ctx: _MessageState) -> str | None:
        """Ask once for the CONTEXT.md refresh a diary turn is closing without.

        A maintenance pass after a post-midnight conversation can write
        today's diary and CONTEXT.md first; the diary turn then reads the file,
        judges the refresh done and closes — even with prompt clauses saying
        the refresh runs every night. A further clause would change nothing; whether the file was written after the turn opened is a fact
        the framework reads off its mtime. Only a diary prompt that asks for
        the file is held to it.
        """
        if _DIARY_REFRESHED_FILE not in self._config.diary_prompt:
            return None
        try:
            mtime: float | None = (
                (self._config.workspace / _DIARY_REFRESHED_FILE).stat().st_mtime
            )
        except FileNotFoundError:
            mtime = None
        if mtime is not None and mtime > ctx.user_row_at:
            return None
        written_at = (
            None
            if mtime is None
            else _dt.datetime.fromtimestamp(mtime, _dt.timezone.utc)
        )
        log.info(
            "[%s] Diary turn closing without having written %s (last write %s) — "
            "re-asking once",
            ctx.trace_id[:8],
            _DIARY_REFRESHED_FILE,
            "none" if written_at is None else maintain_state.format_iso_utc(written_at),
        )
        return _diary_refresh_cue(written_at, self._user_tz)

    async def _handle_agentic_error(
        self,
        ctx: _MessageState,
        error: BaseException,
        _resolve: Callable[[dict[str, Any]], None],
    ) -> None:
        """Handle agentic loop failure: cleanup, resolve future, deliver error."""
        session = ctx.session
        assert session is not None  # set by _setup_session before the loop can fail
        log.error("[%s] Agentic loop failed: %s", ctx.trace_id[:8], error)
        err_type = type(error).__name__
        self._error_counts[err_type] = self._error_counts.get(err_type, 0) + 1
        if metrics.ENABLED:
            metrics.ERRORS_TOTAL.labels(error_type=err_type).inc()
        await self._roll_back_turn(ctx)
        await self._mirror_interims(ctx)
        # Deliver the configured friendly message to the user instead of silence.
        # The user's bridge reads `reply`; an error-only body sends nothing, so a
        # failed turn would otherwise vanish. Operator (agentctl) reads the raw
        # error itself, and system/agent talkers have no delivery path.
        result: dict[str, Any] = {"error": str(error), "session_id": session.id}
        if ctx.talker == "user":
            result["reply"] = _classify_agentic_error(error, self._config.error_message)
        _resolve(result)
        await self._close_ephemeral_after_failure(ctx)

    async def _mirror_interims(self, ctx: _MessageState) -> None:
        """Append each interim the bridge accepted this turn to the rolled-back session.

        ``_roll_back_turn`` dropped every row of the turn, the ``send_message``
        calls among them, but the user has those messages: proactive outbound
        is mirrored into the user session, and this holds it for the in-turn
        path through the same ``append_outbound_to_user`` and the same
        ``[voice]:`` lines as the agent-turn path (``mirror_text``). Without
        the session lock: the message loop holds it for the whole turn, and
        the proactive path's re-acquire would deadlock here. ``get_or_create``
        returns the cached session object the turn holds, so the rows land on
        the session just rolled back; a session the rollback emptied (its
        first turn failed) gets ``_ROLLED_BACK_ANCHOR`` ahead of the rows. A
        failing append is logged; the error reply still goes out.
        """
        if ctx.sink is None:
            return
        for interim in ctx.sink.delivered:
            fired_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(interim.at))
            try:
                await self._session_mgr.append_outbound_to_user(
                    target_key=ctx.session_key,
                    text=mirror_text(interim.text, interim.refs),
                    attachment_refs=interim.refs,
                    source_metadata={
                        "from": "interim_send_message",
                        "fired_at": fired_at,
                    },
                    anchor_text=_ROLLED_BACK_ANCHOR,
                )
            except (
                Exception
            ):  # any failure of the mirror: logged here, the error reply still goes out
                log.warning(
                    "[%s] Mirroring a delivered interim message into %s after the "
                    "rollback failed",
                    ctx.trace_id[:8],
                    ctx.session_key,
                    exc_info=True,
                )

    async def _roll_back_turn(self, ctx: _MessageState) -> None:
        """Drop every row this turn added to its session, in memory and in Postgres.

        First the rows the agentic loop appended (everything past
        ``ctx.msg_count_before``: agent rows, tool results, system hints),
        then this turn's user row, which ``add_user_message`` persisted
        before the turn could fail. The user row goes through
        ``repair_trailing_user_orphan``, not a bare pop: ``save_state`` is
        append-only, so an in-memory pop would leave the row in Postgres
        while rewinding ``_persisted_count`` under it, and the resend would
        re-use an ordinal that is already taken. Left in place, the row
        makes the next ``add_user_message`` raise ``ConsecutiveRoleError``.

        On the pre-loop budget refusal the loop never ran: ``_build_context``
        re-snapshots ``msg_count_before`` after each of
        ``_ensure_context_budget``'s compactions, so nothing lies past it,
        and the user row is still the last row, because ``compact_session``
        bounds its split to that count and keeps the in-flight row verbatim.
        """
        session = ctx.session
        assert session is not None  # set by _setup_session before any turn can fail
        # Strip transient image metadata before persisting
        if ctx.image_blocks and ctx.user_msg_idx < len(session.messages):
            session.messages[ctx.user_msg_idx].pop("_image_blocks", None)  # type: ignore[typeddict-item]  # transient key, stripped before persistence
        if len(session.messages) > ctx.msg_count_before:
            del session.messages[ctx.msg_count_before :]
        await session.repair_trailing_user_orphan()
        await self._session_mgr.save_state(session)

    async def _close_ephemeral_after_failure(self, ctx: _MessageState) -> None:
        """Close a system/agent session that this failed or refused turn created.

        A pre-existing session (e.g. a notification routed into it) stays open.
        """
        if ctx.talker in EPHEMERAL_TALKERS and not ctx.session_preexisted:
            try:
                await self._session_mgr.close_session(ctx.session_key)
                log.info(
                    "Auto-closed %s session for %s", ctx.talker, _log_safe(ctx.sender)
                )
                if metrics.ENABLED:
                    metrics.SESSION_CLOSE_TOTAL.labels(
                        reason=f"auto_{ctx.talker}"
                    ).inc()
            except Exception:
                log.warning(
                    "Auto-close failed for %s session %s",
                    ctx.talker,
                    ctx.sender,
                    exc_info=True,
                )

    async def _roll_back_before_loop(self, ctx: _MessageState) -> None:
        """Undo what a turn that raised before the agentic loop left in its session.

        The caller re-raises, and the message loop's per-item guard reports
        the failure. Before the loop nothing follows this turn's user row, so
        the rollback keeps every row but that one: ``msg_count_before`` is
        taken here, since ``_build_context``'s snapshot may not have run yet
        or may predate a pre-loop compaction. The row leaves memory even when
        Postgres fails the rollback's DELETE (``repair_trailing_user_orphan``
        pops it first), so the next message is not refused; the row it leaves
        in Postgres is cleared by the session's next ``save_state``. That
        failure is logged, and the turn's own exception is what propagates.
        """
        session = ctx.session
        if session is None:
            return
        if ctx.user_row_added:
            ctx.msg_count_before = len(session.messages)
            try:
                await self._roll_back_turn(ctx)
            except (
                Exception
            ):  # any rollback failure: logged here, the turn's own error propagates
                log.warning(
                    "[%s] Rolling back the failed turn failed too: its user row is "
                    "out of the session, and a copy Postgres kept goes at the "
                    "session's next write",
                    ctx.trace_id[:8],
                    exc_info=True,
                )
        await self._close_ephemeral_after_failure(ctx)

    async def _refuse_before_loop(
        self,
        reason: str,
        talker: Talker,
        session: Session | None,
        _resolve: Callable[[dict[str, Any]], None],
        stream_queue: asyncio.Queue[dict[str, Any] | None] | None,
    ) -> None:
        """Report a turn refused before the agentic loop ran.

        The caller has logged and counted the refusal, and rolled back any
        row the turn persisted. The future gets ``error`` (and the session's
        id when the turn reached one); a ``user`` turn also gets ``reply``,
        because a bridge delivers only ``reply`` and an error-only body sends
        the user nothing. It is ``[behavior] error_message``, what
        ``_classify_agentic_error`` gives any failure without an HTTP status.
        A ``/chat/stream`` caller gets the error event and the end of the
        stream, as after a failed loop; without them it waits
        ``agent_timeout`` for a timeout.
        """
        result: dict[str, Any] = {"error": reason}
        if session is not None:
            result["session_id"] = session.id
        if talker == "user":
            result["reply"] = self._config.error_message
        _resolve(result)
        if stream_queue is not None:
            await stream_queue.put({"error": reason, "done": True})
            await stream_queue.put(None)  # sentinel

    # ── Finalization ─────────────────────────────────────────────

    async def _finalize_response(
        self,
        ctx: _MessageState,
        _resolve: Callable[[dict[str, Any]], None],
    ) -> None:
        """Post-loop work: persist, deliver, compact."""
        session = ctx.session
        assert session is not None  # set by _setup_session
        if self._recorded_nothing(ctx):
            # Only a cost-capped first call gets here (an empty one failed the
            # turn): what it delivers is on no row, so the turn's own row
            # goes too, or the next message to the session would be refused.
            await self._roll_back_turn(ctx)
        elif ctx.prompt_seen is not None and not ctx.force_compact:
            # The row that told the changes stays: the session has seen them,
            # and a prompt rendered this turn is the one it sends from now on.
            # The diary turn's rows leave the session (_discard_diary_turn).
            session.prompt_seen = ctx.prompt_seen
            await session.save_prompt()
        await self._persist_response(ctx)
        await self._deliver_reply(ctx, _resolve)
        if ctx.force_compact:
            ctx.continuation = self._summary_continuation(ctx)
            await self._discard_diary_turn(ctx)
        await self._run_compaction_if_needed(ctx)
        await self._auto_close_if_ephemeral(ctx)

    @staticmethod
    def _recorded_nothing(ctx: _MessageState) -> bool:
        """True when the loop left no row after the turn's own
        (``LLMResponse.recorded_nothing``).

        The loop appends neither an empty response nor a cost-capped one, so
        a first call that is either leaves the turn's user row last. The
        forced diary turn is not asked: ``_discard_diary_turn`` drops its
        prompt row, and its compaction runs whatever the turn answered.
        """
        return (
            not ctx.force_compact
            and ctx.response is not None
            and ctx.response.recorded_nothing
        )

    async def _persist_response(self, ctx: _MessageState) -> None:
        """Persist new messages and restore text-only content."""
        session = ctx.session
        assert session is not None  # set by _setup_session
        for msg in session.messages[ctx.msg_count_before :]:
            if msg["role"] == "agent":
                await session.add_assistant_message(msg, persist_only=True)
            elif msg["role"] == "tool_result":
                await session.add_tool_results(msg["results"], persist_only=True)
        if ctx.image_blocks and ctx.user_msg_idx < len(session.messages):
            session.messages[ctx.user_msg_idx].pop("_image_blocks", None)  # type: ignore[typeddict-item]  # transient key, stripped before persistence
        await self._session_mgr.save_state(session)

    async def _deliver_reply(
        self,
        ctx: _MessageState,
        _resolve: Callable[[dict[str, Any]], None],
    ) -> None:
        """Resolve HTTP future with reply content.

        system/agent talkers have no reply path — the future is resolved
        with an empty ``reply`` marked ``silent`` (attachments still listed)
        and nothing is delivered.  reply_to="silent" and a silent-token reply
        resolve the same way for user/operator, and so does a final reply
        that repeats, word for word, a message the turn's interim sink
        already delivered — checked before the voice backstop, so a repeat
        is never spoken either; its attachments still go out.
        """
        session = ctx.session
        response = ctx.response
        assert (
            session is not None and response is not None
        )  # finalize runs only after a successful loop
        reply = response.text or ""
        if response.cost_limited and not reply.strip():
            reply = (
                "[cost limit reached — max_cost_per_message in lucyd.toml. "
                "raise or set to 0 to disable.]"
            )
        silent = (
            _is_silent(reply, self._config.silent_tokens) or ctx.reply_to == "silent"
        )
        if ctx.talker in EPHEMERAL_TALKERS:
            silent = True
        # A bare silent token in the final turn erases substantive text the
        # loop produced earlier (a long reply lost to a bare NO_REPLY close
        # after memory chores leaves the user with nothing). When no attachment carries the
        # reply either, the earlier text IS the reply — deliver it. With
        # attachments present the voice is the reply and the bare token is
        # a legitimate close, and so it is when the model handed one to the
        # user mid-turn (the loop drops it from the final reply's attachments,
        # the sink still holds the path); intentional silences
        # (reply_to="silent", ephemeral talkers) are never overridden.
        handed_mid_turn = ctx.sink is not None and bool(ctx.sink.delivered_paths())
        if (
            silent
            and ctx.reply_to != "silent"
            and ctx.talker not in EPHEMERAL_TALKERS
            and not response.attachments
            and not handed_mid_turn
            and response.fallback_text
            and _is_bare_silent(reply, self._config.silent_tokens)
        ):
            log.info(
                "[%s] Bare silent token displaced an undelivered reply; "
                "delivering %d chars of earlier-turn text",
                ctx.trace_id[:8],
                len(response.fallback_text),
            )
            reply = response.fallback_text
            silent = False
        if not silent and ctx.sink is not None and ctx.sink.is_repeat(reply):
            log.info(
                "[%s] Final reply repeats an interim message word for word — "
                "not delivered again (%d chars)",
                ctx.trace_id[:8],
                len(reply),
            )
            silent = True
        token_info = {
            "input": response.usage.input_tokens,
            "output": response.usage.output_tokens,
        }
        reply_attachments = response.attachments or []
        if not silent:
            # The backstop speaks the prose, tags included, and hands back
            # only what the screen keeps; the text the user reads never carries
            # tags (plugins.AUDIO_TAGS).
            reply, reply_attachments = await self._voice_backstop(
                ctx, reply, reply_attachments
            )
            text_reply = strip_audio_tags(reply)
            if text_reply != reply:
                log.info(
                    "[%s] Stripped audio tags from a text reply (%d → %d chars)",
                    ctx.trace_id[:8],
                    len(reply),
                    len(text_reply),
                )
                reply = text_reply

        ctx.resolved_at = time.time()
        if silent:
            log.info(
                "[%s] Silent reply (talker=%s): %s",
                ctx.trace_id[:8],
                ctx.talker,
                redact_content(reply, 100),
            )
            # Return no deliverable text, per this method's contract. Bridges
            # send whatever ``reply`` holds (telegram.py, email_bridge.py) and none of
            # them read ``silent``, so handing back the raw text delivers it:
            # a bare NO_REPLY closing a tts turn shipped as the voice note's
            # caption. Attachments still go out — there, the voice IS the reply.
            _resolve(
                {
                    "reply": "",
                    "silent": True,
                    "session_id": session.id,
                    "tokens": token_info,
                    "attachments": reply_attachments,
                }
            )
        else:
            _resolve(
                {
                    "reply": reply,
                    "session_id": session.id,
                    "tokens": token_info,
                    "attachments": reply_attachments,
                }
            )

    async def _voice_backstop(
        self,
        ctx: _MessageState,
        reply: str,
        attachments: list[str],
    ) -> tuple[str, list[str]]:
        """Speak a text-only reply to a voice turn.

        Voice in → voice out is the agent's to honour, and on most turns it
        does; when it does not (typically right after a compaction left no
        earlier voice reply in view) the rule fails silently and the user gets
        a screen they may not be able to read. An invariant the framework can
        check is not the model's to remember: if the inbound turn was voice
        and the reply carries no audio, render the reply through the same
        ``tts`` tool the agent would have called and attach it. The voice says
        the prose; the text keeps only what the ear loses (``_split_for_ear``),
        so the user does not get every word twice. Returns ``(text, attachments)``
        to deliver; never blocks delivery — a tts failure logs and the full
        text goes out unchanged. So does a text the exit filter (``[bridges]
        exit_socket``) finds third-party data in, or cannot judge: a voice
        note is opaque to the bridge's filter, a text is not.
        """
        if not ctx.inbound_voice or not reply.strip() or _has_audio(attachments):
            return reply, attachments
        if VOICE_TOOL not in self._tool_registry:
            log.warning(
                "[%s] Voice turn answered in text and no tts tool is registered",
                ctx.trace_id[:8],
            )
            return reply, attachments
        voice, screen = _split_for_ear(reply)
        body, tldr = _closing_tldr(reply)
        if not voice.strip():
            # Nothing but a list or code: a voice turn still gets a voice
            # reply, which says it without the closing tl;dr, and the screen
            # keeps what it can't do without.
            voice, screen = body, reply
        spoken = _speakable(voice)
        if not spoken:
            return reply, attachments
        if self._config.bridges_exit_socket:
            try:
                named = await exit_filter.names_third_party(
                    self._config.bridges_exit_socket, spoken, "voice"
                )
            except exit_filter.ExitUnavailable as e:
                log.error(
                    "[%s] Voice backstop: not spoken, the exit filter did not answer: %s",
                    ctx.trace_id[:8],
                    e,
                )
                return reply, attachments
            if named:
                log.info(
                    "[%s] Voice backstop: not spoken, the exit filter found third-party "
                    "data in it; the text goes out as text",
                    ctx.trace_id[:8],
                )
                return reply, attachments
        with voicing_reply():
            result = await self._tool_registry.execute(VOICE_TOOL, {"text": spoken})
        audio = [a for a in result.get("attachments", []) if _has_audio([a])]
        if not audio:
            log.warning(
                "[%s] Voice backstop: tts returned no audio — %s",
                ctx.trace_id[:8],
                redact_content(result.get("text", ""), 200),
            )
            return reply, attachments
        log.info(
            "[%s] Voice backstop: spoke %d chars of a %d-char text-only reply to a "
            "voice turn; %d chars stay on screen%s",
            ctx.trace_id[:8],
            len(spoken),
            len(reply),
            len(screen),
            ", its closing tl;dr line unspoken among them" if tldr else "",
        )
        return screen, [*attachments, *audio]

    def _summary_continuation(self, ctx: _MessageState) -> SummaryContinuation | None:
        """The diary turn's last request and its answer, for the nightly summary to continue.

        Taken before the turn's rows leave the session, formatted as the loop
        formats each call of the turn (its cache scope, its trailer on the row
        it opened on) with the turn's answer last (``session.SummaryContinuation``).
        None when the turn did not end on an answer (a tool call or a capped
        call left last) or its prompt row carries no clock stamp to name the
        diary by.
        """
        session = ctx.session
        assert session is not None and ctx.fmt_system is not None  # _build_context
        last = session.messages[-1] if session.messages else None
        stamp = opening_stamp(session.messages[ctx.msg_count_before - 1])
        if (
            last is None
            or last["role"] != "agent"
            or last.get("tool_calls")
            or stamp is None
        ):
            return None
        provider = self._get_provider(ctx.role)
        return SummaryContinuation(
            provider=provider,
            system=ctx.fmt_system,
            tools=provider.format_tools(ctx.tools, ctx.withheld) if ctx.tools else [],
            messages=list(
                provider.format_messages(
                    session.messages, cache_scope=ctx.cache_scope, trailer=ctx.trailer
                )
            ),
            made_at=time.monotonic(),
            diary_stamp=stamp,
        )

    async def _discard_diary_turn(self, ctx: _MessageState) -> None:
        """Drop the diary turn's own rows from the session once its events are on record.

        On the forced nightly path the in-flight turn IS the diary turn: its
        prompt (a ~3.7k-token synthetic user row) plus the tool traffic that
        writes the diary (dozens of rows, tens of thousands of tokens). Every output of
        that turn already lives in the workspace — the dated file it wrote under
        ``[behavior.compaction] diary_dir``, and the ``[agent.context]`` files
        it rewrote, which the system prompt reloads every turn — and
        ``_persist_response`` has just mirrored each row into
        ``sessions.events`` — in the session they are pure duplication. The
        compaction's in-flight-turn protection would keep them verbatim, carry
        them into every turn of the following day, and set a post-compaction
        floor close to the threshold, forcing mid-conversation threshold
        compactions that hard-delete the user's raw turns. Runs before the compaction warning, the harvest and
        the compaction, so none of them reads the turn as conversation.

        The prompt sits at ``msg_count_before - 1``: ``_setup_session``
        appends it last and ``_build_context`` snapshots the count after,
        and again after each pre-loop compaction.
        """
        session = ctx.session
        assert session is not None  # set by _setup_session
        prompt_idx = ctx.msg_count_before - 1
        prompt = session.messages[prompt_idx]
        if prompt["role"] != "user" or not prompt.get("synthetic", False):
            raise RuntimeError(
                f"[{ctx.trace_id[:8]}] refusing to discard the diary turn of session "
                f"{session.id}: row {prompt_idx} is not the synthetic prompt "
                f"(role={prompt['role']})"
            )
        dropped = await session.truncate_messages(prompt_idx, reason=_DIARY_TURN_REASON)
        log.info(
            "[%s] Discarded the diary turn from session %s: %d rows",
            ctx.trace_id[:8],
            session.id,
            dropped,
        )

    async def _compact_session(
        self, ctx: _MessageState, keep_recent_pct: float
    ) -> None:
        """Run compaction with shared prompt, cost, and config."""
        assert ctx.session is not None  # set by _setup_session
        prompt = self._config.compaction_prompt.replace(
            "{agent_name}",
            self._config.agent_name,
        ).replace("{max_tokens}", str(self._config.compaction_max_tokens))
        # Tell the summarizer when an identity file changed inside the span it
        # is folding: the oldest row's stamp bounds the span from below, and a
        # stable file newer than it changed the rules mid-conversation. An
        # unstamped oldest row is an in-flight row not yet persisted — a
        # session that short has nothing to summarize.
        oldest = (
            ctx.session.messages[0].get("_created_at") if ctx.session.messages else None
        )
        if isinstance(oldest, _dt.datetime):
            changed = self._context_builder.stable_changed_since(oldest)
            if changed:
                prompt = (
                    f"{prompt}\n{_compaction_identity_note(changed, self._user_tz)}"
                )
                log.info(
                    "[%s] Identity files changed inside the span being compacted — "
                    "note added: %s",
                    ctx.trace_id[:8],
                    ", ".join(name for name, _ in changed),
                )
        # Bound the old/recent split to the pre-turn message count so a live
        # turn's own rows cannot displace the conversation from the verbatim
        # tail. The bound is a no-op on the pre-loop budget path
        # (msg_count_before equals the current length) and on the forced
        # nightly path (_discard_diary_turn has already dropped the turn).
        await self._session_mgr.compact_session(
            ctx.session,
            self._get_provider("compaction"),
            prompt,
            trace_id=ctx.trace_id,
            system_blocks=self._context_builder.build_stable(),
            cost=self._cost_context_for("compaction", ctx.session.id, ctx.call_type),
            keep_recent_pct=keep_recent_pct,
            min_messages=COMPACTION_MIN_MESSAGES,
            tool_result_max_chars=2000,
            split_within=ctx.msg_count_before,
            user_tz=self._user_tz,
            continuation=ctx.continuation,
        )

    async def _ensure_context_budget(self, ctx: _MessageState) -> bool:
        """Compact session if context utilization exceeds 80%.

        Called before the agentic loop to guarantee context fits.
        Returns True if the message can proceed, False if context
        could not be brought within budget (caller should fail).

        Measure, compact, measure again: the schedule holds two passes — the
        configured ``keep_recent_pct``, then an emergency 15% — and every
        pass is weighed before the next one runs or the turn is refused. The
        refusal belongs to a history that is still too large after the last
        compaction, not to the compaction having happened: a turn the
        emergency pass had just made room for was refused anyway, and
        ``process_message`` rolled the user's message back over a
        ``context_budget_exceeded`` that no longer described the session.

        Two figures describe the prompt. ``_history_tokens`` estimates it in
        cl100k tokens from message bodies alone — no system prompt, no tool schemas, no role
        framing — and so reads well under the request the provider receives.
        ``Session.last_input_tokens`` is the size the provider measured on the
        last agent turn, the figure the compaction threshold trusts; it is a
        floor, not the current size, because this turn has appended rows since
        it was taken. The first measurement therefore weighs whichever is
        larger.

        Every measurement after a compaction weighs the estimate alone. Once
        this call has compacted, the measurement describes a request that no
        longer exists and nothing has replaced it: ``compact_session`` strips
        ``usage`` from the rows it keeps, and a session it declines to compact
        — shorter than ``min_messages``, nothing to summarize — leaves the old
        figure standing. Read again it would escalate to the emergency
        compaction and then refuse a turn whose live history is small.
        """
        session = ctx.session
        assert session is not None  # set by _setup_session
        provider = self._get_provider(ctx.role)
        max_ctx = provider.capabilities.max_context_tokens
        if max_ctx <= 0:
            return True

        remaining = [
            ("pre-loop", self._config.compaction_keep_pct),
            ("emergency", 0.15),
        ]
        measured_floor = session.last_input_tokens

        while True:
            ratio = max(_history_tokens(session.messages), measured_floor) / max_ctx
            if ratio <= 0.80:
                return True
            if not remaining:
                log.error(
                    "[%s] Context still over budget after emergency compaction",
                    ctx.trace_id[:8],
                )
                if metrics.ENABLED:
                    metrics.ERRORS_TOTAL.labels(
                        error_type="context_budget_exceeded"
                    ).inc()
                return False

            label, keep_pct = remaining.pop(0)
            # Past this compaction the provider's measurement describes a
            # request that no longer exists (see above): the estimate is the
            # whole figure from here on.
            measured_floor = 0
            log.warning(
                "[%s] Context at %.0f%% — running %s compaction (keep_recent=%.0f%%)",
                ctx.trace_id[:8],
                ratio * 100,
                label,
                keep_pct * 100,
            )
            if metrics.ENABLED:
                metrics.ERRORS_TOTAL.labels(
                    error_type="context_emergency_compaction"
                ).inc()

            await self._compact_session(ctx, keep_pct)

            # Rebuild context after compaction rewrote messages
            await self._build_context(ctx, provider)

    async def _run_compaction_if_needed(self, ctx: _MessageState) -> None:
        """Run consolidation + compaction if threshold is exceeded.

        Consolidation must succeed before compaction runs — compacting
        unconsolidated messages is permanent fact loss. If consolidation
        fails, compaction is skipped this pass; the next message that
        crosses the threshold retries consolidation.

        The forced nightly pass fires regardless of size, so on a quiet day it
        arrives at a list the last one already compacted —
        ``[summary, marker, tail]`` with the diary turn discarded — and hands
        its own summary back to the summarizer, a summary of a summary, one
        generation lossier every night until the tail is gone. Nothing
        appended since that summary was written means there is nothing left to
        fold, and the pass is skipped whole: the harvest too, since it exists
        to rescue facts from rows a compaction is about to summarize away and
        this one destroys nothing. Only the forced path is guarded — a
        threshold compaction fires because the live prompt outgrew the window,
        and skipping it would leave the next turn over budget.
        """
        session = ctx.session
        assert session is not None  # set by _setup_session
        _needs_compact = ctx.force_compact or session.needs_compaction(
            self._config.compaction_threshold
        )
        if not _needs_compact:
            return
        if ctx.force_compact and nothing_appended_since_compaction(session.messages):
            log.info(
                "[%s] Forced compact: nothing appended since the last "
                "compaction — skipped",
                ctx.trace_id[:8],
            )
            return
        harvested_through_now = False
        if self._config.consolidation_enabled:
            # Harvest the about-to-be-compacted messages (facts + an episode, in
            # the agent's voice) before they're summarized away — the same job the
            # scheduled maintenance pass does, fired here so nothing is lost.
            # A span holding no real user message (only the agent's own
            # output) is declined and consumed inside the harvest itself,
            # which reads the span under the maintenance lock.
            harvest = await operations.harvest_conversation(
                session,
                self._config,
                self._pool,
                self.process_message,
                self.get_session_lock,
                # The forced nightly compaction closes the day; a threshold
                # compaction fires because the context filled up mid-exchange,
                # and the harvest brief grades facts accordingly.
                mid_conversation=not ctx.force_compact,
            )
            if not harvest["ok_to_compact"]:
                if metrics.ENABLED:
                    metrics.ERRORS_TOTAL.labels(
                        error_type="consolidation_blocked_compaction"
                    ).inc()
                return  # Skip compaction — don't summarize unconsolidated messages
            # ok_to_compact, not harvested: the harvest also reports False when
            # there was nothing new to consolidate (watermark already at the end),
            # when the span held no extractable text, or when the span gate
            # declined the dispatch — in all three the list is consolidated as
            # far as a harvest could ever take it, so the post-compaction
            # re-point below still owes the rewritten list a watermark.
            harvested_through_now = True
        _pre_compactions = session.compaction_count
        await self._compact_session(ctx, self._config.compaction_keep_pct)
        # compaction_count only moves when the rewrite actually happened, so this
        # skips compact_session's early returns (too few messages, empty
        # transcript, summarizer error) — nothing was rewritten to re-point at.
        if harvested_through_now and session.compaction_count > _pre_compactions:
            await operations.advance_consolidation_after_compaction(
                session,
                self._pool,
                self.get_session_lock,
            )

    async def _auto_close_if_ephemeral(self, ctx: _MessageState) -> None:
        """Auto-close ephemeral sessions (talker 'system' or 'agent')."""
        if (
            ctx.talker in EPHEMERAL_TALKERS
            and not ctx.force_compact
            and not ctx.session_preexisted
        ):
            try:
                await self._session_mgr.close_session(ctx.session_key)
                log.info(
                    "Auto-closed %s session for %s", ctx.talker, _log_safe(ctx.sender)
                )
                if metrics.ENABLED:
                    metrics.SESSION_CLOSE_TOTAL.labels(
                        reason=f"auto_{ctx.talker}"
                    ).inc()
            except Exception:
                log.warning(
                    "Auto-close failed for %s session %s",
                    ctx.talker,
                    ctx.sender,
                    exc_info=True,
                )

    # ── Entry Point ──────────────────────────────────────────────

    async def compact_only(
        self, session: Session, trace_id: str, call_type: str
    ) -> None:
        """Run the nightly forced compaction with no turn in front of it.

        The nightly pass is a diary turn plus a forced compaction of the
        session that turn ran in. An empty ``[behavior.compaction]
        diary_prompt`` leaves nothing to write, but the compaction is still
        owed — it is why the pass fires regardless of the token threshold —
        so ``operations.handle_compact`` dispatches it here instead of through
        a turn. What the turn would have contributed is nothing the compaction
        reads: its rows are dropped again by ``_discard_diary_turn`` before
        the harvest and the split ever see the list.

        *call_type* labels the compaction's own cost rows, as it does on the
        turn path.
        """
        ctx = _MessageState(
            text="",
            sender=self._config.user_name,
            talker="user",
            trace_id=trace_id,
            session_key=f"user:{self._config.user_name}",
            session=session,
            # No turn appended to this list, so the old/recent split has no
            # rows of its own to keep out of the verbatim tail.
            msg_count_before=len(session.messages),
            force_compact=True,
            call_type=call_type,
        )
        await self._run_compaction_if_needed(ctx)

    async def process_message(
        self,
        text: str,
        sender: str,
        talker: Talker,
        attachments: list[Any] | None = None,
        response_future: asyncio.Future[dict[str, Any]] | None = None,
        trace_id: str = "",
        force_compact: bool = False,
        stream_queue: asyncio.Queue[dict[str, Any] | None] | None = None,
        channel: str = "",
        reply_to: str = "",
        session_key: str = "",
        call_type: str = "agentic",
        role: str = "primary",
    ) -> bool:
        """Process a single message through the agentic loop.

        *call_type* labels this message's cost rows in ``metering.costs``.
        A scheduled turn that runs inside a human session passes its own so
        its spend stays separable from conversation.

        *role* is the model role the turn runs on (``config.MODEL_ROLES``):
        its section's provider answers every call of the turn and its rates
        bill them; the agent's own turns run on ``primary``.

        Returns True when the turn completed — the agentic loop returned a
        response and it was finalized — and False when the turn was refused
        or failed before one (role violation, context budget, a model or loop
        error, an answer with nothing in it). Those failures are caught,
        rolled back and reported here rather than raised; the HTTP caller
        reads the same outcome off
        *response_future*. An in-process caller that must
        not treat a failed turn as done work (the harvest, the maintenance
        pass) reads the return value. Any other exception before the loop
        (session setup, context build, the pre-loop compaction) is rolled
        back (``_roll_back_before_loop``) and raised, for the caller to
        report: the message loop's per-item guard, or the endpoint.
        """
        _msg_start = time.time()
        if not trace_id:
            trace_id = str(uuid.uuid4())

        def _resolve(result: dict[str, Any]) -> None:
            """Hand the turn's outcome to its HTTP caller.

            The future answers ``/chat``; the end of the stream answers
            ``/chat/stream`` — with the same ``reply``, after every post-loop
            rewrite, on both. A failure ends the stream where it is
            classified, with the error event, so it only resolves here.
            """
            if response_future is not None and not response_future.done():
                response_future.set_result(result)
            if stream_queue is not None and "error" not in result:
                if result["reply"]:
                    stream_queue.put_nowait({"text": result["reply"]})
                stream_queue.put_nowait(
                    {
                        "done": True,
                        "stop_reason": ctx.response.stop_reason
                        if ctx.response
                        else "end_turn",
                        "reply": result["reply"],
                    }
                )
                stream_queue.put_nowait(None)  # sentinel

        provider = self._get_provider(role)

        # Build context bag
        ctx = _MessageState(
            text=text,
            sender=sender,
            talker=talker,
            trace_id=trace_id,
            channel=channel,
            reply_to=reply_to,
            session_key=session_key or f"{talker}:{sender}",
            role=role,
            model_name=provider.model,
            force_compact=force_compact,
            call_type=call_type,
            cache_scope=_cache_scope_for(talker, force_compact),
        )
        # Whatever this turn does to the session, a refresh of what it held
        # before is no longer what the session's next request sends.
        self._cancel_keep_warm(ctx.session_key)

        # Open the session, then preprocess: a preprocessor bills its own API
        # call (transcription) and names this session on the row. A failure
        # here still owes the session the same rollback as one further down —
        # no user row exists yet, but an ephemeral session this turn opened
        # must not outlive it.
        try:
            await self._resolve_session(ctx)
            # Run preprocessors before core attachment handling
            ctx.text, attachments = await self._run_preprocessors(ctx.text, attachments)
            # Process remaining attachments into text descriptions + image blocks
            ctx.text, ctx.image_blocks = await self._process_attachments(
                ctx.text,
                attachments,
                provider,
            )
        except Exception:
            await self._roll_back_before_loop(ctx)
            raise

        # Session setup: inject warnings, add user message
        try:
            ctx.turn_changes = self._turn_changes(ctx)
            await self._setup_session(ctx)
        except ConsecutiveRoleError:
            log.error(
                "[%s] Consecutive user messages blocked for %s",
                trace_id[:8],
                _log_safe(sender),
            )
            if metrics.ENABLED:
                metrics.ERRORS_TOTAL.labels(
                    error_type="consecutive_role_violation"
                ).inc()
            # add_user_message raised, so this turn persisted nothing: the
            # trailing user row belongs to an earlier turn and stays.
            await self._refuse_before_loop(
                "consecutive user messages — upstream bug",
                talker,
                ctx.session,
                _resolve,
                stream_queue,
            )
            return False
        except Exception:
            await self._roll_back_before_loop(ctx)
            raise

        # Decided once, before the context is built: _build_context withholds
        # send_message from a user turn without one.
        ctx.sink = self._interim_sink_for(ctx)

        # Set structured log context for this message cycle
        set_log_context(
            agent_id=self._config.resolved_agent_id,
            session_id=ctx.session.id if ctx.session else "",
            trace_id=trace_id,
        )

        # Build system prompt, recall, tools; pre-loop context budget check —
        # compact if over 80%
        try:
            await self._build_context(ctx, provider)
            within_budget = await self._ensure_context_budget(ctx)
        except Exception:
            await self._roll_back_before_loop(ctx)
            raise
        if not within_budget:
            # The one refusal after this turn persisted its user row: undo it.
            await self._roll_back_turn(ctx)
            await self._refuse_before_loop(
                "context budget exceeded after emergency compaction",
                talker,
                ctx.session,
                _resolve,
                stream_queue,
            )
            await self._close_ephemeral_after_failure(ctx)
            return False

        session = ctx.session
        assert session is not None  # set by _setup_session above

        # ── Monitor ──────────────────────────────────────────────
        monitor = _MonitorWriter(
            state=self._monitor_state,
            contact=sender,
            session_id=session.id,
            trace_id=trace_id,
            model=ctx.model_name,
        )
        monitor.write("thinking")

        # The operator chat stream's status line while a step's tools run;
        # its reply goes out once, after the loop (_resolve).
        on_status = None
        if stream_queue is not None:

            async def _on_status(status: str) -> None:
                await stream_queue.put({"status": status})

            on_status = _on_status

        await self._carry_held_neighbours(ctx)
        await self._carry_gone_paths(ctx)
        warm = self._warm_prefix(ctx, provider)

        def _on_response(response: LLMResponse) -> None:
            # The entry a call leaves lives from its send on (keep-warm's clock).
            ctx.last_call_at = time.monotonic() - (response._api_latency_ms or 0) / 1000
            monitor.on_response(response)

        try:
            await self._run_agentic(
                ctx,
                provider,
                _on_response,
                monitor.on_tool_results,
                on_status=on_status,
            )
            # Left last, the turn's own row would refuse every later message
            # to this session; with nothing to deliver, the turn has failed.
            # A cost-capped call delivers its note (_finalize_response).
            if (
                self._recorded_nothing(ctx)
                and ctx.response is not None
                and not ctx.response.cost_limited
            ):
                raise EmptyReply(
                    "the model answered with nothing: no text and no tool call "
                    f"(stop_reason={ctx.response.stop_reason}, "
                    f"calls={ctx.response.turns})"
                )
        except Exception as e:
            await self._handle_agentic_error(ctx, e, _resolve)
            if metrics.ENABLED:
                _outcome = "timeout" if isinstance(e, TimeoutError) else "error"
                metrics.MESSAGE_OUTCOME_TOTAL.labels(outcome=_outcome).inc()
            if stream_queue is not None:
                # Emit SSE error event before closing the stream
                await stream_queue.put({"error": str(e), "done": True})
                await stream_queue.put(None)  # sentinel
            return False
        finally:
            monitor.write("idle")

        # Whether the turn did work, for the time-to-first-message label —
        # read off the rows the loop appended, before finalization can
        # compact them away.
        ctx.work = _called_work_tool(session.messages[ctx.msg_count_before :])
        if ctx.talker == "user":
            self._hold_listed_neighbours(ctx)

        # When the final turn emits both `text` and `tool_calls`, the text
        # is preamble/reasoning by Anthropic + OpenAI convention — not a
        # user-facing reply.  Suppress it before downstream consumers (SSE
        # bridge, _deliver_reply) read response.text.  Persistence already
        # captured the original text via session.messages inside the
        # agentic loop, so the session log retains the model's emission.
        if ctx.response and ctx.response.text and ctx.response.tool_calls:
            ctx.response.text = None

        await self._finalize_response(ctx, _resolve)

        # ── Prometheus metrics ────────────────────────────────────────
        if metrics.ENABLED:
            _sid = ctx.session.id if ctx.session else ""
            _labels = {
                "talker": ctx.talker,
                "session_id": _sid,
                "sender": ctx.sender,
            }
            metrics.MESSAGES_TOTAL.labels(**_labels).inc()
            metrics.MESSAGE_DURATION.labels(**_labels).observe(time.time() - _msg_start)
            if ctx.response:
                turns = ctx.response.turns
                if turns > 0:
                    metrics.AGENTIC_TURNS.labels(**_labels).observe(turns)
                _total_cost = ctx.response.total_cost
                if isinstance(_total_cost, (int, float)) and _total_cost > 0:
                    metrics.MESSAGE_COST.labels(**_labels).observe(_total_cost)
            # Outcome: the single most important quality signal
            if ctx.response:
                if ctx.response.cost_limited:
                    _outcome = "cost_limited"
                elif ctx.response.stop_reason != "end_turn":
                    _outcome = "max_turns"
                else:
                    _outcome = "resolved"
            else:
                _outcome = "error"
            metrics.MESSAGE_OUTCOME_TOTAL.labels(outcome=_outcome).inc()
            # Time to the first thing the user received, on the turns someone was
            # reading live: the first interim's bridge 200, else the final
            # reply's resolve, from the user row.
            if ctx.sink is not None:
                first_at = ctx.sink.first_delivered_at or ctx.resolved_at
                metrics.TIME_TO_FIRST_MESSAGE.labels(
                    work="yes" if ctx.work else "no",
                ).observe(max(0.0, first_at - ctx.user_row_at))
        if warm is not None:
            self._start_keep_warm(ctx.session_key, warm, ctx.last_call_at)
        return True
