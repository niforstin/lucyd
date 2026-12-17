"""Knowledge-schema storage helpers + the consolidation watermark.

The persistence primitives shared by the agent's memory tools and the
maintenance harvest: fact upsert, episode storage, conversation
serialization for the harvest brief, and the per-session consolidation
watermark. Fact and episode *extraction* is not done here: the agent does it
itself, in the maintenance pass and the harvest turn, through its memory tools.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import re
from pathlib import Path
from typing import Any

import asyncpg

import metrics
from context import _estimate_tokens, truncate_to_tokens
from memory import vector_literal
from messages import Message, ToolResultsMessage
from session import (
    _text_from_content,
    replaced_voice_notes,
    results_by_id,
    spoken_from_tool_calls,
)
from tools import TOOL_ERROR_PREFIX

log = logging.getLogger(__name__)


# ─── State Tracking ─────────────────────────────────────────────


async def get_unprocessed_range(
    session_id: str,
    messages: list[Message],
    compaction_count: int,
    pool: asyncpg.Pool,
) -> tuple[int, int]:
    """Return (start_idx, end_idx) of messages needing consolidation.

    Uses consolidation_state to determine what's been processed.

    Handles all lifecycle states:
    - First run: process everything
    - Normal accumulation: process new messages only
    - Post-compaction: skip summary message (index 0), process rest
    - No new content: return (0, 0)
    """
    state = await pool.fetchrow(
        "SELECT last_compaction_count, last_message_count "
        "FROM knowledge.consolidation_state "
        "WHERE session_id = $1",
        session_id,
    )

    if state is None:
        return (0, len(messages))

    last_compaction = state["last_compaction_count"]
    last_end = state["last_message_count"]

    if compaction_count > last_compaction:
        return (1, len(messages))

    if len(messages) > last_end:
        return (last_end, len(messages))

    return (0, 0)


async def update_consolidation_state(
    session_id: str,
    compaction_count: int,
    message_count: int,
    pool: asyncpg.Pool,
) -> None:
    await pool.execute(
        """INSERT INTO knowledge.consolidation_state
           (session_id,
            last_compaction_count, last_message_count, last_consolidated_at)
           VALUES ($1, $2, $3, now())
           ON CONFLICT (session_id)
           DO UPDATE SET last_compaction_count = EXCLUDED.last_compaction_count,
                         last_message_count = EXCLUDED.last_message_count,
                         last_consolidated_at = now()""",
        session_id,
        compaction_count,
        message_count,
    )


# ─── Message Serializer ─────────────────────────────────────────

# How much of a call's object and of its result's first line a ``[did]:``
# line carries. 100 holds a typical ``write`` result line whole once the
# workspace prefix is gone; a
# ``memory_write`` line carries the fact's whole value and an ``exec`` line
# its first line of output, of which the start says what happened.
_DID_CHARS = 100
# How much of an ``exec`` command names the call.
_DID_COMMAND_CHARS = 60
# How much of a sub-agent's report a ``[back room]:`` block carries: most
# reports whole and the bulk of all report text, while a day with several
# spawns stays bounded.
_BACK_ROOM_REPORT_CHARS = 6_000
# How much of the task handed to the sub-agent names its report.
_BACK_ROOM_TASK_CHARS = 120
# How a shell result ends when the command exited non-zero
# (``tools.shell._run_command``): the code is the outcome, and it sits on the
# last line, which the first line does not reach.
_EXIT_CODE_RE = re.compile(r"\[exit code: -?\d+\]\s*\Z")


def _clipped(text: str, limit: int) -> str:
    """*text* on one line, cut to *limit* characters with an ellipsis."""
    line = " ".join(text.split())
    return line if len(line) <= limit else line[: limit - 1].rstrip() + "…"


def _did_target(name: str, arguments: dict[str, object]) -> str | None:
    """What a call that changes something names as its object, or None for any other call.

    These are the calls whose effect outlives the turn — a file written or
    edited, a fact stored or retired, an episode recorded, a job scheduled or
    cancelled — and ``exec``, whose command may write anything. ``""`` for
    a call with no object to name (``record_episode``: its result names the
    episode). Every name here is a registered tool and every argument read is
    in its schema (``tests/test_consolidation.py`` holds the two together).
    """
    match name:
        case "write" | "edit":
            return str(arguments.get("file_path", ""))
        case "memory_write":
            return f"{arguments.get('entity', '')}.{arguments.get('attribute', '')}"
        case "memory_forget":
            ids = arguments.get("ids")
            if isinstance(ids, list) and ids:
                return " ".join(f"#{i}" for i in ids)
            return f"{arguments.get('entity', '')}.{arguments.get('attribute', '')}"
        case "record_episode":
            return ""
        case "remind_user" | "schedule_self_task":
            return str(arguments.get("when", ""))
        case "cancel_scheduled":
            return f"job {arguments.get('job_id', '')}"
        case "exec":
            return (
                f"({_clipped(str(arguments.get('command', '')), _DID_COMMAND_CHARS)})"
            )
        case _:
            return None


def _did_from_tool_calls(
    msg: Message,
    results: ToolResultsMessage | None,
    workspace: Path,
) -> str:
    """One ``[did]:`` line per call of *msg* that changes something, with what came back.

    The harvest otherwise reads only what the agent said, so it cannot tell a
    write that happened from a claim of one: a pass that finds a note the
    agent wrote gone (the user deleted it) and sees only "i saved the draft
    to the vault too" records the claim as false. Each line names the
    tool, its object (``_did_target``) and the first line of its result from
    the tool-result row that follows — an ``Error:`` included, since a write
    that failed is what happened too, and a shell result's exit code beside
    it. The object is left out when the result line already names it. A call
    with no result row is said to have none. Paths are given relative to
    *workspace*, as the agent knows its files. A claim with no call behind it
    gets no line, which is how the harvest can see it is only a claim.
    """
    tool_calls = msg.get("tool_calls")
    if not isinstance(tool_calls, list):
        return ""
    by_id = results_by_id(results)
    prefix = f"{workspace}/"
    lines: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        arguments = tc.get("arguments")
        if not isinstance(arguments, dict):
            continue
        name = str(tc.get("name", ""))
        target = _did_target(name, arguments)
        if target is None:
            continue
        target = target.replace(prefix, "")
        result = by_id.get(str(tc.get("id", "")))
        if result is None:
            head = "no result recorded"
        else:
            first = next((line for line in result.splitlines() if line.strip()), "")
            head = _clipped(first.replace(prefix, ""), _DID_CHARS)
            exit_code = _EXIT_CODE_RE.search(result)
            if exit_code is not None and exit_code.group().strip() != first.strip():
                head = f"{head} … {exit_code.group().strip()}"
        named = (
            f" {_clipped(target, _DID_CHARS)}" if target and target not in head else ""
        )
        lines.append(f"[did]: {name}{named} → {head}")
    return "\n".join(lines)


def _back_room_from_tool_calls(msg: Message, results: ToolResultsMessage | None) -> str:
    """One ``[back room]:`` block per sub-agent *msg* sent: the agent's task, then its report.

    A report comes back as the call's result, which the harvest otherwise
    leaves out, and compaction then deletes the only copy: a caveat in a
    report that the agent's reply did not carry would otherwise reach no fact
    and be lost. The task is the start of the prompt the agent gave; the report
    follows whole up to ``_BACK_ROOM_REPORT_CHARS`` and then says how much is
    cut. A spawn that failed shows its error line, and one with no result row
    says it has none.
    """
    tool_calls = msg.get("tool_calls")
    if not isinstance(tool_calls, list):
        return ""
    by_id = results_by_id(results)
    blocks: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict) or tc.get("name") != "sessions_spawn":
            continue
        arguments = tc.get("arguments")
        prompt = arguments.get("prompt", "") if isinstance(arguments, dict) else ""
        task = _clipped(str(prompt), _BACK_ROOM_TASK_CHARS)
        report = by_id.get(str(tc.get("id", "")))
        if report is None:
            blocks.append(f"[back room]: {task} → no report recorded")
        elif report.startswith(TOOL_ERROR_PREFIX):
            blocks.append(
                f"[back room]: {task} → {_clipped(report.splitlines()[0], _DID_CHARS)}"
            )
        else:
            body = report.strip()
            if len(body) > _BACK_ROOM_REPORT_CHARS:
                cut = len(body) - _BACK_ROOM_REPORT_CHARS
                body = (
                    f"{body[:_BACK_ROOM_REPORT_CHARS].rstrip()}\n"
                    f"[… the last {cut:,} chars of the report are not shown]"
                )
            blocks.append(f"[back room]: {task} → its report:\n{body}")
    return "\n".join(blocks)


def serialize_messages(
    messages: list[Message],
    start_idx: int,
    end_idx: int,
    *,
    max_tokens: int,
    workspace: Path,
) -> tuple[str, int]:
    """Convert messages to a text block for LLM extraction.

    Keeps what the user wrote and the agent's content, within *max_tokens*
    cl100k tokens counted line by line (0: no budget, the whole range; the
    callers size it from the reading model's window,
    ``operations._conversation_budget``). Tool results are left out, and so
    are framework-authored ``role='user'`` rows (``UserMessage.synthetic``:
    the loop's ``[system: …]`` advisories, the diary-cron prompt, the
    compaction summary and marker, the external-trigger anchor) — rendered as ``user: …`` they read as something
    the user said, which is what a harvest writes durable facts from. The
    agent's answer to such a row stays: it is its own output. For an agent
    message what it said through its tool calls is recovered from them and
    the tool-result row that follows (see ``spoken_from_tool_calls``) so a
    ``tts`` reply that ends in ``NO_REPLY`` still carries its words, what
    it did through them is named one ``[did]:`` line per call that changes
    something (``_did_from_tool_calls``; its paths relative to *workspace*),
    and what a sub-agent it sent reported follows its task on a
    ``[back room]:`` line (``_back_room_from_tool_calls``).

    Returns ``(text, stop_idx)``: the rows before ``stop_idx`` are in the text
    whole or were left out, none from it on are in it at all — ``end_idx``
    when the range fit the budget. A harvest advances the consolidation
    watermark to ``stop_idx``, never past it, and serializes the rest as its
    next slice. One row larger than the whole budget is the exception: it is
    carried cut to the budget and counted consumed, so a slice always makes
    progress.
    """
    parts: list[str] = []
    tokens = 0
    replaced = replaced_voice_notes(messages[start_idx:])
    for idx in range(start_idx, min(end_idx, len(messages))):
        msg = messages[idx]
        role = msg.get("role", "")
        if role not in ("user", "agent"):
            continue
        if msg["role"] == "user" and msg.get("synthetic", False):
            continue
        if role == "agent":
            text = msg.get("text", "")
            following = messages[idx + 1] if idx + 1 < len(messages) else None
            results = (
                following
                if following is not None and following["role"] == "tool_result"
                else None
            )
            for recovered in (
                spoken_from_tool_calls(msg, results, replaced),
                _did_from_tool_calls(msg, results, workspace),
                _back_room_from_tool_calls(msg, results),
            ):
                if recovered:
                    text = f"{text}\n{recovered}" if text else recovered
        else:
            raw_content = msg.get("content", "")
            # _text_from_content handles str, list[dict], and None
            text = _text_from_content(
                raw_content
                if isinstance(raw_content, (str, list))
                else str(raw_content)
            )
        if not text:
            continue
        line = f"{role}: {text}"
        line_tokens = _estimate_tokens(line) if max_tokens else 0
        if max_tokens and tokens + line_tokens > max_tokens:
            if parts:
                return "\n".join(parts), idx
            log.warning(
                "Harvest conversation: row %d alone is %d cl100k tokens, over "
                "the %d-token (cl100k) budget — carried cut to the budget, the "
                "rest of the row is not harvested",
                idx,
                line_tokens,
                max_tokens,
            )
            return truncate_to_tokens(line, max_tokens), idx + 1
        parts.append(line)
        tokens += line_tokens
    return "\n".join(parts), end_idx


def span_has_user_message(
    messages: list[Message],
    start_idx: int,
    end_idx: int,
) -> bool:
    """True if the span holds a message the user actually wrote.

    Framework-authored ``role='user'`` rows don't count (``UserMessage.
    synthetic``: the diary-cron prompt, compaction summary/marker rows, the
    external-trigger anchor), and neither do the agent's own rows — a span of
    nothing but the agent's own scheduled outbound is its side awaiting a reply, not
    conversation. Rows persisted before the marker existed carry no key and
    count as the user: the conservative direction, since a false positive
    costs one dispatched pass while a false negative would sit on a real
    reply.
    """
    for msg in messages[start_idx:end_idx]:
        if msg["role"] == "user" and not msg.get("synthetic", False):
            return True
    return False


def span_start_date(
    messages: list[Message],
    start_idx: int,
    end_idx: int,
    fallback: _dt.date,
) -> _dt.date:
    """UTC calendar date of the earliest message in the span.

    Read off the transient ``_created_at`` a persisted row carries in memory
    (``Session.load`` / ``save_state``). A span whose rows have none yet —
    appended this turn and not persisted — began today: *fallback* is the
    caller's "today".
    """
    stamps = [
        stamp
        for msg in messages[start_idx:end_idx]
        if isinstance(stamp := msg.get("_created_at"), _dt.datetime)
    ]
    if not stamps:
        return fallback
    return min(stamps).astimezone(_dt.timezone.utc).date()


def span_last_user_at(
    messages: list[Message],
    start_idx: int,
    end_idx: int,
) -> _dt.datetime | None:
    """When the user last wrote inside the span, or ``None`` if they did not.

    Framework-authored ``role='user'`` rows are skipped (``UserMessage.
    synthetic``), and so is a row with no persisted ``_created_at`` — a user
    row is persisted the instant it arrives, so one without a stamp is not
    evidence the user kept talking. The maintain brief compares this against
    when each new fact was written: a fact recorded before the user last wrote
    may have been superseded by what they said after (``operations._facts_block``).
    """
    stamps = [
        stamp
        for msg in messages[start_idx:end_idx]
        if msg["role"] == "user"
        and not msg.get("synthetic", False)
        and isinstance(stamp := msg.get("_created_at"), _dt.datetime)
    ]
    return max(stamps) if stamps else None


async def episodes_on_record_since(
    since: _dt.date,
    pool: asyncpg.Pool,
    *,
    limit: int,
) -> list[asyncpg.Record]:
    """Episodes already recorded for *since* onward, newest first.

    The harvest brief hands these to the agent so a stretch it already
    recorded inline (``record_episode`` at the close of a conversation) is
    not written into episodic memory a second time by the harvest that
    follows it. A calendar day is the sharpest predicate the store offers:
    ``knowledge.episodes`` carries a ``date`` and no finer timestamp, and
    ``session_id`` is the same constant for an inline record and a harvest
    record (``tools/memory_write.py``). Over-inclusive by up to a day on
    purpose — the brief informs, it never suppresses.
    """
    rows: list[asyncpg.Record] = await pool.fetch(
        "SELECT id, date, topics, summary FROM knowledge.episodes "
        "WHERE date >= $1 ORDER BY id DESC LIMIT $2",
        since,
        limit,
    )
    return rows


# knowledge.facts.confidence is REAL: a float4 round-trip perturbs the low
# significant digits, which must not read as a regrade on re-assertion.
_CONFIDENCE_EPSILON = 1e-6


async def upsert_fact(
    entity: str,
    attribute: str,
    value: str,
    pool: asyncpg.Pool,
    confidence: float = 1.0,
    source_session: str = "",
    embedding: list[float] | None = None,
    embedding_model: str = "",
) -> str:
    """Insert or update a single fact. Returns 'new', 'updated', 'regraded', or 'unchanged'.

    The only writer of a fact's value. Leaves exactly ONE live row for
    ``(entity, attribute)``: the row whose value equals the write is kept
    (touched, or re-graded in place — a graded re-assertion is newer
    information about the same value, and created_at, recall's recency key,
    must not move for it), a new row is inserted when none matches, and
    every other live row for the pair is invalidated in the same transaction.
    So a pair that has acquired two live rows (an alias merge re-homing a
    fact next to its duplicate) is folded by the next write to it. 'updated'
    covers that fold too — the caller reads the live rows beforehand if it
    wants to name what was folded. Caller must normalize entity/attribute
    and resolve aliases beforehand. A new row stores *embedding* (of
    ``memory.fact_embedding_text``) with the model that made it; a kept row
    keeps its own, and the index run embeds any row left without one.
    """
    rows = await pool.fetch(
        "SELECT id, value, confidence FROM knowledge.facts "
        "WHERE entity = $1 AND attribute = $2 AND invalidated_at IS NULL "
        "ORDER BY created_at, id",
        entity,
        attribute,
    )
    match = next((r for r in rows if r["value"] == value), None)
    others = [r["id"] for r in rows if match is None or r["id"] != match["id"]]

    async with pool.acquire() as conn, conn.transaction():
        if others:
            await conn.execute(
                "UPDATE knowledge.facts SET invalidated_at = now() "
                "WHERE id = ANY($1::int[]) AND invalidated_at IS NULL",
                others,
            )
        if match is not None:
            if abs(match["confidence"] - confidence) > _CONFIDENCE_EPSILON:
                await conn.execute(
                    "UPDATE knowledge.facts "
                    "SET confidence = $2, accessed_at = now() WHERE id = $1",
                    match["id"],
                    confidence,
                )
                return "updated" if others else "regraded"
            await conn.execute(
                "UPDATE knowledge.facts SET accessed_at = now() WHERE id = $1",
                match["id"],
            )
            return "updated" if others else "unchanged"
        await conn.execute(
            "INSERT INTO knowledge.facts "
            "(entity, attribute, value, confidence, source_session, "
            "embedding, embedding_model) "
            "VALUES ($1, $2, $3, $4, $5, $6::vector, $7)",
            entity,
            attribute,
            value,
            confidence,
            source_session,
            vector_literal(embedding) if embedding else None,
            embedding_model if embedding else None,
        )
    return "updated" if rows else "new"


async def store_episode(
    data: dict[str, Any],
    session_id: str,
    pool: asyncpg.Pool,
    *,
    day: _dt.date,
) -> int | None:
    """Store extracted episode in DB. Returns episode ID or None.

    *day* is the UTC calendar day of the conversation the episode narrates,
    never the day it is written: a pass at 00:03Z narrates the evening
    before (``tools.memory_write.narrating``). UTC, as ``span_start_date``,
    ``episodes_on_record_since`` and recall's ``search_episodes`` read it.
    """
    episode = data.get("episode", {})
    topics = episode.get("topics", [])
    decisions = episode.get("decisions", [])
    summary = episode.get("summary", "")
    emotional_tone = episode.get("emotional_tone", "")

    if not topics and not decisions and emotional_tone == "neutral":
        return None

    if not summary:
        return None

    episode_id: int | None = await pool.fetchval(
        """INSERT INTO knowledge.episodes
           (session_id, date, topics, decisions, summary, emotional_tone)
           VALUES ($1, $2, $3::jsonb, $4::jsonb, $5, $6)
           RETURNING id""",
        session_id,
        day,
        json.dumps(topics),
        json.dumps(decisions),
        summary,
        emotional_tone,
    )
    if metrics.ENABLED:
        metrics.MEMORY_OPS_TOTAL.labels(operation="episode_created").inc()

    return episode_id
