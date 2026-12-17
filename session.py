"""Session manager — persistence, routing, and compaction.

Sessions stored in PostgreSQL: sessions.sessions, sessions.messages,
sessions.events. Messages loaded into RAM during processing and
persisted back to Postgres on state changes.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import logging
import re
import time
import uuid
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import asyncpg

import metrics
from config import USER_CLOCK_FMT
from messages import (
    AssistantMessage,
    Message,
    ToolResultEntry,
    ToolResultsMessage,
    UserMessage,
)

if TYPE_CHECKING:
    from metering import MeteringDB

from providers import CostContext, LLMProvider, LLMResponse, ModelRefusal, SystemPrompt
from tools import (
    INTERIM_VOICE_NOTE,
    SEND_MESSAGE_TOOL,
    TOOL_ERROR_PREFIX,
    VOICE_NOTE_REPLACES,
    VOICE_TOOL,
)

log = logging.getLogger(__name__)

# The fewest rows a compaction folds: below it there is no conversation worth
# summarizing yet (``SessionManager.compact_session`` returns), and the nightly
# report owes no compaction (``operations.handle_compact``).
COMPACTION_MIN_MESSAGES = 4


AUDIT_TRUNCATION_LIMIT = 500


# The anchor row ``append_outbound_to_user`` gives an empty session for a
# proactive outbound (an agent turn's send_message, /api/v1/outbound/send):
# framework-authored, so the next turn opens on a user row.
PROACTIVE_ANCHOR = (
    "[external trigger: agent acted on a scheduled task and sent you the "
    "following message]"
)


class ConsecutiveRoleError(RuntimeError):
    pass


def _text_from_content(content: str | list[dict[str, str]] | None) -> str:
    """Extract text from message content.

    Content should always be ``str`` in the internal session format.
    Non-string content (e.g. legacy content block lists) is detected,
    logged, and coerced — the operator should investigate via the
    ``session_invalid_content_format_total`` metric.
    """
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    # Non-string content: legacy format or upstream bug.
    log.warning(
        "Non-string content detected (type=%s), coercing", type(content).__name__
    )
    if metrics.ENABLED:
        metrics.ERRORS_TOTAL.labels(error_type="invalid_content_format").inc()
    if isinstance(content, list):
        return " ".join(
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def _opens_a_turn(msg: Message) -> bool:
    """True for a user row that opened a turn and so awaits an agent reply.

    Every ``role='user'`` row does except the two compaction writes — the
    summary and its marker (``UserMessage.compaction``). A session that
    compaction reduced to those two ends on a user row that is neither an
    unanswered message nor an orphan.
    """
    return msg["role"] == "user" and not msg.get("compaction", False)


def _prompt_from_row(value: str | None) -> list[dict[str, str]] | None:
    """A stored prompt column (asyncpg hands JSONB over as its text)."""
    if value is None:
        return None
    blocks: list[dict[str, str]] = json.loads(value)
    return blocks


def _prompt_to_row(blocks: list[dict[str, str]] | None) -> str | None:
    return None if blocks is None else json.dumps(blocks, ensure_ascii=False)


def _validate_turn_structure(messages: list[Message]) -> None:
    """Detect corrupted turn structure in a message list.

    Checks strict adjacency: every agent message with tool_calls must
    be immediately followed by a tool_result message.  Violations are
    logged and counted via Prometheus — the session is NOT mutated.
    The API call will reject the invalid structure, and the operator
    investigates and fixes the DB manually.
    """
    i = 0
    while i < len(messages):
        msg = messages[i]
        if msg["role"] == "agent" and msg.get("tool_calls"):
            if i + 1 < len(messages) and messages[i + 1]["role"] == "tool_result":
                i += 2  # valid pair, skip both
                continue
            # Orphaned tool_calls: no adjacent tool_result
            tc_ids = [tc.get("id", "?") for tc in msg.get("tool_calls", [])]
            log.error(
                "Session corruption: orphaned tool_calls at index %d "
                "(tool_call_ids=%s, next_role=%s)",
                i,
                tc_ids,
                messages[i + 1]["role"] if i + 1 < len(messages) else "END",
            )
            if metrics.ENABLED:
                metrics.ERRORS_TOTAL.labels(error_type="session_corruption").inc()
        elif msg["role"] == "tool_result":
            # tool_result without preceding agent(tool_calls)
            log.error(
                "Session corruption: orphaned tool_result at index %d",
                i,
            )
            if metrics.ENABLED:
                metrics.ERRORS_TOTAL.labels(error_type="session_corruption").inc()
        i += 1


def _context_tokens_from_usage(usage: dict[str, int] | None) -> int:
    """Prompt size the provider measured for an agent message, in tokens.

    ``None`` — the message carries no ``usage`` at all — means not measured
    yet, and is a designed state rather than a fault: ``compact_session``
    strips ``usage`` from every row it keeps, and ``append_outbound_to_user``
    writes a message no provider call produced. Both leave the newest agent
    message unmeasured until the next reply, so this reports 0 quietly. An
    error counter here would count the healthy path.

    A ``usage`` dict without ``context_tokens`` is malformed — every provider
    writes the field in ``LLMResponse.to_internal_message`` — and raises, so
    a broken measurement surfaces at the caller's boundary instead of passing
    for a plausible number.
    """
    if usage is None:
        return 0
    return int(usage["context_tokens"])


class Session:
    """A single conversation session backed by PostgreSQL."""

    def __init__(
        self,
        session_id: str,
        pool: asyncpg.Pool,
        model: str = "",
        contact: str = "",
    ) -> None:
        self.id = session_id
        self._pool = pool
        self.messages: list[Message] = []
        self.model = model
        self.contact = contact
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.compaction_count = 0
        # The system prompt this session sends on every call, and the render it
        # was last told about (MessagePipeline._prompt_changes); None until its
        # first turn renders it and after a compaction.
        self.prompt_sent: list[dict[str, str]] | None = None
        self.prompt_seen: list[dict[str, str]] | None = None
        self.trace_id = ""  # Set per-message; included in events
        self._persisted_count = 0  # Messages already in DB; append-only beyond this

    async def load(self) -> bool:
        """Load session state and messages from Postgres. Return True if loaded."""
        row = await self._pool.fetchrow(
            "SELECT * FROM sessions.sessions WHERE id = $1",
            self.id,
        )
        if not row:
            return False

        self.model = row["model"]
        self.contact = row["contact"]
        self.total_input_tokens = row["total_input_tokens"]
        self.total_output_tokens = row["total_output_tokens"]
        self.compaction_count = row["compaction_count"]
        self.prompt_sent = _prompt_from_row(row["prompt_sent"])
        self.prompt_seen = _prompt_from_row(row["prompt_seen"])

        # Load messages ordered by ordinal
        msg_rows = await self._pool.fetch(
            "SELECT content, created_at FROM sessions.messages "
            "WHERE session_id = $1 ORDER BY ordinal",
            self.id,
        )
        self.messages = []
        for r in msg_rows:
            msg: Message = json.loads(r["content"])
            msg["_created_at"] = r["created_at"]  # type: ignore[typeddict-unknown-key]  # transient key, stripped before persistence
            self.messages.append(msg)
        self._persisted_count = len(self.messages)
        _validate_turn_structure(self.messages)

        log.info("Resumed session %s (%d messages)", self.id, len(self.messages))
        return True

    async def repair_trailing_user_orphan(self) -> bool:
        """Drop a trailing user message no agent reply will ever follow.

        Four paths leave one behind: the daemon dying (SIGTERM/SIGKILL/fatal
        exception) between ``add_user_message`` and ``_persist_response``, the
        agentic loop failing outright, the turn being refused because its
        history stays over the context budget, and any other exception before
        the loop. The first three leave the row in Postgres —
        ``add_user_message`` persists immediately — while the response was
        only ever in-memory; on the fourth, the write itself may be what
        failed, and the DELETE then matches nothing. On the next user turn
        ``add_user_message`` would raise ``ConsecutiveRoleError`` and the
        session would be wedged until an outbound agent message restored
        alternation.

        The row leaves memory first, so the session is unwedged even when
        Postgres fails the DELETE; ``_persisted_count`` is rewound before it,
        so the next ``save_state`` deletes a row the DELETE left behind
        instead of writing a second row at its ordinal.

        Call after ``load()``, and when a failed or refused turn is rolled
        back (``pipeline.MessagePipeline._roll_back_turn``).  Returns
        ``True`` if a repair was performed.

        A trailing compaction row (the marker, ``UserMessage.compaction``)
        is not an orphan — it never awaited a reply — and is left alone;
        deleting it would eat the session's summary one load at a time.
        """
        if not self.messages or not _opens_a_turn(self.messages[-1]):
            return False
        orphan_ordinal = len(self.messages) - 1
        self.messages.pop()
        self._persisted_count = len(self.messages)
        await self._pool.execute(
            "DELETE FROM sessions.messages WHERE session_id = $1 AND ordinal = $2",
            self.id,
            orphan_ordinal,
        )
        log.warning(
            "Session %s: repaired trailing orphan user message at ordinal %d "
            "(no agent reply was persisted for it)",
            self.id,
            orphan_ordinal,
        )
        if metrics.ENABLED:
            metrics.ERRORS_TOTAL.labels(error_type="orphan_user_repaired").inc()
        return True

    async def truncate_messages(self, count: int, *, reason: str) -> int:
        """Drop the rows at index >= ``count``, in memory and in Postgres.

        The rows are gone from the session but not from the record: every
        message row was already mirrored into ``sessions.events`` when it was
        persisted, and this call appends a ``discard`` event carrying
        *reason* and the count, so the audit trail explains the gap.
        Returns the number of rows dropped; ``0`` when there was nothing past
        ``count``. The pipeline uses it to discard the nightly diary turn
        once that turn has run (``pipeline._discard_diary_turn``).
        """
        dropped = len(self.messages) - count
        if dropped <= 0:
            return 0
        del self.messages[count:]
        await self._pool.execute(
            "DELETE FROM sessions.messages WHERE session_id = $1 AND ordinal >= $2",
            self.id,
            count,
        )
        self._persisted_count = min(self._persisted_count, count)
        await self.append_event(
            {
                "type": "discard",
                "reason": reason,
                "from_ordinal": count,
                "removed_messages": dropped,
            }
        )
        return dropped

    async def _save_session_meta(self, conn: asyncpg.Connection) -> None:
        """Update session metadata row."""
        await conn.execute(
            """UPDATE sessions.sessions SET
               model = $2, updated_at = now(),
               total_input_tokens = $3, total_output_tokens = $4,
               compaction_count = $5
               WHERE id = $1""",
            self.id,
            self.model,
            self.total_input_tokens,
            self.total_output_tokens,
            self.compaction_count,
        )

    async def record_turn(
        self,
        index: int,
        *,
        note: str,
        tools: str,
        images: bool,
        effort: str,
        withheld: list[str],
    ) -> None:
        """Keep what the turn opened by row *index* is sent with on that row: its note, tools, images, level.

        ``UserMessage.turn_note``, ``turn_tools``, ``turn_images``,
        ``turn_compaction`` (the session's compaction count), ``turn_effort``
        and ``turn_withheld``: written before the turn's first call, so every
        later request renders the turn as it was sent. The row is already
        stored (``add_user_message``), so it is written again in place, and
        one ``turn_note`` event keeps the note beside the row's own event.
        """
        row = self.messages[index]
        assert row["role"] == "user"  # the row the turn opened on
        row["turn_note"] = note
        row["turn_tools"] = tools
        row["turn_compaction"] = self.compaction_count
        if images:
            row["turn_images"] = True
        else:
            row.pop("turn_images", None)
        row["turn_effort"] = effort
        if withheld:
            row["turn_withheld"] = withheld
        else:
            row.pop("turn_withheld", None)
        await self.rewrite_row(index)
        await self.append_event(
            {
                "type": "turn_note",
                "ordinal": index,
                "note": note,
                "tools": tools,
                "effort": effort,
                "withheld": withheld,
            }
        )

    async def rewrite_row(self, index: int) -> None:
        """Store row *index* again as it stands in memory, when it is stored already."""
        if index >= self._persisted_count:
            return
        row = self.messages[index]
        await self._pool.execute(
            "UPDATE sessions.messages SET content = $3::jsonb "
            "WHERE session_id = $1 AND ordinal = $2",
            self.id,
            index,
            json.dumps(
                {k: v for k, v in row.items() if not k.startswith("_")},
                ensure_ascii=False,
            ),
        )

    async def save_prompt(self) -> None:
        """Persist ``prompt_sent`` and ``prompt_seen``: written when they change, not with every row."""
        await self._pool.execute(
            "UPDATE sessions.sessions SET prompt_sent = $2::jsonb, "
            "prompt_seen = $3::jsonb WHERE id = $1",
            self.id,
            _prompt_to_row(self.prompt_sent),
            _prompt_to_row(self.prompt_seen),
        )

    async def save_state(self) -> None:
        """Persist session state + append new messages to Postgres.

        Only inserts messages beyond ``_persisted_count`` — existing
        rows keep their original ``created_at`` timestamps. Rows at or past
        ``_persisted_count`` are deleted first: they are rows this session
        dropped from memory while Postgres failed the delete (a rollback's
        ``repair_trailing_user_orphan``), and left there they would share an
        ordinal with the row that replaces them.
        """
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await self._save_session_meta(conn)
                await conn.execute(
                    "DELETE FROM sessions.messages WHERE session_id = $1 AND ordinal >= $2",
                    self.id,
                    self._persisted_count,
                )
                for i in range(self._persisted_count, len(self.messages)):
                    msg = self.messages[i]
                    content = {k: v for k, v in msg.items() if not k.startswith("_")}
                    # Carry the assigned time back so a later compaction can
                    # re-insert this row without losing it.
                    msg["_created_at"] = await conn.fetchval(  # type: ignore[typeddict-unknown-key]  # transient key, stripped before persistence
                        """INSERT INTO sessions.messages
                           (session_id, role, content, ordinal)
                           VALUES ($1, $2, $3::jsonb, $4)
                           RETURNING created_at""",
                        self.id,
                        msg["role"],
                        json.dumps(content, ensure_ascii=False),
                        i,
                    )
                self._persisted_count = len(self.messages)

    async def replace_all_messages(self) -> None:
        """Delete and re-insert all messages atomically.

        Used by compaction which rewrites the entire message list.
        Normal message flow uses ``save_state()`` (append-only).

        Each surviving message re-inserts under its original
        ``created_at`` (carried in memory since ``load``/``save_state``);
        rows compaction itself introduces have none and fall to ``now()``.
        Without this the retained verbatim tail would be re-stamped with
        the compaction instant, and the two readers of that column —
        the situational brief's "last user activity" gauge and the
        ``/maintain`` idle gate — would read a fabricated timeline.

        Every row then carries its assigned time back into memory, as
        ``save_state`` does, so the list mirrors the table without a reload.
        The summary row's stamp is what tells the next forced compaction
        whether anything has been appended since this one
        (``nothing_appended_since_compaction``); left unstamped
        until the next daemon start, it reads as a row that never reached
        Postgres.
        """
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await self._save_session_meta(conn)
                await conn.execute(
                    "DELETE FROM sessions.messages WHERE session_id = $1",
                    self.id,
                )
                for i, msg in enumerate(self.messages):
                    content = {k: v for k, v in msg.items() if not k.startswith("_")}
                    msg["_created_at"] = await conn.fetchval(  # type: ignore[typeddict-unknown-key]  # transient key, stripped before persistence
                        """INSERT INTO sessions.messages
                           (session_id, role, content, ordinal, created_at)
                           VALUES ($1, $2, $3::jsonb, $4,
                                   COALESCE($5::timestamptz, now()))
                           RETURNING created_at""",
                        self.id,
                        msg["role"],
                        json.dumps(content, ensure_ascii=False),
                        i,
                        msg.get("_created_at"),
                    )
                self._persisted_count = len(self.messages)

    async def append_event(self, event: dict[str, Any]) -> None:
        """Append event to sessions.events table."""
        event["timestamp"] = time.time()
        if self.trace_id:
            event["trace_id"] = self.trace_id
        await self._pool.execute(
            """INSERT INTO sessions.events
               (session_id, event_type, payload, trace_id)
               VALUES ($1, $2, $3::jsonb, $4)""",
            self.id,
            event.get("type", "unknown"),
            json.dumps(event, ensure_ascii=False),
            event.get("trace_id"),
        )

    async def add_user_message(
        self,
        text: str,
        sender: str = "",
        source: str = "",
        *,
        synthetic: bool = False,
        system_cue: str = "",
        turn_changes: str = "",
    ) -> None:
        """Add user message to session.

        ``synthetic=True`` marks the row as framework-authored (see
        ``UserMessage``) — set by the pipeline for the diary-cron turn,
        whose prompt arrives as ``role='user'`` without the user having
        written anything.

        ``system_cue`` carries the framework's own per-turn lines for this
        turn (``UserMessage.system_cue``). It is stored in its own field and
        mirrored into the row's event, so *text* holds the user's words alone
        wherever either is read back. ``turn_changes`` (the workspace lines
        changed since the session last saw them, ``UserMessage.turn_changes``)
        is stored and mirrored the same way.

        Raises ``ConsecutiveRoleError`` if the last message is already
        a user message — the caller must ensure role alternation. The one
        user row that may legitimately be last is a compaction write
        (``UserMessage.compaction``): a session compacted down to its
        summary ends on the marker, which opened no turn. The provider
        accepts the consecutive user rows that follow — every compacted
        session already opens on summary, marker, user.
        """
        if self.messages and _opens_a_turn(self.messages[-1]):
            raise ConsecutiveRoleError(
                f"Cannot add user message: last message is already role=user "
                f"(session {self.id}, {len(self.messages)} messages)"
            )
        user_msg: UserMessage = {"role": "user", "content": text}
        if system_cue:
            user_msg["system_cue"] = system_cue
        if turn_changes:
            user_msg["turn_changes"] = turn_changes
        if synthetic:
            user_msg["synthetic"] = True
        self.messages.append(user_msg)
        event: dict[str, Any] = {
            "type": "message",
            "role": "user",
            "content": text,
            "from": sender,
            "source": source,
        }
        if system_cue:
            event["system_cue"] = system_cue
        if turn_changes:
            event["turn_changes"] = turn_changes
        await self.append_event(event)
        await self.save_state()

    async def add_assistant_message(
        self, msg: AssistantMessage, persist_only: bool = False
    ) -> None:
        """Add assistant response (from LLMResponse.to_internal_message()).

        When persist_only=True, skip appending to self.messages (use when the
        agentic loop already appended to session.messages in-place).
        """
        if not persist_only:
            self.messages.append(msg)
        usage = msg.get("usage", {})
        self.total_input_tokens += usage.get("input_tokens", 0)
        self.total_output_tokens += usage.get("output_tokens", 0)
        await self.append_event({"type": "message", **msg})
        if not persist_only:
            await self.save_state()

    async def add_tool_results(
        self, results: list[ToolResultEntry], persist_only: bool = False
    ) -> None:
        """Add tool results to session.

        When persist_only=True, skip appending to self.messages (use when the
        agentic loop already appended to session.messages in-place).
        """
        if not persist_only:
            tr_msg: ToolResultsMessage = {"role": "tool_result", "results": results}
            self.messages.append(tr_msg)
        for r in results:
            await self.append_event(
                {
                    "type": "tool_result",
                    "tool_use_id": r.get("tool_call_id", ""),
                    "content": _text_from_content(r.get("content", ""))[
                        :AUDIT_TRUNCATION_LIMIT
                    ],
                }
            )
        if not persist_only:
            await self.save_state()

    async def add_subagent_record(
        self, call_id: str, outcome: str, rows: Sequence[Message]
    ) -> None:
        """Store what a sub-agent spawned in this session's turn did, as one ``subagent`` event.

        The nested loop's rows live only in ``tools.agents.tool_sessions_spawn``;
        this is their one durable copy. They are stored as this turn's own
        are (``add_assistant_message``, ``add_tool_results``): agent and user
        rows whole, each tool result cut at ``AUDIT_TRUNCATION_LIMIT``. They sit
        under ``rows``, so nothing that reads the agent's own rows by
        ``role`` or ``tool_calls`` counts a helper's. ``call_id`` names the
        ``sessions_spawn`` call; ``outcome`` is ``ok``, ``timeout`` or ``error``.
        """
        stored: list[dict[str, Any]] = []  # Any justified: JSON-bound message payloads
        for msg in rows:
            if msg["role"] == "tool_result":
                stored.append(
                    {
                        "role": "tool_result",
                        "results": [
                            {
                                "tool_use_id": r.get("tool_call_id", ""),
                                "tool_name": r.get("tool_name", ""),
                                "content": _text_from_content(r.get("content", ""))[
                                    :AUDIT_TRUNCATION_LIMIT
                                ],
                            }
                            for r in msg["results"]
                        ],
                    }
                )
            else:
                stored.append({k: v for k, v in msg.items() if not k.startswith("_")})
        await self.append_event(
            {"type": "subagent", "call_id": call_id, "outcome": outcome, "rows": stored}
        )

    @property
    def last_input_tokens(self) -> int:
        """Prompt size the provider measured on the newest agent message.

        0 when the session holds no agent message yet, or when the newest
        one carries no measurement — see ``_context_tokens_from_usage``.
        """
        for msg in reversed(self.messages):
            if msg["role"] == "agent":
                return _context_tokens_from_usage(msg.get("usage"))
        return 0

    def needs_compaction(self, threshold: int) -> bool:
        """Check if session needs compaction based on token count."""
        return self.last_input_tokens > threshold


class SessionManager:
    """Manages session routing and lifecycle via PostgreSQL."""

    def __init__(
        self,
        pool: asyncpg.Pool,
        agent_name: str = "Assistant",
    ) -> None:
        self._pool = pool
        self.agent_name = agent_name
        self._sessions: dict[str, Session] = {}
        self._on_close_callbacks: list[
            Callable[[Session], Coroutine[None, None, None] | None]
        ] = []

    # ── Public API ───────────────────────────────────────────────

    async def has_session(self, sender: str) -> bool:
        """Check if a sender has an active session."""
        if sender in self._sessions:
            return True
        row = await self._pool.fetchval(
            "SELECT 1 FROM sessions.sessions WHERE contact = $1 AND closed_at IS NULL",
            sender,
        )
        return row is not None

    async def list_contacts(self) -> list[str]:
        """Return list of contacts with active sessions."""
        rows = await self._pool.fetch(
            "SELECT DISTINCT contact FROM sessions.sessions WHERE closed_at IS NULL",
        )
        return [r["contact"] for r in rows]

    def list_sessions(self) -> list[Session]:
        """Return list of currently loaded sessions."""
        return list(self._sessions.values())

    async def session_count(self) -> int:
        """Number of active sessions."""
        val = await self._pool.fetchval(
            "SELECT COUNT(*) FROM sessions.sessions WHERE closed_at IS NULL",
        )
        return val or 0

    async def get_index(self) -> dict[str, dict[str, str | float]]:
        """Return session index: contact → {session_id, created_at}."""
        rows = await self._pool.fetch(
            "SELECT contact, id, created_at FROM sessions.sessions "
            "WHERE closed_at IS NULL",
        )
        return {
            r["contact"]: {
                "session_id": r["id"],
                "created_at": r["created_at"].timestamp(),
            }
            for r in rows
        }

    def get_loaded(self, contact: str) -> Session | None:
        """Return loaded session for contact, or None if not loaded."""
        return self._sessions.get(contact)

    async def save_state(self, session: Session) -> None:
        """Persist session state to Postgres."""
        await session.save_state()

    async def get_or_create(self, contact: str, model: str = "") -> Session:
        """Get existing session for contact, or create new one."""
        if contact in self._sessions:
            return self._sessions[contact]

        # Check for existing active session in DB
        row = await self._pool.fetchrow(
            "SELECT id FROM sessions.sessions WHERE contact = $1 AND closed_at IS NULL",
            contact,
        )

        if row:
            session = Session(
                row["id"],
                self._pool,
                model=model,
                contact=contact,
            )
            if await session.load():
                # Repair any orphan user message left by a mid-loop daemon
                # shutdown — see Session.repair_trailing_user_orphan.
                await session.repair_trailing_user_orphan()
                # A concurrent close_session may have closed this session
                # after the fetchrow above — its cache pop can't remove an
                # entry that isn't cached yet. Re-verify before caching: a
                # resurrected closed session swallows every later message
                # while staying invisible to all closed_at-IS-NULL consumers
                # (compaction, harvest, diary).
                still_open = await self._pool.fetchval(
                    "SELECT 1 FROM sessions.sessions "
                    "WHERE id = $1 AND closed_at IS NULL",
                    row["id"],
                )
                if still_open:
                    self._sessions[contact] = session
                    return session

        # Create new session
        session_id = str(uuid.uuid4())
        session = Session(
            session_id,
            self._pool,
            model=model,
            contact=contact,
        )

        await self._pool.execute(
            """INSERT INTO sessions.sessions (id, contact, model)
               VALUES ($1, $2, $3)""",
            session_id,
            contact,
            model,
        )

        await session.append_event(
            {
                "type": "session",
                "id": session_id,
                "model": model,
                "contact": contact,
            }
        )

        self._sessions[contact] = session
        log.info("Created session %s for %s", session_id, contact)
        if metrics.ENABLED:
            metrics.SESSION_OPEN_TOTAL.inc()
        return session

    def on_close(
        self, callback: Callable[[Session], Coroutine[None, None, None] | None]
    ) -> None:
        """Register a callback for session close.

        Callback signature: async def cb(session) or def cb(session).
        Callbacks fire once the session's row is marked closed; the Session
        object they receive still holds its messages.
        """
        self._on_close_callbacks.append(callback)

    async def close_session(self, contact: str) -> bool:
        """Close the session for a contact. Next message starts fresh.

        A session this process has not loaded (after a restart, until its next
        message) is loaded for the callbacks: the pre-close harvest is the last
        read of what its unharvested span said.
        """
        session = self._sessions.pop(contact, None)

        # Find session in DB
        row = await self._pool.fetchrow(
            "SELECT id FROM sessions.sessions WHERE contact = $1 AND closed_at IS NULL",
            contact,
        )
        if not row:
            return False
        if session is None and self._on_close_callbacks:
            session = Session(row["id"], self._pool, contact=contact)
            await session.load()

        # Mark as closed in DB. A closed session sends nothing again, so its
        # prompt (some 100 KB a session) is not kept.
        await self._pool.execute(
            "UPDATE sessions.sessions SET closed_at = now(), prompt_sent = NULL, "
            "prompt_seen = NULL WHERE id = $1",
            row["id"],
        )

        # Fire callbacks (consolidation). Session object still valid in memory.
        if session:
            for cb in self._on_close_callbacks:
                try:
                    result = cb(session)
                    if asyncio.iscoroutine(result):
                        await result
                except Exception:
                    log.exception("on_close callback failed")

        # The callbacks can run for seconds (the pre-close harvest is a full
        # LLM turn). A concurrent get_or_create that read the row before the
        # UPDATE above can re-cache the now-closed session in that window —
        # pop again so the stale object can't swallow subsequent messages.
        self._sessions.pop(contact, None)

        return True

    async def roll_over(self, contact: str) -> Session | None:
        """Close the contact's session and open its successor on the closed one's last rows.

        The weekly reset's close (``operations.handle_session_reset``). The
        successor holds the closed session's rows after its compaction rows —
        the verbatim tail the last compaction kept and whatever came after it —
        made to fit a new prompt as a compaction makes its tail
        (``_keep_under_a_new_prompt``), each under its own ``created_at``. The
        summary stays behind: shedding the week's drift is what the reset is
        for. On an empty history the agent's first reply takes its register
        from its files' prose alone and the session keeps it.

        None, and nothing opened, when no session was open or the closed one
        held nothing past its summary. The session is loaded first, so the
        on-close callbacks (the pre-close harvest) receive it whole.
        """
        if not await self.has_session(contact):
            return None
        session = await self.get_or_create(contact)
        tail: list[Message] = [
            dict(msg)  # type: ignore[misc]  # a copy of the row, its keys untouched
            for msg in session.messages
            if not msg.get("compaction", False)
        ]
        if not await self.close_session(contact):
            return None
        if not tail:
            return None
        successor = await self.get_or_create(contact, session.model)
        _keep_under_a_new_prompt(tail)
        successor.messages = tail
        await successor.replace_all_messages()
        return successor

    async def close_session_by_id(self, session_id: str) -> bool:
        """Close a session by its UUID."""
        row = await self._pool.fetchrow(
            "SELECT contact FROM sessions.sessions WHERE id = $1 AND closed_at IS NULL",
            session_id,
        )
        if not row:
            return False
        return await self.close_session(row["contact"])

    async def append_outbound_to_user(
        self,
        target_key: str,
        text: str,
        attachment_refs: Sequence[Mapping[str, Any]],
        source_metadata: dict[str, Any],
        *,
        anchor_text: str = PROACTIVE_ANCHOR,
    ) -> None:
        """Append a proactive AssistantMessage to a target session.

        Used by ``send_message`` (called from agent:self turns) and by
        ``POST /api/v1/outbound/send`` to write the outbound into the user's
        session history so the user's next reply has full context, and by
        the pipeline's rollback mirror for a message a failed user turn had
        already sent mid-turn.

        - Loads or creates the target session.
        - If the session has no prior messages, prepends a synthetic
          anchor UserMessage so provider role-alternation holds for the
          next turn. *anchor_text* is what it says: the proactive paths'
          scheduled-task line by default; the rollback mirror passes its
          own, since no scheduled task sent its message.
        - Appends an AssistantMessage with the outbound text and any
          attachment references (paths + metadata, not raw bytes), copied
          into the row: callers hand their own typed refs
          (``send_message.AttachmentRef``) or plain dicts, and the row is
          the session's from here on.
        - Tags the message with ``source_metadata`` (e.g. ``{"from":
          "agent_self_send_message", "fired_at": iso}``) so operators can
          distinguish proactive outbounds from in-turn replies.

        Concurrency: the caller is responsible for acquiring
        ``pipeline.get_session_lock(target_key)`` before invoking this
        method. ``SessionManager`` itself does not own the pipeline
        reference.
        """
        session = await self.get_or_create(target_key)

        if not session.messages:
            anchor: UserMessage = {
                "role": "user",
                "content": anchor_text,
                "synthetic": True,
            }
            session.messages.append(anchor)

        outbound: AssistantMessage = {"role": "agent", "text": text}
        if attachment_refs:
            outbound["attachments"] = [dict(ref) for ref in attachment_refs]
        if source_metadata:
            outbound["source_metadata"] = source_metadata
        session.messages.append(outbound)

        await session.append_event(
            {
                "type": "message",
                "role": "agent",
                "text": text,
                "from": "agent_self_outbound",
                **source_metadata,
            }
        )
        await session.save_state()

    async def compact_session(
        self,
        session: Session,
        provider: LLMProvider,
        compaction_prompt: str,
        trace_id: str = "",
        *,
        keep_recent_pct: float,
        min_messages: int = COMPACTION_MIN_MESSAGES,
        tool_result_max_chars: int = 2000,
        system_blocks: list[dict[str, str]] | None = None,
        cost: CostContext | None = None,
        split_within: int | None = None,
        user_tz: _dt.tzinfo = _dt.timezone.utc,
        continuation: SummaryContinuation | None = None,
    ) -> None:
        """Compact old messages using a summarization model.
        A *continuation* (the forced nightly path's diary turn,
        ``SummaryContinuation``) is asked for the summary first, through
        ``_continued_summary``: the same split, the same summary row and
        tail, the history read from the diary's cache; without one, or when
        it cannot give the summary, the request below makes it.

        ``split_within`` bounds the old/recent split to the first N messages —
        the count that existed before the in-flight turn appended its own rows.
        Rows at index >= ``split_within`` always survive verbatim (they are the
        in-flight turn's traffic; the next compaction folds them). Without the
        bound, a turn that appends many rows (e.g. the daily diary) computes
        the split over the inflated list and displaces the actual conversation
        from the kept tail. ``None`` splits over the full list. The
        ``min_messages`` short-circuit is evaluated against the same bounded
        count: fewer than ``min_messages`` pre-turn rows means there is no
        conversation worth summarizing yet.

        The split is then aligned forward to the next ``user`` row, so the
        summarized half always ends on a completed turn and the kept tail
        always opens on one. Handed a half-turn, the summarizer narrates a
        finished exchange as an interrupted one ("i was mid-setup when the
        conversation cut off — still open"), and the next conversation
        starts from that false open thread. The far limit is
        ``pre_turn_count``: on a live turn the in-flight turn's own user row
        sits right before it, so the walk stops there at the latest and the
        in-flight rows still survive verbatim. Net effect on
        ``keep_recent_pct``: on a live turn the verbatim tail can be up to
        one turn *shorter* than the fraction implies.

        The forced nightly compaction discards its own diary turn before
        calling here (``pipeline._discard_diary_turn``), so it arrives with
        no in-flight rows and the bound is the end of the list. There a
        walk that finds no later user row would summarize everything — the
        user's closing turn included — and read the fraction as zero
        (e.g. 38 rows, the user's last message at row 24, ``int(38 * 0.7)
        = 26``, ``summary + 0 recent``). So on that path only, the split
        falls back to the last real user row at or before the fraction
        point, and the tail can be up to one turn *longer* than the
        fraction implies. A day with no real user row to fall back to —
        only synthetic ones, or a single turn opening at row 0 — still
        folds to the summary and marker, a legal terminal shape, see
        ``UserMessage.compaction``.

        The call runs at the provider's own ``max_tokens``: the summary's
        length is the prompt's to set. On a thinking model that cap also
        holds the thinking, and a summary length sent as the cap is spent
        thinking (at high effort a 2048-token cap cuts summaries short or
        leaves them empty).

        The summary row names its write time in ``user_tz`` and that the
        conversation continues after it: a prose summary of "the day" reads
        as a finished day, and a mid-day compaction's summary can lead the
        agent to call that morning "yesterday". A later
        compaction folds the row forward with its stamp, so the next summary
        sees when the earlier one was written too.
        """
        pre_turn_count = (
            len(session.messages)
            if split_within is None
            else min(split_within, len(session.messages))
        )
        if pre_turn_count < min_messages:
            return

        split_point = int(pre_turn_count * (1 - keep_recent_pct))
        fraction_point = split_point

        # Never split mid-tool-exchange: a tool_result at the boundary would be
        # orphaned from its tool_call in the summarized half. Walk forward to
        # the next non-tool_result row — past pre_turn_count if necessary,
        # which only keeps more rows verbatim.
        while (
            split_point < len(session.messages) - 1
            and session.messages[split_point]["role"] == "tool_result"
        ):
            split_point += 1

        # Never split mid-turn: an agent row at the boundary means the user
        # message it answers is in the summarized half and its completion in
        # the kept tail. Walk forward to the next user row, bounded by the
        # pre-turn count (see the docstring). Runs after the tool_result walk,
        # so it can only move the boundary later, never back onto an orphan.
        while (
            split_point < pre_turn_count
            and session.messages[split_point]["role"] != "user"
        ):
            split_point += 1

        # The forward walk ran off the end of the list without meeting a
        # user row: the closing turn spans everything from the fraction
        # point on. On a live turn the bound is the in-flight user row and
        # the walk stops there; with no in-flight rows (the forced nightly
        # path) it would fold the whole day and zero the fraction. Fall back
        # to the last real user row at or before the fraction point instead
        # — never a synthetic one (the summary, the marker, a scheduled-task
        # anchor: retaining those keeps a framework turn verbatim night after
        # night), never row 0 (a split there summarizes nothing). No
        # candidate → summary + marker, the terminal shape.
        if (
            split_point == pre_turn_count == len(session.messages)
            and fraction_point < pre_turn_count
        ):
            candidate = fraction_point
            while candidate > 0:
                row = session.messages[candidate]
                if row["role"] == "user" and not row.get("synthetic", False):
                    break
                candidate -= 1
            if candidate > 0:
                split_point = candidate

        old_messages = session.messages[:split_point]
        recent_messages = session.messages[split_point:]

        conversation_text = _render_transcript(
            old_messages,
            tool_result_max_chars,
            tool_traffic=True,
        )
        if not conversation_text.strip():
            return
        # The kept tail follows the summary verbatim in every later turn, so
        # the summarizer reads it too, or a correction made there cannot reach
        # the summary, which would otherwise state readings of the user's that
        # the kept rows corrected. Its conversation only: that section is a
        # fraction of what the whole tail renders to, and what the agent
        # concluded from a tool result is in its reply.
        kept_text = _render_transcript(
            recent_messages,
            tool_result_max_chars,
            tool_traffic=False,
        )
        kept_section = (
            f"{_KEPT_TAIL_HEADER}\n\n{kept_text}{_KEPT_TAIL_END}\n\n"
            if kept_text.strip()
            else ""
        )

        summary_messages: list[Message] = [
            {
                "role": "user",
                "content": (
                    f"{compaction_prompt}\n\n---\n\n"
                    f"{conversation_text}"
                    "--- END OF CONVERSATION ---\n\n"
                    f"{kept_section}"
                    "Write ONLY the summary. Do not continue, extend, or "
                    "invent conversation turns beyond what appears above."
                ),
            },
        ]
        continued = (
            await _continued_summary(
                continuation,
                provider,
                compaction_prompt,
                recent_messages,
                session.id,
                trace_id,
                cost,
            )
            if continuation is not None
            else None
        )
        if continued is not None:
            response = continued
            summary = response.text or ""
            unusable = None
        else:
            # One call, and a prefix nothing else ever sends: the persona-only
            # system block with no tools matches no conversation entry, and the
            # transcript is unique. A cache write here is paid and never read,
            # so no breakpoints at all — plain input is the cheaper price.
            if system_blocks:
                fmt_system = provider.format_system(system_blocks, cache_scope="none")
            else:
                fmt_system = provider.format_system(
                    [
                        {
                            "text": (
                                "You are a conversation summarizer. You receive a conversation "
                                "transcript and produce a factual summary. NEVER generate new "
                                "dialogue, fake timestamps, or fabricated exchanges. ONLY "
                                "summarize content that explicitly appears in the input."
                            ),
                            "tier": "stable",
                        }
                    ],
                    cache_scope="none",
                )
            fmt_messages = provider.format_messages(
                summary_messages, cache_scope="none"
            )

            try:
                response = await provider.complete(fmt_system, fmt_messages, [])
                summary = response.text or ""
            except Exception as e:
                log.error("Compaction failed: %s", e, exc_info=True)
                return

            # A declined summary, one cut off at the output cap, and an empty one
            # are no summary: replacing the history with it would lose what the
            # older rows say.
            unusable = _unusable_summary(response.stop_reason, summary)

            # Record compaction cost
            if (
                cost is not None
                and cost.metering
                and cost.cost_rates
                and response.usage
            ):
                await cost.metering.record(
                    session_id=session.id,
                    model=response.model,
                    provider=cost.provider_name,
                    usage=response.usage,
                    cost_rates=cost.cost_rates,
                    call_type="compaction",
                    trace_id=trace_id,
                    success=unusable is None,
                    error_type=unusable,
                    converter=cost.converter,
                    currency=cost.currency,
                    key_env=response.key_env,
                )
        if unusable == "refusal":
            log.error(
                "Compaction declined by the model (stop_reason=refusal); "
                "session %s keeps its history uncompacted",
                session.id,
            )
            if metrics.ENABLED:
                metrics.ERRORS_TOTAL.labels(error_type=ModelRefusal.__name__).inc()
            return
        if unusable is not None:
            log.error(
                "Compaction summary unusable (%s, %d output tokens, %d chars); "
                "session %s keeps its history uncompacted — if it was cut, check "
                "the compaction model's max_tokens",
                unusable,
                response.usage.output_tokens,
                len(summary),
                session.id,
            )
            if metrics.ENABLED:
                metrics.ERRORS_TOTAL.labels(error_type="compaction_summary_cut").inc()
            return

        # Replace old messages with summary + compaction marker
        written = _dt.datetime.now(user_tz).strftime(USER_CLOCK_FMT)
        prefix: list[Message] = [
            {
                "role": "user",
                "content": (
                    f"[Previous conversation summary, written {written}; "
                    f"the conversation continues after it]\n{summary}"
                ),
                "synthetic": True,
                "compaction": True,
            },
            {
                "role": "user",
                "content": (
                    "[system: This conversation was compacted. The summary above covers "
                    "earlier messages. Some details may be lost. Use memory_search or "
                    "memory_get to find specific information from before compaction.]"
                ),
                "synthetic": True,
                "compaction": True,
            },
        ]
        session.messages = prefix + recent_messages
        _keep_under_a_new_prompt(session.messages)
        session.prompt_sent = session.prompt_seen = None

        session.compaction_count += 1
        # Counted here, at the rewrite: every early return above (too short,
        # nothing to render, a failed or unusable summary) rewrote nothing.
        if metrics.ENABLED:
            metrics.COMPACTION_TOTAL.inc()
        await session.replace_all_messages()
        await session.save_prompt()
        await session.append_event(
            {
                "type": "compaction",
                "summary_tokens": response.usage.output_tokens,
                "removed_messages": len(old_messages),
                "compaction_number": session.compaction_count,
                "summary": summary,
            }
        )
        log.info(
            "Compacted session %s: %d messages → summary + %d recent",
            session.id,
            len(old_messages),
            len(recent_messages),
        )


def _keep_under_a_new_prompt(messages: list[Message]) -> None:
    """Make rows kept from an earlier history fit a history that starts again.

    A compaction keeps its verbatim tail, and the weekly reset carries it into
    the next session (``SessionManager.roll_over``); either way the next turn
    renders the system prompt again from the files. So what a kept row told of
    a file changed since the old prompt is in the new one; every thinking block
    of the kept rows was returned under the old prompt and history, so their
    turns go back rebuilt from text and tool calls, as before the append-only
    form (``UserMessage.turn_note``); and no kept agent row's measured prompt
    size stands for the history now in front of it.
    """
    for msg in messages:
        if msg["role"] == "agent":
            msg.pop("usage", None)
        elif msg["role"] == "user":
            for key in (
                "turn_changes",
                "turn_note",
                "turn_tools",
                "turn_images",
                "turn_compaction",
                "turn_effort",
                "turn_withheld",
            ):
                msg.pop(key, None)  # type: ignore[misc]  # a literal key of UserMessage


def nothing_appended_since_compaction(messages: list[Message]) -> bool:
    """True when the list still ends where the last compaction left it.

    Compaction writes its summary and marker at the head of the list, so on a
    session it has rewritten every row is older than row 0 — until something
    is appended.  Nothing appended means the only thing a further pass could
    summarize is the previous pass's summary.

    Read off the transient ``_created_at`` a persisted row carries in memory
    (``Session.load`` / ``save_state`` / ``replace_all_messages``).  A row
    without one has not reached Postgres yet, which puts it after every row
    that has: it is new conversation, so it answers False.  An unstamped
    summary row answers False too — with no baseline there is nothing to
    compare against, and the compaction runs as it always did.
    """
    if not messages:
        return False
    summary = messages[0]
    if summary["role"] != "user" or not summary.get("compaction", False):
        return False
    written_at = summary.get("_created_at")
    if not isinstance(written_at, _dt.datetime):
        return False
    return all(
        isinstance(stamp := msg.get("_created_at"), _dt.datetime)
        and stamp <= written_at
        for msg in messages[1:]
    )


def results_by_id(results: ToolResultsMessage | None) -> dict[str, str]:
    """Each result of the tool-result row *results*, by the id of its call."""
    if results is None:
        return {}
    return {r["tool_call_id"]: r["content"] for r in results["results"]}


def replaced_voice_notes(rows: Sequence[Message]) -> frozenset[str]:
    """The voice files a later note of their turn replaced, as the loop's
    result for that note names them (``tools.VOICE_NOTE_REPLACES``)."""
    return frozenset(
        r["content"].split(VOICE_NOTE_REPLACES, 1)[1].split()[0]
        for row in rows
        if row["role"] == "tool_result"
        for r in row["results"]
        if r.get("tool_name") == VOICE_TOOL and VOICE_NOTE_REPLACES in r["content"]
    )


def spoken_from_tool_calls(
    msg: Message, results: ToolResultsMessage | None, replaced: frozenset[str]
) -> str:
    """Recover what the agent addressed to the user through its tool calls.

    Two tools carry the agent's words: a voice reply (the ``tts`` tool) renders the
    script into the call's ``text`` argument, and ``send_message`` delivers
    its ``text`` argument as the agent calls it. On either the agent message
    may carry no ``text`` key of its own — the turn ends with a bare
    ``NO_REPLY`` — and without this the reply serializes as ``agent:
    NO_REPLY`` and the agent's whole side is lost to the harvest. The label follows
    the tool and what went out: a ``tts`` script is ``[voice]:``; a
    ``send_message`` text is ``[voice]:`` only when its paired result — the
    row in *results* with the call's id — reports a voice note went out
    (``tools.INTERIM_VOICE_NOTE``, the words the in-turn sink writes), else
    ``[sent]:``, so a text acknowledgment is not remembered as speech. A call
    of either tool whose result is an ``Error:`` — the registry's prefix for
    every failed tool result and the loop's refusal string — put nothing out
    and is not recovered at all: a script the voice tool refused (too long
    for a voice note) was never heard, and remembered as spoken it stands in
    the agent's memory as something the user was told. An unconfirmed delivery (a
    bridge timeout) still reads as sent, and a call with no result row (a
    kept-tail row cut from it) as spoken. A note a later note of its turn
    replaced — its file in *replaced* (``replaced_voice_notes``) — was never
    heard and is not recovered either. A tool the framework does not
    know is not recovered: it has no way to say what that tool did with a
    ``text`` argument. Read by the harvest serializer and the compaction
    summarizer's kept tail.
    """
    tool_calls = msg.get("tool_calls")
    if not isinstance(tool_calls, list):
        return ""
    by_id = results_by_id(results)
    lines: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        arguments = tc.get("arguments")
        if not isinstance(arguments, dict):
            continue
        spoken = arguments.get("text")
        if not (isinstance(spoken, str) and spoken.strip()):
            continue
        name = tc.get("name")
        if name not in (VOICE_TOOL, SEND_MESSAGE_TOOL):
            continue
        answer = by_id.get(str(tc.get("id", "")), "")
        if answer.startswith(TOOL_ERROR_PREFIX):
            continue
        own = answer.split(VOICE_NOTE_REPLACES, 1)[0]
        if name == VOICE_TOOL and any(path in own for path in replaced):
            continue
        if name == VOICE_TOOL or INTERIM_VOICE_NOTE in answer:
            label = "[voice]"
        else:
            label = "[sent]"
        lines.append(f"{label}: {spoken.strip()}")
    return "\n".join(lines)


_KEPT_TAIL_HEADER = (
    "--- KEPT VERBATIM AFTER YOUR SUMMARY ---\n"
    "These later messages stay in the conversation word for word, right after "
    "your summary (their tool calls are left out here). Do not summarize or "
    "retell them. Where they correct or update something in the conversation "
    "above, your summary must not state the version they replaced."
)
_KEPT_TAIL_END = "--- END OF KEPT MESSAGES ---"


def _render_transcript(
    rows: list[Message],
    tool_result_max_chars: int,
    *,
    tool_traffic: bool,
) -> str:
    """*rows* as the compaction summarizer reads them, a blank line between blocks.

    ``user:`` and ``assistant:`` text; with *tool_traffic* each tool call
    and tool result cut to *tool_result_max_chars*, without it only what the
    agent said to the user through a tool (``spoken_from_tool_calls``: a
    voice reply ends in no text of its own). A synthetic row is the
    framework addressing the model (``UserMessage.synthetic``); rendered as
    "user:" it reads as something the user said, so it is left out. The one
    kept is the previous summary — row 0 of a compacted session, the history
    a compaction folds forward. Its marker at row 1 carries the same flags,
    so the position is what tells them apart.
    """
    text = ""
    replaced = replaced_voice_notes(rows)
    for idx, msg in enumerate(rows):
        if msg["role"] == "user":
            if msg.get("synthetic", False) and not (
                idx == 0 and msg.get("compaction", False)
            ):
                continue
            if msg["content"]:
                text += f"user: {msg['content']}\n\n"
        elif msg["role"] == "agent":
            if msg.get("text", ""):
                text += f"assistant: {msg['text']}\n\n"
            if not tool_traffic:
                following = rows[idx + 1] if idx + 1 < len(rows) else None
                results = (
                    following
                    if following is not None and following["role"] == "tool_result"
                    else None
                )
                spoken = spoken_from_tool_calls(msg, results, replaced)
                if spoken:
                    text += f"assistant {spoken}\n\n"
                continue
            for tc in msg.get("tool_calls", []):
                tc_name = tc.get("name", "unknown")
                tc_args = str(tc.get("arguments", {}))[:tool_result_max_chars]
                text += f"assistant [tool_call]: {tc_name}({tc_args})\n\n"
        elif msg["role"] == "tool_result" and tool_traffic:
            for r in msg["results"]:
                content = _text_from_content(r.get("content", ""))[
                    :tool_result_max_chars
                ]
                text += f"tool_result: {content}\n\n"
    return text


# How long before the diary turn's cache entry would end the summary still
# continues its request: the call goes out at once, and a minute covers the
# diary's last call having started before the turn was handed over.
_CONTINUATION_MARGIN_S = 60.0
# The clock stamp a user row opens with (config.USER_CLOCK_FMT, bracketed).
_OPENING_STAMP_RE = re.compile(r"^\[[^\]\n]+\]")


@dataclass
class SummaryContinuation:
    """The nightly diary turn's last request with its answer, which the summary continues.

    The diary turn runs in the session minutes before the nightly compaction
    and leaves the session's prompt in the provider's cache for the ``loop``
    lifetime. Sent again with one more user message asking for the summary,
    it begins with exactly what the diary's last call sent, so the summary
    reads the history from that cache instead of paying it as plain input
    (``MessagePipeline._summary_continuation`` builds it before the diary
    turn's rows leave the session).
    """

    provider: LLMProvider
    system: SystemPrompt
    tools: list[dict[str, Any]]
    messages: list[dict[str, Any]]  # formatted, through the diary turn's answer
    made_at: float  # time.monotonic() when the diary turn ended
    diary_stamp: str  # the stamp the diary prompt's row opens with


def opening_stamp(row: Message) -> str | None:
    """The clock stamp *row*'s text opens with, as the pipeline stamps a user row; None without one."""
    content = row.get("content")
    if not isinstance(content, str):
        return None
    found = _OPENING_STAMP_RE.match(content)
    return found.group(0) if found else None


def _continuation_ask(
    compaction_prompt: str, recent: list[Message], diary_stamp: str
) -> str | None:
    """The message that asks the continued diary request for the summary; None when the span cannot be named."""
    if recent:
        first_kept = opening_stamp(recent[0])
        if first_kept is None:
            return None
        span = (
            "The conversation to summarize is the one above, from its start up to "
            f"the message that opens {first_kept}. That message and the ones after "
            "it stay verbatim after your summary: read them, so a correction made "
            "there reaches the summary, but do not summarize them. "
        )
    else:
        span = "The conversation to summarize is the whole one above. "
    return (
        f"{compaction_prompt}\n\n---\n\n{span}"
        f"The turn that opens {diary_stamp} and everything after it is your nightly "
        "diary, not conversation: leave it out.\n\n"
        "Write ONLY the summary, and call no tool. Do not continue, extend, or "
        "invent conversation turns beyond what appears above."
    )


async def _continued_summary(
    continuation: SummaryContinuation,
    provider: LLMProvider,
    compaction_prompt: str,
    recent: list[Message],
    session_id: str,
    trace_id: str,
    cost: CostContext | None,
) -> LLMResponse | None:
    """The summary from the diary turn's request continued; None when the summary makes its own request.

    Only on the compaction's own model (``continuation.provider is
    provider``: another model has another cache and would write the summary
    itself), only while the diary's cache entry lives, only for an answer
    that is a summary: anything else hands the summary to the request the
    compaction always made.
    """
    if continuation.provider is not provider:
        return None
    age = time.monotonic() - continuation.made_at
    if age >= provider.cache_lifetime("loop") - _CONTINUATION_MARGIN_S:
        log.info(
            "Compaction: the diary turn ended %.0fs ago, its cache entry is too old "
            "to read; the summary makes its own request",
            age,
        )
        return None
    ask = _continuation_ask(compaction_prompt, recent, continuation.diary_stamp)
    if ask is None:
        return None
    messages = continuation.messages + provider.format_messages(
        [{"role": "user", "content": ask}], cache_scope="none"
    )
    try:
        response = await provider.complete(
            continuation.system, messages, continuation.tools
        )
    # Every provider error: the summary still owes the night its compaction,
    # and the request below is the one that has always made it.
    except Exception as e:
        log.warning(
            "Compaction: the summary continuing the diary turn failed (%s: %s); "
            "it makes its own request",
            type(e).__name__,
            str(e)[:200],
        )
        return None
    unusable = ("tool_call" if response.tool_calls else None) or _unusable_summary(
        response.stop_reason, response.text or ""
    )
    if cost is not None and cost.metering and cost.cost_rates and response.usage:
        await cost.metering.record(
            session_id=session_id,
            model=response.model,
            provider=cost.provider_name,
            usage=response.usage,
            cost_rates=cost.cost_rates,
            call_type="compaction",
            trace_id=trace_id,
            success=unusable is None,
            error_type=unusable,
            converter=cost.converter,
            currency=cost.currency,
            key_env=response.key_env,
        )
    if unusable is not None:
        log.warning(
            "Compaction: the summary continuing the diary turn is unusable (%s); "
            "it makes its own request",
            unusable,
        )
        return None
    log.info(
        "Compaction: the summary continued the diary turn's request (%d tokens read "
        "from the cache, %d as input)",
        response.usage.cache_read_tokens,
        response.usage.input_tokens,
    )
    return response


def _unusable_summary(stop_reason: str, summary: str) -> str | None:
    """Why a compaction summary cannot replace the history, or None if it can.

    The reason is the ``metering.costs.error_type`` of the call: ``refusal``
    (declined), ``max_tokens`` (cut off at the output cap, its last thought
    unfinished) or ``empty_summary`` (nothing written).
    """
    if stop_reason in ("refusal", "max_tokens"):
        return stop_reason
    if not summary.strip():
        return "empty_summary"
    return None


# ─── Shared Query Functions ──────────────────────────────────────


async def build_session_info(
    pool: asyncpg.Pool,
    session_id: str,
    session: Session | None = None,
    max_context_tokens: int = 0,
    metering: MeteringDB | None = None,
) -> dict[str, Any]:  # Any justified: JSON-serializable dict with mixed value types
    """Build enriched session info dict. Used by both CLI and HTTP API.

    Returns dict with: session_id, context_tokens, context_pct, cost,
    message_count, compaction_count, event_count.
    """
    info: dict[str, Any] = {
        "session_id": session_id
    }  # Any justified: JSON-serializable dict

    messages: list[Message] = []
    compaction_count = 0
    model = ""
    if session:
        messages = session.messages
        compaction_count = session.compaction_count
        model = session.model
    else:
        row = await pool.fetchrow(
            "SELECT compaction_count, model FROM sessions.sessions WHERE id = $1",
            session_id,
        )
        if row:
            compaction_count = row["compaction_count"]
            model = row["model"] or ""
        msg_rows = await pool.fetch(
            "SELECT content FROM sessions.messages "
            "WHERE session_id = $1 ORDER BY ordinal",
            session_id,
        )
        messages = [json.loads(r["content"]) for r in msg_rows]

    info["message_count"] = len(messages)
    info["compaction_count"] = compaction_count
    info["model"] = model

    context_tokens = 0
    for msg in reversed(messages):
        if msg["role"] == "agent":
            context_tokens = _context_tokens_from_usage(msg.get("usage"))
            break
    info["context_tokens"] = context_tokens
    if context_tokens > 0 and max_context_tokens > 0:
        info["context_pct"] = context_tokens * 100 // max_context_tokens
    else:
        info["context_pct"] = 0

    # Per-session cost
    session_cost = await metering.session_cost(session_id) if metering else 0.0
    info["cost"] = round(session_cost, 6)

    # Event count
    event_count = await pool.fetchval(
        "SELECT COUNT(*) FROM sessions.events WHERE session_id = $1",
        session_id,
    )
    info["event_count"] = event_count or 0

    return info


async def read_history_events(
    pool: asyncpg.Pool,
    session_id: str,
    full: bool = False,
) -> list[dict[str, Any]]:  # Any justified: JSON-deserialized event payloads
    """Read session history from events table.

    When full=False, returns only message events (user + assistant text).
    When full=True, includes all events.
    Returns chronological list[dict].
    """
    if full:
        rows = await pool.fetch(
            "SELECT payload FROM sessions.events "
            "WHERE session_id = $1 ORDER BY created_at",
            session_id,
        )
        return [json.loads(r["payload"]) for r in rows]

    # Messages only
    rows = await pool.fetch(
        "SELECT payload FROM sessions.events "
        "WHERE session_id = $1 AND event_type = 'message' "
        "ORDER BY created_at",
        session_id,
    )
    events: list[dict[str, Any]] = []
    for r in rows:
        event = json.loads(r["payload"])
        role = event.get("role", "")
        if role == "user":
            events.append(
                {
                    "type": "message",
                    "role": "user",
                    "content": _text_from_content(event.get("content", "")),
                    "from": event.get("from", ""),
                    "timestamp": event.get("timestamp", 0),
                }
            )
        elif role == "agent":
            events.append(
                {
                    "type": "message",
                    "role": "agent",
                    "text": event.get("text", ""),
                    "timestamp": event.get("timestamp", 0),
                }
            )
    return events
