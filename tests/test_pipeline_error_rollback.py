"""Rollback of a failed agentic turn — pipeline._handle_agentic_error.

The rollback drops the trailing user row so the next turn does not hit
``ConsecutiveRoleError``.  ``Session.save_state`` is append-only by contract,
so popping in memory alone leaves the row in ``sessions.messages`` while
``_persisted_count`` rewinds below it — and the user's resend then re-uses an
ordinal that is already taken: two 529s on one message produce a duplicate
``(session_id, ordinal)`` pair, and the message itself is never seen again.
"""

import types

import pytest

from pipeline import MessagePipeline, _MessageState
from session import Session, SessionManager


class _Overloaded(Exception):
    """Stands in for a provider 529 — the classifier reads ``status_code`` only."""

    status_code = 529


def _pipeline_stub(pool):
    """A ``MessagePipeline`` carrying only what ``_handle_agentic_error`` reads.

    The error path and the rollback/close helpers it calls read exactly these
    three attributes; a fully constructed pipeline additionally needs a
    Config, provider, context builder, tool registry and queue that this path
    never touches.
    """
    pipeline = object.__new__(MessagePipeline)
    pipeline._error_counts = {}
    pipeline._session_mgr = SessionManager(pool)
    pipeline._config = types.SimpleNamespace(error_message="fallback")
    return pipeline


async def _ordinals(pool, session_id):
    rows = await pool.fetch(
        "SELECT ordinal FROM sessions.messages WHERE session_id = $1 ORDER BY ordinal",
        session_id,
    )
    return [r["ordinal"] for r in rows]


async def _duplicate_ordinal_count(pool, session_id):
    return await pool.fetchval(
        "SELECT COUNT(*) FROM ("
        "  SELECT ordinal FROM sessions.messages WHERE session_id = $1"
        "  GROUP BY session_id, ordinal HAVING COUNT(*) > 1"
        ") d",
        session_id,
    )


async def _session_mid_failed_turn(pool, session_id):
    """A session whose persisted tail is a user row the agentic loop then failed on.

    Mirrors the live shape: ``add_user_message`` persists immediately, the loop
    appends its own rows in memory only (``_persist_response`` never runs), and
    ``msg_count_before`` is the pre-loop length.
    """
    await pool.execute(
        "INSERT INTO sessions.sessions (id, contact, model) VALUES ($1, $2, $3)",
        session_id,
        "user:test",
        "test-model",
    )
    session = Session(session_id, pool, model="test-model", contact="user:test")
    await session.add_user_message("first", sender="test")
    session.messages.append(
        {
            "role": "agent",
            "text": "hi",
            "usage": {"input_tokens": 5, "output_tokens": 3},
        }
    )
    await session.save_state()
    await session.add_user_message("the message that matters", sender="test")
    assert await _ordinals(pool, session_id) == [0, 1, 2]

    msg_count_before = len(session.messages)
    # What run_agentic_loop leaves behind when it raises mid-turn.
    session.messages.append({"role": "agent", "text": "partial"})
    session.messages.append({"role": "tool_result", "results": []})

    ctx = _MessageState(
        text="the message that matters",
        sender="test",
        talker="user",
        trace_id="rollback-test",
        session_key="user:test",
        session=session,
        user_msg_idx=msg_count_before - 1,
        session_preexisted=True,
        msg_count_before=msg_count_before,
    )
    return session, ctx


class TestAgenticErrorRollback:
    @pytest.mark.asyncio
    async def test_orphan_row_is_deleted_and_persisted_count_resynced(self, pool):
        session, ctx = await _session_mid_failed_turn(pool, "rollback-1")
        resolved: dict = {}

        await MessagePipeline._handle_agentic_error(
            _pipeline_stub(pool),
            ctx,
            _Overloaded("overloaded"),
            resolved.update,
        )

        # In-memory: rolled back past the loop's rows and past the orphan.
        assert [m["role"] for m in session.messages] == ["user", "agent"]
        # Postgres: the orphan row is gone, not merely popped in memory.
        assert await _ordinals(pool, "rollback-1") == [0, 1]
        # The append-only watermark matches the real row count again.
        assert session._persisted_count == 2
        # The failed turn still reports back to the caller.
        assert resolved["session_id"] == "rollback-1"
        assert resolved["reply"].startswith("LUCYD [Info]")

    @pytest.mark.asyncio
    async def test_resend_after_failed_turn_lands_on_a_fresh_ordinal(self, pool):
        session, ctx = await _session_mid_failed_turn(pool, "rollback-2")

        await MessagePipeline._handle_agentic_error(
            _pipeline_stub(pool),
            ctx,
            _Overloaded("overloaded"),
            lambda _r: None,
        )
        # The user resends the message the error notice told them to retry.
        await session.add_user_message("the message that matters", sender="test")

        assert await _ordinals(pool, "rollback-2") == [0, 1, 2]
        assert await _duplicate_ordinal_count(pool, "rollback-2") == 0
        reloaded = Session("rollback-2", pool)
        await reloaded.load()
        assert reloaded.messages[-1]["content"] == "the message that matters"
