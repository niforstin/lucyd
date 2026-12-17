"""Tests for session.py — PostgreSQL persistence, state, compaction, persist methods."""

import datetime as _dt
import json
from dataclasses import replace
from zoneinfo import ZoneInfo

import pytest

import metrics
from messages import provider_text
from providers import CostContext
from config import USER_CLOCK_FMT
from session import (
    AUDIT_TRUNCATION_LIMIT,
    ConsecutiveRoleError,
    Session,
    SessionManager,
    _context_tokens_from_usage,
    _text_from_content,
    _validate_turn_structure,
    build_session_info,
    read_history_events,
)


# ── Test helpers for the production call path (bundles) ─────────────
# Values are test constants, NOT config defaults — config is the
# single source of truth in lucyd.toml; tests just need known values.

_TEST_COMPACTION = dict(
    keep_recent_pct=0.33,
    min_messages=4,
    tool_result_max_chars=2000,
)

_TEST_COST = CostContext(
    metering=None,
    session_id="",
    model_name="test",
    cost_rates=[],
)


def _errors_total() -> dict[str, float]:
    """Every ``lucyd_errors_total`` counter value, keyed by ``error_type``.

    Compared before/after a call, this proves an error was or was not
    counted — including one counted under a label this test does not name.
    """
    if not metrics.ENABLED:
        return {}
    return {
        sample.labels["error_type"]: sample.value
        for family in metrics.ERRORS_TOTAL.collect()
        for sample in family.samples
        if sample.name == "lucyd_errors_total"
    }


class MockCompactionProvider:
    """Minimal mock provider for compaction tests."""

    def __init__(
        self,
        summary_text: str = "Mock summary.",
        stop_reason: str = "end_turn",
        served: str = "test",
    ):
        self.summary_text = summary_text
        self.stop_reason = stop_reason
        self.served = served  # the model the API reports; "test" is _TEST_COST's
        self.call_count = 0
        self.cache_scopes: list[str | None] = []
        self.call_kwargs: list[dict[str, object]] = []

    def format_system(self, blocks, **kwargs):
        self.cache_scopes.append(kwargs.get("cache_scope"))
        return [{"type": "text", "text": b["text"]} for b in blocks]

    def format_messages(self, messages, **kwargs):
        self.cache_scopes.append(kwargs.get("cache_scope"))
        return [{"role": m["role"], "content": m.get("content", "")} for m in messages]

    async def complete(self, system, messages, tools, **kwargs):
        self.call_count += 1
        self.call_kwargs.append(kwargs)
        from providers import LLMResponse, Usage

        return LLMResponse(
            text=self.summary_text,
            tool_calls=[],
            stop_reason=self.stop_reason,
            usage=Usage(input_tokens=50, output_tokens=30),
            model=self.served,
        )


# ── Helper: create a DB-backed session with a row in sessions.sessions ──


async def _create_session(pool, session_id, model="", contact=""):
    """Insert a sessions.sessions row and return a Session object."""
    await pool.execute(
        """INSERT INTO sessions.sessions (id, contact, model)
           VALUES ($1, $2, $3)""",
        session_id,
        contact,
        model,
    )
    return Session(session_id, pool, model=model, contact=contact)


# ─── Event Persistence ──────────────────────────────────────────────


class TestEventPersistence:
    @pytest.mark.asyncio
    async def test_append_creates_event_row(self, pool):
        session = await _create_session(pool, "test-abc")
        await session.append_event(
            {"type": "message", "role": "user", "content": "hello"}
        )

        rows = await pool.fetch(
            "SELECT * FROM sessions.events WHERE session_id = $1", "test-abc"
        )
        assert len(rows) == 1
        payload = json.loads(rows[0]["payload"])
        assert payload["content"] == "hello"

    @pytest.mark.asyncio
    async def test_multiple_appends(self, pool):
        session = await _create_session(pool, "test-abc-multi")
        await session.append_event(
            {"type": "message", "role": "user", "content": "first"}
        )
        await session.append_event(
            {"type": "message", "role": "user", "content": "second"}
        )

        rows = await pool.fetch(
            "SELECT payload FROM sessions.events WHERE session_id = $1 ORDER BY created_at",
            "test-abc-multi",
        )
        assert len(rows) == 2
        assert json.loads(rows[0]["payload"])["content"] == "first"
        assert json.loads(rows[1]["payload"])["content"] == "second"


# ─── State Round-Trip ───────────────────────────────────────────────


class TestStateRoundTrip:
    @pytest.mark.asyncio
    async def test_state_preserves_compaction_fields(self, pool):
        session = await _create_session(pool, "test-state")
        session.compaction_count = 3
        session.messages = [{"role": "user", "content": "test"}]
        await session.save_state()

        loaded = Session("test-state", pool)
        assert await loaded.load() is True
        assert loaded.compaction_count == 3
        assert len(loaded.messages) == 1


# ─── Compaction Threshold ───────────────────────────────────────────


class TestCompactionThreshold:
    def test_needs_compaction_above_threshold(self):
        session = Session("test-warn", None)
        session.messages = [
            {
                "role": "agent",
                "text": "response",
                "usage": {
                    "input_tokens": 160000,
                    "output_tokens": 500,
                    "context_tokens": 160000,
                },
            }
        ]
        assert session.needs_compaction(150000) is True

    def test_no_compaction_below_threshold(self):
        session = Session("test-ok", None)
        session.messages = [
            {
                "role": "agent",
                "text": "response",
                "usage": {
                    "input_tokens": 100000,
                    "output_tokens": 500,
                    "context_tokens": 100000,
                },
            }
        ]
        assert session.needs_compaction(150000) is False


# ─── Persist Methods ────────────────────────────────────────────────


class TestPersistMethods:
    """Tests for add_assistant_message(persist_only=True) and add_tool_results(persist_only=True)."""

    @pytest.mark.asyncio
    async def test_persist_assistant_message_updates_tokens(self, pool):
        session = await _create_session(pool, "test-persist")
        assert session.total_input_tokens == 0
        assert session.total_output_tokens == 0

        msg = {
            "role": "agent",
            "text": "hello",
            "usage": {"input_tokens": 1000, "output_tokens": 200},
        }
        await session.add_assistant_message(msg, persist_only=True)

        assert session.total_input_tokens == 1000
        assert session.total_output_tokens == 200
        # Should NOT have appended to messages list
        assert len(session.messages) == 0

    @pytest.mark.asyncio
    async def test_persist_assistant_message_writes_event(self, pool):
        session = await _create_session(pool, "test-persist-j")
        msg = {
            "role": "agent",
            "text": "hi",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        await session.add_assistant_message(msg, persist_only=True)

        rows = await pool.fetch(
            "SELECT payload FROM sessions.events WHERE session_id = $1",
            "test-persist-j",
        )
        assert len(rows) == 1
        event = json.loads(rows[0]["payload"])
        assert event["type"] == "message"
        assert event["role"] == "agent"

    @pytest.mark.asyncio
    async def test_persist_tool_results_writes_events(self, pool):
        session = await _create_session(pool, "test-persist-t")
        results = [
            {"tool_call_id": "tc1", "content": "result one"},
            {"tool_call_id": "tc2", "content": "result two"},
        ]
        await session.add_tool_results(results, persist_only=True)

        rows = await pool.fetch(
            "SELECT payload FROM sessions.events WHERE session_id = $1 ORDER BY created_at",
            "test-persist-t",
        )
        assert len(rows) == 2
        assert json.loads(rows[0]["payload"])["tool_use_id"] == "tc1"
        assert json.loads(rows[1]["payload"])["tool_use_id"] == "tc2"

    @pytest.mark.asyncio
    async def test_persist_tool_results_truncates(self, pool):
        session = await _create_session(pool, "test-trunc")
        long_content = "x" * 1000
        results = [{"tool_call_id": "tc1", "content": long_content}]
        await session.add_tool_results(results, persist_only=True)

        rows = await pool.fetch(
            "SELECT payload FROM sessions.events WHERE session_id = $1",
            "test-trunc",
        )
        event = json.loads(rows[0]["payload"])
        assert len(event["content"]) == AUDIT_TRUNCATION_LIMIT


# ─── Audit Truncation Limit ────────────────────────────────────────


class TestAuditTruncationLimit:
    def test_constant_value(self):
        assert AUDIT_TRUNCATION_LIMIT == 500

    @pytest.mark.asyncio
    async def test_add_tool_results_truncates(self, pool):
        session = await _create_session(pool, "test-trunc2")
        long_content = "y" * 1000
        await session.add_tool_results(
            [{"tool_call_id": "tc1", "content": long_content}]
        )

        rows = await pool.fetch(
            "SELECT payload FROM sessions.events WHERE session_id = $1 "
            "AND event_type = 'tool_result'",
            "test-trunc2",
        )
        event = json.loads(rows[0]["payload"])
        assert len(event["content"]) == AUDIT_TRUNCATION_LIMIT


# ─── Session Manager ───────────────────────────────────────────────


class TestSessionManager:
    @pytest.mark.asyncio
    async def test_get_or_create_new(self, pool):
        mgr = SessionManager(pool)
        session = await mgr.get_or_create("user1", model="test")
        assert session is not None
        assert session.id  # Should have a UUID

    @pytest.mark.asyncio
    async def test_get_or_create_returns_same(self, pool):
        mgr = SessionManager(pool)
        s1 = await mgr.get_or_create("user1")
        s2 = await mgr.get_or_create("user1")
        assert s1.id == s2.id

    @pytest.mark.asyncio
    async def test_different_contacts_different_sessions(self, pool):
        mgr = SessionManager(pool)
        s1 = await mgr.get_or_create("user1")
        s2 = await mgr.get_or_create("user2")
        assert s1.id != s2.id


class TestOrphanUserRepair:
    """Resume-time repair of mid-loop-shutdown orphan user messages.

    When the daemon dies between ``add_user_message`` and
    ``_persist_response`` (SIGTERM / fatal exception / SIGKILL), the DB
    is left with a trailing ``role=user`` row.  On the next user turn
    ``add_user_message`` would raise ``ConsecutiveRoleError`` and wedge
    the session.  ``Session.repair_trailing_user_orphan`` and the
    ``SessionManager.get_or_create`` resume path repair this.
    """

    @pytest.mark.asyncio
    async def test_repair_pops_trailing_user_message(self, pool):
        session = await _create_session(pool, "orphan-1", contact="user:test")
        await session.add_user_message("hello", sender="test")
        # Simulate a normal turn that completed.
        session.messages.append(
            {
                "role": "agent",
                "text": "hi",
                "usage": {"input_tokens": 5, "output_tokens": 3},
            }
        )
        await session.save_state()
        # Simulate mid-loop crash on the next user message: user persisted,
        # agentic loop never finalized.
        await session.add_user_message("are you there?", sender="test")
        assert session.messages[-1]["role"] == "user"

        # Reload as if the daemon restarted.
        reloaded = Session("orphan-1", pool)
        assert await reloaded.load() is True
        assert len(reloaded.messages) == 3
        assert reloaded.messages[-1]["role"] == "user"

        repaired = await reloaded.repair_trailing_user_orphan()
        assert repaired is True
        assert len(reloaded.messages) == 2
        assert reloaded.messages[-1]["role"] == "agent"

        # DB row is gone — a third reload sees the repaired state.
        again = Session("orphan-1", pool)
        await again.load()
        assert len(again.messages) == 2
        assert again.messages[-1]["role"] == "agent"

    @pytest.mark.asyncio
    async def test_repair_noop_when_last_message_is_agent(self, pool):
        session = await _create_session(pool, "orphan-2", contact="user:test")
        await session.add_user_message("hello", sender="test")
        session.messages.append(
            {
                "role": "agent",
                "text": "hi",
                "usage": {"input_tokens": 5, "output_tokens": 3},
            }
        )
        await session.save_state()

        reloaded = Session("orphan-2", pool)
        await reloaded.load()
        repaired = await reloaded.repair_trailing_user_orphan()
        assert repaired is False
        assert len(reloaded.messages) == 2

    @pytest.mark.asyncio
    async def test_repair_noop_on_empty_session(self, pool):
        session = await _create_session(pool, "orphan-3", contact="user:test")
        repaired = await session.repair_trailing_user_orphan()
        assert repaired is False
        assert len(session.messages) == 0

    @pytest.mark.asyncio
    async def test_repair_allows_next_user_message_to_succeed(self, pool):
        """End-to-end: orphan user → reload → repair → next add_user_message OK."""
        session = await _create_session(pool, "orphan-4", contact="user:test")
        await session.add_user_message("first", sender="test")
        # Crash before any agent reply.

        reloaded = Session("orphan-4", pool)
        await reloaded.load()
        await reloaded.repair_trailing_user_orphan()

        # Next user message must not raise ConsecutiveRoleError.
        await reloaded.add_user_message("retry", sender="test")
        assert len(reloaded.messages) == 1
        assert reloaded.messages[-1]["content"] == "retry"

    @pytest.mark.asyncio
    async def test_session_manager_repairs_on_resume(self, pool):
        """SessionManager.get_or_create runs the repair on a freshly loaded session."""
        # Set up a session with a persisted orphan user message.
        seed = await _create_session(pool, "orphan-5", contact="user:resume")
        await seed.add_user_message("hello", sender="test")

        # New SessionManager instance — no in-memory cache; resume forces DB load.
        mgr = SessionManager(pool)
        session = await mgr.get_or_create("user:resume")
        assert session.id == "orphan-5"
        assert len(session.messages) == 0

        # The DB-side row is gone; a follow-up user message goes through.
        await session.add_user_message("retry", sender="test")
        assert len(session.messages) == 1


# ─── Message Order ──────────────────────────────────────────────────


class TestMessageOrder:
    @pytest.mark.asyncio
    async def test_add_user_then_assistant_preserves_order(self, pool):
        session = await _create_session(pool, "test-order")
        await session.add_user_message("hello", sender="test", source="cli")
        session.messages.append(
            {
                "role": "agent",
                "text": "hi back",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
        )

        assert session.messages[0]["role"] == "user"
        assert session.messages[0]["content"] == "hello"
        assert session.messages[1]["role"] == "agent"
        assert session.messages[1]["text"] == "hi back"


class TestSyntheticMark:
    @pytest.mark.asyncio
    async def test_add_user_message_marks_and_persists_synthetic(self, pool):
        """synthetic=True lands in the stored row; the default leaves no key."""
        session = await _create_session(pool, "test-synthetic")
        await session.add_user_message("real words", sender="n")
        session.messages.append({"role": "agent", "text": "reply"})
        await session.save_state()
        await session.add_user_message(
            "[AUTOMATED DAILY MAINTENANCE] …",
            sender="n",
            synthetic=True,
        )

        stored = await pool.fetch(
            "SELECT content FROM sessions.messages "
            "WHERE session_id = $1 ORDER BY ordinal",
            session.id,
        )
        rows = [json.loads(r["content"]) for r in stored]
        assert "synthetic" not in rows[0], "a real message must carry no mark"
        assert rows[2].get("synthetic") is True


# ─── Compaction End-to-End ──────────────────────────────────────────


class TestCompactionEndToEnd:
    """TEST-4: Verify SessionManager.compact_session end-to-end."""

    @pytest.fixture
    async def six_message_session(self, pool):
        """Create a session with 6 messages (3 user + 3 assistant with usage)."""
        session = await _create_session(pool, "test-e2e-compact")
        for i in range(3):
            session.messages.append({"role": "user", "content": f"user message {i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"assistant reply {i}",
                    "usage": {
                        "input_tokens": 100 * (i + 1),
                        "output_tokens": 50 * (i + 1),
                    },
                }
            )
        return session

    @pytest.mark.asyncio
    async def test_compact_replaces_messages_with_summary_plus_recent(
        self, pool, six_message_session
    ):
        """After compaction, messages = [summary_msg] + recent_messages."""
        session = six_message_session
        mgr = SessionManager(pool)

        mock_provider = MockCompactionProvider(
            summary_text="Summary of old conversation."
        )
        await mgr.compact_session(
            session,
            mock_provider,
            "Summarize this conversation.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        # split_point = 6 * 2 // 3 = 4, so 4 old, 2 recent
        # Result: 1 summary + 1 compaction marker + 2 recent = 4
        assert len(session.messages) == 4
        assert session.messages[0]["content"].startswith(
            "[Previous conversation summary, written "
        )
        assert "Summary of old conversation." in session.messages[0]["content"]
        # Compaction marker
        assert (
            "[system: This conversation was compacted" in session.messages[1]["content"]
        )
        # Both compaction-introduced rows are framework-authored, not the user
        # talking — they must carry the synthetic mark or the idle measure
        # reads every nightly compaction as user activity.
        assert session.messages[0].get("synthetic") is True
        assert session.messages[1].get("synthetic") is True
        # Recent messages preserved — and never marked
        assert session.messages[2]["role"] == "user"
        assert session.messages[2]["content"] == "user message 2"
        assert "synthetic" not in session.messages[2]
        assert session.messages[3]["role"] == "agent"
        assert session.messages[3]["text"] == "assistant reply 2"

    @pytest.mark.asyncio
    async def test_compaction_is_metered_under_the_model_that_served_it(
        self, pool, six_message_session, cost_db
    ):
        """The row names the model the API reports, not the configured one."""
        session = six_message_session

        await SessionManager(pool).compact_session(
            session,
            MockCompactionProvider(served="claude-opus-5-5-redirect"),
            "Summarize this conversation.",
            cost=replace(
                _TEST_COST,
                metering=cost_db,
                session_id=session.id,
                cost_rates=[1.0, 1.0],
            ),
            **_TEST_COMPACTION,
        )

        rows = await cost_db.query(
            "SELECT model FROM metering.costs WHERE session_id = $1", session.id
        )
        assert [r["model"] for r in rows] == ["claude-opus-5-5-redirect"]

    @pytest.mark.asyncio
    async def test_declined_compaction_keeps_the_history_and_meters_the_call(
        self, pool, six_message_session, cost_db
    ):
        """A summary the model declined to write is no summary.

        Read as end_turn, an empty (or partial) declined summary replaced the
        whole older history, which compaction then deletes.
        """
        session = six_message_session
        before = [dict(m) for m in session.messages]
        mgr = SessionManager(pool)
        errors_before = _errors_total()

        await mgr.compact_session(
            session,
            MockCompactionProvider(summary_text="partial", stop_reason="refusal"),
            "Summarize this conversation.",
            cost=replace(
                _TEST_COST,
                metering=cost_db,
                session_id=session.id,
                cost_rates=[1.0, 1.0],
            ),
            **_TEST_COMPACTION,
        )

        assert session.messages == before
        assert session.compaction_count == 0
        rows = await cost_db.query(
            "SELECT call_type, success, error_type FROM metering.costs "
            "WHERE session_id = $1",
            session.id,
        )
        assert [(r["call_type"], r["success"], r["error_type"]) for r in rows] == [
            ("compaction", False, "refusal")
        ]
        if metrics.ENABLED:
            after = _errors_total()
            assert (
                after.get("ModelRefusal", 0) == errors_before.get("ModelRefusal", 0) + 1
            )

    @pytest.mark.asyncio
    async def test_compaction_call_runs_at_the_models_own_output_cap(
        self, pool, six_message_session
    ):
        """The summary's length lives in the prompt; the call's cap is the model's.

        On a thinking model ``max_tokens`` caps thinking and text together.
        Sent the 2048-token length budget as the cap, a model at high effort
        spends it thinking: the summary comes back at exactly 2048 output
        tokens, cut mid-sentence, or empty.
        """
        mock_provider = MockCompactionProvider()
        await SessionManager(pool).compact_session(
            six_message_session,
            mock_provider,
            "Summarize this conversation.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )
        assert mock_provider.call_kwargs == [{}]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("summary_text", "stop_reason", "error_type"),
        [
            ("the plan was set and then", "max_tokens", "max_tokens"),
            ("", "max_tokens", "max_tokens"),
            ("", "end_turn", "empty_summary"),
            (" \n", "end_turn", "empty_summary"),
        ],
    )
    async def test_cut_or_empty_summary_keeps_the_history_and_meters_the_call(
        self, pool, six_message_session, cost_db, summary_text, stop_reason, error_type
    ):
        """A summary cut off at the output cap, or empty, is no summary.

        An empty one would replace the history, the previous summary among
        them, with a bare header.
        """
        session = six_message_session
        before = [dict(m) for m in session.messages]
        errors_before = _errors_total()

        await SessionManager(pool).compact_session(
            session,
            MockCompactionProvider(summary_text=summary_text, stop_reason=stop_reason),
            "Summarize this conversation.",
            cost=replace(
                _TEST_COST,
                metering=cost_db,
                session_id=session.id,
                cost_rates=[1.0, 1.0],
            ),
            **_TEST_COMPACTION,
        )

        assert session.messages == before
        assert session.compaction_count == 0
        rows = await cost_db.query(
            "SELECT call_type, success, error_type FROM metering.costs "
            "WHERE session_id = $1",
            session.id,
        )
        assert [(r["call_type"], r["success"], r["error_type"]) for r in rows] == [
            ("compaction", False, error_type)
        ]
        events = await pool.fetch(
            "SELECT 1 FROM sessions.events WHERE session_id = $1 "
            "AND event_type = 'compaction'",
            session.id,
        )
        assert events == []
        if metrics.ENABLED:
            after = _errors_total()
            assert (
                after.get("compaction_summary_cut", 0)
                == errors_before.get("compaction_summary_cut", 0) + 1
            )

    @pytest.mark.asyncio
    async def test_compaction_sends_no_cache_breakpoints(
        self, pool, six_message_session
    ):
        """A one-shot call whose prefix nothing reads back pays for no cache write."""
        mgr = SessionManager(pool)
        mock_provider = MockCompactionProvider()
        await mgr.compact_session(
            six_message_session,
            mock_provider,
            "Summarize this conversation.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )
        assert mock_provider.cache_scopes == ["none", "none"]

    @pytest.mark.asyncio
    async def test_compact_increments_compaction_count(self, pool, six_message_session):
        session = six_message_session
        mgr = SessionManager(pool)
        assert session.compaction_count == 0

        mock_provider = MockCompactionProvider(summary_text="Summary.")
        await mgr.compact_session(
            session,
            mock_provider,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        assert session.compaction_count == 1

        # Compact again (add messages to get back above threshold)
        for i in range(4):
            session.messages.append({"role": "user", "content": f"extra {i}"})
        await mgr.compact_session(
            session,
            mock_provider,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )
        assert session.compaction_count == 2

    @pytest.mark.asyncio
    async def test_compact_writes_compaction_event(self, pool, six_message_session):
        session = six_message_session
        mgr = SessionManager(pool)

        mock_provider = MockCompactionProvider(summary_text="Event summary test.")
        await mgr.compact_session(
            session,
            mock_provider,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        rows = await pool.fetch(
            "SELECT payload FROM sessions.events WHERE session_id = $1 "
            "AND event_type = 'compaction'",
            "test-e2e-compact",
        )
        assert len(rows) >= 1
        event = json.loads(rows[0]["payload"])
        assert event["type"] == "compaction"
        assert event["compaction_number"] == 1
        assert event["removed_messages"] == 4  # 6 * 2 // 3
        assert "Event summary test." in event["summary"]

    @pytest.mark.asyncio
    async def test_compaction_event_keeps_the_whole_summary(
        self, pool, six_message_session
    ):
        # The event is the only permanent copy: the summary row itself is
        # replaced at the next compaction, and a row cut at 2000 characters loses the rest.
        session = six_message_session
        mgr = SessionManager(pool)
        long_summary = "word " * 600

        mock_provider = MockCompactionProvider(summary_text=long_summary)
        await mgr.compact_session(
            session,
            mock_provider,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        rows = await pool.fetch(
            "SELECT payload FROM sessions.events WHERE session_id = $1 "
            "AND event_type = 'compaction'",
            "test-e2e-compact",
        )
        event = json.loads(rows[0]["payload"])
        assert len(event["summary"]) > 2000
        assert event["summary"].rstrip() == long_summary.rstrip()

    @pytest.mark.asyncio
    async def test_compact_saves_state(self, pool, six_message_session):
        session = six_message_session
        mgr = SessionManager(pool)

        mock_provider = MockCompactionProvider(summary_text="State save test.")
        await mgr.compact_session(
            session,
            mock_provider,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        # Reload from DB and verify compacted state
        reloaded = Session("test-e2e-compact", pool)
        await reloaded.load()
        assert reloaded.compaction_count == 1
        assert len(reloaded.messages) == 4  # 1 summary + 1 compaction marker + 2 recent

    @pytest.mark.asyncio
    async def test_compact_skips_when_fewer_than_4_messages(self, pool):
        """Sessions with < 4 messages should not be compacted."""
        session = await _create_session(pool, "test-skip-compact")
        session.messages = [
            {"role": "user", "content": "hello"},
            {
                "role": "agent",
                "text": "hi",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
            {"role": "user", "content": "bye"},
        ]
        mgr = SessionManager(pool)
        mock_provider = MockCompactionProvider(summary_text="Should not appear.")
        await mgr.compact_session(
            session,
            mock_provider,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        # Messages unchanged
        assert len(session.messages) == 3
        assert session.compaction_count == 0
        # Provider should not have been called
        assert mock_provider.call_count == 0

    @pytest.mark.asyncio
    async def test_compact_custom_keep_recent_pct(self, pool):
        """keep_recent_pct controls how many recent messages are kept verbatim."""
        session = await _create_session(pool, "test-keep-pct")
        for i in range(10):
            session.messages.append({"role": "user", "content": f"msg {i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"reply {i}",
                    "usage": {"input_tokens": 100, "output_tokens": 50},
                }
            )
        assert len(session.messages) == 20
        mgr = SessionManager(pool)
        mock_provider = MockCompactionProvider(summary_text="Summary.")

        # keep_recent_pct=0.25 -> split_point = int(20 * 0.75) = 15, which is
        # "reply 7" (agent) — the turn-alignment walk moves it to 16 ("user
        # msg 8"), so 16 old -> summary, 4 recent kept.
        # Result: 1 summary + 1 marker + 4 recent = 6
        await mgr.compact_session(
            session,
            mock_provider,
            "Summarize.",
            cost=_TEST_COST,
            **{**_TEST_COMPACTION, "keep_recent_pct": 0.25},
        )
        assert len(session.messages) == 6
        assert session.messages[0]["content"].startswith(
            "[Previous conversation summary, written "
        )
        assert session.messages[2]["content"] == "msg 8"
        # Last message should be the final assistant reply
        assert session.messages[-1]["text"] == "reply 9"

    @pytest.mark.asyncio
    async def test_compact_keep_recent_pct_clamped(self, pool):
        """keep_recent_pct clamping now happens in config.py, not session.py.

        compact_session uses keep_recent_pct directly (no re-clamping).
        With keep_recent_pct=0.0, all messages are old -> summary + marker only.
        """
        session = await _create_session(pool, "test-clamp")
        for i in range(10):
            session.messages.append({"role": "user", "content": f"msg {i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"reply {i}",
                    "usage": {"input_tokens": 100, "output_tokens": 50},
                }
            )
        mgr = SessionManager(pool)
        mock_provider = MockCompactionProvider(summary_text="Summary.")

        # keep_recent_pct=0.0 -> split_point = int(20 * 1.0) = 20
        # All 20 old -> summary + marker, 0 recent kept
        await mgr.compact_session(
            session,
            mock_provider,
            "Summarize.",
            cost=_TEST_COST,
            **{**_TEST_COMPACTION, "keep_recent_pct": 0.0},
        )
        assert len(session.messages) == 2  # summary + marker, no recent kept

    @pytest.mark.asyncio
    async def test_compact_skips_orphaned_tool_results(self, pool):
        """Compaction split must not leave tool_result without matching tool_use."""
        session = await _create_session(pool, "test-tool-boundary")
        # Build: 8 user/assistant pairs + 1 tool exchange + 1 user/assistant
        for i in range(8):
            session.messages.append({"role": "user", "content": f"msg {i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"reply {i}",
                    "tool_calls": [],
                    "usage": {"input_tokens": 100, "output_tokens": 50},
                }
            )
        # Tool exchange at positions 16-18
        session.messages.append(
            {
                "role": "agent",
                "text": "",
                "tool_calls": [
                    {"id": "tool_1", "name": "tts", "arguments": {"text": "hi"}}
                ],
                "usage": {"input_tokens": 100, "output_tokens": 50},
            }
        )
        session.messages.append(
            {
                "role": "tool_result",
                "results": [{"tool_call_id": "tool_1", "content": "sent"}],
            }
        )
        session.messages.append(
            {
                "role": "agent",
                "text": "done",
                "usage": {"input_tokens": 100, "output_tokens": 50},
            }
        )
        # Final pair at 19-20
        session.messages.append({"role": "user", "content": "last msg"})
        session.messages.append(
            {
                "role": "agent",
                "text": "last reply",
                "usage": {"input_tokens": 100, "output_tokens": 50},
            }
        )
        # 21 messages total. keep_recent_pct=0.25 -> split at int(21*0.75)=15
        # Position 15 is an assistant (reply 7). No tool_result -> split unchanged.
        # But if we force split to land on tool_result (index 17):
        # keep_recent_pct such that split = 17 -> 17/21 = 0.81 -> 1-pct = 0.19
        # split_point = int(21 * 0.81) = 17 -> message[17] is tool_result
        mgr = SessionManager(pool)
        mock_provider = MockCompactionProvider(summary_text="Summary.")

        await mgr.compact_session(
            session,
            mock_provider,
            "Summarize.",
            cost=_TEST_COST,
            **{**_TEST_COMPACTION, "keep_recent_pct": 0.19},
        )
        # Split should skip past tool_result at index 17 to index 18 (assistant)
        # old=18, recent=3 -> summary + marker + 3 = 5
        # Verify no tool_result in first position of recent messages
        assert session.messages[0]["content"].startswith(
            "[Previous conversation summary, written "
        )
        for msg in session.messages[2:]:
            if msg.get("role") == "tool_result":
                # Any remaining tool_result must have a preceding assistant with tool_use
                idx = session.messages.index(msg)
                prev = session.messages[idx - 1]
                assert prev.get("role") == "agent"
                assert prev.get("tool_calls"), "tool_result without preceding tool_use"


# ─── Compaction Split Bounded to Pre-Turn Count ─────────────────────


class TestCompactionSummaryStamp:
    """The summary row says when it was written and that the conversation goes on after it.

    A prose summary of "the day" reads as a finished day: a threshold compaction mid-conversation sums up the day so
    far, and a few hours later the model places a same-morning decision of the user's on the day before and calls it
    "yesterday". The framework knows the write time; the model does not.
    """

    _TZ = ZoneInfo("Europe/Vienna")

    @pytest.fixture
    async def session(self, pool):
        session = await _create_session(pool, "test-compact-stamp")
        for i in range(3):
            session.messages.append({"role": "user", "content": f"user message {i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"assistant reply {i}",
                    "usage": {"input_tokens": 100, "output_tokens": 50},
                }
            )
        return session

    def _stamps(self, before: _dt.datetime, after: _dt.datetime) -> set[str]:
        """The write times a compaction between *before* and *after* can show, in the user's zone."""
        return {
            t.astimezone(self._TZ).strftime(USER_CLOCK_FMT) for t in (before, after)
        }

    @pytest.mark.asyncio
    async def test_the_summary_row_names_its_write_time_in_the_users_zone(
        self, pool, session
    ):
        before = _dt.datetime.now(_dt.timezone.utc)
        await SessionManager(pool).compact_session(
            session,
            MockCompactionProvider(summary_text="Wednesday was event prep."),
            "Summarize this conversation.",
            cost=_TEST_COST,
            user_tz=self._TZ,
            **_TEST_COMPACTION,
        )
        after = _dt.datetime.now(_dt.timezone.utc)
        header, _, body = session.messages[0]["content"].partition("\n")
        assert header in {
            f"[Previous conversation summary, written {s}; the conversation continues after it]"
            for s in self._stamps(before, after)
        }, header
        assert body == "Wednesday was event prep."

    @pytest.mark.asyncio
    async def test_the_next_summary_is_shown_when_the_one_it_folds_was_written(
        self, pool, session
    ):
        mgr = SessionManager(pool)
        before = _dt.datetime.now(_dt.timezone.utc)
        await mgr.compact_session(
            session,
            MockCompactionProvider(summary_text="Summary A."),
            "Summarize this conversation.",
            cost=_TEST_COST,
            user_tz=self._TZ,
            **_TEST_COMPACTION,
        )
        after = _dt.datetime.now(_dt.timezone.utc)
        for i in range(3, 6):
            session.messages.append({"role": "user", "content": f"user message {i}"})
            session.messages.append({"role": "agent", "text": f"assistant reply {i}"})
        captured: list[str] = []
        provider = MockCompactionProvider(summary_text="Summary B.")
        original = provider.complete

        async def capturing(system, messages, tools, **kwargs):
            captured.append(messages[0]["content"])
            return await original(system, messages, tools, **kwargs)

        provider.complete = capturing
        await mgr.compact_session(
            session,
            provider,
            "Summarize this conversation.",
            cost=_TEST_COST,
            user_tz=self._TZ,
            **_TEST_COMPACTION,
        )
        assert any(
            f"user: [Previous conversation summary, written {s}; the conversation continues after it]"
            f"\nSummary A." in captured[0]
            for s in self._stamps(before, after)
        ), captured[0]


class TestCompactionSplitWithin:
    """split_within bounds the old/recent split to the pre-turn messages.

    Regression for the diary-cron displacement bug: the daily /compact turn
    appends ~25 tool-traffic rows
    before compaction runs, and an unbounded split computed over the
    inflated list pushed every actual conversation row out of the
    verbatim tail on short sessions.
    """

    @staticmethod
    def _conversation_rows(n_pairs):
        """N user/agent pairs — the pre-turn conversation."""
        rows = []
        for i in range(n_pairs):
            rows.append({"role": "user", "content": f"user msg {i}"})
            rows.append(
                {
                    "role": "agent",
                    "text": f"reply {i}",
                    "usage": {"input_tokens": 100, "output_tokens": 50},
                }
            )
        return rows

    @staticmethod
    def _turn_rows(n_exchanges):
        """In-flight turn traffic: tool_call/tool_result pairs + final reply."""
        rows = []
        for i in range(n_exchanges):
            rows.append(
                {
                    "role": "agent",
                    "text": "",
                    "tool_calls": [
                        {
                            "id": f"turn_{i}",
                            "name": "memory_get",
                            "arguments": {"key": f"k{i}"},
                        }
                    ],
                    "usage": {"input_tokens": 100, "output_tokens": 50},
                }
            )
            rows.append(
                {
                    "role": "tool_result",
                    "results": [{"tool_call_id": f"turn_{i}", "content": f"v{i}"}],
                }
            )
        rows.append(
            {
                "role": "agent",
                "text": "turn final reply",
                "usage": {"input_tokens": 100, "output_tokens": 50},
            }
        )
        return rows

    @pytest.mark.asyncio
    async def test_tail_keeps_pre_turn_conversation_and_all_turn_rows(self, pool):
        """Split over the pre-turn prefix: the kept tail is the last ~25% of the
        N conversation rows, and all M in-flight turn rows survive."""
        session = await _create_session(pool, "test-split-within")
        session.messages = self._conversation_rows(10)  # N = 20
        turn = self._turn_rows(12)  # M = 25
        session.messages += turn
        mgr = SessionManager(pool)
        provider = MockCompactionProvider(summary_text="Summary.")

        # split = int(20 * 0.75) = 15 over the prefix only; 15 is "reply 7"
        # (agent), so the turn-alignment walk moves it to 16 ("user msg 8")
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **{**_TEST_COMPACTION, "keep_recent_pct": 0.25},
            split_within=20,
        )

        # summary + marker + 4 conversation rows (16..19) + 25 turn rows
        assert len(session.messages) == 2 + 4 + 25
        assert session.messages[2]["content"] == "user msg 8"
        assert session.messages[3]["text"] == "reply 8"
        assert session.messages[5]["text"] == "reply 9"
        # Every in-flight turn row survives verbatim, in order
        assert session.messages[-len(turn) :] == turn

    @pytest.mark.asyncio
    async def test_zero_tail_case_keeps_conversation_verbatim(self, pool):
        """Small N, large M: without the bound the split lands inside the turn
        rows and zero conversation rows survive. With it, the tail is real
        conversation."""
        session = await _create_session(pool, "test-split-zero-tail")
        session.messages = self._conversation_rows(3)  # N = 6
        turn = self._turn_rows(12)  # M = 25
        session.messages += turn
        mgr = SessionManager(pool)
        provider = MockCompactionProvider(summary_text="Summary.")

        # Unbounded split would be int(31 * 0.67) = 20 — past all 6
        # conversation rows. Bounded: int(6 * 0.67) = 4.
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
            split_within=6,
        )

        # summary + marker + 2 conversation rows (4..5) + 25 turn rows
        assert len(session.messages) == 2 + 2 + 25
        assert session.messages[2]["content"] == "user msg 2"
        assert session.messages[3]["text"] == "reply 2"
        assert session.messages[-len(turn) :] == turn

    @pytest.mark.asyncio
    async def test_min_messages_evaluated_against_pre_turn_count(self, pool):
        """Fewer than min_messages pre-turn rows → no compaction, even though
        the turn rows inflate the full list past the threshold."""
        session = await _create_session(pool, "test-split-min-msgs")
        session.messages = [
            {"role": "user", "content": "hello"},
            {
                "role": "agent",
                "text": "hi",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
            {"role": "user", "content": "ping"},
        ]
        session.messages += self._turn_rows(12)  # 3 + 25 = 28 total
        before = list(session.messages)
        mgr = SessionManager(pool)
        provider = MockCompactionProvider(summary_text="Should not appear.")

        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
            split_within=3,
        )

        assert session.messages == before
        assert session.compaction_count == 0
        assert provider.call_count == 0

    @pytest.mark.asyncio
    async def test_boundary_walk_skips_tool_result_within_prefix(self, pool):
        """A tool_result at the bounded split point still triggers the forward
        walk — the split never orphans a tool_result from its tool_call."""
        session = await _create_session(pool, "test-split-boundary-walk")
        rows = self._conversation_rows(3)  # indices 0..5
        rows.append(
            {
                "role": "agent",
                "text": "",
                "tool_calls": [
                    {"id": "conv_tool", "name": "memory_get", "arguments": {"key": "k"}}
                ],
                "usage": {"input_tokens": 100, "output_tokens": 50},
            }
        )  # index 6
        rows.append(
            {
                "role": "tool_result",
                "results": [{"tool_call_id": "conv_tool", "content": "v"}],
            }
        )  # index 7
        rows.append(
            {
                "role": "agent",
                "text": "after tool",
                "usage": {"input_tokens": 100, "output_tokens": 50},
            }
        )  # index 8
        rows.append({"role": "user", "content": "closing"})  # index 9
        session.messages = rows + self._turn_rows(2)  # prefix 10 + turn 5
        mgr = SessionManager(pool)
        provider = MockCompactionProvider(summary_text="Summary.")

        # split = int(10 * 0.7) = 7 → lands on the tool_result, walks to 8
        # ("after tool", agent) → the turn-alignment walk moves it to 9
        # ("closing", the next user row)
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **{**_TEST_COMPACTION, "keep_recent_pct": 0.3},
            split_within=10,
        )

        # summary + marker + row 9 + 5 turn rows
        assert len(session.messages) == 2 + 1 + 5
        assert session.messages[2]["content"] == "closing"
        # No tool_result orphaned at the start of the kept tail
        for msg in session.messages[2:]:
            if msg.get("role") == "tool_result":
                idx = session.messages.index(msg)
                prev = session.messages[idx - 1]
                assert prev.get("role") == "agent"
                assert prev.get("tool_calls"), "tool_result without preceding tool_use"


# ─── Compaction Split Aligned To A Turn Boundary ────────────────────


class TestCompactionTurnAlignment:
    """The split never lands inside a turn.

    Regression for summaries that narrate a completed turn as "cut off …
    still open": a split between two tool calls of one agent turn shows the
    summarizer the turn's start while the kept tail holds its finish. After the tool_result walk, the split advances to the
    next user row, bounded by the pre-turn count.
    """

    _conversation_rows = staticmethod(TestCompactionSplitWithin._conversation_rows)
    _turn_rows = staticmethod(TestCompactionSplitWithin._turn_rows)

    @staticmethod
    def _long_agent_turn(question, n_exchanges, answer):
        """user question → N tool exchanges → final answer: one completed turn."""
        rows = [{"role": "user", "content": question}]
        for i in range(n_exchanges):
            rows.append(
                {
                    "role": "agent",
                    "text": "",
                    "tool_calls": [
                        {
                            "id": f"lt_{i}",
                            "name": "exec",
                            "arguments": {"cmd": f"step {i}"},
                        }
                    ],
                    "usage": {"input_tokens": 100, "output_tokens": 50},
                }
            )
            rows.append(
                {
                    "role": "tool_result",
                    "results": [{"tool_call_id": f"lt_{i}", "content": f"out {i}"}],
                }
            )
        rows.append(
            {
                "role": "agent",
                "text": answer,
                "usage": {"input_tokens": 100, "output_tokens": 50},
            }
        )
        return rows

    @staticmethod
    def _capturing(provider):
        """Wrap the mock so the test can read what the summarizer was handed."""
        captured = []
        original = provider.complete

        async def complete(system, messages, tools, **kwargs):
            captured.extend(messages)
            return await original(system, messages, tools, **kwargs)

        provider.complete = complete
        return captured

    @pytest.mark.asyncio
    async def test_split_inside_an_agent_turn_advances_to_the_next_user_row(self, pool):
        """The raw split lands mid-turn; the kept tail opens on the next user
        row and the summarizer sees the whole completed turn."""
        session = await _create_session(pool, "test-align-mid-turn")
        rows = self._conversation_rows(3)  # 0..5
        rows += self._long_agent_turn("long q", 2, "long answer")  # 6..11
        rows += [
            {"role": "user", "content": "next"},  # 12
            {
                "role": "agent",
                "text": "reply next",
                "usage": {"input_tokens": 100, "output_tokens": 50},
            },
        ]  # 13
        rows.append({"role": "user", "content": "now"})  # 14 in-flight
        turn = self._turn_rows(2)
        session.messages = rows + turn
        mgr = SessionManager(pool)
        provider = MockCompactionProvider(summary_text="Summary.")
        captured = self._capturing(provider)

        # split = int(15 * 0.7) = 10 → tool_result → 11 ("long answer") →
        # turn alignment → 12 ("next")
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **{**_TEST_COMPACTION, "keep_recent_pct": 0.3},
            split_within=15,
        )

        assert len(session.messages) == 2 + 3 + len(turn)
        assert session.messages[2]["content"] == "next"
        assert session.messages[3]["text"] == "reply next"
        assert session.messages[4]["content"] == "now"
        assert session.messages[-len(turn) :] == turn
        sent = captured[0]["content"]
        assert "long q" in sent and "long answer" in sent  # the turn, whole
        assert "next" not in sent.split("--- END OF CONVERSATION ---")[0]

    @pytest.mark.asyncio
    async def test_no_user_row_before_the_bound_falls_back_to_the_in_flight_turn(
        self, pool
    ):
        """One very long completed turn fills the tail region: the walk stops
        at the in-flight turn's own user row (pre_turn_count - 1), so the
        long turn is summarized whole and the in-flight rows survive."""
        session = await _create_session(pool, "test-align-fallback")
        rows = self._conversation_rows(2)  # 0..3
        rows += self._long_agent_turn("long q", 6, "long answer")  # 4..17
        rows.append({"role": "user", "content": "now"})  # 18 in-flight
        turn = self._turn_rows(2)
        session.messages = rows + turn
        mgr = SessionManager(pool)
        provider = MockCompactionProvider(summary_text="Summary.")
        captured = self._capturing(provider)

        # split = int(19 * 0.7) = 13 (agent) → no user row until 18 ("now")
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **{**_TEST_COMPACTION, "keep_recent_pct": 0.3},
            split_within=19,
        )

        assert len(session.messages) == 2 + 1 + len(turn)
        assert session.messages[2]["content"] == "now"
        assert session.messages[-len(turn) :] == turn
        assert "long answer" in captured[0]["content"]

    @pytest.mark.asyncio
    async def test_no_user_row_and_no_bound_keeps_the_closing_turn(self, pool):
        """Without ``split_within`` the far limit is the end of the list, and
        a trailing turn with no later user row would be summarized in full.
        With no in-flight rows the split falls back to that turn's own user
        row instead."""
        session = await _create_session(pool, "test-align-unbounded")
        rows = self._conversation_rows(2)  # 0..3
        rows += self._long_agent_turn("long q", 6, "long answer")  # 4..17
        session.messages = rows
        mgr = SessionManager(pool)
        provider = MockCompactionProvider(summary_text="Summary.")
        captured = self._capturing(provider)

        # split = int(18 * 0.7) = 12 (tool_result) → 13 (agent) → walks to 18
        # → back to 4 ("long q"), the last real user row before 12
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **{**_TEST_COMPACTION, "keep_recent_pct": 0.3},
        )

        assert len(session.messages) == 2 + 14  # summary + marker + the turn
        assert session.messages[2]["content"] == "long q"
        assert session.messages[-1]["text"] == "long answer"
        assert session.compaction_count == 1
        sent = captured[0]["content"].split("--- END OF CONVERSATION ---")[0]
        assert "user msg 1" in sent
        assert "long answer" not in sent

    @pytest.mark.asyncio
    async def test_split_already_on_a_user_row_is_unchanged(self, pool):
        """A split that already lands on a user row does not move."""
        session = await _create_session(pool, "test-align-noop")
        session.messages = self._conversation_rows(10)  # 0..19
        mgr = SessionManager(pool)
        provider = MockCompactionProvider(summary_text="Summary.")

        # split = int(20 * 0.7) = 14 → "user msg 7" already
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **{**_TEST_COMPACTION, "keep_recent_pct": 0.3},
        )

        assert len(session.messages) == 2 + 6
        assert session.messages[2]["content"] == "user msg 7"
        assert session.messages[-1]["text"] == "reply 9"


# ─── Nightly Fold: The Closing Turn Spans The Tail ───────────────────


class TestCompactionNightlyClosingTurn:
    """The forward walk cannot empty the verbatim tail on the nightly path.

    A nightly compaction of 38 rows, the user's last real message at row 24,
    ``int(38 * 0.7) = 26``: a walk that finds no user row at or after 26
    runs to the end of the list and folds the whole day (``38 messages →
    summary + 0 recent``) while ``keep_recent_pct`` says 0.30. With no
    in-flight rows to protect, the split falls back to the last real user
    row at or before the fraction point, so the tail opens on the user's
    closing turn instead of vanishing.
    """

    _conversation_rows = staticmethod(TestCompactionSplitWithin._conversation_rows)
    _turn_rows = staticmethod(TestCompactionSplitWithin._turn_rows)
    _long_agent_turn = staticmethod(TestCompactionTurnAlignment._long_agent_turn)
    _capturing = staticmethod(TestCompactionTurnAlignment._capturing)

    @staticmethod
    def _compacted_prefix():
        """The two rows every compaction leaves at the head of the session."""
        return [
            {
                "role": "user",
                "content": "[Previous conversation summary]\nearlier",
                "synthetic": True,
                "compaction": True,
            },
            {
                "role": "user",
                "content": "[system: This conversation was compacted.]",
                "synthetic": True,
                "compaction": True,
            },
        ]

    @pytest.mark.asyncio
    async def test_closing_turn_past_the_fraction_point_opens_the_tail(self, pool):
        """The nightly shape: summary + marker + 22 retained rows + a
        14-row closing turn whose user row sits before the fraction point.
        The tail opens on that user row; nothing after it is summarized."""
        session = await _create_session(pool, "test-nightly-closing-turn")
        rows = self._compacted_prefix()  # 0..1
        rows += self._conversation_rows(11)  # 2..23
        rows += self._long_agent_turn("voice note", 6, "final reply")  # 24..37
        assert len(rows) == 38
        session.messages = rows
        mgr = SessionManager(pool)
        provider = MockCompactionProvider(summary_text="Summary.")
        captured = self._capturing(provider)

        # int(38 * 0.7) = 26 lands on a tool_result; rows 27..37 are agent or
        # tool_result, so the forward walk exhausts the list. The nightly
        # caller passes the pre-discard count (39: the diary prompt row was
        # dropped), which the bound clamps to the 38 rows that exist.
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **{**_TEST_COMPACTION, "keep_recent_pct": 0.3},
            split_within=39,
        )

        assert len(session.messages) == 2 + 14
        assert session.messages[2]["content"] == "voice note"
        assert "synthetic" not in session.messages[2]
        assert session.messages[-1]["text"] == "final reply"
        sent = captured[0]["content"].split("--- END OF CONVERSATION ---")[0]
        assert "user msg 10" in sent  # the retained rows fold
        assert "voice note" not in sent  # the closing turn stays
        assert "final reply" not in sent

    @pytest.mark.asyncio
    async def test_only_synthetic_user_rows_fold_to_the_terminal_shape(self, pool):
        """A day whose only user rows are framework-authored — the summary,
        the marker, a scheduled-task anchor — still converges to summary +
        marker: the fallback never opens the tail on a synthetic row, or the
        framework's own turn would be retained verbatim night after night."""
        session = await _create_session(pool, "test-nightly-synthetic-only")
        rows = self._compacted_prefix()  # 0..1
        rows.append(
            {
                "role": "user",
                "synthetic": True,
                "content": "[external trigger: agent acted on a scheduled task]",
            }
        )  # 2
        rows += self._turn_rows(3)  # 3..9
        assert len(rows) == 10
        session.messages = rows
        mgr = SessionManager(pool)
        provider = MockCompactionProvider(summary_text="Summary.")

        # int(10 * 0.7) = 7 → agent, tool_result, agent → exhausted; walking
        # back from 7 meets only synthetic user rows and row 0.
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **{**_TEST_COMPACTION, "keep_recent_pct": 0.3},
            split_within=11,
        )

        assert len(session.messages) == 2
        assert session.messages[0]["content"].startswith(
            "[Previous conversation summary, written "
        )
        assert "Summary." in session.messages[0]["content"]
        assert session.compaction_count == 1

    @pytest.mark.asyncio
    async def test_single_turn_on_a_fresh_session_folds_whole(self, pool):
        """No prior compaction and one long turn: the only real user row is
        row 0, and a split there would summarize nothing. The day is carried
        as its summary — the terminal shape — not left verbatim."""
        session = await _create_session(pool, "test-nightly-single-turn")
        rows = self._long_agent_turn("only question", 5, "only answer")  # 0..11
        assert len(rows) == 12
        session.messages = rows
        mgr = SessionManager(pool)
        provider = MockCompactionProvider(summary_text="Summary.")

        # int(12 * 0.7) = 8 → tool_result → 9 → exhausted at 12; walking
        # back reaches row 0, which is never a candidate.
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **{**_TEST_COMPACTION, "keep_recent_pct": 0.3},
            split_within=13,
        )

        assert len(session.messages) == 2
        assert provider.call_count == 1
        assert session.compaction_count == 1


# ─── Compaction Rows Are A Legal Terminal Shape ─────────────────────


class TestCompactionOnlySession:
    """A session compacted down to summary + marker is legal.

    The forced nightly compaction discards its own diary turn first, so on a
    quiet night the aligned split can run off the end and leave only the two
    compaction rows. Both are ``role='user'``; without the ``compaction``
    mark the alternation guard would reject the user's next message and the
    orphan repair would delete the marker on the next load.
    """

    @staticmethod
    def _one_long_turn():
        """user question → two tool exchanges → answer: no later user row."""
        return [
            {"role": "user", "content": "long q"},
            {
                "role": "agent",
                "text": "",
                "tool_calls": [{"id": "t0", "name": "exec", "arguments": {"cmd": "a"}}],
                "usage": {"input_tokens": 100, "output_tokens": 50},
            },
            {
                "role": "tool_result",
                "results": [{"tool_call_id": "t0", "content": "out 0"}],
            },
            {
                "role": "agent",
                "text": "",
                "tool_calls": [{"id": "t1", "name": "exec", "arguments": {"cmd": "b"}}],
                "usage": {"input_tokens": 100, "output_tokens": 50},
            },
            {
                "role": "tool_result",
                "results": [{"tool_call_id": "t1", "content": "out 1"}],
            },
            {
                "role": "agent",
                "text": "long answer",
                "usage": {"input_tokens": 100, "output_tokens": 50},
            },
        ]

    async def _compacted_to_summary(self, pool, session_id):
        session = await _create_session(pool, session_id, contact="user:test")
        session.messages = self._one_long_turn()
        await session.save_state()
        mgr = SessionManager(pool)
        provider = MockCompactionProvider(summary_text="Summary.")
        # split = int(6 * 0.7) = 4 (tool_result) → 5 (agent) → walks to 6
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **{**_TEST_COMPACTION, "keep_recent_pct": 0.3},
        )
        assert len(session.messages) == 2
        return session

    @pytest.mark.asyncio
    async def test_compaction_rows_carry_the_mark(self, pool):
        session = await _create_session(pool, "test-cmark", contact="user:test")
        session.messages = self._one_long_turn() + [
            {"role": "user", "content": "next"},
            {
                "role": "agent",
                "text": "reply",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        ]
        mgr = SessionManager(pool)
        await mgr.compact_session(
            session,
            MockCompactionProvider("Summary."),
            "Summarize.",
            cost=_TEST_COST,
            **{**_TEST_COMPACTION, "keep_recent_pct": 0.3},
        )
        assert session.messages[0]["compaction"] is True
        assert session.messages[0]["synthetic"] is True
        assert session.messages[1]["compaction"] is True
        assert session.messages[1]["synthetic"] is True
        assert not any(m.get("compaction") for m in session.messages[2:])
        # The mark round-trips through Postgres.
        reloaded = Session("test-cmark", pool)
        await reloaded.load()
        assert reloaded.messages[0]["compaction"] is True
        assert reloaded.messages[1]["compaction"] is True

    @pytest.mark.asyncio
    async def test_next_user_message_is_accepted_after_the_marker(self, pool):
        session = await self._compacted_to_summary(pool, "test-conly-add")
        assert session.messages[-1]["role"] == "user"
        await session.add_user_message("morning", sender="test")
        assert len(session.messages) == 3
        assert session.messages[-1]["content"] == "morning"

    @pytest.mark.asyncio
    async def test_reload_leaves_the_marker_alone(self, pool):
        await self._compacted_to_summary(pool, "test-conly-load")
        mgr = SessionManager(pool)
        reloaded = await mgr.get_or_create("user:test")
        assert reloaded.id == "test-conly-load"
        assert len(reloaded.messages) == 2
        assert reloaded.messages[1]["compaction"] is True
        assert await reloaded.repair_trailing_user_orphan() is False

    @pytest.mark.asyncio
    async def test_a_prompt_after_the_marker_is_still_an_orphan(self, pool):
        """The exemption is for the compaction rows only — a synthetic turn
        prompt (the diary) the daemon died on is still repaired."""
        session = await self._compacted_to_summary(pool, "test-conly-orphan")
        await session.add_user_message(
            "[AUTOMATED DAILY MAINTENANCE]", sender="test", synthetic=True
        )
        reloaded = Session("test-conly-orphan", pool)
        await reloaded.load()
        assert await reloaded.repair_trailing_user_orphan() is True
        assert len(reloaded.messages) == 2
        assert reloaded.messages[-1]["compaction"] is True

    @pytest.mark.asyncio
    async def test_a_real_trailing_user_message_still_raises(self, pool):
        session = await self._compacted_to_summary(pool, "test-conly-real")
        await session.add_user_message("first", sender="test")
        with pytest.raises(ConsecutiveRoleError):
            await session.add_user_message("second", sender="test")


class TestTruncateMessages:
    """``Session.truncate_messages`` drops rows in memory and in Postgres."""

    async def _two_exchanges(self, pool, session_id):
        session = await _create_session(pool, session_id, contact="user:test")
        for i in range(2):
            await session.add_user_message(f"q{i}", sender="test")
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"a{i}",
                    "usage": {"input_tokens": 5, "output_tokens": 3},
                }
            )
            await session.save_state()
        assert len(session.messages) == 4
        return session

    @pytest.mark.asyncio
    async def test_truncate_drops_rows_and_frees_the_ordinals(self, pool):
        session = await self._two_exchanges(pool, "test-trunc")
        dropped = await session.truncate_messages(2, reason="diary_turn")
        assert dropped == 2
        assert [m.get("content", m.get("text")) for m in session.messages] == [
            "q0",
            "a0",
        ]
        # Postgres agrees, and the freed ordinals are reusable.
        reloaded = Session("test-trunc", pool)
        await reloaded.load()
        assert len(reloaded.messages) == 2
        await session.add_user_message("q2", sender="test")
        session.messages.append(
            {
                "role": "agent",
                "text": "a2",
                "usage": {"input_tokens": 5, "output_tokens": 3},
            }
        )
        await session.save_state()
        again = Session("test-trunc", pool)
        await again.load()
        assert [m.get("content", m.get("text")) for m in again.messages] == [
            "q0",
            "a0",
            "q2",
            "a2",
        ]
        # The audit trail explains the gap.
        events = await read_history_events(pool, "test-trunc", full=True)
        discard = [e for e in events if e.get("type") == "discard"]
        assert len(discard) == 1
        assert discard[0]["reason"] == "diary_turn"
        assert discard[0]["from_ordinal"] == 2
        assert discard[0]["removed_messages"] == 2

    @pytest.mark.asyncio
    async def test_truncate_past_the_end_is_a_noop(self, pool):
        session = await self._two_exchanges(pool, "test-trunc-noop")
        assert await session.truncate_messages(4, reason="diary_turn") == 0
        assert await session.truncate_messages(9, reason="diary_turn") == 0
        assert len(session.messages) == 4
        events = await read_history_events(pool, "test-trunc-noop", full=True)
        assert not [e for e in events if e.get("type") == "discard"]


# ─── Compaction Round-Trip ──────────────────────────────────────────


class TestCompactionRoundTrip:
    """End-to-end compaction: real Session, mock only the LLM provider."""

    @pytest.mark.asyncio
    async def test_round_trip(self, pool):
        """Compact a 30-message session, verify structure and provider input."""
        session = await _create_session(pool, "test-roundtrip")
        for i in range(15):
            session.messages.append({"role": "user", "content": f"user msg {i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"reply {i}",
                    "content": f"reply {i}",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                }
            )
        await session.save_state()
        assert len(session.messages) == 30

        # Capture what the provider receives
        captured_input = []
        provider = MockCompactionProvider(summary_text="Round-trip summary.")
        original_complete = provider.complete

        async def capturing_complete(system, messages, tools, **kwargs):
            captured_input.extend(messages)
            return await original_complete(system, messages, tools, **kwargs)

        provider.complete = capturing_complete

        mgr = SessionManager(pool)
        await mgr.compact_session(
            session,
            provider,
            "Summarize this conversation.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        # split_point = 30 * 2 // 3 = 20 old, 10 recent
        # Result: 1 summary + 1 compaction marker + 10 recent = 12
        assert len(session.messages) == 12
        assert session.messages[0]["content"].startswith(
            "[Previous conversation summary, written "
        )
        assert "Round-trip summary." in session.messages[0]["content"]
        # Compaction marker
        assert (
            "[system: This conversation was compacted" in session.messages[1]["content"]
        )

        # Recent 10 messages preserved unchanged
        assert session.messages[2]["content"] == "user msg 10"
        assert session.messages[-1]["text"] == "reply 14"

        assert session.compaction_count == 1

        # DB reflects compacted state
        reloaded = Session("test-roundtrip", pool)
        await reloaded.load()
        assert reloaded.compaction_count == 1
        assert len(reloaded.messages) == 12

        # Provider received the oldest 2/3 as formatted text
        # 30 msgs, split_point=20: old = indices 0-19 (user 0..9, reply 0..9)
        assert len(captured_input) == 1  # single user message with conversation text
        sent_text, _, kept_part = captured_input[0]["content"].partition(
            "--- END OF CONVERSATION ---"
        )
        assert "user msg 0" in sent_text
        assert "user msg 9" in sent_text  # last user message in old 2/3
        assert "reply 9" in sent_text  # last assistant message in old 2/3
        # Recent 1/3 messages NOT in the transcript it summarizes; they follow
        # it as the read-only kept section
        assert "user msg 10" not in sent_text
        assert "reply 14" not in sent_text
        assert "user: user msg 10" in kept_part
        assert "assistant: reply 14" in kept_part

    @pytest.mark.asyncio
    async def test_double_compaction_preserves_prior_summary(self, pool):
        """Second compaction includes first summary in its input."""
        session = await _create_session(pool, "test-double")

        # Round 1: 30 messages
        for i in range(15):
            session.messages.append({"role": "user", "content": f"r1 msg {i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"r1 reply {i}",
                    "content": f"r1 reply {i}",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                }
            )
        await session.save_state()

        mgr = SessionManager(pool)
        provider_a = MockCompactionProvider(summary_text="Summary A.")
        await mgr.compact_session(
            session,
            provider_a,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )
        assert session.compaction_count == 1
        assert "Summary A." in session.messages[0]["content"]

        # Round 2: add 30 more messages, then compact again
        for i in range(15):
            session.messages.append({"role": "user", "content": f"r2 msg {i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"r2 reply {i}",
                    "content": f"r2 reply {i}",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                }
            )
        await session.save_state()

        # Capture round 2 input
        captured_input = []
        provider_b = MockCompactionProvider(summary_text="Summary B.")
        original_complete = provider_b.complete

        async def capturing_complete(system, messages, tools, **kwargs):
            captured_input.extend(messages)
            return await original_complete(system, messages, tools, **kwargs)

        provider_b.complete = capturing_complete

        await mgr.compact_session(
            session,
            provider_b,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        assert session.compaction_count == 2
        # Current messages start with Summary B, not Summary A
        assert "Summary B." in session.messages[0]["content"]

        # Summary A was in the old 2/3 and sent to the provider
        sent_text = captured_input[0]["content"]
        assert "Summary A." in sent_text

    @pytest.mark.asyncio
    async def test_compaction_folds_the_prior_summary_and_drops_framework_rows(
        self, pool
    ):
        """The summarizer reads the previous summary and the conversation, not framework prose.

        Both compaction rows and the loop's advisories are synthetic
        (``UserMessage.synthetic``). The previous summary is the history this
        compaction folds forward — dropped, every earlier conversation would
        vanish from the next summary. The marker and a ``LoopGuard`` nudge are
        the framework addressing the model; rendered as ``user: …`` they read
        as something the user said. The agent's answer to the nudge is its own
        output and stays.
        """
        session = await _create_session(pool, "test-summary-folds")
        session.messages.extend(
            [
                {
                    "role": "user",
                    "content": "[Previous conversation summary]\nSummary A.",
                    "synthetic": True,
                    "compaction": True,
                },
                {
                    "role": "user",
                    "content": (
                        "[system: This conversation was compacted. The summary above covers "
                        "earlier messages.]"
                    ),
                    "synthetic": True,
                    "compaction": True,
                },
                {"role": "user", "content": "the user's first question"},
                {
                    "role": "agent",
                    "tool_calls": [
                        {"id": "t1", "name": "read", "arguments": {"path": "/x"}}
                    ],
                },
                {
                    "role": "tool_result",
                    "results": [
                        {"tool_call_id": "t1", "tool_name": "read", "content": "same"}
                    ],
                },
                {
                    "role": "user",
                    "synthetic": True,
                    "content": (
                        "[system: You have called read with identical arguments 3 times with "
                        "the same result. This is not making progress.]"
                    ),
                },
                {"role": "agent", "text": "answered after the nudge"},
                {"role": "user", "content": "the user's second question"},
                {"role": "agent", "text": "reply two"},
                {"role": "user", "content": "the user's third question"},
                {"role": "agent", "text": "reply three"},
                {"role": "user", "content": "the user's fourth question"},
                {"role": "agent", "text": "reply four"},
            ]
        )
        await session.save_state()

        captured: list[list[dict[str, str]]] = []
        provider = MockCompactionProvider(summary_text="Summary B.")
        original = provider.complete

        async def capturing(system, messages, tools, **kwargs):
            captured.append(messages)
            return await original(system, messages, tools, **kwargs)

        provider.complete = capturing
        await SessionManager(pool).compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        # 13 rows: int(13 * 0.67) = 8 is an agent row, so the split walks to 9.
        assert session.messages[2]["content"] == "the user's third question"
        transcript = captured[0][0]["content"]
        assert "Summary A." in transcript
        assert "the user's first question" in transcript
        assert "answered after the nudge" in transcript
        assert "the user's second question" in transcript
        assert "identical arguments" not in transcript
        assert "This conversation was compacted" not in transcript


# ─── Compaction Replaces Messages ───────────────────────────────────


class TestCompactionReplacesMessages:
    """Compaction replaces old messages with summary, keeps recent."""

    @pytest.mark.asyncio
    async def test_compaction_replaces_not_appends(self, pool):
        """After compaction, old messages are GONE, replaced by summary."""
        session = await _create_session(pool, "test-replace")
        for i in range(6):
            session.messages.append({"role": "user", "content": f"msg-{i}"})
        mgr = SessionManager(pool)
        mock = MockCompactionProvider("Summary text.")
        await mgr.compact_session(
            session,
            mock,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        # Old messages should be gone
        contents = [m.get("content", "") for m in session.messages]
        assert "msg-0" not in contents
        assert "msg-1" not in contents
        assert "msg-2" not in contents
        # Summary should be first
        assert "Summary text." in session.messages[0]["content"]

    @pytest.mark.asyncio
    async def test_compaction_strips_stale_usage(self, pool):
        """After compaction, surviving assistant messages have no stale usage."""
        session = await _create_session(pool, "test-usage-strip")
        # Build a conversation with assistant messages carrying usage data
        for i in range(10):
            session.messages.append({"role": "user", "content": f"msg-{i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"reply-{i}",
                    "usage": {
                        "context_tokens": 50000,
                        "input_tokens": 40000,
                        "output_tokens": 200,
                        "cache_read_tokens": 10000,
                    },
                }
            )
        mgr = SessionManager(pool)
        mock = MockCompactionProvider("Summary.")
        await mgr.compact_session(
            session,
            mock,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        # No surviving assistant message should carry usage
        for msg in session.messages:
            if msg.get("role") == "agent":
                assert "usage" not in msg, "Stale usage not stripped after compaction"
        # last_input_tokens should return 0 (no usage data)
        assert session.last_input_tokens == 0

    @pytest.mark.asyncio
    async def test_compaction_then_read_counts_no_error(self, pool, caplog):
        """Reading the context size after a compaction is not an error.

        The production sequence: a measured conversation is compacted, which
        strips the usage the measurement lived in, and the next reader walks
        back to a message that carries none. That is the designed state, so
        it must not log a warning or move ``lucyd_errors_total`` — an alert
        rule summing that counter reads red on a healthy agent otherwise.
        """
        session = await _create_session(pool, "test-compaction-no-error")
        for i in range(10):
            session.messages.append({"role": "user", "content": f"msg-{i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"reply-{i}",
                    "usage": {
                        "context_tokens": 50000,
                        "input_tokens": 40000,
                        "output_tokens": 200,
                        "cache_read_tokens": 10000,
                        "cache_write_tokens": 0,
                    },
                }
            )
        mgr = SessionManager(pool)
        await mgr.compact_session(
            session,
            MockCompactionProvider("Summary."),
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        before = _errors_total()
        caplog.clear()
        assert session.last_input_tokens == 0
        assert _errors_total() == before
        assert caplog.text == ""


# ─── Compaction Timestamp Preservation ──────────────────────────────


async def _persist_turns(session, turns):
    """Append *turns* user/agent pairs, one ``save_state`` per turn.

    One transaction per turn is what gives the rows distinct
    ``created_at`` values — ``now()`` is the transaction timestamp, so a
    single bulk save would stamp every row identically.
    """
    for i in range(turns):
        session.messages.append({"role": "user", "content": f"user message {i}"})
        session.messages.append({"role": "agent", "text": f"assistant reply {i}"})
        await session.save_state()


async def _message_timestamps(pool, session_id):
    rows = await pool.fetch(
        "SELECT created_at FROM sessions.messages "
        "WHERE session_id = $1 ORDER BY ordinal",
        session_id,
    )
    return [r["created_at"] for r in rows]


class TestCompactionTimestampPreservation:
    """Compaction must not re-stamp the verbatim tail it retains."""

    @pytest.mark.asyncio
    async def test_retained_tail_keeps_original_created_at(self, pool):
        """The kept messages carry their real times, not the compaction instant."""
        session = await _create_session(pool, "test-compact-ts-live")
        await _persist_turns(session, 6)
        before = await _message_timestamps(pool, session.id)
        assert len(set(before)) > 1, "fixture must produce distinct timestamps"

        mgr = SessionManager(pool)
        await mgr.compact_session(
            session,
            MockCompactionProvider("Summary."),
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        after = await _message_timestamps(pool, session.id)
        kept = len(after) - 2  # summary + compaction marker precede the tail
        assert kept > 0
        assert after[2:] == before[-kept:]
        assert len(set(after[2:])) > 1, "retained tail collapsed to one timestamp"

    @pytest.mark.asyncio
    async def test_reloaded_session_keeps_original_created_at(self, pool):
        """Same guarantee after a daemon restart, where times come from load()."""
        session = await _create_session(pool, "test-compact-ts-reload")
        await _persist_turns(session, 6)
        before = await _message_timestamps(pool, session.id)

        reloaded = Session("test-compact-ts-reload", pool)
        assert await reloaded.load()

        mgr = SessionManager(pool)
        await mgr.compact_session(
            reloaded,
            MockCompactionProvider("Summary."),
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        after = await _message_timestamps(pool, reloaded.id)
        kept = len(after) - 2
        assert after[2:] == before[-kept:]

    @pytest.mark.asyncio
    async def test_created_at_never_reaches_persisted_content(self, pool):
        """The carried timestamp is transient — it must not land in the jsonb."""
        session = await _create_session(pool, "test-compact-ts-transient")
        await _persist_turns(session, 6)
        mgr = SessionManager(pool)
        await mgr.compact_session(
            session,
            MockCompactionProvider("Summary."),
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        leaked = await pool.fetchval(
            "SELECT COUNT(*) FROM sessions.messages "
            "WHERE session_id = $1 AND content::text LIKE '%_created_at%'",
            session.id,
        )
        assert leaked == 0

    @pytest.mark.asyncio
    async def test_summary_row_carries_its_new_stamp_back_into_memory(self, pool):
        """The rows compaction introduces take ``now()`` — memory must hold it.

        The in-memory list is the one every reader works from until the daemon
        restarts, and two of them ask when a row was written: the identity note
        (``pipeline._compaction_identity_note``) and the forced compaction's
        nothing-appended guard.  Left unstamped, the summary row reads as an
        in-flight row on every later pass in the same process.
        """
        session = await _create_session(pool, "test-compact-ts-carry-back")
        await _persist_turns(session, 6)
        mgr = SessionManager(pool)
        await mgr.compact_session(
            session,
            MockCompactionProvider("Summary."),
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        persisted = await _message_timestamps(pool, session.id)
        assert [m.get("_created_at") for m in session.messages] == persisted


# ─── Session Manager Lifecycle ──────────────────────────────────────


class TestSessionManagerLifecycle:
    """Session creation and persistence."""

    @pytest.mark.asyncio
    async def test_close_session_removes_from_active(self, pool):
        mgr = SessionManager(pool)
        await mgr.get_or_create("user1")
        assert await mgr.has_session("user1") is True

        result = await mgr.close_session("user1")
        assert result is True
        assert await mgr.has_session("user1") is False

    @pytest.mark.asyncio
    async def test_close_nonexistent_returns_false(self, pool):
        mgr = SessionManager(pool)
        result = await mgr.close_session("nonexistent")
        assert result is False

    @pytest.mark.asyncio
    async def test_close_by_id(self, pool):
        mgr = SessionManager(pool)
        session = await mgr.get_or_create("user1")
        sid = session.id
        result = await mgr.close_session_by_id(sid)
        assert result is True
        assert await mgr.has_session("user1") is False

    @pytest.mark.asyncio
    async def test_close_by_unknown_id_returns_false(self, pool):
        mgr = SessionManager(pool)
        result = await mgr.close_session_by_id("nonexistent-uuid")
        assert result is False


# ─── Session Add Messages ──────────────────────────────────────────


class TestSessionAddMessages:
    """add_user_message and add_assistant_message."""

    @pytest.mark.asyncio
    async def test_add_user_message_persists(self, pool):
        session = await _create_session(pool, "test-add-user")
        await session.add_user_message("hello", sender="nico", source="telegram")
        assert len(session.messages) == 1
        assert session.messages[0]["role"] == "user"
        assert session.messages[0]["content"] == "hello"

        # Verify persisted to DB
        reloaded = Session("test-add-user", pool)
        await reloaded.load()
        assert len(reloaded.messages) == 1

    @pytest.mark.asyncio
    async def test_add_assistant_message_updates_tokens(self, pool):
        session = await _create_session(pool, "test-add-asst")
        msg = {
            "role": "agent",
            "text": "hi",
            "usage": {"input_tokens": 500, "output_tokens": 100},
        }
        await session.add_assistant_message(msg)
        assert session.total_input_tokens == 500
        assert session.total_output_tokens == 100
        assert len(session.messages) == 1


# ─── _validate_turn_structure ────────────────────────────────────────


class TestValidateTurnStructure:
    """Turn structure validation detects corruption without mutating."""

    def test_valid_structure_no_errors(self, caplog):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "agent", "tool_calls": [{"id": "tc1"}]},
            {"role": "tool_result", "results": []},
            {"role": "agent", "text": "done"},
        ]
        original = [dict(m) for m in messages]
        _validate_turn_structure(messages)
        assert messages == original
        assert "corruption" not in caplog.text

    def test_orphaned_tool_calls_detected_not_mutated(self, caplog):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "agent", "tool_calls": [{"id": "tc1"}]},
            {"role": "user", "content": "interruption"},
        ]
        original_len = len(messages)
        _validate_turn_structure(messages)
        assert len(messages) == original_len  # NOT mutated
        assert messages[1].get("tool_calls") is not None  # NOT stripped
        assert "orphaned tool_calls at index 1" in caplog.text

    def test_orphaned_tool_result_detected_not_removed(self, caplog):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "tool_result", "results": []},
            {"role": "agent", "text": "ok"},
        ]
        original_len = len(messages)
        _validate_turn_structure(messages)
        assert len(messages) == original_len  # NOT removed
        assert "orphaned tool_result at index 1" in caplog.text

    def test_tool_calls_at_end_detected(self, caplog):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "agent", "tool_calls": [{"id": "tc1"}]},
        ]
        _validate_turn_structure(messages)
        assert messages[1].get("tool_calls") is not None  # NOT stripped
        assert "orphaned tool_calls" in caplog.text


# ─── _context_tokens_from_usage ──────────────────────────────────────


class TestContextTokensFromUsage:
    """Tests for _context_tokens_from_usage helper."""

    def test_reads_context_tokens_field(self):
        usage = {"context_tokens": 500, "input_tokens": 300, "cache_read_tokens": 100}
        assert _context_tokens_from_usage(usage) == 500

    def test_no_usage_is_unmeasured_not_an_error(self, caplog):
        """A message with no usage is between measurements, not broken.

        Compaction strips usage from every row it keeps and a proactive
        outbound never had any, so this is the designed state of the newest
        agent message — it reports 0 without a warning and without counting
        an error.
        """
        before = _errors_total()
        assert _context_tokens_from_usage(None) == 0
        assert _errors_total() == before
        assert caplog.text == ""

    def test_usage_without_the_field_raises(self):
        """A stored measurement missing its field is malformed, not a zero.

        Every provider writes ``context_tokens`` in
        ``LLMResponse.to_internal_message``. Reporting a plausible number
        here would hide a broken measurement behind a healthy-looking one.
        """
        usage = {
            "input_tokens": 300,
            "cache_read_tokens": 100,
            "cache_write_tokens": 50,
        }
        with pytest.raises(KeyError, match="context_tokens"):
            _context_tokens_from_usage(usage)


# ─── _text_from_content ─────────────────────────────────────────────


class TestTextFromContent:
    """Tests for _text_from_content helper."""

    def test_plain_string_passthrough(self):
        assert _text_from_content("hello world") == "hello world"

    def test_empty_string(self):
        assert _text_from_content("") == ""

    def test_none_returns_empty(self):
        assert _text_from_content(None) == ""

    def test_list_content_coerced_with_warning(self, caplog):
        """Non-string content is coerced but triggers a warning."""
        content = [
            {"type": "text", "text": "describe this"},
            {"type": "image", "media_type": "image/jpeg", "data": "base64data"},
        ]
        result = _text_from_content(content)
        assert result == "describe this"
        assert "Non-string content detected" in caplog.text

    def test_integer_coerced_with_warning(self, caplog):
        assert _text_from_content(42) == ""
        assert "Non-string content detected" in caplog.text


# ─── Content Blocks in Audit ────────────────────────────────────────


class TestContentBlocksInAudit:
    """Content blocks handled correctly in event audit trail."""

    @pytest.mark.asyncio
    async def test_add_tool_results_with_content_blocks(self, pool):
        """Tool result with list content truncates text, not the list."""
        session = await _create_session(pool, "test-blocks-audit")
        block_content = [
            {"type": "text", "text": "x" * 1000},
            {"type": "image", "media_type": "image/jpeg", "data": "abc"},
        ]
        await session.add_tool_results(
            [{"tool_call_id": "tc1", "content": block_content}]
        )

        rows = await pool.fetch(
            "SELECT payload FROM sessions.events WHERE session_id = $1 "
            "AND event_type = 'tool_result'",
            "test-blocks-audit",
        )
        event = json.loads(rows[0]["payload"])
        # Should be a truncated string, not a list
        assert isinstance(event["content"], str)
        assert len(event["content"]) == AUDIT_TRUNCATION_LIMIT

    @pytest.mark.asyncio
    async def test_persist_tool_results_with_content_blocks(self, pool):
        session = await _create_session(pool, "test-blocks-persist")
        block_content = [
            {"type": "text", "text": "result text"},
            {"type": "image", "media_type": "image/png", "data": "data"},
        ]
        await session.add_tool_results(
            [{"tool_call_id": "tc1", "content": block_content}],
            persist_only=True,
        )

        rows = await pool.fetch(
            "SELECT payload FROM sessions.events WHERE session_id = $1 "
            "AND event_type = 'tool_result'",
            "test-blocks-persist",
        )
        event = json.loads(rows[0]["payload"])
        assert isinstance(event["content"], str)
        assert "result text" in event["content"]


# ─── Compaction with Content Blocks ─────────────────────────────────


class TestCompactionWithContentBlocks:
    """Compaction handles vision messages without crashing."""

    @pytest.mark.asyncio
    async def test_compaction_extracts_text_from_content_blocks(self, pool):
        """Session with vision content blocks compacts without error."""
        session = await _create_session(pool, "test-compact-blocks")
        session.messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is in this photo"},
                    {"type": "image", "media_type": "image/jpeg", "data": "base64data"},
                ],
            },
            {
                "role": "agent",
                "text": "I see a cat.",
                "usage": {"input_tokens": 500, "output_tokens": 50},
            },
            {"role": "user", "content": "thanks"},
            {
                "role": "agent",
                "text": "you're welcome",
                "usage": {"input_tokens": 600, "output_tokens": 30},
            },
            {"role": "user", "content": "another question"},
            {
                "role": "agent",
                "text": "another answer",
                "usage": {"input_tokens": 700, "output_tokens": 40},
            },
        ]
        mgr = SessionManager(pool)
        mock = MockCompactionProvider("Summary of vision conversation.")
        await mgr.compact_session(
            session,
            mock,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        assert mock.call_count == 1
        assert len(session.messages) == 4  # 1 summary + 1 compaction marker + 2 recent
        assert "Summary of vision conversation." in session.messages[0]["content"]


# ─── Compaction Anti-Hallucination ──────────────────────────────────


class TestCompactionAntiHallucination:
    """Compaction input must include structural boundaries against fabrication."""

    @pytest.mark.asyncio
    async def test_compaction_includes_end_marker_and_anti_fabrication(self, pool):
        """The conversation text sent to the provider must include an end-of-input
        marker and anti-fabrication instructions to prevent the model from
        generating fake dialogue beyond the real transcript."""
        session = await _create_session(pool, "test-anti-hallucination")
        for i in range(6):
            session.messages.append({"role": "user", "content": f"user msg {i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"reply {i}",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                }
            )

        captured_messages = []
        captured_system = []
        provider = MockCompactionProvider(summary_text="Clean summary.")
        original_complete = provider.complete

        async def capturing_complete(system, messages, tools, **kwargs):
            captured_system.extend(system)
            captured_messages.extend(messages)
            return await original_complete(system, messages, tools, **kwargs)

        provider.complete = capturing_complete

        mgr = SessionManager(pool)
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        # Verify end-of-input marker in message content
        sent_text = captured_messages[0]["content"]
        assert "--- END OF CONVERSATION ---" in sent_text
        assert "Do not continue, extend, or invent" in sent_text

        # Verify anti-fabrication system prompt
        system_text = captured_system[0]["text"]
        assert "NEVER generate new dialogue" in system_text
        assert "NEVER" in system_text

    @pytest.mark.asyncio
    async def test_compaction_end_marker_after_all_conversation_content(self, pool):
        """End marker must appear AFTER all conversation content, not before."""
        session = await _create_session(pool, "test-marker-position")
        for i in range(6):
            session.messages.append({"role": "user", "content": f"msg {i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"reply {i}",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                }
            )

        captured = []
        provider = MockCompactionProvider(summary_text="Summary.")
        original_complete = provider.complete

        async def capturing_complete(system, messages, tools, **kwargs):
            captured.extend(messages)
            return await original_complete(system, messages, tools, **kwargs)

        provider.complete = capturing_complete

        mgr = SessionManager(pool)
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        sent_text = captured[0]["content"]
        # Last real message should appear BEFORE the end marker
        last_msg_pos = sent_text.rfind("reply 3")  # last message in old 2/3
        end_marker_pos = sent_text.find("--- END OF CONVERSATION ---")
        assert last_msg_pos < end_marker_pos, (
            "End marker must come after all conversation content"
        )


# ─── Compaction State Persistence Order ─────────────────────────────


class TestCompactionStatePersistenceOrder:
    """save_state() must be called before append_event() in compaction."""

    @pytest.mark.asyncio
    async def test_save_state_before_append_event(self, pool):
        """State is persisted before the audit event, so a crash between
        the two doesn't lose the compaction."""
        from unittest.mock import patch

        session = await _create_session(pool, "test-persist-order")
        for i in range(15):
            session.messages.append({"role": "user", "content": f"msg {i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"reply {i}",
                    "content": f"reply {i}",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                }
            )
        await session.save_state()

        call_order = []
        orig_replace = session.replace_all_messages
        orig_append = session.append_event

        async def tracking_replace():
            call_order.append("replace_all_messages")
            return await orig_replace()

        async def tracking_append(event):
            call_order.append("append_event")
            return await orig_append(event)

        mgr = SessionManager(pool)
        provider = MockCompactionProvider(summary_text="Summary.")

        with (
            patch.object(session, "replace_all_messages", tracking_replace),
            patch.object(session, "append_event", tracking_append),
        ):
            await mgr.compact_session(
                session,
                provider,
                "Summarize.",
                cost=_TEST_COST,
                **_TEST_COMPACTION,
            )

        assert "replace_all_messages" in call_order
        assert "append_event" in call_order
        replace_idx = call_order.index("replace_all_messages")
        append_idx = call_order.index("append_event")
        assert replace_idx < append_idx, (
            "replace_all_messages must be called before append_event"
        )


# ─── build_session_info Tests ──────────────────────────────────────


class TestBuildSessionInfo:
    """Tests for the shared build_session_info() function."""

    @pytest.mark.asyncio
    async def test_with_live_session(self, pool):
        """Enriches from live session object."""
        session = await _create_session(
            pool, "sess-1", model="primary", contact="alice"
        )
        session.messages = [
            {"role": "user", "content": "hello"},
            {
                "role": "agent",
                "text": "hi",
                "usage": {
                    "input_tokens": 500,
                    "output_tokens": 100,
                    "cache_read_tokens": 200,
                    "cache_write_tokens": 50,
                    "context_tokens": 750,
                },
            },
        ]
        session.compaction_count = 2

        info = await build_session_info(
            pool,
            session_id="sess-1",
            session=session,
            max_context_tokens=10000,
        )

        assert info["session_id"] == "sess-1"
        assert info["message_count"] == 2
        assert info["compaction_count"] == 2
        # The size the provider measured for the prompt, as
        # LLMResponse.to_internal_message stored it — not a billing figure.
        assert info["context_tokens"] == 750
        assert info["context_pct"] == 750 * 100 // 10000
        assert info["model"] == "primary"

    @pytest.mark.asyncio
    async def test_from_db(self, pool):
        """Loads from DB when no live session."""
        session = await _create_session(pool, "sess-2", model="primary")
        session.messages = [
            {"role": "user", "content": "test"},
            {
                "role": "agent",
                "text": "ok",
                "usage": {"input_tokens": 300, "context_tokens": 300},
            },
        ]
        session.compaction_count = 1
        await session.save_state()

        info = await build_session_info(
            pool,
            session_id="sess-2",
        )

        assert info["message_count"] == 2
        assert info["compaction_count"] == 1
        assert info["context_tokens"] == 300
        # Root fix for empty model column: from-DB path must also return model.
        assert info["model"] == "primary"

    @pytest.mark.asyncio
    async def test_no_session_returns_defaults(self, pool):
        """Returns defaults when session does not exist."""
        info = await build_session_info(
            pool,
            session_id="nonexistent",
        )

        assert info["message_count"] == 0
        assert info["compaction_count"] == 0
        assert info["context_tokens"] == 0
        assert info["context_pct"] == 0
        assert info["cost"] == 0.0


# ─── read_history_events Tests ─────────────────────────────────────


class TestReadHistoryEvents:
    """Tests for read_history_events()."""

    @pytest.mark.asyncio
    async def test_reads_user_and_assistant(self, pool):
        """Default mode returns user + assistant messages."""
        session = await _create_session(pool, "s-1")
        await session.append_event({"type": "session", "id": "s-1"})
        await session.append_event(
            {
                "type": "message",
                "role": "user",
                "content": "hello",
                "from": "alice",
            }
        )
        await session.append_event(
            {
                "type": "message",
                "role": "agent",
                "text": "hi there",
            }
        )
        await session.append_event(
            {
                "type": "tool_result",
                "tool_use_id": "t1",
                "content": "ok",
            }
        )

        result = await read_history_events(pool, "s-1")

        assert len(result) == 2
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "hello"
        assert result[0]["from"] == "alice"
        assert result[1]["role"] == "agent"
        assert result[1]["text"] == "hi there"

    @pytest.mark.asyncio
    async def test_full_mode_includes_all(self, pool):
        """Full mode includes session, tool_result, etc."""
        session = await _create_session(pool, "s-full")
        await session.append_event({"type": "session", "id": "s-full"})
        await session.append_event(
            {
                "type": "message",
                "role": "user",
                "content": "hello",
            }
        )
        await session.append_event(
            {
                "type": "tool_result",
                "tool_use_id": "t1",
                "content": "ok",
            }
        )
        await session.append_event(
            {
                "type": "message",
                "role": "agent",
                "text": "done",
            }
        )

        result = await read_history_events(pool, "s-full", full=True)

        assert len(result) == 4
        assert result[0]["type"] == "session"
        assert result[2]["type"] == "tool_result"

    @pytest.mark.asyncio
    async def test_empty_session(self, pool):
        """No events returns empty list."""
        result = await read_history_events(pool, "nonexistent")
        assert result == []

    @pytest.mark.asyncio
    async def test_chronological_order(self, pool):
        """Events returned in insertion order."""
        session = await _create_session(pool, "s-chrono")
        await session.append_event(
            {
                "type": "message",
                "role": "user",
                "content": "first",
            }
        )
        await session.append_event(
            {
                "type": "message",
                "role": "user",
                "content": "second",
            }
        )

        result = await read_history_events(pool, "s-chrono")

        assert result[0]["content"] == "first"
        assert result[1]["content"] == "second"


# ─── Compaction Identity + Verification ─────────────────────────────


class TestCompactionIdentity:
    """system_blocks parameter passes agent identity to compaction model."""

    @pytest.mark.asyncio
    async def test_system_blocks_used_when_provided(self, pool):
        """When system_blocks is provided, they replace the default summarizer prompt."""
        session = await _create_session(pool, "test-identity")
        for i in range(6):
            session.messages.append({"role": "user", "content": f"msg {i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"reply {i}",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                }
            )

        captured_system = []
        provider = MockCompactionProvider(summary_text="Identity-aware summary.")
        original_complete = provider.complete

        async def capturing_complete(system, messages, tools, **kwargs):
            captured_system.extend(system)
            return await original_complete(system, messages, tools, **kwargs)

        provider.complete = capturing_complete

        persona_blocks = [{"text": "I am Lucy, a test agent.", "tier": "stable"}]
        mgr = SessionManager(pool)
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            system_blocks=persona_blocks,
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        assert len(captured_system) == 1
        assert "Lucy" in captured_system[0]["text"]
        assert "conversation summarizer" not in captured_system[0]["text"]

    @pytest.mark.asyncio
    async def test_fallback_without_system_blocks(self, pool):
        """When system_blocks is None, the default summarizer prompt is used."""
        session = await _create_session(pool, "test-fallback")
        for i in range(6):
            session.messages.append({"role": "user", "content": f"msg {i}"})
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"reply {i}",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                }
            )

        captured_system = []
        provider = MockCompactionProvider(summary_text="Default summary.")
        original_complete = provider.complete

        async def capturing_complete(system, messages, tools, **kwargs):
            captured_system.extend(system)
            return await original_complete(system, messages, tools, **kwargs)

        provider.complete = capturing_complete

        mgr = SessionManager(pool)
        await mgr.compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        assert "conversation summarizer" in captured_system[0]["text"]


# ─── Framework cues beside the user's words ─────────────────────────


_USER_WORDS = (
    "[Mon, 02. Mar 2026 - 09:15 UTC]\n"
    "[voice message, saved: /tmp/lucyd-http/1700000000000_file_1.oga]: "
    "can you put that on my list for tomorrow"
)
_PRESSURE_CUE = (
    "[system: context at 121,571 tokens (60% of capacity). compaction will "
    "summarize older messages at 150,000.]"
)


class TestSystemCue:
    """The framework's per-turn lines persist beside the user's words, not inside them.

    Concatenated into the text the pipeline hands ``add_user_message``, a
    framework cue (an identity cue, the context-pressure warning) would sit
    inside the transcript of the user's message, and every transcript
    renderer would replay framework text as something the user said.
    """

    @pytest.mark.asyncio
    async def test_cue_round_trips_in_its_own_field(self, pool):
        session = await _create_session(pool, "test-cue-roundtrip")
        await session.add_user_message(
            _USER_WORDS,
            sender="n",
            system_cue=_PRESSURE_CUE,
        )

        stored = await pool.fetchrow(
            "SELECT content FROM sessions.messages "
            "WHERE session_id = $1 AND ordinal = 0",
            session.id,
        )
        row = json.loads(stored["content"])
        assert row["content"] == _USER_WORDS
        assert "[system:" not in row["content"]
        assert row["system_cue"] == _PRESSURE_CUE

        reloaded = Session(session.id, pool)
        assert await reloaded.load() is True
        assert reloaded.messages[0]["content"] == _USER_WORDS
        assert reloaded.messages[0]["system_cue"] == _PRESSURE_CUE

    @pytest.mark.asyncio
    async def test_row_without_a_cue_stores_no_key(self, pool):
        """The shape every row written before the field existed still has."""
        session = await _create_session(pool, "test-cue-absent")
        await session.add_user_message("what's the plan", sender="n")

        stored = await pool.fetchrow(
            "SELECT content FROM sessions.messages "
            "WHERE session_id = $1 AND ordinal = 0",
            session.id,
        )
        row = json.loads(stored["content"])
        assert row == {"role": "user", "content": "what's the plan"}
        assert provider_text(row) == "what's the plan"

    @pytest.mark.asyncio
    async def test_event_mirrors_the_cue_beside_the_content(self, pool):
        """The audit trail records the cue too — and still not as the user's words."""
        session = await _create_session(pool, "test-cue-event")
        await session.add_user_message(
            _USER_WORDS,
            sender="n",
            system_cue=_PRESSURE_CUE,
        )

        rows = await pool.fetch(
            "SELECT payload FROM sessions.events "
            "WHERE session_id = $1 AND event_type = 'message'",
            session.id,
        )
        payload = json.loads(rows[0]["payload"])
        assert payload["content"] == _USER_WORDS
        assert payload["system_cue"] == _PRESSURE_CUE

        events = await read_history_events(pool, session.id)
        assert events[0]["content"] == _USER_WORDS

    @pytest.mark.asyncio
    async def test_compaction_transcript_carries_his_words_alone(self, pool):
        """The summarizer's input is the conversation, not the framework's notes."""
        session = await _create_session(pool, "test-cue-compaction")
        await session.add_user_message(
            _USER_WORDS,
            sender="n",
            system_cue=_PRESSURE_CUE,
        )
        for i in range(5):
            session.messages.append(
                {
                    "role": "agent",
                    "text": f"reply {i}",
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "context_tokens": 10,
                    },
                }
            )
            session.messages.append({"role": "user", "content": f"msg {i}"})
        await session.save_state()

        captured: list[list[dict[str, str]]] = []
        provider = MockCompactionProvider(summary_text="Summary.")
        original = provider.complete

        async def capturing(system, messages, tools, **kwargs):
            captured.append(messages)
            return await original(system, messages, tools, **kwargs)

        provider.complete = capturing
        await SessionManager(pool).compact_session(
            session,
            provider,
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )

        transcript = captured[0][0]["content"]
        assert "can you put that on my list for tomorrow" in transcript
        assert _PRESSURE_CUE not in transcript
        assert "[system: context at" not in transcript
