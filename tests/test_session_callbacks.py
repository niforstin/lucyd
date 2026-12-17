"""Tests for session lifecycle callbacks (on_close, async/sync, ordering)."""

import logging

import pytest

from session import SessionManager


@pytest.fixture
async def session_mgr(pool):
    """SessionManager with a test session ready."""
    mgr = SessionManager(pool, agent_name="TestAgent")
    session = await mgr.get_or_create("test-user")
    await session.add_user_message("hello")
    await session.add_assistant_message({"role": "agent", "text": "hi there"})
    await session.save_state()
    return mgr


class TestSyncCallback:
    @pytest.mark.asyncio
    async def test_sync_callback_fires(self, session_mgr):
        called = []

        def on_close(session):
            called.append(session.id)

        session_mgr.on_close(on_close)
        await session_mgr.close_session("test-user")
        assert len(called) == 1

    @pytest.mark.asyncio
    async def test_sync_callback_receives_session(self, session_mgr):
        received_messages = []

        def on_close(session):
            received_messages.extend(session.messages)

        session_mgr.on_close(on_close)
        await session_mgr.close_session("test-user")
        assert len(received_messages) >= 2  # user + assistant


class TestAsyncCallback:
    @pytest.mark.asyncio
    async def test_async_callback_fires(self, session_mgr):
        called = []

        async def on_close(session):
            called.append(session.id)

        session_mgr.on_close(on_close)
        await session_mgr.close_session("test-user")
        assert len(called) == 1


class TestCallbackFailure:
    @pytest.mark.asyncio
    async def test_failure_logged_not_raised(self, session_mgr, caplog):
        def bad_callback(session):
            raise RuntimeError("callback error")

        session_mgr.on_close(bad_callback)

        with caplog.at_level(logging.ERROR):
            # Should not raise
            result = await session_mgr.close_session("test-user")

        assert result is True
        assert "on_close callback failed" in caplog.text

    @pytest.mark.asyncio
    async def test_async_failure_logged(self, session_mgr, caplog):
        async def bad_async_callback(session):
            raise RuntimeError("async error")

        session_mgr.on_close(bad_async_callback)

        with caplog.at_level(logging.ERROR):
            result = await session_mgr.close_session("test-user")

        assert result is True
        assert "on_close callback failed" in caplog.text


class TestCallbackOrdering:
    @pytest.mark.asyncio
    async def test_multiple_callbacks_fire_in_order(self, session_mgr):
        order = []

        def cb1(session):
            order.append("first")

        async def cb2(session):
            order.append("second")

        def cb3(session):
            order.append("third")

        session_mgr.on_close(cb1)
        session_mgr.on_close(cb2)
        session_mgr.on_close(cb3)

        await session_mgr.close_session("test-user")
        assert order == ["first", "second", "third"]

    @pytest.mark.asyncio
    async def test_callback_fires_before_archive(self, session_mgr):
        """Callback should see the session before it's archived/removed."""
        session_id = None
        messages_count = 0

        def on_close(session):
            nonlocal session_id, messages_count
            session_id = session.id
            messages_count = len(session.messages)

        session_mgr.on_close(on_close)
        await session_mgr.close_session("test-user")

        assert session_id is not None
        assert messages_count >= 2  # had messages before close


class TestAgentName:
    @pytest.mark.asyncio
    async def test_agent_name_stored(self, pool):
        mgr = SessionManager(pool, agent_name="Lucy")
        assert mgr.agent_name == "Lucy"

    @pytest.mark.asyncio
    async def test_agent_name_default(self, pool):
        mgr = SessionManager(pool)
        assert mgr.agent_name == "Assistant"


class TestCloseRace:
    """Regression: the weekly-reset/maintain race.

    close_session pops the cache, closes in DB, then runs callbacks for
    seconds (the pre-close harvest is an LLM turn). A concurrent
    get_or_create that read the still-open row would re-cache the closed
    session, which would then swallow messages invisibly to every
    closed_at-IS-NULL consumer (compaction, harvest, diary).
    """

    @pytest.mark.asyncio
    async def test_get_or_create_does_not_resurrect_concurrently_closed_session(
        self,
        pool,
        monkeypatch,
    ):
        from session import Session

        mgr = SessionManager(pool, agent_name="TestAgent")
        session = await mgr.get_or_create("user:race")
        await session.add_user_message("hello")
        await session.save_state()
        closed_id = session.id

        # Fresh manager = empty cache, forcing the DB-load path.
        mgr2 = SessionManager(pool, agent_name="TestAgent")

        original_repair = Session.repair_trailing_user_orphan

        async def close_midway_then_repair(self):  # type: ignore[no-untyped-def]
            # Simulate close_session committing between get_or_create's
            # fetchrow and its cache insert.
            await pool.execute(
                "UPDATE sessions.sessions SET closed_at = now() WHERE id = $1",
                self.id,
            )
            await original_repair(self)

        monkeypatch.setattr(
            Session,
            "repair_trailing_user_orphan",
            close_midway_then_repair,
        )

        resumed = await mgr2.get_or_create("user:race")
        assert resumed.id != closed_id
        assert mgr2._sessions["user:race"].id != closed_id

    @pytest.mark.asyncio
    async def test_close_session_pops_session_recached_during_callbacks(self, pool):
        mgr = SessionManager(pool, agent_name="TestAgent")
        session = await mgr.get_or_create("user:race2")
        await session.add_user_message("hello")
        await session.save_state()

        def recache(s):  # type: ignore[no-untyped-def]
            # Simulate a concurrent get_or_create re-caching the session
            # while the close callbacks run.
            mgr._sessions["user:race2"] = s

        mgr.on_close(recache)
        await mgr.close_session("user:race2")
        assert "user:race2" not in mgr._sessions


class TestASessionClosedBeforeItWasLoaded:
    """A close reaches the callbacks whether or not this process loaded the
    session: after a restart nothing is loaded until its next message, and a
    reset then (``POST /api/v1/sessions/reset``, agentctl's) skipped the
    pre-close harvest, the last chance to keep what the unharvested span
    said (a closed session is never harvested again)."""

    @pytest.mark.asyncio
    async def test_the_callbacks_receive_it_whole(self, pool):
        first = SessionManager(pool, agent_name="TestAgent")
        session = await first.get_or_create("user:restarted")
        await session.add_user_message("hello")
        await session.add_assistant_message({"role": "agent", "text": "hi there"})
        await session.save_state()

        restarted = SessionManager(pool, agent_name="TestAgent")
        received: list[tuple[str, int]] = []
        restarted.on_close(lambda s: received.append((s.id, len(s.messages))))

        assert await restarted.close_session("user:restarted")
        assert received == [(session.id, 2)]
        assert restarted.get_loaded("user:restarted") is None

    @pytest.mark.asyncio
    async def test_without_callbacks_nothing_is_loaded(self, pool, caplog):
        first = SessionManager(pool, agent_name="TestAgent")
        await first.get_or_create("user:quiet")
        restarted = SessionManager(pool, agent_name="TestAgent")

        with caplog.at_level(logging.INFO):
            assert await restarted.close_session("user:quiet")
        assert "Resumed session" not in caplog.text
