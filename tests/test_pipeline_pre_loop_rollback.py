"""A turn that raises before the agentic loop leaves nothing behind in its session.

``add_user_message`` appends the turn's user row and then writes it (an event,
then the row); ``_build_context`` and ``_ensure_context_budget`` run after it.
An exception from any of them leaves ``process_message`` and the message
loop's per-item guard answers the caller, but the row must not outlive the
turn: left last in the cached session, it makes every later
``add_user_message`` there raise ``ConsecutiveRoleError``, so every message
after it is refused until a restart. The rollback must hold when Postgres is
still down for it, too: the row leaves memory at once, and the write that
failed to delete it is made good by the session's next write.

Everything below the provider is real: the daemon's message loop, a
``MessagePipeline`` with ``SessionManager`` on the test database,
``ContextBuilder`` and ``SkillLoader`` on a temporary workspace. Postgres
failures are injected at the pool the session writes through; the prompt's
render, before the row, fails on a skills directory that is a stray file, and
the context build, after it, on a provider that cannot format the prompt.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import asyncpg
import pytest

import maintain_state
from config import Config
from context import ContextBuilder
from lucyd import LucydDaemon
from pipeline import MessagePipeline
from providers import CostContext, ModelCapabilities
from providers.smoke_local import SmokeLocalProvider
from session import Session, SessionManager
from skills import SkillLoader
from tools import ToolRegistry


def _unmetered_cost(_role: str, _session_id: str, _call_type: str) -> CostContext:
    """The daemon's ``cost_context_for`` stand-in: this harness meters nothing."""
    return CostContext.none()


_ERROR_MESSAGE = "LUCYD [Error] - test notice"
_BLIP = "connection was closed in the middle of operation"
_WAIT_S = (
    5.0  # generous bound on steps that take milliseconds; a hang fails, not blocks
)


class _FlakyPool:
    """The test database as a session sees it, with an outage scheduled on it.

    ``outage(after=n, calls=m)``: the next ``n`` calls go through, the ``m``
    after them fail as a dropped connection, naming the statement they carried.
    """

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool
        self._passes = 0
        self._failures = 0

    def outage(self, *, after: int, calls: int) -> None:
        self._passes, self._failures = after, calls

    def _call(self, what: str) -> None:
        if self._passes > 0:
            self._passes -= 1
        elif self._failures > 0:
            self._failures -= 1
            raise asyncpg.ConnectionDoesNotExistError(f"{_BLIP} ({what})")

    async def execute(self, query: str, *args: object) -> str:
        self._call(" ".join(query.split()[:3]))
        return await self._pool.execute(query, *args)

    def acquire(self) -> Any:  # Any: asyncpg's pool-acquire context, passed through
        self._call("acquire")
        return self._pool.acquire()


class _Agent:
    def __init__(
        self,
        daemon: LucydDaemon,
        session_mgr: SessionManager,
        workspace: Path,
        user_key: str,
        provider: SmokeLocalProvider,
    ) -> None:
        self.daemon = daemon
        self.session_mgr = session_mgr
        self.workspace = workspace
        self.user_key = user_key
        self.provider = provider

    async def session_on(self, pool: _FlakyPool, key: str) -> Session:
        """The cached session for *key*, writing through *pool*."""
        session = await self.session_mgr.get_or_create(key, model="test-model")
        session._pool = pool  # type: ignore[assignment]  # the fault-injecting stand-in
        return session

    async def ask(
        self, text: str, talker: str = "user", sender: str = "testuser"
    ) -> dict[str, Any]:
        """Queue a sync message on the running loop and wait for its answer."""
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        await self.daemon.queue.put(
            {
                "talker": talker,
                "sender": sender,
                "text": text,
                "response_future": future,
            }
        )
        return await asyncio.wait_for(future, timeout=_WAIT_S)

    def break_skills_dir(self) -> None:
        (self.workspace / "skills").write_text("not a directory")

    def mend_skills_dir(self) -> None:
        (self.workspace / "skills").unlink()
        (self.workspace / "skills").mkdir()

    def break_context_build(self) -> None:
        def refuse(*_a: object, **_k: object) -> str:
            raise ValueError("the provider cannot format this prompt")

        self.provider.format_system = refuse  # type: ignore[method-assign]  # the failing stand-in

    def mend_context_build(self) -> None:
        del self.provider.format_system


@pytest.fixture
async def agent(pool, tmp_path, tmp_workspace, minimal_toml_data, monkeypatch):
    """A daemon whose message loop runs, on a real pipeline, until the test ends."""
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)
    data = minimal_toml_data
    data["agent"]["workspace"] = str(tmp_workspace)
    data["behavior"]["error_message"] = _ERROR_MESSAGE
    data["paths"] = {
        "data_dir": str(tmp_path / "data"),
        "state_dir": str(tmp_path / "state"),
        "log_file": str(tmp_path / "lucyd.log"),
    }
    config = Config(data)
    caps = ModelCapabilities(supports_tools=False, max_context_tokens=200_000)
    provider = SmokeLocalProvider(
        model="test-model", reply_text="done", capabilities=caps
    )
    session_mgr = SessionManager(pool)
    daemon = LucydDaemon(config)
    daemon.pipeline = MessagePipeline(
        config=config,
        get_provider=lambda _role: provider,
        cost_context_for=_unmetered_cost,
        session_mgr=session_mgr,
        context_builder=ContextBuilder(
            workspace=tmp_workspace,
            stable_files=config.context_stable,
            semi_stable_files=config.context_semi_stable,
            self_writes=maintain_state.self_writes_path(config.data_dir),
        ),
        tool_registry=ToolRegistry(),
        skill_loader=SkillLoader(tmp_workspace, config.skills_dir),
        pool=pool,
        memory_interface=None,
        preprocessors=[],
        queue=daemon.queue,
    )
    loop_task = asyncio.create_task(daemon._message_loop())
    yield _Agent(
        daemon, session_mgr, tmp_workspace, f"user:{config.user_name}", provider
    )
    await daemon.queue.put(None)
    await asyncio.wait_for(loop_task, timeout=_WAIT_S)


async def _rows(pool: asyncpg.Pool, session_id: str) -> list[tuple[int, str, str]]:
    rows = await pool.fetch(
        "SELECT ordinal, role, COALESCE(content->>'content', content->>'text') AS text "
        "FROM sessions.messages WHERE session_id = $1 ORDER BY ordinal, id",
        session_id,
    )
    return [(r["ordinal"], r["role"], r["text"]) for r in rows]


async def _assert_only_the_next_turn_is_kept(
    pool: asyncpg.Pool, session: Session
) -> None:
    """The session holds the answered next message, in memory and in Postgres, once."""
    assert [m["role"] for m in session.messages] == ["user", "agent"]
    assert "the next message" in session.messages[0]["content"]
    rows = await _rows(pool, session.id)
    assert [(ordinal, role) for ordinal, role, _ in rows] == [(0, "user"), (1, "agent")]
    assert "the next message" in rows[0][2]
    assert rows[1][2] == "done"
    assert session._persisted_count == 2


@pytest.mark.parametrize(("write", "after"), [("event", 0), ("row", 1)])
async def test_a_turn_whose_user_row_write_fails_is_rolled_back_and_the_next_message_runs(
    agent,
    pool,
    write,
    after,
):
    flaky = _FlakyPool(pool)
    session = await agent.session_on(flaky, agent.user_key)
    flaky.outage(
        after=after, calls=1
    )  # add_user_message: the event write, then the row write

    failed = await agent.ask("the lost message")
    answered = await agent.ask("the next message")

    assert failed["error"].startswith("ConnectionDoesNotExistError: ")
    assert failed["reply"] == _ERROR_MESSAGE
    assert answered["reply"] == "done"
    await _assert_only_the_next_turn_is_kept(pool, session)


async def test_a_turn_whose_context_build_raises_is_rolled_back_and_the_next_message_runs(
    agent,
    pool,
):
    session = await agent.session_on(_FlakyPool(pool), agent.user_key)
    agent.break_skills_dir()

    failed = await agent.ask("the lost message")
    agent.mend_skills_dir()
    answered = await agent.ask("the next message")

    assert failed["error"].startswith("NotADirectoryError: ")
    assert failed["reply"] == _ERROR_MESSAGE
    assert answered["reply"] == "done"
    await _assert_only_the_next_turn_is_kept(pool, session)


@pytest.mark.parametrize(
    ("state", "original"),
    [
        (
            "never written",
            "ConnectionDoesNotExistError: " + _BLIP + " (INSERT INTO sessions.events)",
        ),
        ("written", "ValueError: "),
    ],
)
async def test_with_postgres_still_down_for_the_rollback_the_turns_own_error_is_reported_and_the_next_message_runs(
    agent,
    pool,
    caplog,
    state,
    original,
):
    flaky = _FlakyPool(pool)
    session = await agent.session_on(flaky, agent.user_key)
    if state == "never written":
        # The event write fails, and so does the rollback's DELETE after it.
        flaky.outage(after=0, calls=2)
    else:
        # The row is written (event, row); the context build fails; the DELETE fails.
        agent.break_context_build()
        flaky.outage(after=2, calls=1)

    with caplog.at_level(logging.WARNING, logger="lucyd"):
        failed = await agent.ask("the lost message")

    assert failed["error"].startswith(original)
    assert failed["reply"] == _ERROR_MESSAGE
    [guard] = [r for r in caplog.records if r.levelno == logging.ERROR]
    trace_tag = guard.getMessage().split("]")[0] + "]"
    [rollback] = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and "roll" in r.getMessage().lower()
    ]
    assert rollback.getMessage().startswith(trace_tag)
    assert rollback.exc_info is not None
    assert "DELETE FROM sessions.messages" in str(rollback.exc_info[1])
    # The row left memory although Postgres could not delete it.
    assert session.messages == []

    if state == "written":
        agent.mend_context_build()
    answered = await agent.ask("the next message")

    assert answered["reply"] == "done"
    await _assert_only_the_next_turn_is_kept(pool, session)


async def test_a_system_turn_that_raises_before_the_loop_closes_the_session_it_opened(
    agent,
    pool,
):
    agent.break_skills_dir()

    failed = await agent.ask("an event", talker="system", sender="automation")

    assert failed["error"].startswith("NotADirectoryError: ")
    assert "reply" not in failed
    assert not await agent.session_mgr.has_session("system:automation")
