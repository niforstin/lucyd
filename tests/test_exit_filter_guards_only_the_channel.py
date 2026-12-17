"""The exit filter (``[bridges] exit_socket``; ``exit_filter``) guards the user's channel, never the agent's store.

What the user tells the agent is the agent's to keep, whatever it names: ``memory_write`` and ``record_episode``
store it as written, and a compaction summary replaces the history as the model wrote it, with the filter set or
not, up or down. The filter is never asked for them. Its channel side (the bridge, voice scripts) is in
``tests/test_telegram_exit.py``.

The filter is ``conftest.FakeExitFilter``: it knows one stored name, "Huber".
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from zoneinfo import ZoneInfo

import pytest

import maintain_state
from context import ContextBuilder
from pipeline import MessagePipeline, _MessageState
from providers import LLMResponse, Usage
from session import Session, SessionManager
from tools.memory_write import configure, handle_memory_write, handle_record_episode

_STABLE_FILES = ("SOUL.md", "AGENTS.md", "USER.md")
_NAMED = "The user called Frau Huber about the offer."


def _config(socket_path: str) -> SimpleNamespace:
    return SimpleNamespace(user_name="nicolas", bridges_exit_socket=socket_path)


async def _count(pool: Any, table: str) -> int:
    count: int = await pool.fetchval(f"SELECT count(*) FROM knowledge.{table}")
    return count


@pytest.mark.asyncio
async def test_memory_write_stores_a_fact_naming_someone_the_filter_knows(
    pool: Any, exit_server: Any
) -> None:
    configure(pool=pool, config=_config(exit_server.path))
    try:
        out = await handle_memory_write(
            "anna_huber", "next_call", "the Huber call is on Friday"
        )
    finally:
        configure(pool=None)
    assert out.startswith("Stored ["), out
    assert await _count(pool, "facts") == 1
    assert exit_server.requests == [], "a store never asks the channel's filter"


@pytest.mark.asyncio
async def test_memory_write_stores_while_the_filter_is_down(pool: Any) -> None:
    with tempfile.TemporaryDirectory(prefix="lucyd-exit-") as d:
        configure(pool=pool, config=_config(os.path.join(d, "none.sock")))
        try:
            out = await handle_memory_write("nicolas", "hobby", "hiking")
        finally:
            configure(pool=None)
    assert out.startswith("Stored ["), out
    assert await _count(pool, "facts") == 1


@pytest.mark.asyncio
async def test_record_episode_stores_one_naming_someone_the_filter_knows(
    pool: Any, exit_server: Any
) -> None:
    configure(pool=pool, config=_config(exit_server.path))
    try:
        out = await handle_record_episode(
            "The user prepped the Huber call.",
            topics=["huber"],
            decisions=["email Frau Huber"],
            emotional_tone="calm",
        )
    finally:
        configure(pool=None)
    assert out.startswith("Episode #"), out
    assert await _count(pool, "episodes") == 1
    assert exit_server.requests == []


@pytest.mark.asyncio
async def test_record_episode_stores_while_the_filter_is_down(pool: Any) -> None:
    with tempfile.TemporaryDirectory(prefix="lucyd-exit-") as d:
        configure(pool=pool, config=_config(os.path.join(d, "none.sock")))
        try:
            out = await handle_record_episode(
                "The user prepped a call.", topics=["prep"], emotional_tone="calm"
            )
        finally:
            configure(pool=None)
    assert out.startswith("Episode #"), out
    assert await _count(pool, "episodes") == 1


class _Summarizer:
    """A compaction provider that answers one fixed summary."""

    def __init__(self, summary: str) -> None:
        self.summary = summary

    def format_system(
        self, blocks: list[dict[str, str]], **_: object
    ) -> list[dict[str, str]]:
        return [{"type": "text", "text": b["text"]} for b in blocks]

    def format_messages(
        self, messages: list[dict[str, Any]], **_: object
    ) -> list[dict[str, Any]]:
        return [{"role": m["role"], "content": m.get("content", "")} for m in messages]

    async def complete(
        self, system: object, messages: object, tools: object, **_: object
    ) -> LLMResponse:
        return LLMResponse(
            text=self.summary,
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(input_tokens=50, output_tokens=30),
        )


async def _compact(pool: Any, root: Path, socket_path: str) -> Session:
    """One compaction through ``MessagePipeline._compact_session`` with a real ``SessionManager``, the
    deployment's exit socket set to *socket_path*."""
    workspace = root / "workspace"
    workspace.mkdir()
    for name in _STABLE_FILES:
        (workspace / name).write_text(f"# {name}\n")
    (root / "data").mkdir()
    summarizer = _Summarizer(_NAMED)
    fake = SimpleNamespace(
        _session_mgr=SessionManager(pool),
        _config=SimpleNamespace(
            compaction_prompt="Summarize this for {agent_name}.",
            agent_name="Lucy",
            compaction_max_tokens=2048,
            bridges_exit_socket=socket_path,
        ),
        _context_builder=ContextBuilder(
            workspace=workspace,
            stable_files=list(_STABLE_FILES),
            semi_stable_files=["MEMORY.md"],
            self_writes=maintain_state.self_writes_path(root / "data"),
        ),
        _user_tz=ZoneInfo("Europe/Vienna"),
        _get_provider=lambda _role: summarizer,
        _cost_context_for=lambda _role, _session_id, _call_type: None,
    )
    await pool.execute(
        "INSERT INTO sessions.sessions (id, contact, model) VALUES ($1, $2, '')",
        "s-compact-exit",
        "user:nicolas",
    )
    session = Session("s-compact-exit", pool, contact="user:nicolas")
    for i in range(3):
        session.messages.append({"role": "user", "content": f"user message {i}"})
        session.messages.append(
            {
                "role": "agent",
                "text": f"assistant reply {i}",
                "usage": {"input_tokens": 100, "output_tokens": 50},
            }
        )
    ctx = _MessageState(
        text="x",
        sender="nicolas",
        talker="user",
        trace_id="t",
        session_key="user:nicolas",
    )
    ctx.session = session
    ctx.msg_count_before = len(session.messages)
    await MessagePipeline._compact_session(cast(MessagePipeline, fake), ctx, 0.3)
    return session


@pytest.mark.asyncio
async def test_a_compaction_summary_keeps_the_names_the_model_wrote(
    pool: Any,
    exit_server: Any,
    tmp_path: Path,
) -> None:
    session = await _compact(pool, tmp_path, exit_server.path)
    assert session.compaction_count == 1
    assert session.messages[0]["content"].partition("\n")[2] == _NAMED
    assert exit_server.requests == []


@pytest.mark.asyncio
async def test_the_history_compacts_while_the_filter_is_down(
    pool: Any, tmp_path: Path
) -> None:
    with tempfile.TemporaryDirectory(prefix="lucyd-exit-") as d:
        session = await _compact(pool, tmp_path, os.path.join(d, "none.sock"))
    assert session.compaction_count == 1
    assert session.messages[0]["content"].endswith(_NAMED)
