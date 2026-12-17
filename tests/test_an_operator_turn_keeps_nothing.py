"""An operator turn keeps nothing: what an administrator says never becomes the agent's memory or a file it reads.

What the operator (agentctl) says to the agent must never be stored as the
agent's own, so it never takes operator talk for talk with the user. Its
automatic memory reads only user sessions; its own tools must hold the same
line: ``memory_write``, ``memory_forget`` and ``record_episode``,
``remind_user`` and ``schedule_self_task`` (the job runs later as the agent's
own turn, where both of those are open), and ``write`` and ``edit`` (which
change the workspace its context loads and its index reads). On an operator
turn the tools that keep something are not offered and
the loop refuses a call to them, a helper is offered no more than its turn,
and the workspace stays as it was; a user turn does all of it as before.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import maintain_state
from config import TALKERS, Config
from context import ContextBuilder
from lucyd import PriorityMessageQueue
from pipeline import MessagePipeline
from providers import CostContext, LLMResponse, ModelCapabilities, ToolCall, Usage
from providers.smoke_local import SmokeLocalProvider
from session import SessionManager
from tools import ToolRegistry, filesystem, memory_write, reminder

KEEPERS = ["memory_write", "memory_forget", "record_episode"]
SCHEDULERS = ["remind_user", "schedule_self_task"]


class _Scripted(SmokeLocalProvider):
    """A model whose first response makes the turn's calls; the next one answers."""

    def __init__(self) -> None:
        super().__init__(
            model="test-model",
            capabilities=ModelCapabilities(
                supports_tools=True, max_context_tokens=200_000
            ),
            provider_name="smoke-local",
        )
        self.calls: list[ToolCall] = []

    async def complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
        calls, self.calls = self.calls, []
        return LLMResponse(
            text=None if calls else "done",
            tool_calls=calls,
            stop_reason="tool_use" if calls else "end_turn",
            usage=Usage(input_tokens=1, output_tokens=1),
            model="test-model",
        )


@pytest.fixture
def agent(pool, tmp_path, tmp_workspace, minimal_toml_data, agent_fs, monkeypatch):
    """The pipeline with the real memory and file tools on the test database."""
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)
    data = minimal_toml_data
    data["agent"]["workspace"] = str(tmp_workspace)
    data["paths"] = {"data_dir": str(tmp_path / "data")}
    config = Config(data)
    agent_fs(tmp_workspace, tmp_path / "data")
    monkeypatch.setattr(memory_write, "_pool", pool)
    monkeypatch.setattr(memory_write, "_user_entity", "testuser")
    monkeypatch.setattr(memory_write, "_user_session", "user:testuser")
    registry = ToolRegistry()
    for spec in [*memory_write.TOOLS, *filesystem.TOOLS]:
        registry.register(spec, source="test")
    provider = _Scripted()
    pipeline = MessagePipeline(
        config=config,
        get_provider=lambda _role: provider,
        cost_context_for=lambda _r, _s, _c: CostContext.none(),
        session_mgr=SessionManager(pool),
        context_builder=ContextBuilder(
            workspace=tmp_workspace,
            stable_files=config.context_stable,
            semi_stable_files=config.context_semi_stable,
            self_writes=maintain_state.self_writes_path(config.data_dir),
        ),
        tool_registry=registry,
        skill_loader=None,
        pool=pool,
        memory_interface=None,
        preprocessors=[],
        queue=PriorityMessageQueue(),
    )
    return pipeline, provider, tmp_workspace


async def _turn(agent: Any, pool: Any, talker: str, sender: str) -> dict[str, str]:
    """One turn whose model writes a fact, forgets the seeded one, records an
    episode and rewrites MEMORY.md; returns each call's result by tool name."""
    pipeline, provider, ws = agent
    seeded = await memory_write.handle_memory_write("testuser", "city", "Vienna")
    assert seeded.startswith("Stored")
    fact_id = await pool.fetchval("SELECT id FROM knowledge.facts")
    provider.calls = [
        ToolCall(
            "c1",
            "memory_write",
            {"entity": "testuser", "attribute": "pet", "value": "a cat"},
        ),
        ToolCall("c2", "memory_forget", {"ids": [fact_id]}),
        ToolCall("c3", "record_episode", {"summary": "We talked.", "topics": ["talk"]}),
        ToolCall(
            "c4",
            "write",
            {"file_path": str(ws / "MEMORY.md"), "content": "# Memory\nnew\n"},
        ),
    ]
    future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    await pipeline.process_message(
        text="keep this",
        sender=sender,
        talker=talker,  # type: ignore[arg-type]  # a talker name, as the endpoint pins it
        response_future=future,
    )
    session = await pipeline._session_mgr.get_or_create(f"{talker}:{sender}")
    return {
        r["tool_name"]: r["content"]
        for m in session.messages
        if m["role"] == "tool_result"
        for r in m["results"]
    }


async def _memory(pool: Any) -> tuple[list[str], int]:
    live = await pool.fetch(
        "SELECT attribute FROM knowledge.facts WHERE invalidated_at IS NULL ORDER BY id"
    )
    return [r["attribute"] for r in live], await pool.fetchval(
        "SELECT count(*) FROM knowledge.episodes"
    )


@pytest.mark.asyncio
async def test_an_operator_turn_stores_no_fact_or_episode_and_writes_no_workspace_file(
    agent, pool
):
    results = await _turn(agent, pool, "operator", "agentctl")
    for name in KEEPERS:
        assert results[name] == f"Error: {name} is not available here"
    assert results["write"].startswith("Error: Not written — ")
    assert await _memory(pool) == (["city"], 0)
    assert (agent[2] / "MEMORY.md").read_text() == "# Memory\nLong-term memories."


@pytest.mark.asyncio
async def test_a_user_turn_still_stores_forgets_records_and_writes(agent, pool):
    results = await _turn(agent, pool, "user", "testuser")
    assert results["memory_write"].startswith("Stored")
    assert results["record_episode"].startswith("Episode #")
    assert results["write"].startswith("Written")
    assert await _memory(pool) == (["pet"], 1)
    assert (agent[2] / "MEMORY.md").read_text() == "# Memory\nnew\n"


def test_the_tools_that_keep_something_are_offered_to_every_talker_but_the_operator():
    registry = ToolRegistry()
    for spec in [*memory_write.TOOLS, *reminder.TOOLS]:
        registry.register(spec, source="test")
    for talker in sorted(TALKERS):
        offered = {s["name"] for s in registry.get_schemas_for_talker(talker)}
        kept = set(KEEPERS + SCHEDULERS) & offered
        assert kept == (set() if talker == "operator" else set(KEEPERS + SCHEDULERS))
        assert {"list_scheduled", "cancel_scheduled"} <= offered


@pytest.mark.asyncio
@pytest.mark.parametrize("talker", ["operator", "user"])
async def test_a_helper_is_offered_what_its_turn_is_offered(talker, monkeypatch):
    """A helper inherits its turn's talker: on an operator turn it is not
    offered the memory tools either, even with [tools] subagent_deny empty."""
    import tools.agents as agents
    from tools import set_dispatching_talker

    registry = ToolRegistry()
    for spec in [*memory_write.TOOLS, *filesystem.TOOLS]:
        registry.register(spec, source="test")
    provider = MagicMock()
    provider.capabilities = ModelCapabilities(supports_tools=True)
    config = MagicMock()
    config.subagent_max_turns = 5
    config.subagent_timeout = 60.0
    config.loop_guard_repeat_limit = 4
    config.api_retries = 0
    config.api_retry_base_delay = 0.0
    config.user_tz = None
    monkeypatch.setattr(agents, "_config", config)
    monkeypatch.setattr(agents, "_provider", provider)
    monkeypatch.setattr(agents, "_get_provider", None)
    monkeypatch.setattr(agents, "_tool_registry", registry)
    monkeypatch.setattr(agents, "_subagent_deny", set())
    loop = AsyncMock(
        return_value=LLMResponse(
            text="ok", tool_calls=[], stop_reason="end_turn", usage=Usage()
        )
    )
    set_dispatching_talker(talker)
    try:
        with (
            patch("agentic.run_agentic_loop", loop),
            patch.object(agents, "_build_subagent_preamble", return_value="brief"),
        ):
            assert await agents.tool_sessions_spawn("look something up") == "ok"
    finally:
        set_dispatching_talker("")
    given = {t["name"] for t in loop.call_args.kwargs["tools"]}
    assert given >= {"read", "write", "edit"}
    assert (set(KEEPERS) <= given) is (talker != "operator")


def test_the_operator_framing_says_nothing_of_the_session_stays(tmp_workspace: Path):
    builder = ContextBuilder(
        workspace=tmp_workspace,
        stable_files=["SOUL.md"],
        semi_stable_files=[],
        self_writes=tmp_workspace.parent / "self-writes.json",
    )
    framing = builder.build(talker="operator")[-1]["text"]
    assert "nothing of this session stays with you" in framing
    assert "does NOT feed user memory" not in framing
