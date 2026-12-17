"""A sub-agent's tool calls and results are stored in the session that spawned it.

The nested loop under ``sessions_spawn`` keeps its rows in a list local to
``tools.agents.tool_sessions_spawn``: without this record, what a helper
opened, ran and read reaches no table, so a review sees only the brief the
agent wrote and the answer it got back. Each spawn now leaves one
``subagent`` event in the spawning session, under that turn's trace, naming the
spawn's tool call, with the helper's rows stored as the turn's own are (agent
rows whole, each tool result cut at ``AUDIT_TRUNCATION_LIMIT``).

Real pool, real ``SessionManager`` and ``Session``, the real agentic loop as
the parent turn; only the provider is scripted.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

import tools.agents as agents
from agentic import LoopConfig, run_agentic_loop
from providers import CostContext, LLMResponse, ModelCapabilities, ToolCall, Usage
from session import AUDIT_TRUNCATION_LIMIT, SessionManager
from tools import ToolRegistry, ToolSpec, set_dispatching_session

_LONG = "x" * (AUDIT_TRUNCATION_LIMIT + 300)


def _end_turn(text: str) -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=[],
        stop_reason="end_turn",
        usage=Usage(input_tokens=10, output_tokens=5),
    )


def _tool_use(call_id: str, name: str, args: dict[str, Any]) -> LLMResponse:
    return LLMResponse(
        text=None,
        tool_calls=[ToolCall(id=call_id, name=name, arguments=args)],
        stop_reason="tool_use",
        usage=Usage(input_tokens=10, output_tokens=5),
    )


class _Scripted:
    """One script for the parent and its sub-agent: their calls are sequential."""

    provider_name = "test"
    model = "test-model"

    def __init__(self, script: list[LLMResponse | BaseException]) -> None:
        self._script = list(script)

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(supports_tools=True, max_context_tokens=200_000)

    def format_tools(
        self, tools: list[dict[str, Any]], withheld: frozenset[str] = frozenset()
    ) -> list[dict[str, Any]]:
        return tools

    def format_system(
        self, blocks: list[dict[str, str]], **_: object
    ) -> list[dict[str, str]]:
        return blocks

    def format_messages(self, messages: list[Any], **_: object) -> list[Any]:
        return messages

    async def complete(
        self,
        system: object,
        messages: list[Any],
        tools: list[dict[str, Any]],
        **_: object,
    ) -> LLMResponse:
        step = self._script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


class _SpawnConfig:
    """The config surface tools.agents reads at spawn time."""

    subagent_max_turns = 10
    subagent_timeout = 600.0
    api_retries = 0
    api_retry_base_delay = 0.0
    loop_guard_repeat_limit = 0
    user_tz = None


@pytest.fixture
def spawn_registry() -> ToolRegistry:
    registry = ToolRegistry()

    def probe(query: str = "") -> str:
        return f"probe saw {query}: {_LONG}"

    registry.register(
        ToolSpec(
            name="probe",
            description="reads a source",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
            function=probe,
        ),
        source="test",
    )
    registry.register(
        ToolSpec(
            name="sessions_spawn",
            description="spawns a helper",
            input_schema={
                "type": "object",
                "properties": {"prompt": {"type": "string"}},
            },
            function=agents.tool_sessions_spawn,
        ),
        source="test",
    )
    return registry


@pytest.fixture
def wired(
    spawn_registry: ToolRegistry, pool: Any, monkeypatch: pytest.MonkeyPatch
) -> SessionManager:
    mgr = SessionManager(pool)
    for name, value in (
        ("_config", _SpawnConfig()),
        ("_get_provider", None),
        ("_tool_registry", spawn_registry),
        ("_cost_context_for", None),
        ("_subagent_deny", {"sessions_spawn"}),
        ("_default_max_turns", 10),
        ("_default_timeout", 600.0),
        ("_provider", None),
    ):
        monkeypatch.setattr(agents, name, value)
    monkeypatch.setattr(agents, "_session_manager", mgr, raising=False)
    return mgr


async def _parent_turn(
    mgr: SessionManager,
    registry: ToolRegistry,
    script: list[LLMResponse | BaseException],
) -> tuple[str, LLMResponse]:
    """Run the parent turn through the real loop; return its session id and response."""
    session = await mgr.get_or_create("user:nicolas")
    session.trace_id = "trace-parent-1"
    provider = _Scripted(script)
    agents._provider = provider  # type: ignore[assignment]  # restored by the fixture's monkeypatch
    set_dispatching_session(session.id)
    messages: list[Any] = [{"role": "user", "content": "check this for me"}]
    response = await run_agentic_loop(
        provider=provider,  # type: ignore[arg-type]
        system=[],
        messages=messages,
        tools=registry.get_schemas(),
        tool_executor=registry,
        config=LoopConfig(max_turns=5, api_retries=0),
        cost=CostContext(
            metering=None, session_id=session.id, model_name="", cost_rates=[]
        ),
    )
    return session.id, response


async def _records(
    pool: Any, session_id: str
) -> list[tuple[dict[str, Any], str | None]]:
    rows = await pool.fetch(
        "SELECT payload, trace_id FROM sessions.events "
        "WHERE session_id = $1 AND event_type = 'subagent' ORDER BY id",
        session_id,
    )
    return [(json.loads(r["payload"]), r["trace_id"]) for r in rows]


async def test_a_spawn_stores_the_helpers_tool_calls_and_results_in_the_spawning_session(
    wired: SessionManager, spawn_registry: ToolRegistry, pool: Any
) -> None:
    session_id, response = await _parent_turn(
        wired,
        spawn_registry,
        [
            _tool_use(
                "toolu_spawn_1", "sessions_spawn", {"prompt": "find the primary source"}
            ),
            _tool_use("toolu_probe_1", "probe", {"query": "the law text"}),
            _end_turn("helper: the source says yes"),
            _end_turn("done"),
        ],
    )

    assert response.text == "done"
    records = await _records(pool, session_id)
    assert len(records) == 1
    payload, trace_id = records[0]
    assert trace_id == "trace-parent-1"
    assert payload["call_id"] == "toolu_spawn_1"
    assert payload["outcome"] == "ok"
    agent_rows = [r for r in payload["rows"] if r["role"] == "agent"]
    result_rows = [r for r in payload["rows"] if r["role"] == "tool_result"]
    assert [tc["name"] for r in agent_rows for tc in r.get("tool_calls", [])] == [
        "probe"
    ]
    assert agent_rows[0]["tool_calls"][0]["arguments"] == {"query": "the law text"}
    assert agent_rows[-1]["text"] == "helper: the source says yes"
    (result,) = [res for r in result_rows for res in r["results"]]
    assert result["tool_use_id"] == "toolu_probe_1"
    assert result["tool_name"] == "probe"
    assert result["content"].startswith("probe saw the law text: ")
    assert len(result["content"]) == AUDIT_TRUNCATION_LIMIT


async def test_the_record_carries_no_top_level_message_fields(
    wired: SessionManager, spawn_registry: ToolRegistry, pool: Any
) -> None:
    """Readers of the agent's own rows filter on payload role and tool_calls: a helper's row never matches."""
    session_id, _ = await _parent_turn(
        wired,
        spawn_registry,
        [
            _tool_use("toolu_spawn_2", "sessions_spawn", {"prompt": "look"}),
            _end_turn("helper answer"),
            _end_turn("done"),
        ],
    )

    ((payload, _),) = await _records(pool, session_id)
    assert set(payload) == {
        "type",
        "call_id",
        "outcome",
        "rows",
        "timestamp",
        "trace_id",
    }
    agent_events = await pool.fetchval(
        "SELECT count(*) FROM sessions.events WHERE session_id = $1 AND payload->>'role' = 'agent'",
        session_id,
    )
    # The parent loop's own rows are persisted by the pipeline, which this test does not run:
    # an agent-role event here could only be a helper's row.
    assert agent_events == 0


async def test_a_failed_spawn_still_records_what_ran(
    wired: SessionManager, spawn_registry: ToolRegistry, pool: Any
) -> None:
    session_id, response = await _parent_turn(
        wired,
        spawn_registry,
        [
            _tool_use("toolu_spawn_3", "sessions_spawn", {"prompt": "dig"}),
            _tool_use("toolu_probe_3", "probe", {"query": "first"}),
            RuntimeError("provider fell over"),
            _end_turn("done"),
        ],
    )

    assert response.text == "done"
    ((payload, trace_id),) = await _records(pool, session_id)
    assert payload["call_id"] == "toolu_spawn_3"
    assert payload["outcome"] == "error"
    assert trace_id == "trace-parent-1"
    names = [
        tc["name"]
        for r in payload["rows"]
        if r["role"] == "agent"
        for tc in r.get("tool_calls", [])
    ]
    assert names == ["probe"]
