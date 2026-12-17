"""The agent's background turns read the prompt cache the user's turns wrote: one tool list, one top-level effort.

Anthropic's caching page ("Invalidation hierarchy") and the migration guide
("Choosing an effort level"): the tools come first in a request's prefix and a
new top-level effort starts the cache over on Claude Fable 5.2, so a pass, a
harvest, the smoke and the diary turn, offering no ``send_message`` and running
at ``medium`` against the user's turns' ``low``, would write their whole
prompt again on every first call. Every request of the model lists every
tool and carries the persona's level at top level; a turn that offers fewer
tools removes the rest after its row (``tool_removal``, beta
``mid-conversation-tool-changes-2026-07-01``), and a turn whose level differs
says so in a per-message effort before its row (beta
``mid-conversation-output-config-2026-07-01``). Both are kept on the turn's
row (``turn_withheld``, ``turn_effort``), so every later request renders them
in place.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import anthropic
import httpx
import pytest

import maintain_state
from agentic import LoopConfig, run_agentic_loop
from config import Config
from context import ContextBuilder
from lucyd import PriorityMessageQueue
from messages import Message, mark_turn_opener
from pipeline import MessagePipeline
from providers import CostContext, LLMResponse, ToolCall, Usage
from providers.anthropic import AnthropicProvider
from providers.key_pool import KeyPool, KeyState
from session import SessionManager
from tools import ToolRegistry, ToolSpec

MODEL = "claude-fable-5-2"
EFFORT_BETA = "mid-conversation-output-config-2026-07-01"
TOOLS_BETA = "mid-conversation-tool-changes-2026-07-01"
SEND = "send_message"


def _p(own: str = "medium", request: str = "low") -> AnthropicProvider:
    return AnthropicProvider(
        api_key="k",
        model=MODEL,
        cache_control=True,
        cache_ttl="1h",
        thinking_mode="adaptive",
        thinking_effort=own,
        request_effort=request,
    )


def _bare(item: Any) -> Any:
    if isinstance(item, dict):
        return {k: _bare(v) for k, v in item.items() if k != "cache_control"}
    if isinstance(item, list):
        return [_bare(v) for v in item]
    return item


def _opener(text: str, effort: str, withheld: list[str] | None = None) -> Message:
    row: dict[str, Any] = {
        "role": "user",
        "content": text,
        "turn_note": "",
        "turn_tools": "T",
        "turn_effort": effort,
    }
    if withheld:
        row["turn_withheld"] = withheld
    return row  # type: ignore[return-value]  # a row as the pipeline keeps it


def _agent(n: int, *, text: str = "", call: str = "") -> Message:
    blocks: list[dict[str, Any]] = [
        {"type": "thinking", "thinking": f"step {n}", "signature": f"sig-{n}"}
    ]
    if text:
        blocks.append({"type": "text", "text": text})
    if call:
        blocks.append({"type": "tool_use", "id": call, "name": "read", "input": {}})
    row: dict[str, Any] = {"role": "agent", "model": MODEL, "content_blocks": blocks}
    if text:
        row["text"] = text
    if call:
        row["tool_calls"] = [{"id": call, "name": "read", "arguments": {}}]
    return row  # type: ignore[return-value]  # an agent row


def _results(call: str) -> Message:
    return {
        "role": "tool_result",
        "results": [{"tool_call_id": call, "tool_name": "read", "content": "ok"}],
    }


def _efforts(request: list[dict[str, Any]]) -> list[tuple[int, str]]:
    return [
        (i, m["output_config"]["effort"])
        for i, m in enumerate(request)
        if "output_config" in m
    ]


def _changes(request: list[dict[str, Any]]) -> list[tuple[int, list[tuple[str, str]]]]:
    return [
        (i, [(b["type"], b["tool"]["name"]) for b in m["content"]])
        for i, m in enumerate(request)
        if m["role"] == "system"
        and isinstance(m["content"], list)
        and m["content"]
        and m["content"][0].get("type") in ("tool_removal", "tool_addition")
    ]


class TestTheWire:
    def test_a_background_section_sends_the_user_turns_level_at_top_level_and_its_own_before_its_row(
        self,
    ):
        p = _p("medium", "low")
        rows = [_opener("[ts] the pass", "medium", [SEND])]
        mark_turn_opener(rows)
        request = p.format_messages(rows, cache_scope="loop")
        assert p._build_output_config() == {"effort": "low"}
        assert _efforts(request) == [(0, "medium")]
        assert request[0]["content"] == []
        assert request[1]["role"] == "user"

    def test_a_user_turn_section_sends_no_effort_message(self):
        p = _p("low", "low")
        rows = [_opener("[ts] hello", "low")]
        mark_turn_opener(rows)
        assert _efforts(p.format_messages(rows, cache_scope="conversation")) == []
        assert p._build_output_config() == {"effort": "low"}

    def test_a_withheld_tool_is_removed_last_after_the_turns_note(self):
        rows = [_opener("[ts] the pass", "medium", [SEND])]
        mark_turn_opener(rows)
        request = _p().format_messages(rows)
        assert request[-2].get("clear_at") == "next_user_message"
        assert _changes(request) == [(len(request) - 1, [("tool_removal", SEND)])]

    def test_the_diary_request_begins_with_the_user_turns_last_request(self):
        user = _p("low", "low")
        rows: list[Message] = [
            _opener("[ts] the user's question", "low"),
            _agent(1, call="t1"),
            _results("t1"),
        ]
        mark_turn_opener(rows)
        last = user.format_messages(rows, cache_scope="conversation")
        rows += [
            _agent(2, text="the answer"),
            _opener("[ts] the diary", "medium", [SEND]),
        ]
        mark_turn_opener(rows)
        diary = _p("medium", "low").format_messages(rows, cache_scope="loop")
        assert _bare(diary[: len(last)]) == _bare(last)
        assert [m["role"] for m in diary[len(last) :]] == [
            "assistant",
            "system",  # the diary's level, after the user's last answer
            "user",
            "system",  # the turn's note
            "system",  # send_message removed
        ]
        assert _efforts(diary) == [(len(last) + 1, "medium")]

    def test_a_later_turn_keeps_the_level_and_the_removal_where_they_were_sent(self):
        p = _p("medium", "low")
        rows: list[Message] = [_opener("[ts] pass one", "medium", [SEND])]
        mark_turn_opener(rows)
        first = p.format_messages(rows)
        rows += [_agent(1, text="done"), _opener("[ts] pass two", "medium", [SEND])]
        mark_turn_opener(rows)
        second = p.format_messages(rows)
        assert _bare(second[: len(first)]) == _bare(first)
        assert _efforts(second) == [(0, "medium")]  # still in force: not said again
        assert len(_changes(second)) == 1

    def test_a_later_turn_that_offers_the_tool_again_adds_it_back(self):
        p = _p("low", "low")
        rows: list[Message] = [
            _opener("[ts] an email", "low", [SEND]),
            _agent(1, text="noted"),
            _opener("[ts] the user's message", "low"),
        ]
        mark_turn_opener(rows)
        request = p.format_messages(rows, cache_scope="conversation")
        assert [c for _, c in _changes(request)] == [
            [("tool_removal", SEND)],
            [("tool_addition", SEND)],
        ]
        assert request[-1]["content"][0]["type"] == "tool_addition"

    def test_a_user_turn_after_a_turn_at_another_level_sets_its_level_again(self):
        rows: list[Message] = [
            _opener("[ts] the diary", "medium"),
            _agent(1, text="written"),
            _opener("[ts] the user's message", "low"),
        ]
        mark_turn_opener(rows)
        request = _p("low", "low").format_messages(rows, cache_scope="conversation")
        assert [e for _, e in _efforts(request)] == ["medium", "low"]

    def test_a_request_whose_rows_carry_no_level_starts_with_its_own(self):
        rows: list[Message] = [{"role": "user", "content": "summarize this"}]
        request = _p("medium", "low").format_messages(rows, cache_scope="none")
        assert _efforts(request) == [(0, "medium")]


def _client(answers: list[httpx.Response], seen: list[httpx.Request]) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return answers.pop(0)

    return anthropic.Anthropic(
        api_key="k",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )


_OK = {
    "id": "m",
    "type": "message",
    "role": "assistant",
    "model": MODEL,
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


def _refusal(message: str) -> httpx.Response:
    return httpx.Response(
        400,
        json={
            "type": "error",
            "error": {"type": "invalid_request_error", "message": message},
        },
    )


class TestTheBetasFailLoudly:
    def _send(self, answers: list[httpx.Response]) -> tuple[list[Any], Any]:
        p = _p()
        seen: list[httpx.Request] = []
        p.client = _client(answers, seen)
        rows = [_opener("[ts] the pass", "medium", [SEND])]
        mark_turn_opener(rows)
        tools = [{"name": SEND, "description": "d", "input_schema": {}}]
        raised = None
        try:
            asyncio.run(p.complete([], p.format_messages(rows), tools, max_tokens=0))
        except anthropic.BadRequestError as e:
            raised = e
        return seen, raised

    def test_each_message_asks_for_its_beta_and_the_request_for_the_user_turns_level(
        self,
    ):
        seen, raised = self._send([httpx.Response(200, json=_OK)])
        assert raised is None
        betas = seen[0].headers["anthropic-beta"].split(",")
        assert EFFORT_BETA in betas and TOOLS_BETA in betas
        assert json.loads(seen[0].content)["output_config"] == {"effort": "low"}

    @pytest.mark.parametrize(
        ("message", "beta"),
        [
            ("messages.0.output_config: Extra inputs are not permitted", EFFORT_BETA),
            (f"unknown beta {TOOLS_BETA}", TOOLS_BETA),
            ("messages.3.content.0.tool_removal: unexpected", TOOLS_BETA),
        ],
    )
    def test_a_refused_one_is_raised_at_once_with_one_error_line(
        self, message: str, beta: str, caplog: pytest.LogCaptureFixture
    ):
        seen, raised = self._send([_refusal(message), httpx.Response(200, json=_OK)])
        assert isinstance(raised, anthropic.BadRequestError)
        assert len(seen) == 1
        lines = [r for r in caplog.records if r.levelname == "ERROR"]
        assert len(lines) == 1 and beta in lines[0].getMessage()


def test_a_section_on_the_persona_model_requests_at_the_persona_level(
    minimal_toml_data,
):
    data = minimal_toml_data
    primary = data["models"]["primary"]
    primary.update(model=MODEL, thinking_effort="low")
    data["models"]["fable_medium"] = dict(primary, thinking_effort="medium")
    data["models"]["other"] = dict(primary, model="claude-opus-5-5")
    config = Config(data)
    assert config.request_effort("primary") == "low"
    assert config.request_effort("fable_medium") == "low"
    assert config.request_effort("other") == ""


class _Recording(AnthropicProvider):
    """The agent's provider wire, recording each request instead of sending it."""

    def __init__(self, own: str, request: str) -> None:
        super().__init__(
            api_key="k",
            model=MODEL,
            cache_control=True,
            thinking_mode="adaptive",
            thinking_effort=own,
            request_effort=request,
        )
        self.requests: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
        self.calls: list[ToolCall] = []

    async def complete(
        self,
        system: Any,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        self.requests.append((messages, tools))
        calls, self.calls = self.calls, []
        return LLMResponse(
            text=None if calls else "done",
            tool_calls=calls,
            stop_reason="tool_use" if calls else "end_turn",
            usage=Usage(input_tokens=1, output_tokens=1),
            model=MODEL,
        )


def _registry() -> ToolRegistry:
    async def _read() -> str:
        return "ok"

    async def _send(text: str = "") -> str:
        return "sent"

    registry = ToolRegistry()
    registry.register(
        ToolSpec("read", "Read.", {"type": "object", "properties": {}}, _read),
        source="test",
    )
    registry.register(
        ToolSpec(
            SEND,
            "Send.",
            {"type": "object", "properties": {}},
            _send,
            talkers=frozenset({"agent", "user"}),
        ),
        source="test",
    )
    return registry


@pytest.fixture
def pipeline_of(pool, tmp_path, tmp_workspace, minimal_toml_data, monkeypatch):
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)
    data = minimal_toml_data
    data["agent"]["workspace"] = str(tmp_workspace)
    primary = data["models"]["primary"]
    primary.update(model=MODEL, thinking_effort="low")
    data["models"]["fable_medium"] = dict(primary, thinking_effort="medium")
    data["models"]["routing"] = {"mind": "fable_medium"}
    data["paths"] = {"data_dir": str(tmp_path / "data")}
    config = Config(data)
    providers = {
        "primary": _Recording("low", "low"),
        "fable_medium": _Recording("medium", config.request_effort("fable_medium")),
    }
    sessions = SessionManager(pool)
    pipeline = MessagePipeline(
        config=config,
        get_provider=lambda role: providers[config.model_section(role)],
        cost_context_for=lambda _r, _s, _c: CostContext.none(),
        session_mgr=sessions,
        context_builder=ContextBuilder(
            workspace=tmp_workspace,
            stable_files=config.context_stable,
            semi_stable_files=config.context_semi_stable,
            self_writes=maintain_state.self_writes_path(config.data_dir),
        ),
        tool_registry=_registry(),
        skill_loader=None,
        pool=pool,
        memory_interface=None,
        preprocessors=[],
        queue=PriorityMessageQueue(),
    )
    return pipeline, providers, sessions


class TestATurnOfAnyTalker:
    @pytest.mark.asyncio
    async def test_a_pass_sends_every_tool_and_removes_send_message_after_its_row(
        self, pipeline_of
    ):
        pipeline, providers, sessions = pipeline_of
        session = await sessions.get_or_create("system:maintenance")
        rows = session.messages
        await pipeline.process_message(
            text="the pass",
            sender="maintenance",
            talker="system",
            reply_to="silent",
            session_key="system:maintenance",
            role="maintain",
        )
        (messages, tools), *_ = providers["fable_medium"].requests
        assert [t["name"] for t in tools] == ["read", SEND]
        assert _efforts(messages) == [(0, "medium")]
        assert [c for _, c in _changes(messages)] == [[("tool_removal", SEND)]]
        opener = next(m for m in rows if m["role"] == "user")
        assert opener.get("turn_withheld") == [SEND]
        assert opener.get("turn_effort") == "medium"

    @pytest.mark.asyncio
    async def test_an_agent_turn_sends_the_same_tools_and_removes_nothing(
        self, pipeline_of
    ):
        pipeline, providers, _ = pipeline_of
        await pipeline.process_message(
            text="the pass", sender="maintenance", talker="system", role="maintain"
        )
        await pipeline.process_message(
            text="[Scheduled task] water the plants", sender="self", talker="agent"
        )
        _, pass_tools = providers["fable_medium"].requests[0]
        messages, agent_tools = providers["primary"].requests[0]
        assert json.dumps(agent_tools) == json.dumps(pass_tools)
        assert _changes(messages) == [] and _efforts(messages) == []


@pytest.mark.asyncio
async def test_the_loop_refuses_a_withheld_tool_it_listed():
    provider = _Recording("low", "low")
    provider.calls = [ToolCall(id="c1", name=SEND, arguments={"text": "hi"})]
    messages: list[Message] = [{"role": "user", "content": "the pass"}]
    registry = _registry()
    response = await run_agentic_loop(
        provider=provider,
        system=[],
        messages=messages,
        tools=registry.get_schemas(),
        withheld=frozenset({SEND}),
        tool_executor=registry,
        config=LoopConfig(max_turns=3),
        cost=CostContext.none(),
    )
    assert response.text == "done"
    results = [m for m in messages if m["role"] == "tool_result"]
    assert [r["content"] for m in results for r in m["results"]] == [
        f"Error: {SEND} is not available here"
    ]
    assert [t["name"] for t in provider.requests[0][1]] == ["read", SEND]


class _Key:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, json=_OK)


@pytest.mark.asyncio
async def test_the_smokes_probe_carries_both_betas_on_every_key(tmp_path: Path):
    keys = {"KEY_A": _Key(), "KEY_B": _Key()}
    members: list[tuple[str, Any]] = []
    for env, key in keys.items():
        member = _p("medium", "low")
        member.key_env = env
        member.client = anthropic.Anthropic(
            api_key="k",
            http_client=httpx.Client(transport=httpx.MockTransport(key.handler)),
            max_retries=0,
        )
        members.append((env, member))
    state = KeyState(tmp_path / "key-pool.json")
    for env in keys:
        state.load_signed(env, env)
    probed = await KeyPool("fable_medium", members, state).probe(every=True)
    assert [env for env, _ in probed] == ["KEY_A", "KEY_B"]
    for key in keys.values():
        (request,) = key.requests
        betas = request.headers["anthropic-beta"].split(",")
        assert EFFORT_BETA in betas and TOOLS_BETA in betas
        body = json.loads(request.content)
        assert [t["name"] for t in body["tools"]] == ["probe"]
        assert _efforts(body["messages"]) == [(0, "medium")]
        # its first turn removes the tool and its second adds it back, the
        # re-add a user turn sends after a sink-less turn kept in the user's session
        assert [c for _, c in _changes(body["messages"])] == [
            [("tool_removal", "probe")],
            [("tool_addition", "probe")],
        ]


@pytest.mark.asyncio
async def test_the_smokes_probe_builds_every_section_a_role_runs_on(
    tmp_path, minimal_toml_data, monkeypatch
):
    from lucyd import LucydDaemon

    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)
    data = minimal_toml_data
    data["models"]["fable_medium"] = dict(data["models"]["primary"])
    data["models"]["routing"] = {"mind": "fable_medium"}
    data["paths"] = {"data_dir": str(tmp_path / "data")}
    daemon = LucydDaemon(Config(data))
    built: list[str] = []
    daemon._providers = {"primary": _p("low", "low")}

    def _create(section: str) -> Any:
        built.append(section)
        return _p("medium", "low")

    daemon._create_provider_for = _create  # type: ignore[method-assign]  # no key to build with
    assert await daemon._probe_key_pools(every=True) == []  # no pool among them
    assert built == ["fable_medium"]
