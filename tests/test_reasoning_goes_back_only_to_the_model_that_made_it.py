"""A row's reasoning is replayed only to the model that made it.

Two models now share a session (the user's turns on the persona model, the diary on
another; a switch of the speaking model). Each agent row carries ``model``,
the configured model of the provider that wrote it (``LLMResponse.
to_internal_message``). The Anthropic wire sends a row's signed
``thinking_block`` and the Responses wire its ``output_items`` only when that
model is the one being called; any other row (another model, another provider,
a row written before rows carried ``model``) is rebuilt from its text and tool
calls, as rows of another provider always were. Before, both wires replayed
every row's artifact whatever model wrote it.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from agentic import LoopConfig, run_agentic_loop
from messages import mark_turn_opener
from providers import LLMResponse, ModelCapabilities, ToolCall, Usage
from providers.openai_responses import OpenAIResponsesProvider
from providers.smoke_local import SmokeLocalProvider
from tools import ToolRegistry, ToolSpec

_SIGNED = {"type": "thinking", "thinking": "plan it", "signature": "sig-1"}
_REASONING = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [],
    "encrypted_content": "gAAAA-sealed-1",
}
_COMMENTARY = {
    "type": "message",
    "id": "msg_1",
    "role": "assistant",
    "status": "completed",
    "phase": "commentary",
    "content": [{"type": "output_text", "text": "Looking.", "annotations": []}],
}
_CALL_ITEM = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_1",
    "name": "echo",
    "arguments": '{"text": "hi"}',
    "status": "completed",
}
_CALL = {"id": "call_1", "name": "echo", "arguments": {"text": "hi"}}
_RESULT = {
    "role": "tool_result",
    "results": [{"tool_call_id": "call_1", "tool_name": "echo", "content": "ok"}],
}


def _anthropic(model: str) -> Any:
    pytest.importorskip("anthropic")
    from providers.anthropic import AnthropicProvider

    return AnthropicProvider(api_key="k", model=model)


def _anthropic_rows(written_by: str | None) -> list[Any]:
    agent: dict[str, Any] = {
        "role": "agent",
        "text": "Looking.",
        "thinking": "plan it",
        "content_blocks": [
            dict(_SIGNED),
            {"type": "text", "text": "Looking."},
            {
                "type": "tool_use",
                "id": "call_1",
                "name": "echo",
                "input": {"text": "hi"},
            },
        ],
        "tool_calls": [dict(_CALL)],
    }
    if written_by is not None:
        agent["model"] = written_by
    rows: list[Any] = [{"role": "user", "content": "check it"}]
    mark_turn_opener(rows)
    return [*rows, agent, _RESULT]


def _responses_rows(written_by: str | None) -> list[Any]:
    agent: dict[str, Any] = {
        "role": "agent",
        "text": "Looking.",
        "tool_calls": [dict(_CALL)],
        "output_items": [_REASONING, _COMMENTARY, _CALL_ITEM],
    }
    if written_by is not None:
        agent["model"] = written_by
    return [{"role": "user", "content": "check it"}, agent, _RESULT]


class TestTheAnthropicWire:
    def test_the_model_that_signed_a_block_gets_it_back(self):
        out = _anthropic("claude-a").format_messages(_anthropic_rows("claude-a"))
        assert out[1]["content"][0] == _SIGNED

    @pytest.mark.parametrize("written_by", ["claude-b", None])
    def test_another_model_gets_the_row_without_its_thinking(self, written_by):
        out = _anthropic("claude-a").format_messages(_anthropic_rows(written_by))
        assert [b["type"] for b in out[1]["content"]] == ["text", "tool_use"]
        assert "sig-1" not in json.dumps(out)
        # The call and its result still pair.
        assert out[1]["content"][1]["id"] == out[2]["content"][0]["tool_use_id"]


class TestTheResponsesWire:
    def test_the_model_that_made_the_items_gets_them_back_verbatim(self):
        p = OpenAIResponsesProvider(api_key="k", model="gpt-a")
        items = p.format_messages(_responses_rows("gpt-a"))
        assert items[1:4] == [_REASONING, _COMMENTARY, _CALL_ITEM]

    @pytest.mark.parametrize("written_by", ["gpt-b", None])
    def test_another_model_gets_the_row_rebuilt_without_reasoning(self, written_by):
        p = OpenAIResponsesProvider(api_key="k", model="gpt-a")
        items = p.format_messages(_responses_rows(written_by))
        assert items[1:3] == [
            {"role": "assistant", "content": "Looking."},
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "echo",
                "arguments": '{"text": "hi"}',
            },
        ]
        assert "reasoning" not in json.dumps(items)
        assert items[3]["type"] == "function_call_output"
        assert items[3]["call_id"] == "call_1"


class _OneCall(SmokeLocalProvider):
    """Answers with one tool call, then with text: a two-call tool loop."""

    def __init__(self, model: str) -> None:
        super().__init__(
            model=model, capabilities=ModelCapabilities(), provider_name="smoke-local"
        )
        self.calls = 0

    async def complete(self, system: Any, messages: Any, tools: Any, **kw: Any) -> Any:
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                text=None,
                tool_calls=[ToolCall(id="c1", name="echo", arguments={"text": "x"})],
                stop_reason="tool_use",
                usage=Usage(input_tokens=1, output_tokens=1),
                model="served-snapshot-2026",
            )
        return LLMResponse(
            text="done",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(input_tokens=1, output_tokens=1),
            model="served-snapshot-2026",
        )


class TestTheLoopStampsItsRows:
    @pytest.mark.asyncio
    async def test_every_agent_row_carries_the_configured_model(self):
        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                name="echo",
                description="echo",
                input_schema={"type": "object", "properties": {}},
                function=lambda text="": text,
            ),
            source="test",
        )
        messages: list[Any] = [{"role": "user", "content": "go"}]
        await run_agentic_loop(
            _OneCall("configured-model"),
            "persona",
            messages,
            registry.get_schemas(),
            registry,
            config=LoopConfig(api_retries=0),
        )
        agents = [m for m in messages if m["role"] == "agent"]
        # The configured name, which each wire compares with its own, never
        # the snapshot the API says served the call.
        assert [m.get("model") for m in agents] == ["configured-model"] * 2
