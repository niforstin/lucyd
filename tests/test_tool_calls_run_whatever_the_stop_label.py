"""A response's tool calls always get their results, whatever its stop label says.

The stop label is the provider's mapping, not the model's choice: each
provider maps a stop reason it does not know to ``end_turn`` (Anthropic's
``stop_sequence``, ``pause_turn`` and ``model_context_window_exceeded``; an
OpenAI-compatible ``finish_reason`` of ``stop`` or anything unmapped). The
loop used to end the turn on such a response and keep its tool-call row with
no result after it: the session then failed ``_validate_turn_structure`` on
every load and every later request carried a tool call without its result,
which a provider refuses.
"""

import logging
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agentic import LoopConfig, run_agentic_loop
from pipeline import _MonitorWriter
from providers import LLMResponse, ToolCall, Usage
from providers.openai import OpenAIProvider
from session import _validate_turn_structure
from tools import ToolRegistry, ToolSpec

_LOOP_CONFIG = LoopConfig(timeout=600.0, api_retries=0, max_turns=5)


class _Scripted:
    """A provider that answers each call with the next scripted response."""

    model = "test-model"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def format_tools(self, tools, withheld=frozenset()):
        return tools

    def format_messages(self, messages, **_kwargs):
        return messages

    async def complete(self, system, messages, tools, **kwargs):
        self.calls += 1
        return self._responses.pop(0)


def _registry(ran: list[str]) -> ToolRegistry:
    def echo(text: str = "") -> str:
        ran.append(text)
        return f"echo:{text}"

    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="echo",
            description="echo tool",
            input_schema={"type": "object"},
            function=echo,
        ),
        source="test",
    )
    return reg


def _reply(text: str) -> LLMResponse:
    return LLMResponse(text=text, tool_calls=[], stop_reason="end_turn", usage=Usage())


def _assert_whole(messages, caplog) -> None:
    with caplog.at_level(logging.ERROR, logger="session"):
        _validate_turn_structure(messages)
    assert "Session corruption" not in caplog.text


class TestTheLoopRunsEveryToolCall:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("label", ["end_turn", "tool_use", "max_tokens"])
    async def test_a_tool_call_runs_and_the_loop_goes_on_whatever_its_label(
        self, label, caplog
    ):
        call = LLMResponse(
            text="Let me look.",
            tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "x"})],
            stop_reason=label,
            usage=Usage(),
        )
        provider = _Scripted([call, _reply("Done")])
        ran: list[str] = []
        reg = _registry(ran)
        messages = [{"role": "user", "content": "go"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=_LOOP_CONFIG,
        )

        assert ran == ["x"]
        assert provider.calls == 2
        assert resp.text == "Done"
        assert [m["role"] for m in messages if not m.get("synthetic")] == [
            "user",
            "agent",
            "tool_result",
            "agent",
        ]
        assert messages[2]["results"][0]["tool_call_id"] == "tc-1"
        _assert_whole(messages, caplog)

    @pytest.mark.asyncio
    async def test_a_session_never_ends_on_a_tool_call_without_its_result(self, caplog):
        """The last turn a loop has may carry a call too: it still runs."""
        call = LLMResponse(
            text=None,
            tool_calls=[ToolCall(id="tc-9", name="echo", arguments={"text": "y"})],
            stop_reason="end_turn",
            usage=Usage(),
        )
        ran: list[str] = []
        reg = _registry(ran)
        messages = [{"role": "user", "content": "go"}]

        await run_agentic_loop(
            provider=_Scripted([call]),
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=1),
        )

        assert ran == ["y"]
        assert messages[-1]["role"] == "tool_result"
        _assert_whole(messages, caplog)


class TestAnOpenAICompatibleStop:
    """Through the OpenAI provider's own parse: a tool call under ``finish_reason`` ``stop``."""

    @staticmethod
    def _completion(*, content, tool_calls, finish_reason):
        choice = MagicMock()
        choice.message.content = content
        choice.message.tool_calls = tool_calls
        choice.finish_reason = finish_reason
        resp = MagicMock()
        resp.model = "test-model"
        resp.choices = [choice]
        resp.usage = SimpleNamespace(
            prompt_tokens=50, completion_tokens=30, prompt_tokens_details=None
        )
        return resp

    @pytest.mark.asyncio
    async def test_its_tool_call_runs_and_its_result_follows_it(self, caplog):
        pytest.importorskip("openai")
        provider = OpenAIProvider(api_key="test-key", model="test-model")
        tc = MagicMock()
        tc.id = "call-1"
        tc.function.name = "echo"
        tc.function.arguments = '{"text": "z"}'
        answers = [
            self._completion(content=None, tool_calls=[tc], finish_reason="stop"),
            self._completion(content="Done", tool_calls=None, finish_reason="stop"),
        ]
        ran: list[str] = []
        reg = _registry(ran)
        messages = [{"role": "user", "content": "go"}]

        with patch.object(
            provider.client.chat.completions, "create", side_effect=answers
        ):
            resp = await run_agentic_loop(
                provider=provider,
                system=provider.format_system([]),
                messages=messages,
                tools=reg.get_schemas(),
                tool_executor=reg,
                config=_LOOP_CONFIG,
            )

        assert ran == ["z"]
        assert resp.text == "Done"
        assert [m["role"] for m in messages] == [
            "user",
            "agent",
            "tool_result",
            "agent",
        ]
        _assert_whole(messages, caplog)


class TestTheMonitorShowsTheCallsInFlight:
    def test_a_response_with_tool_calls_is_tools_in_flight_whatever_its_label(self):
        state: dict[str, object] = {}
        monitor = _MonitorWriter(state, "user", "s-1", "t-1", "m")
        monitor._turn_started_at = time.time()

        monitor.on_response(
            LLMResponse(
                text=None,
                tool_calls=[ToolCall(id="tc-1", name="echo", arguments={})],
                stop_reason="end_turn",
                usage=Usage(),
            )
        )

        assert state["state"] == "tools"
        assert state["tools_in_flight"] == ["echo"]
