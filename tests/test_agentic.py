"""Tests for agentic.py — run_agentic_loop, the tool-call log line.

Uses a MockProvider that returns pre-configured LLMResponse sequences.
No real API calls.
"""

import datetime as _dt
import logging
from dataclasses import dataclass, replace

import pytest

from agentic import (
    LoopConfig,
    run_single_shot,
    is_transient_error,
    run_agentic_loop,
)
from providers import (
    CostContext,
    LLMResponse,
    ModelCapabilities,
    ModelRefusal,
    ToolCall,
    Usage,
)
from providers.anthropic import AnthropicProvider
from providers.openai import OpenAIProvider
from session import Session, _validate_turn_structure
from tools import ToolRegistry, ToolSpec

# Default LoopConfig for tests (provided by config in production)
_LOOP_CONFIG = LoopConfig(
    timeout=600.0,
    api_retries=2,
    api_retry_base_delay=2.0,
)

_TEST_COST = CostContext(
    metering=None,
    session_id="test-sess",
    model_name="opus",
    cost_rates=[5.0, 25.0, 0.5],
)

# ─── Helpers ─────────────────────────────────────────────────────


@dataclass
class MockUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


class MockProvider:
    """Returns pre-configured LLMResponse objects in sequence."""

    model = "test-model"

    def __init__(
        self, responses: list[LLMResponse], caps: ModelCapabilities | None = None
    ):
        self._responses = list(responses)
        self._call_count = 0
        self._capabilities = caps or ModelCapabilities()

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def format_tools(self, tools, withheld=frozenset()):
        return tools

    def format_system(self, blocks, **_kwargs):
        return blocks

    def format_messages(self, messages, **_kwargs):
        return messages

    async def complete(self, system, messages, tools, **kwargs):
        idx = min(self._call_count, len(self._responses) - 1)
        self._call_count += 1
        return self._responses[idx]


def _persisted(messages):
    """The rows as session.save_state writes them: transient ``_`` keys
    (``_turn_opener``, ``_created_at``, ``_image_blocks``) stripped."""
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]


def _end_turn_response(text="Done", input_tokens=100, output_tokens=50):
    return LLMResponse(
        text=text,
        tool_calls=[],
        stop_reason="end_turn",
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def _tool_use_response(tool_name="echo", arguments=None):
    return LLMResponse(
        text=None,
        tool_calls=[
            ToolCall(id="tc-1", name=tool_name, arguments=arguments or {"text": "hi"})
        ],
        stop_reason="tool_use",
        usage=Usage(input_tokens=100, output_tokens=50),
    )


def _make_registry():
    reg = ToolRegistry()

    def echo(text: str = "") -> str:
        return f"echo:{text}"

    async def async_echo(text: str = "") -> str:
        return f"async:{text}"

    reg.register(
        ToolSpec(
            name="echo",
            description="echo tool",
            input_schema={"type": "object"},
            function=echo,
        ),
        source="test",
    )
    reg.register(
        ToolSpec(
            name="async_echo",
            description="async echo",
            input_schema={"type": "object"},
            function=async_echo,
        ),
        source="test",
    )
    return reg


class TestToolCallLogLine:
    """The per-call log line names the tool, its argument keys and their sizes, never a value.

    The log kept every call's arguments: memory_write's entity and value,
    exec and web_search texts.
    """

    @pytest.mark.asyncio
    async def test_the_tool_call_line_shows_keys_and_sizes_never_the_values(
        self, caplog
    ):
        provider = MockProvider(
            [
                _tool_use_response("echo", {"text": "Alice prefers oat milk"}),
                _end_turn_response("ok"),
            ]
        )
        reg = _make_registry()

        with caplog.at_level(logging.DEBUG):
            await run_agentic_loop(
                provider=provider,
                system=[],
                messages=[{"role": "user", "content": "go"}],
                tools=reg.get_schemas(),
                tool_executor=reg,
                config=replace(_LOOP_CONFIG, max_turns=3),
            )

        assert "Tool call: echo(text=<22 chars>)" in caplog.text
        assert "Alice" not in caplog.text
        assert "oat milk" not in caplog.text

    @pytest.mark.asyncio
    async def test_a_value_that_is_not_text_is_sized_as_json(self, caplog):
        def forget(ids: list[int], why: str = "") -> str:
            return f"forgot {len(ids)}"

        provider = MockProvider(
            [
                _tool_use_response("forget", {"ids": [10051, 10052], "why": ""}),
                _end_turn_response("ok"),
            ]
        )
        reg = ToolRegistry()
        reg.register(
            ToolSpec(
                name="forget",
                description="forget",
                input_schema={"type": "object"},
                function=forget,
            ),
            source="test",
        )

        with caplog.at_level(logging.INFO, logger="agentic"):
            await run_agentic_loop(
                provider=provider,
                system=[],
                messages=[{"role": "user", "content": "go"}],
                tools=reg.get_schemas(),
                tool_executor=reg,
                config=replace(_LOOP_CONFIG, max_turns=3),
            )

        assert "Tool call: forget(ids=<14 chars>, why=<0 chars>)" in caplog.text
        assert "10051" not in caplog.text


# ─── Agentic Loop ────────────────────────────────────────────────


class TestAgenticLoop:
    @pytest.mark.asyncio
    async def test_single_turn_end_turn(self):
        provider = MockProvider([_end_turn_response("Hello")])
        reg = _make_registry()
        messages = [{"role": "user", "content": "Hi"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=[],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        assert resp.text == "Hello"
        assert resp.stop_reason == "end_turn"

    @pytest.mark.asyncio
    async def test_tool_use_then_end_turn(self):
        provider = MockProvider(
            [
                _tool_use_response("echo", {"text": "ping"}),
                _end_turn_response("Pong"),
            ]
        )
        reg = _make_registry()
        messages = [{"role": "user", "content": "ping me"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        assert resp.text == "Pong"
        # Messages should have been mutated in-place:
        # user + assistant(tool_use) + tool_result + assistant(end_turn)
        assert len(messages) == 4

    @pytest.mark.asyncio
    async def test_max_turns_stops_loop(self):
        # Provider always returns tool_use — loop must stop at max_turns
        provider = MockProvider([_tool_use_response()] * 10)
        reg = _make_registry()
        messages = [{"role": "user", "content": "go"}]

        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=2),
        )
        # Should have stopped after 2 turns
        assert provider._call_count == 2

    @pytest.mark.asyncio
    async def test_tool_exception_returns_error_string(self):
        def explode(**kwargs):
            raise RuntimeError("kaboom")

        reg = ToolRegistry()
        reg.register(
            ToolSpec(
                name="bomb",
                description="explodes",
                input_schema={"type": "object"},
                function=explode,
            ),
            source="test",
        )

        provider = MockProvider(
            [
                _tool_use_response("bomb", {}),
                _end_turn_response("recovered"),
            ]
        )
        messages = [{"role": "user", "content": "boom"}]

        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        # The tool error should be in the tool_result message
        tool_results = [m for m in messages if m.get("role") == "tool_result"]
        assert len(tool_results) >= 1
        assert "Error:" in tool_results[0]["results"][0]["content"]

    @pytest.mark.asyncio
    async def test_cost_recorded_in_db(self, cost_db):
        provider = MockProvider([_end_turn_response()])
        reg = _make_registry()
        messages = [{"role": "user", "content": "hi"}]

        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=[],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=1),
            cost=replace(_TEST_COST, metering=cost_db),
        )

        rows = await cost_db.query("SELECT COUNT(*) AS cnt FROM metering.costs")
        count = rows[0]["cnt"]
        assert count >= 1

    @pytest.mark.asyncio
    async def test_max_cost_circuit_breaker(self, cost_db):
        # High token counts to trigger cost limit quickly
        resp1 = LLMResponse(
            text=None,
            tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "x"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=10_000_000, output_tokens=1_000_000),
        )
        resp2 = _end_turn_response()
        provider = MockProvider([resp1, resp2])
        reg = _make_registry()
        messages = [{"role": "user", "content": "expensive"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5, max_cost=0.01),
            cost=replace(_TEST_COST, metering=cost_db, session_id="cost-test"),
        )
        assert resp.cost_limited is True

    @pytest.mark.asyncio
    async def test_intermediate_text_dropped_when_final_has_text(self):
        """When the final turn has text, intermediate text alongside tool
        calls is dropped — it's thinking out loud, not a deliberate message."""
        resp_with_both = LLMResponse(
            text="Thinking out loud",
            tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "x"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=100, output_tokens=50),
        )
        provider = MockProvider([resp_with_both, _end_turn_response("Final")])
        reg = _make_registry()
        messages = [{"role": "user", "content": "go"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        assert resp.text == "Final"

    @pytest.mark.asyncio
    async def test_intermediate_text_surfaced_on_empty_end(self):
        """When the final turn is empty, intermediate text alongside tool
        calls is surfaced as the response so the user isn't left with
        silence."""
        turn1 = LLMResponse(
            text="First thought",
            tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "a"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=100, output_tokens=50),
        )
        turn2 = LLMResponse(
            text="Second thought",
            tool_calls=[ToolCall(id="tc-2", name="echo", arguments={"text": "b"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=100, output_tokens=50),
        )
        turn3 = _end_turn_response("")  # empty end_turn

        provider = MockProvider([turn1, turn2, turn3])
        reg = _make_registry()
        messages = [{"role": "user", "content": "check these docs"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=10),
        )
        assert resp.text == "First thought\n\nSecond thought"

    @pytest.mark.asyncio
    async def test_messages_mutated_in_place(self):
        provider = MockProvider([_end_turn_response("Done")])
        reg = _make_registry()
        messages = [{"role": "user", "content": "hi"}]
        original_id = id(messages)

        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=[],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=1),
        )
        # Same list object, but with new messages appended
        assert id(messages) == original_id
        assert len(messages) == 2  # user + assistant


# ─── Phase 3: Behavioral Survivors ──────────────────────────────


class TestCostAccumulation:
    """Mutant #53: accumulated_cost += turn_cost → = turn_cost"""

    @pytest.mark.asyncio
    async def test_cost_accumulates_across_turns(self, cost_db):
        """Cost must ACCUMULATE (+=) not reset (=) across turns."""
        # Two tool-use turns, each with known token counts
        turn1 = LLMResponse(
            text=None,
            tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "a"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=1_000_000, output_tokens=100_000),
        )
        turn2 = LLMResponse(
            text=None,
            tool_calls=[ToolCall(id="tc-2", name="echo", arguments={"text": "b"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=1_000_000, output_tokens=100_000),
        )
        # End turn — cost should already be $10 total
        end = _end_turn_response("Done", input_tokens=100, output_tokens=50)

        provider = MockProvider([turn1, turn2, end])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        # max_cost = $8 — with accumulation, this triggers after turn 2
        # turn1: 1M * 5.0/1M + 100K * 25.0/1M = 5.0 + 2.5 = 7.5
        # turn2: another 7.5, total = 15.0 → exceeds $8
        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=10, max_cost=8.0),
            cost=replace(_TEST_COST, metering=cost_db, session_id="accum-test"),
        )
        assert resp.cost_limited is True


class TestMaxCostZeroUnlimited:
    """Mutant #55/#56: max_cost=0 should mean unlimited."""

    @pytest.mark.asyncio
    async def test_max_cost_zero_means_unlimited(self, cost_db):
        """max_cost=0 must NOT trigger the cost limit."""
        turn1 = LLMResponse(
            text=None,
            tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "a"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=10_000_000, output_tokens=1_000_000),
        )
        end = _end_turn_response("Done normally")

        provider = MockProvider([turn1, end])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=10, max_cost=0.0),
            cost=replace(_TEST_COST, metering=cost_db, session_id="zero-cost-test"),
        )
        assert resp.text == "Done normally"
        assert "Cost limit" not in (resp.text or "")


class TestCostLimitPreservesText:
    """Cost limit preserves agent text without appending framework noise."""

    @pytest.mark.asyncio
    async def test_cost_limit_preserves_agent_text(self, cost_db):
        """Cost limit keeps agent text intact and sets cost_limited flag."""
        resp1 = LLMResponse(
            text="Here is your answer",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(input_tokens=10_000_000, output_tokens=1_000_000),
        )
        provider = MockProvider([resp1])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=[],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=1, max_cost=0.01),
            cost=replace(_TEST_COST, metering=cost_db, session_id="append-test"),
        )
        assert resp.text == "Here is your answer"
        assert resp.cost_limited is True


class TestLoopTermination:
    """Mutant #90: stop_reason != 'tool_use' or not tool_calls → and"""

    @pytest.mark.asyncio
    async def test_end_turn_exits_loop(self):
        """stop_reason='end_turn' exits loop even if something weird happened."""
        provider = MockProvider([_end_turn_response("Done")])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=[],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        assert resp.text == "Done"
        assert provider._call_count == 1

    @pytest.mark.asyncio
    async def test_tool_use_continues_loop(self):
        """stop_reason='tool_use' with tool_calls continues loop."""
        provider = MockProvider(
            [
                _tool_use_response("echo", {"text": "hi"}),
                _end_turn_response("Done"),
            ]
        )
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        assert resp.text == "Done"
        assert provider._call_count == 2


class TestToolResultDictKeys:
    """Mutant #115: tool_call_id key name."""

    @pytest.mark.asyncio
    async def test_tool_result_has_correct_keys(self):
        """Tool result dict must have 'tool_call_id' and 'content' keys."""
        provider = MockProvider(
            [
                _tool_use_response("echo", {"text": "x"}),
                _end_turn_response("Done"),
            ]
        )
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        # Find tool_result in messages
        tool_results = [m for m in messages if m.get("role") == "tool_result"]
        assert len(tool_results) >= 1
        result = tool_results[0]["results"][0]
        assert "tool_call_id" in result
        assert "content" in result
        assert result["tool_call_id"] == "tc-1"


class TestReturnExceptions:
    """Mutant #125: return_exceptions=True → False"""

    @pytest.mark.asyncio
    async def test_parallel_tool_error_collected_not_raised(self):
        """Tool exception is collected as error string, not re-raised."""

        def explode(**kwargs):
            raise RuntimeError("kaboom")

        def ok(**kwargs):
            return "ok-result"

        reg = ToolRegistry()
        reg.register(
            ToolSpec(
                name="bomb",
                description="explodes",
                input_schema={"type": "object", "properties": {}},
                function=explode,
            ),
            source="test",
        )
        reg.register(
            ToolSpec(
                name="ok_tool",
                description="works",
                input_schema={"type": "object", "properties": {}},
                function=ok,
            ),
            source="test",
        )

        resp1 = LLMResponse(
            text=None,
            tool_calls=[
                ToolCall(id="tc-1", name="bomb", arguments={}),
                ToolCall(id="tc-2", name="ok_tool", arguments={}),
            ],
            stop_reason="tool_use",
            usage=Usage(input_tokens=100, output_tokens=50),
        )
        provider = MockProvider([resp1, _end_turn_response("Done")])
        messages = [{"role": "user", "content": "test"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        # Should reach end_turn, not crash
        assert resp.text == "Done"
        # Tool results should contain both — error string and success
        tool_results = [m for m in messages if m.get("role") == "tool_result"]
        assert len(tool_results) >= 1
        results = tool_results[0]["results"]
        assert len(results) == 2


class TestFallbackText:
    """Mutant #163-166: fallback text logic."""

    @pytest.mark.asyncio
    async def test_fallback_on_normal_end_turn(self):
        """Intermediate text is surfaced when the final turn is empty,
        so the user isn't left with silence."""
        turn1 = LLMResponse(
            text="Intermediate thought",
            tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "x"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=100, output_tokens=50),
        )
        end = _end_turn_response(None)  # None text
        end.text = None

        provider = MockProvider([turn1, end])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        assert resp.text == "Intermediate thought"

    @pytest.mark.asyncio
    async def test_note_returned_as_thinking_beside_a_tool_call_is_never_the_reply(
        self,
    ):
        """Opus 5.5 returns the note it writes between tool calls as a thinking block.

        The fallback reads ``text`` only, so on that model a final turn with no
        text has no fallback and the reply stays empty. That is the intended
        boundary: under ``display = "summarized"`` the thinking text is the
        reasoning summary ("I'll save this to memory first and then reply
        with NO_REPLY"), never words for the user.
        """
        turn1 = LLMResponse(
            text=None,
            tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "x"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=100, output_tokens=50),
            thinking="I'll save this to memory first and then reply with NO_REPLY.",
        )
        end = _end_turn_response(None)
        end.thinking = "Nothing to add."

        provider = MockProvider([turn1, end])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        assert resp.text is None
        assert resp.fallback_text is None

    @pytest.mark.asyncio
    async def test_no_fallback_when_final_has_text(self):
        """Fallback NOT used when final response already has text."""
        turn1 = LLMResponse(
            text="Intermediate",
            tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "x"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=100, output_tokens=50),
        )
        provider = MockProvider([turn1, _end_turn_response("Final answer")])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        assert resp.text == "Final answer"
        assert "Intermediate" not in resp.text
        # The losing text is preserved for the delivery layer, which needs
        # it when the final text is a bare silent token.
        assert resp.fallback_text == "Intermediate"

    @pytest.mark.asyncio
    async def test_fallback_text_preserved_on_bare_sentinel_close(self):
        """A swallowed reply at loop level: a substantive reply
        alongside tool calls, then a bare NO_REPLY final turn. The final
        text wins as always, but the earlier reply must survive on
        ``response.fallback_text`` for the delivery layer."""
        turn1 = LLMResponse(
            text="good to hear the day got better.",
            tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "x"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=100, output_tokens=50),
        )
        provider = MockProvider([turn1, _end_turn_response("NO_REPLY")])
        reg = _make_registry()
        messages = [{"role": "user", "content": "the day got better after all"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        assert resp.text == "NO_REPLY"
        assert resp.fallback_text == "good to hear the day got better."

    @pytest.mark.asyncio
    async def test_fallback_text_holds_every_earlier_turns_text_never_the_final_turns(
        self,
    ):
        """Text beside tool calls is collected, whatever the call's stop label
        (an end_turn response with calls is not final: its calls run); the
        preserved fallback holds those earlier turns' text, never the final
        turn's own."""
        turn1 = LLMResponse(
            text="Earlier narration",
            tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "x"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=100, output_tokens=50),
        )
        turn2 = LLMResponse(
            text="Narration beside a call",
            tool_calls=[ToolCall(id="tc-2", name="echo", arguments={"text": "y"})],
            stop_reason="end_turn",
            usage=Usage(input_tokens=100, output_tokens=50),
        )
        provider = MockProvider([turn1, turn2, _end_turn_response("Final")])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        assert resp.text == "Final"
        assert resp.fallback_text == "Earlier narration\n\nNarration beside a call"

    @pytest.mark.asyncio
    async def test_no_fallback_when_tool_produces_attachments(self) -> None:
        """Fallback text is suppressed when tools produce attachments.

        When the model emits text + tool_use (e.g. tts) in the same turn,
        the text is a preamble, not the reply.  The attachment (audio file)
        IS the reply.  Surfacing the preamble sends a spurious text message.
        """
        turn1 = LLMResponse(
            text="hier",
            tool_calls=[
                ToolCall(id="tc-tts", name="tts_stub", arguments={"text": "hello"})
            ],
            stop_reason="tool_use",
            usage=Usage(input_tokens=100, output_tokens=50),
        )
        end = _end_turn_response(None)
        end.text = None

        # Tool that returns an attachment (like tts)
        def tts_stub(text: str = "") -> dict[str, object]:
            return {"text": "Generated audio", "attachments": ["/tmp/audio.mp3"]}

        reg = _make_registry()
        reg.register(
            ToolSpec(
                name="tts_stub",
                description="tts stub",
                input_schema={"type": "object"},
                function=tts_stub,
            ),
            source="test",
        )

        provider = MockProvider([turn1, end])
        messages: list[dict[str, object]] = [{"role": "user", "content": "test"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        # Text alongside attachments is preserved (not suppressed)
        assert resp.text == "hier"
        # Attachment from tts must be present
        assert resp.attachments == ["/tmp/audio.mp3"]


class TestToolsFormatting:
    """Mutant #12: fmt_tools = ... → None"""

    @pytest.mark.asyncio
    async def test_empty_tools_gives_empty_list(self):
        """When no tools, format_tools result should be empty list, not None."""
        provider = MockProvider([_end_turn_response("Ok")])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=[],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=1),
        )
        assert resp.text == "Ok"

    @pytest.mark.asyncio
    async def test_tools_passed_to_provider(self):
        """When tools are provided, they're formatted and passed to complete."""
        calls = []

        class TrackingProvider(MockProvider):
            async def complete(self, system, messages, tools, **kwargs):
                calls.append(tools)
                return await super().complete(system, messages, tools)

        provider = TrackingProvider([_end_turn_response("Ok")])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=1),
        )
        assert len(calls) == 1
        assert len(calls[0]) > 0  # tools were passed, not None


class TestTurnTrailer:
    """The per-turn trailer reaches format_messages on every iteration and
    never lands in the message list the session persists."""

    @pytest.mark.asyncio
    async def test_trailer_passed_to_format_messages_on_every_iteration(self):
        seen: list[str] = []

        class TrackingProvider(MockProvider):
            def format_messages(self, messages, *, cache_scope="loop", trailer=""):
                seen.append(trailer)
                return messages

        provider = TrackingProvider(
            [
                _tool_use_response("echo", {"text": "x"}),
                _end_turn_response("Ok"),
            ]
        )
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]
        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=3),
            trailer="[system: recall]",
        )
        assert seen == ["[system: recall]", "[system: recall]"]
        assert all("[system: recall]" not in str(m) for m in messages)

    @pytest.mark.asyncio
    async def test_cache_scope_reaches_format_messages_on_every_iteration(self):
        seen: list[str] = []

        class TrackingProvider(MockProvider):
            def format_messages(self, messages, *, cache_scope="loop", trailer=""):
                seen.append(cache_scope)
                return messages

        provider = TrackingProvider(
            [
                _tool_use_response("echo", {"text": "x"}),
                _end_turn_response("Ok"),
            ]
        )
        reg = _make_registry()
        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=[{"role": "user", "content": "test"}],
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=3),
            cache_scope="conversation",
        )
        assert seen == ["conversation", "conversation"]


class TestMaxTokensWithToolCalls:
    """Truncated response with tool_use blocks: execute tools, continue loop."""

    @pytest.mark.asyncio
    async def test_max_tokens_with_tool_calls_executes_and_continues(self):
        """Complete tool calls in a truncated response must be executed
        and the loop must continue — the model's work is valid."""
        truncated = LLMResponse(
            text="I'll read that file",
            tool_calls=[ToolCall(id="tc-trunc", name="echo", arguments={"text": "x"})],
            stop_reason="max_tokens",
            usage=Usage(input_tokens=100, output_tokens=16384),
        )
        provider = MockProvider([truncated, _end_turn_response("Done")])
        reg = _make_registry()
        messages = [{"role": "user", "content": "read the file"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        # Loop continued past truncation and reached end_turn
        assert resp.text == "Done"
        assert provider._call_count == 2
        # Tool results from the executed tool call are in the history
        tool_results = [m for m in messages if m.get("role") == "tool_result"]
        assert len(tool_results) == 1
        assert tool_results[0]["results"][0]["tool_call_id"] == "tc-trunc"
        assert "echo:x" in tool_results[0]["results"][0]["content"]

    @pytest.mark.asyncio
    async def test_max_tokens_with_tool_calls_tools_actually_run(self):
        """Verify the tools are actually executed, not stubbed with errors."""
        call_log = []

        def tracked_echo(text: str = "") -> str:
            call_log.append(text)
            return f"echo:{text}"

        reg = ToolRegistry()
        reg.register(
            ToolSpec(
                name="echo",
                description="echo tool",
                input_schema={"type": "object"},
                function=tracked_echo,
            ),
            source="test",
        )

        truncated = LLMResponse(
            text=None,
            tool_calls=[
                ToolCall(id="tc-trunc", name="echo", arguments={"text": "ping"})
            ],
            stop_reason="max_tokens",
            usage=Usage(input_tokens=100, output_tokens=16384),
        )
        provider = MockProvider([truncated, _end_turn_response("Done")])
        messages = [{"role": "user", "content": "go"}]

        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        assert call_log == ["ping"], "Tool must actually execute"

    @pytest.mark.asyncio
    async def test_max_tokens_without_tool_calls_returns_normally(self):
        """Truncated response without tool_calls should still return normally."""
        truncated = LLMResponse(
            text="I was saying—",
            tool_calls=[],
            stop_reason="max_tokens",
            usage=Usage(input_tokens=100, output_tokens=16384),
        )
        provider = MockProvider([truncated])
        reg = _make_registry()
        messages = [{"role": "user", "content": "go"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=[],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        assert resp.text == "I was saying—"
        assert resp.stop_reason == "max_tokens"


class TestLoopAdvisoryFollowsToolResults:
    """A loop advisory reaches the next request behind the turn's tool results.

    The truncation note is written on a turn that carries tool calls. Placed
    between the agent's tool-call row and its tool results, it would break the
    request on every wire: Anthropic combines
    consecutive user turns, and a user message answering tool_use must open
    with its tool_result blocks; OpenAI and Mistral need every ``tool``
    message to follow the assistant message carrying the tool_calls with
    nothing in between. Both reject it on the path where the loop is trying
    to recover. Each request below is built by the real provider formatter.
    On the Anthropic wire the advisory is a ``role: system`` message after the
    user turn of tool results, which carries no text
    (tests/test_loop_hints_go_as_system_messages.py).
    """

    _TRUNCATION = "Your response was truncated (max output tokens)"

    class _WireProvider(MockProvider):
        """MockProvider that formats with a real provider's wire format and
        keeps every request it was sent."""

        def __init__(self, responses: list[LLMResponse], wire: str):
            super().__init__(responses)
            self._wire = (
                AnthropicProvider(
                    api_key="test-key", model="test-model", cache_control=True
                )
                if wire == "anthropic"
                else OpenAIProvider(api_key="test-key", model="test-model")
            )
            self.requests: list[list[dict[str, object]]] = []

        def format_messages(self, messages, **kwargs):
            return self._wire.format_messages(messages, **kwargs)

        async def complete(self, system, messages, tools, **kwargs):
            self.requests.append(messages)
            return await super().complete(system, messages, tools, **kwargs)

    @staticmethod
    def _truncated_call() -> LLMResponse:
        return LLMResponse(
            text=None,
            tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "x"})],
            stop_reason="max_tokens",
            usage=Usage(input_tokens=100, output_tokens=16384),
        )

    async def _second_request(self, first, wire):
        provider = self._WireProvider([first, _end_turn_response("Done")], wire)
        reg = _make_registry()
        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=[{"role": "user", "content": "go"}],
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        assert len(provider.requests) == 2
        return provider.requests[1]

    @staticmethod
    def _texts(content) -> list[str]:
        if isinstance(content, str):
            return [content]
        return [b["text"] for b in content if b.get("type") == "text"]

    def _assert_anthropic_order(self, request, advisory: str) -> None:
        """tool_use → a user message of its tool_result alone → the advisory as a system message."""
        i = next(
            n
            for n, m in enumerate(request)
            if m["role"] == "assistant"
            and any(b.get("type") == "tool_use" for b in m["content"])
        )
        answer = request[i + 1]
        assert answer["role"] == "user"
        assert isinstance(answer["content"], list), answer["content"]
        assert [b["type"] for b in answer["content"]] == ["tool_result"]
        assert answer["content"][0]["tool_use_id"] == "tc-1"
        assert request[i + 2]["role"] == "system"
        assert advisory in request[i + 2]["content"]
        assert not any(
            advisory in t
            for m in request
            if m["role"] == "user"
            for t in self._texts(m["content"])
        )

    def _assert_openai_order(self, request, advisory: str) -> None:
        """assistant(tool_calls) → its ``tool`` message → the advisory."""
        i = next(
            n
            for n, m in enumerate(request)
            if m["role"] == "assistant" and m.get("tool_calls")
        )
        assert request[i + 1]["role"] == "tool"
        assert request[i + 1]["tool_call_id"] == "tc-1"
        later = [
            t
            for m in request[i + 2 :]
            if m["role"] == "user"
            for t in self._texts(m["content"])
        ]
        assert any(advisory in t for t in later)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("wire", ["anthropic", "openai"])
    async def test_truncation_note_reaches_the_next_request_after_the_tool_results(
        self, wire
    ):
        request = await self._second_request(self._truncated_call(), wire)
        if wire == "anthropic":
            self._assert_anthropic_order(request, self._TRUNCATION)
        else:
            self._assert_openai_order(request, self._TRUNCATION)

    @pytest.mark.asyncio
    async def test_the_truncation_note_is_one_row_behind_the_tool_results(self, caplog):
        """The transcript passes the load-time check."""
        reg = _make_registry()
        messages = [{"role": "user", "content": "go"}]
        await run_agentic_loop(
            provider=MockProvider([self._truncated_call(), _end_turn_response("Done")]),
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        with caplog.at_level(logging.ERROR, logger="session"):
            _validate_turn_structure(messages)
        assert "Session corruption" not in caplog.text
        assert [m["role"] for m in messages] == [
            "user",
            "agent",
            "tool_result",
            "user",
            "agent",
        ]
        advisory = messages[3]
        assert advisory["synthetic"] is True
        assert self._TRUNCATION in advisory["content"]

    @pytest.mark.asyncio
    async def test_an_advisory_on_the_last_turn_leaves_no_user_row(self):
        """No call follows the last turn, so nothing reads its advisory; a
        trailing user row would make the session's next user message raise
        ``ConsecutiveRoleError``."""
        reg = _make_registry()
        messages = [{"role": "user", "content": "go"}]
        await run_agentic_loop(
            provider=MockProvider([self._truncated_call()]),
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=1),
        )
        assert [m["role"] for m in messages] == ["user", "agent", "tool_result"]


class TestLoopNeverEndsOnItsOwnHint:
    """No synthetic ``[system: …]`` row the loop wrote is left as the session's last row.

    Every hint — the ``LoopGuard`` nudge, the final re-ask, the truncation
    note — is written for the next
    call to read. When no recorded response answers it — the turn cap ends
    the loop behind it, or the next call's response is cost-capped or empty,
    and neither is appended — it stays last, and the session's next user
    message raises ``ConsecutiveRoleError``: ``MessagePipeline`` refuses it
    as "consecutive user messages — upstream bug" until the session is
    reloaded. The tests run the loop on a real ``Session``, persist what it
    left, and send the next user message.
    """

    _NUDGE = "identical arguments"

    @staticmethod
    async def _session(pool, session_id):
        await pool.execute(
            "INSERT INTO sessions.sessions (id, contact, model) VALUES ($1, $2, $3)",
            session_id,
            "user:test",
            "test-model",
        )
        session = Session(session_id, pool, model="test-model", contact="user:test")
        await session.add_user_message("go", sender="test")
        return session

    @staticmethod
    async def _run_then_send_the_next_message(
        session, responses, *, cost=None, final_nudge=None, **config
    ):
        reg = _make_registry()
        await run_agentic_loop(
            provider=MockProvider(responses),
            system=[],
            messages=session.messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, **config),
            cost=cost,
            final_nudge=final_nudge,
        )
        await session.save_state()  # what _persist_response ends with
        await session.add_user_message("and now?", sender="test")
        return [m["role"] for m in session.messages]

    @staticmethod
    def _expensive_call() -> LLMResponse:
        return LLMResponse(
            text=None,
            tool_calls=[ToolCall(id="tc-9", name="echo", arguments={"text": "more"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=10_000_000, output_tokens=1_000_000),
        )

    @pytest.mark.asyncio
    async def test_a_nudge_on_the_last_turn_does_not_refuse_the_next_user_message(
        self, pool
    ):
        session = await self._session(pool, "nudge-last-turn")
        roles = await self._run_then_send_the_next_message(
            session,
            [_tool_use_response("echo", {"text": "same"})],
            max_turns=2,
            loop_guard_repeat_limit=2,
        )
        assert roles == ["user", "agent", "tool_result", "agent", "tool_result", "user"]
        assert not any(self._NUDGE in str(m.get("content")) for m in session.messages)

    @pytest.mark.asyncio
    async def test_a_nudge_before_a_cost_capped_call_does_not_refuse_the_next_user_message(
        self,
        pool,
        cost_db,
        caplog,
    ):
        """The capped response is not appended — its tool calls never run, and
        an agent row with tool calls and no results would break the next
        request — so the nudge ahead of it goes too, and the session ends on
        the tool results it followed."""
        session = await self._session(pool, "nudge-cost-cap")
        roles = await self._run_then_send_the_next_message(
            session,
            [_tool_use_response("echo", {"text": "same"}), self._expensive_call()],
            cost=replace(_TEST_COST, metering=cost_db, session_id="nudge-cost-cap"),
            max_turns=5,
            max_cost=0.01,
            loop_guard_repeat_limit=1,
        )
        assert roles == ["user", "agent", "tool_result", "user"]
        with caplog.at_level(logging.ERROR, logger="session"):
            _validate_turn_structure(session.messages)
        assert "Session corruption" not in caplog.text

    @pytest.mark.asyncio
    async def test_a_re_ask_before_a_cost_capped_call_leaves_the_reply_it_asked_about_last(
        self,
        pool,
        cost_db,
    ):
        session = await self._session(pool, "reask-cost-cap")
        roles = await self._run_then_send_the_next_message(
            session,
            [_end_turn_response("Reads clean."), self._expensive_call()],
            cost=replace(_TEST_COST, metering=cost_db, session_id="reask-cost-cap"),
            final_nudge=lambda _response: "[system: is that text for the user?]",
            max_turns=5,
            max_cost=0.01,
        )
        assert roles == ["user", "agent", "user"]
        assert session.messages[1]["text"] == "Reads clean."

    @pytest.mark.asyncio
    async def test_a_truncation_note_answered_by_an_empty_response_does_not_refuse_the_next_user_message(
        self,
        pool,
    ):
        """An empty final response is not appended, so the note it answered
        would be last."""
        session = await self._session(pool, "hint-empty-close")
        roles = await self._run_then_send_the_next_message(
            session,
            [
                TestLoopAdvisoryFollowsToolResults._truncated_call(),
                _end_turn_response(""),
            ],
            max_turns=3,
        )
        assert roles == ["user", "agent", "tool_result", "user"]

    @pytest.mark.asyncio
    async def test_a_nudge_with_a_call_after_it_reaches_the_model_and_stays(self):
        repeat = _tool_use_response("echo", {"text": "same"})
        provider = TestSubAgentLoopGuard._RecordingProvider(
            [repeat, repeat, _end_turn_response("Stuck on echo.")]
        )
        reg = _make_registry()
        messages = [{"role": "user", "content": "go"}]
        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5, loop_guard_repeat_limit=2),
        )
        assert any(self._NUDGE in str(m.get("content")) for m in provider.requests[2])
        assert [m["role"] for m in messages] == [
            "user",
            "agent",
            "tool_result",
            "agent",
            "tool_result",
            "user",
            "agent",
        ]
        assert messages[5]["synthetic"] is True
        assert self._NUDGE in messages[5]["content"]

    @pytest.mark.asyncio
    async def test_the_callers_synthetic_row_survives_a_cost_capped_first_call(
        self, cost_db
    ):
        """Only rows the loop wrote are dropped. The nightly diary turn opens
        on a synthetic prompt row the caller has already persisted, and
        ``pipeline._discard_diary_turn`` finds it by its position."""
        prompt = {"role": "user", "content": "write today's diary", "synthetic": True}
        messages = [prompt]
        reg = _make_registry()
        response = await run_agentic_loop(
            provider=MockProvider([self._expensive_call()]),
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5, max_cost=0.01),
            cost=replace(_TEST_COST, metering=cost_db, session_id="diary-cost-cap"),
        )
        assert response.cost_limited is True
        assert messages == [prompt]


class TestLoopSaysWhenItRecordedNothing:
    """``LLMResponse.recorded_nothing``: the loop left no row behind the ones
    it was handed, so the caller's turn row is still last. The pipeline fails
    or rolls back such a turn (``tests/test_pipeline_refusal.py``)."""

    @staticmethod
    async def _run(responses, cost=None, **config):
        messages = [{"role": "user", "content": "go"}]
        reg = _make_registry()
        response = await run_agentic_loop(
            provider=MockProvider(responses),
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5, **config),
            cost=cost,
        )
        return response, [m["role"] for m in messages]

    @pytest.mark.asyncio
    async def test_an_empty_first_response_records_nothing(self):
        response, roles = await self._run([_end_turn_response("")])
        assert response.recorded_nothing is True
        assert roles == ["user"]

    @pytest.mark.asyncio
    async def test_a_cost_capped_first_call_records_nothing(self, cost_db):
        response, roles = await self._run(
            [TestLoopNeverEndsOnItsOwnHint._expensive_call()],
            cost=replace(_TEST_COST, metering=cost_db, session_id="capped-first"),
            max_cost=0.01,
        )
        assert response.cost_limited is True
        assert response.recorded_nothing is True
        assert roles == ["user"]

    @pytest.mark.asyncio
    async def test_a_reply_is_recorded(self):
        response, roles = await self._run([_end_turn_response("Done")])
        assert response.recorded_nothing is False
        assert roles == ["user", "agent"]

    @pytest.mark.asyncio
    async def test_an_empty_close_after_a_tool_round_is_not_nothing(self):
        response, roles = await self._run(
            [_tool_use_response(), _end_turn_response("")]
        )
        assert response.recorded_nothing is False
        assert roles == ["user", "agent", "tool_result"]


class TestCostInit:
    """Mutant #15: accumulated_cost = 0.0 → 1.0"""

    @pytest.mark.asyncio
    async def test_initial_cost_is_zero(self, cost_db):
        """Without any API calls, accumulated cost should be zero."""
        # Single end turn, very small token counts
        provider = MockProvider(
            [_end_turn_response("Ok", input_tokens=1, output_tokens=1)]
        )
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        # Very tight cost limit — if initial cost was 1.0, this would trigger
        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=[],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=1, max_cost=0.5),
            cost=replace(_TEST_COST, metering=cost_db, session_id="init-test"),
        )
        assert "Cost limit" not in (resp.text or "")


class TestCostCallType:
    """CostContext.call_type labels the loop's rows in metering.costs.

    A scheduled turn that runs inside the user's own session (the nightly
    diary) is otherwise byte-identical to conversation in metering, so the
    autonomous-vs-human spend split cannot be computed at all.
    """

    @pytest.mark.asyncio
    async def test_call_type_defaults_to_agentic(self, cost_db):
        provider = MockProvider([_end_turn_response()])
        reg = _make_registry()

        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=1),
            cost=replace(_TEST_COST, metering=cost_db, session_id="default-ct"),
        )

        rows = await cost_db.query(
            "SELECT call_type FROM metering.costs WHERE session_id = $1", "default-ct"
        )
        assert [r["call_type"] for r in rows] == ["agentic"]

    @pytest.mark.asyncio
    async def test_call_type_is_carried_to_the_cost_row(self, cost_db):
        provider = MockProvider([_end_turn_response()])
        reg = _make_registry()

        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=1),
            cost=replace(
                _TEST_COST,
                metering=cost_db,
                session_id="labelled-ct",
                call_type="daily_maintenance",
            ),
        )

        rows = await cost_db.query(
            "SELECT call_type FROM metering.costs WHERE session_id = $1", "labelled-ct"
        )
        assert [r["call_type"] for r in rows] == ["daily_maintenance"]

    @pytest.mark.asyncio
    async def test_call_type_labels_every_turn_not_just_the_last(self, cost_db):
        """Multi-turn loops record one row per turn — all of them must carry it."""
        tool_turn = LLMResponse(
            text=None,
            tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "x"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=100, output_tokens=50),
        )
        provider = MockProvider([tool_turn, _end_turn_response()])
        reg = _make_registry()

        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=[{"role": "user", "content": "hi"}],
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
            cost=replace(
                _TEST_COST,
                metering=cost_db,
                session_id="multi-ct",
                call_type="daily_maintenance",
            ),
        )

        rows = await cost_db.query(
            "SELECT call_type FROM metering.costs WHERE session_id = $1", "multi-ct"
        )
        assert len(rows) == 2
        assert {r["call_type"] for r in rows} == {"daily_maintenance"}


# ─── Provider Retry with Backoff ────────────────────────────────


class TestIsTransientError:
    """is_transient_error classification."""

    def test_rate_limit_is_transient(self):
        class RateLimitError(Exception):
            pass

        assert is_transient_error(RateLimitError("429")) is True

    def test_connection_error_is_transient(self):
        assert is_transient_error(ConnectionError("reset")) is True

    def test_os_error_is_transient(self):
        assert is_transient_error(OSError("network down")) is True

    def test_auth_error_not_transient(self):
        class AuthenticationError(Exception):
            pass

        assert is_transient_error(AuthenticationError("bad key")) is False

    def test_bad_request_not_transient(self):
        class BadRequestError(Exception):
            pass

        assert is_transient_error(BadRequestError("invalid")) is False

    def test_permission_denied_not_transient(self):
        class PermissionDeniedError(Exception):
            pass

        assert is_transient_error(PermissionDeniedError("denied")) is False

    def test_unknown_error_not_transient(self):
        assert is_transient_error(ValueError("nope")) is False

    def test_api_status_error_with_500(self):
        class APIStatusError(Exception):
            status_code = 500

        assert is_transient_error(APIStatusError("server error")) is True

    def test_api_status_error_with_400(self):
        class APIStatusError(Exception):
            status_code = 400

        assert is_transient_error(APIStatusError("bad request")) is False

    def test_not_found_error_not_transient(self):
        class NotFoundError(Exception):
            pass

        assert is_transient_error(NotFoundError("404")) is False

    def test_unprocessable_entity_not_transient(self):
        class UnprocessableEntityError(Exception):
            pass

        assert is_transient_error(UnprocessableEntityError("422")) is False

    def test_api_connection_error_is_transient(self):
        class APIConnectionError(Exception):
            pass

        assert is_transient_error(APIConnectionError("reset")) is True

    def test_api_timeout_error_is_transient(self):
        class APITimeoutError(Exception):
            pass

        assert is_transient_error(APITimeoutError("timeout")) is True

    def test_internal_server_error_is_transient(self):
        class InternalServerError(Exception):
            pass

        assert is_transient_error(InternalServerError("500")) is True

    def test_overloaded_error_is_transient(self):
        class OverloadedError(Exception):
            pass

        assert is_transient_error(OverloadedError("overloaded")) is True

    def test_api_status_error_with_429_is_transient(self):
        class APIStatusError(Exception):
            status_code = 429

        assert is_transient_error(APIStatusError("rate limited")) is True

    def test_api_status_error_with_503_is_transient(self):
        class APIStatusError(Exception):
            status_code = 503

        assert is_transient_error(APIStatusError("service unavailable")) is True

    def test_api_status_error_with_401_not_transient(self):
        class APIStatusError(Exception):
            status_code = 401

        assert is_transient_error(APIStatusError("unauthorized")) is False

    def test_mistral_error_429_is_transient(self):
        class MistralError(Exception):
            status_code = 429

        assert is_transient_error(MistralError("rate limited")) is True

    def test_mistral_error_500_is_transient(self):
        class MistralError(Exception):
            status_code = 500

        assert is_transient_error(MistralError("server error")) is True

    def test_mistral_error_401_not_transient(self):
        class MistralError(Exception):
            status_code = 401

        assert is_transient_error(MistralError("unauthorized")) is False

    def test_mistral_error_400_not_transient(self):
        class MistralError(Exception):
            status_code = 400

        assert is_transient_error(MistralError("bad request")) is False

    def test_mistral_sdk_error_503_is_transient(self):
        class SDKError(Exception):
            status_code = 503

        assert is_transient_error(SDKError("service unavailable")) is True

    def test_mistral_error_no_status_not_transient(self):
        class MistralError(Exception):
            pass

        assert is_transient_error(MistralError("unknown")) is False


class TestRetryLogic:
    """Provider retry in agentic loop."""

    @pytest.mark.asyncio
    async def test_retry_succeeds_on_second_attempt(self):
        """Transient error on first call, success on second."""
        call_count = [0]
        ok_response = _end_turn_response("Recovered")

        class RetryProvider(MockProvider):
            async def complete(self, system, messages, tools, **kwargs):
                call_count[0] += 1
                if call_count[0] == 1:
                    exc = type("RateLimitError", (Exception,), {})("429")
                    raise exc
                return ok_response

        provider = RetryProvider([ok_response])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=[],
            tool_executor=reg,
        )
        assert resp.text == "Recovered"
        assert call_count[0] == 2

    @pytest.mark.asyncio
    async def test_no_retry_on_auth_error(self):
        """Auth errors propagate immediately without retry."""
        call_count = [0]
        AuthError = type("AuthenticationError", (Exception,), {})

        class AuthFailProvider(MockProvider):
            async def complete(self, system, messages, tools, **kwargs):
                call_count[0] += 1
                raise AuthError("bad key")

        provider = AuthFailProvider([_end_turn_response()])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        with pytest.raises(Exception, match="bad key"):
            await run_agentic_loop(
                provider=provider,
                system=[],
                messages=messages,
                tools=[],
                tool_executor=reg,
            )
        assert call_count[0] == 1  # No retry

    @pytest.mark.asyncio
    async def test_exhausted_retries_propagates(self):
        """After all retries exhausted, the error propagates."""
        RateLimit = type("RateLimitError", (Exception,), {})

        class AlwaysFailProvider(MockProvider):
            async def complete(self, system, messages, tools, **kwargs):
                raise RateLimit("429 always")

        provider = AlwaysFailProvider([_end_turn_response()])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        with pytest.raises(Exception, match="429 always"):
            await run_agentic_loop(
                provider=provider,
                system=[],
                messages=messages,
                tools=[],
                tool_executor=reg,
            )


# ─── Strategy Tests ──────────────────────────────────────────────


def _refusal_response(text=None):
    return LLMResponse(
        text=text,
        tool_calls=[],
        stop_reason="refusal",
        usage=Usage(input_tokens=1000, output_tokens=0),
    )


class TestModelRefusal:
    """A declined call ends the turn loudly, after it is metered.

    Read as end_turn, a decline before output ended a user turn with no
    reply and a mid-stream decline delivered its partial text as complete.
    The loop raises instead, so the pipeline's failure path counts it,
    rolls the turn back and tells the user one plain line; the call is
    billed, so its usage is recorded first.
    """

    @pytest.mark.asyncio
    async def test_declined_call_is_metered_then_raises(self, cost_db):
        provider = MockProvider([_refusal_response()])
        messages = [{"role": "user", "content": "hi"}]

        with pytest.raises(ModelRefusal):
            await run_agentic_loop(
                provider=provider,
                system=[],
                messages=messages,
                tools=[],
                tool_executor=_make_registry(),
                config=replace(_LOOP_CONFIG, max_turns=5),
                cost=replace(_TEST_COST, metering=cost_db, session_id="refused-loop"),
            )

        rows = await cost_db.query(
            "SELECT input_tokens, success, error_type FROM metering.costs "
            "WHERE session_id = $1",
            "refused-loop",
        )
        assert [(r["input_tokens"], r["success"], r["error_type"]) for r in rows] == [
            (1000, False, "refusal")
        ]
        assert _persisted(messages) == [{"role": "user", "content": "hi"}]
        assert provider._call_count == 1

    @pytest.mark.asyncio
    async def test_partial_text_of_a_declined_call_is_never_the_reply(self):
        provider = MockProvider(
            [_tool_use_response(), _refusal_response("Here is how you")]
        )
        messages = [{"role": "user", "content": "hi"}]

        with pytest.raises(ModelRefusal):
            await run_agentic_loop(
                provider=provider,
                system=[],
                messages=messages,
                tools=_make_registry().get_schemas(),
                tool_executor=_make_registry(),
                config=replace(_LOOP_CONFIG, max_turns=5),
            )
        assert not any(m.get("text") == "Here is how you" for m in messages)

    @pytest.mark.asyncio
    async def test_single_shot_decline_is_metered_then_raises(self, cost_db):
        provider = MockProvider([_refusal_response()])

        with pytest.raises(ModelRefusal):
            await run_single_shot(
                provider=provider,
                system=[],
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
                tool_executor=ToolRegistry(),
                config=_LOOP_CONFIG,
                cost=replace(_TEST_COST, metering=cost_db, session_id="refused-shot"),
            )

        rows = await cost_db.query(
            "SELECT success, error_type FROM metering.costs WHERE session_id = $1",
            "refused-shot",
        )
        assert [(r["success"], r["error_type"]) for r in rows] == [(False, "refusal")]


class TestRunSingleShot:
    """Verify run_single_shot calls model once without tools."""

    async def test_single_call(self):
        provider = MockProvider([_end_turn_response("Hello")])
        reg = ToolRegistry()
        messages = [{"role": "user", "content": "test"}]
        resp = await run_single_shot(
            provider=provider,
            system=[],
            messages=messages,
            tools=[{"name": "read", "description": "Read", "input_schema": {}}],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
        )
        assert resp.text == "Hello"
        assert resp.stop_reason == "end_turn"
        assert provider._call_count == 1  # exactly one call


# Context budget management is no longer handled inside the agentic
# loop — the pipeline's _ensure_context_budget compacts before dispatch
# (see pipeline.py:_ensure_context_budget and docs/diagrams.md). The
# loop trusts that context fits. Tests for budget enforcement live
# alongside that path, not here.


class TestLoopGuard:
    def test_nudge_after_repeat_limit(self):
        from agentic import LoopGuard

        g = LoopGuard(repeat_limit=3)
        assert g.observe("exec", {"command": "false"}, "[exit code: 1]") is None
        assert g.observe("exec", {"command": "false"}, "[exit code: 1]") is None
        nudge = g.observe("exec", {"command": "false"}, "[exit code: 1]")
        assert nudge is not None
        assert "exec" in nudge
        assert "[system:" in nudge

    def test_nudge_fires_only_once_per_signature(self):
        from agentic import LoopGuard

        g = LoopGuard(repeat_limit=2)
        assert g.observe("read", {"path": "/x"}, "err") is None
        assert g.observe("read", {"path": "/x"}, "err") is not None
        # Further identical calls stay silent — no nudge spam.
        assert g.observe("read", {"path": "/x"}, "err") is None

    def test_distinct_calls_do_not_trip(self):
        from agentic import LoopGuard

        g = LoopGuard(repeat_limit=2)
        assert g.observe("exec", {"command": "a"}, "x") is None
        assert g.observe("exec", {"command": "b"}, "x") is None

    def test_disabled_when_limit_zero(self):
        from agentic import LoopGuard

        g = LoopGuard(repeat_limit=0)
        for _ in range(10):
            assert g.observe("exec", {"command": "false"}, "err") is None


class TestSubAgentCostAttribution:
    """A spawned sub-agent bills to the session that spawned it.

    tools/agents.py used to build its CostContext with
    ``session_id=f"sub-{parent_session_id}" if parent_session_id else ""``,
    but ``parent_session_id`` was absent from the tool's input_schema and no
    caller ever passed it — so every sub-agent turn recorded with an empty
    session_id and dropped out of every per-contact cost query. The loop now publishes
    its session id before dispatching tools, and the spawn tool reads it.
    """

    class _SpawnConfig:
        """Minimal config surface tools.agents reads at spawn time."""

        subagent_max_turns = 50
        subagent_timeout = 600.0
        api_retries = 2
        api_retry_base_delay = 2.0
        loop_guard_repeat_limit = 3
        user_tz = _dt.timezone.utc  # the preamble's clock zone

    @pytest.fixture
    def spawn_registry(self, cost_db):
        """Registry holding the REAL sessions_spawn, wired to the test metering DB."""
        import tools.agents as mod

        original = (
            mod._config,
            mod._provider,
            mod._tool_registry,
            mod._cost_context_for,
            mod._subagent_deny,
            mod._default_max_turns,
            mod._default_timeout,
        )

        reg = _make_registry()
        reg.register(
            ToolSpec(
                name="sessions_spawn",
                description="spawn a sub-agent",
                input_schema={"type": "object"},
                function=mod.tool_sessions_spawn,
            ),
            source="test",
        )
        mod._config = self._SpawnConfig()
        mod._provider = MockProvider([_end_turn_response("sub done")])
        mod._tool_registry = reg
        # What the daemon hands the tool: the subagent role's rates, billed to
        # the session the spawning loop published.
        mod._cost_context_for = lambda _role, session_id, call_type: CostContext(
            metering=cost_db,
            session_id=session_id,
            call_type=call_type,
            model_name="opus",
            cost_rates=[5.0, 25.0, 0.5],
            provider_name="anthropic",
            currency="EUR",
        )
        mod._subagent_deny = {"sessions_spawn"}
        mod._default_max_turns = 50
        mod._default_timeout = 600.0
        yield reg
        (
            mod._config,
            mod._provider,
            mod._tool_registry,
            mod._cost_context_for,
            mod._subagent_deny,
            mod._default_max_turns,
            mod._default_timeout,
        ) = original

    async def _spawn_from_parent(self, reg, cost_db, parent_session: str):
        """Run a parent loop whose first turn spawns a sub-agent."""
        provider = MockProvider(
            [
                _tool_use_response("sessions_spawn", {"prompt": "do the legwork"}),
                _end_turn_response("relayed"),
            ]
        )
        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=[{"role": "user", "content": "hi"}],
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
            cost=replace(_TEST_COST, metering=cost_db, session_id=parent_session),
        )
        return await cost_db.query(
            "SELECT call_type FROM metering.costs WHERE session_id = $1 ORDER BY id",
            parent_session,
        )

    @pytest.mark.asyncio
    async def test_sub_agent_row_carries_the_parent_session_id(
        self, spawn_registry, cost_db
    ):
        """The regression: pre-fix the sub-agent's row had session_id = ''."""
        rows = await self._spawn_from_parent(
            spawn_registry, cost_db, "parent-attributed"
        )
        # 2 parent turns (tool_use + end_turn) + 1 sub-agent turn, all on the session.
        assert len(rows) == 3
        empty = await cost_db.query(
            "SELECT count(*) AS n FROM metering.costs WHERE session_id = ''"
        )
        assert empty[0]["n"] == 0

    @pytest.mark.asyncio
    async def test_sub_agent_row_is_separable_by_call_type(
        self, spawn_registry, cost_db
    ):
        """Same session id as the parent, so call_type is the only separator."""
        rows = await self._spawn_from_parent(
            spawn_registry, cost_db, "parent-separable"
        )
        assert [r["call_type"] for r in rows] == ["agentic", "subagent", "agentic"]


class TestSubAgentLoopGuard:
    """A spawned sub-agent runs under the configured wedge guard.

    tools/agents.py built its LoopConfig without ``loop_guard_repeat_limit``,
    so every sub-agent loop ran on the dataclass default of 0 — the guard off —
    while the parent ran with ``[behavior.loop_guard] repeat_limit``. A helper
    re-issuing an identical call burned its whole turn budget unnudged.
    """

    class _RecordingProvider(MockProvider):
        """MockProvider that keeps the message list each request carried."""

        def __init__(self, responses: list[LLMResponse]):
            super().__init__(responses)
            self.requests: list[list[dict[str, object]]] = []

        async def complete(self, system, messages, tools, **kwargs):
            self.requests.append(list(messages))
            return await super().complete(system, messages, tools, **kwargs)

    @pytest.mark.asyncio
    async def test_identical_repeats_in_a_sub_agent_draw_the_nudge(self):
        import tools.agents as mod

        original = (
            mod._config,
            mod._provider,
            mod._get_provider,
            mod._tool_registry,
            mod._cost_context_for,
            mod._subagent_deny,
            mod._default_max_turns,
            mod._default_timeout,
        )
        repeat = _tool_use_response("echo", {"text": "same"})
        provider = self._RecordingProvider(
            [repeat, repeat, repeat, _end_turn_response("gave up")]
        )
        mod._config = TestSubAgentCostAttribution._SpawnConfig()  # repeat_limit = 3
        mod._provider = provider
        mod._get_provider = None
        mod._tool_registry = _make_registry()
        mod._cost_context_for = None
        mod._subagent_deny = {"sessions_spawn"}
        mod._default_max_turns = 10
        mod._default_timeout = 600.0
        try:
            result = await mod.tool_sessions_spawn(prompt="do the legwork")
        finally:
            (
                mod._config,
                mod._provider,
                mod._get_provider,
                mod._tool_registry,
                mod._cost_context_for,
                mod._subagent_deny,
                mod._default_max_turns,
                mod._default_timeout,
            ) = original

        assert result == "gave up"
        assert len(provider.requests) == 4
        nudges = [
            m
            for m in provider.requests[3]
            if m.get("synthetic") and "identical arguments" in str(m.get("content"))
        ]
        assert len(nudges) == 1
        # Two repeats are under the limit — no nudge before the third.
        assert not any(
            "identical arguments" in str(m.get("content")) for m in provider.requests[2]
        )


class TestPromptTokenTrace:
    """The per-iteration ``prompt=`` line counts the whole prompt.

    Anthropic splits the prompt across three disjoint counters. The line used
    to sum only the uncached and cache-read parts, so a cold request — where
    the entire prompt is a cache write — logged as ``prompt=1k``.
    """

    @staticmethod
    def _logged_prompt_k(caplog) -> int:
        line = next(
            r.getMessage()
            for r in caplog.records
            if "turn 0: prompt=" in r.getMessage()
        )
        return int(line.split("prompt=")[1].split("k")[0])

    @pytest.mark.asyncio
    async def test_cold_turn_counts_the_cache_write(self, caplog):
        """A cold request (1,500 uncached + 60,000 written + 0 read) must not log as prompt=1k."""
        response = LLMResponse(
            text="Done",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(
                input_tokens=1500,
                output_tokens=50,
                cache_write_tokens=60000,
                cache_read_tokens=0,
            ),
        )
        with caplog.at_level(logging.INFO, logger="agentic"):
            await run_agentic_loop(
                provider=MockProvider([response]),
                system=[],
                messages=[{"role": "user", "content": "Hi"}],
                tools=[],
                tool_executor=_make_registry(),
                config=replace(_LOOP_CONFIG, max_turns=5),
            )
        assert self._logged_prompt_k(caplog) == 61  # (1500 + 60000 + 0) // 1000

    @pytest.mark.asyncio
    async def test_warm_turn_sums_all_three_counters(self, caplog):
        """All three non-zero: the figure is their sum, not any two of them.

        Leaving the write out logs the previous turn's total, because the
        omitted write is exactly the delta.
        """
        response = LLMResponse(
            text="Done",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(
                input_tokens=1700,
                output_tokens=50,
                cache_write_tokens=1400,
                cache_read_tokens=84000,
            ),
        )
        with caplog.at_level(logging.INFO, logger="agentic"):
            await run_agentic_loop(
                provider=MockProvider([response]),
                system=[],
                messages=[{"role": "user", "content": "Hi"}],
                tools=[],
                tool_executor=_make_registry(),
                config=replace(_LOOP_CONFIG, max_turns=5),
            )
        assert self._logged_prompt_k(caplog) == 87  # (1700 + 1400 + 84000) // 1000


class TestOnlyOfferedToolsExecute:
    """The loop executes only the tools it sent to the API for this call.

    Offering and dispatch used to be two checks: ``[tools] subagent_deny`` and
    ``ToolSpec.talkers`` filter the schema list the model is told about, but the
    loop ran any *registered* tool the model named. A helper or a system turn
    that named ``send_message`` anyway would have reached the user's bridge.
    """

    @pytest.fixture
    def bridge_sends(self, monkeypatch):
        """The REAL send_message tool, wired to a recording outbound bridge."""
        from unittest.mock import AsyncMock, MagicMock

        import bridge_client
        from tools.send_message import configure

        sent: list[str] = []

        async def fake_send_to_user(text, attachments, primary, token, http_client):
            sent.append(text)

        monkeypatch.setattr(bridge_client, "send_to_user", fake_send_to_user)

        class _Lock:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

        session_mgr = MagicMock()
        session_mgr.append_outbound_to_user = AsyncMock()
        configure(
            bridges_primary="telegram",
            http_auth_token="t",
            user_session_key="user:n",
            allowed_paths=[],
            http_client=AsyncMock(),
            session_mgr=session_mgr,
            pipeline_lock_factory=lambda key: _Lock(),
        )
        return sent

    @staticmethod
    def _registry_with_send_message() -> ToolRegistry:
        from tools.send_message import TOOLS as SEND_MESSAGE_TOOLS

        reg = _make_registry()
        for spec in SEND_MESSAGE_TOOLS:
            reg.register(spec, source="test")
        return reg

    @staticmethod
    def _tool_results(messages) -> list[dict]:
        return [
            r for m in messages if m.get("role") == "tool_result" for r in m["results"]
        ]

    @pytest.mark.asyncio
    async def test_sub_agent_naming_send_message_gets_an_error_and_nothing_is_sent(
        self,
        bridge_sends,
    ):
        """send_message is in the default deny list; the helper names it anyway."""
        import tools.agents as mod
        from config import SUBAGENT_DENY_DEFAULT

        original = (
            mod._config,
            mod._provider,
            mod._get_provider,
            mod._tool_registry,
            mod._cost_context_for,
            mod._subagent_deny,
            mod._default_max_turns,
            mod._default_timeout,
        )
        provider = TestSubAgentLoopGuard._RecordingProvider(
            [
                _tool_use_response("send_message", {"text": "hello from the helper"}),
                _end_turn_response("helper done"),
            ]
        )
        mod._config = TestSubAgentCostAttribution._SpawnConfig()
        mod._provider = provider
        mod._get_provider = None
        mod._tool_registry = self._registry_with_send_message()
        mod._cost_context_for = None
        mod._subagent_deny = set(SUBAGENT_DENY_DEFAULT)
        mod._default_max_turns = 10
        mod._default_timeout = 600.0
        try:
            result = await mod.tool_sessions_spawn(prompt="look something up")
        finally:
            (
                mod._config,
                mod._provider,
                mod._get_provider,
                mod._tool_registry,
                mod._cost_context_for,
                mod._subagent_deny,
                mod._default_max_turns,
                mod._default_timeout,
            ) = original

        assert bridge_sends == []
        assert result == "helper done"
        results = self._tool_results(provider.requests[1])
        assert [r["content"] for r in results] == [
            "Error: send_message is not available here"
        ]

    @pytest.mark.asyncio
    async def test_talker_gated_tool_named_on_a_turn_it_was_not_offered_is_blocked(
        self,
        bridge_sends,
    ):
        """A system turn is not offered send_message (talkers={"agent", "user"}),
        and a call the model makes anyway is refused by the loop by name: the
        bridge sees nothing, the result row carries the refusal, the reply stands."""
        reg = self._registry_with_send_message()
        offered = reg.get_schemas_for_talker("system")
        assert "send_message" not in {t["name"] for t in offered}
        messages = [{"role": "user", "content": "maintenance pass"}]
        resp = await run_agentic_loop(
            provider=MockProvider(
                [
                    _tool_use_response("send_message", {"text": "unasked ping"}),
                    _end_turn_response("done"),
                ]
            ),
            system=[],
            messages=messages,
            tools=offered,
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
            cost=_TEST_COST,
        )
        assert bridge_sends == []
        assert resp.text == "done"
        assert [r["content"] for r in self._tool_results(messages)] == [
            "Error: send_message is not available here",
        ]

    @pytest.mark.asyncio
    async def test_talker_gated_tool_offered_on_its_turn_still_executes(
        self, bridge_sends
    ):
        """An agent turn is offered send_message, and the call reaches the bridge."""
        from tools import set_dispatching_talker

        reg = self._registry_with_send_message()
        messages = [{"role": "user", "content": "[Scheduled task] tell the user"}]
        set_dispatching_talker("agent")  # as the pipeline publishes it before the loop
        try:
            await run_agentic_loop(
                provider=MockProvider(
                    [
                        _tool_use_response("send_message", {"text": "the result"}),
                        _end_turn_response("done"),
                    ]
                ),
                system=[],
                messages=messages,
                tools=reg.get_schemas_for_talker("agent"),
                tool_executor=reg,
                config=replace(_LOOP_CONFIG, max_turns=5),
                cost=_TEST_COST,
            )
        finally:
            set_dispatching_talker("")
        assert bridge_sends == ["the result"]
        assert not self._tool_results(messages)[0]["content"].startswith("Error:")

    @pytest.mark.asyncio
    async def test_blocked_call_leaves_the_offered_call_beside_it_running(self):
        """One refused call in a parallel batch does not stop the loop or its siblings."""
        reg = _make_registry()
        offered = [t for t in reg.get_schemas() if t["name"] == "echo"]
        messages = [{"role": "user", "content": "Hi"}]
        batch = LLMResponse(
            text=None,
            tool_calls=[
                ToolCall(id="tc-1", name="echo", arguments={"text": "hi"}),
                ToolCall(id="tc-2", name="async_echo", arguments={"text": "hi"}),
            ],
            stop_reason="tool_use",
            usage=Usage(input_tokens=100, output_tokens=50),
        )
        resp = await run_agentic_loop(
            provider=MockProvider([batch, _end_turn_response("done")]),
            system=[],
            messages=messages,
            tools=offered,
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=5),
            cost=_TEST_COST,
        )
        assert resp.text == "done"
        assert {r["tool_name"]: r["content"] for r in self._tool_results(messages)} == {
            "echo": "echo:hi",
            "async_echo": "Error: async_echo is not available here",
        }

    @pytest.mark.asyncio
    async def test_blocked_call_logs_one_warning_naming_the_tool_and_session(
        self, caplog
    ):
        reg = _make_registry()
        offered = [t for t in reg.get_schemas() if t["name"] == "echo"]
        with caplog.at_level(logging.WARNING, logger="agentic"):
            await run_agentic_loop(
                provider=MockProvider(
                    [
                        _tool_use_response("async_echo", {"text": "hi"}),
                        _end_turn_response("done"),
                    ]
                ),
                system=[],
                messages=[{"role": "user", "content": "Hi"}],
                tools=offered,
                tool_executor=reg,
                config=replace(_LOOP_CONFIG, max_turns=5),
                cost=_TEST_COST,
            )
        refused = [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.WARNING and "not offered" in r.getMessage()
        ]
        assert len(refused) == 1
        assert "async_echo" in refused[0]
        assert "test-sess" in refused[0]


class TestFinalNudge:
    """At most two re-asks of the final text per loop (the second for a question the
    first one's round raised: a pass's re-ask round wrote near facts nobody asked
    about); whatever comes back after them is the reply.

    The hook ``pipeline.py`` rides to catch a content-free caption under a
    voice note (e.g. a proofread verdict sent as the voice note's caption).
    Shape and doctrine are ``LoopGuard``'s — one synthetic ``[system: …]`` row, advisory only, the
    model keeps the last word.
    """

    @staticmethod
    async def _run(responses, nudge, *, max_turns=5, registry=None):
        reg = registry or _make_registry()
        messages = [{"role": "user", "content": "hi"}]
        response = await run_agentic_loop(
            provider=MockProvider(responses),
            system=[],
            messages=messages,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=max_turns),
            cost=_TEST_COST,
            final_nudge=nudge,
        )
        return response, messages

    @staticmethod
    def _always(text="[system: is that text for the user?]"):
        """A hook that re-asks every final text, recording what it was shown."""
        seen: list[str | None] = []

        def nudge(response):
            seen.append(response.text)
            return text

        return nudge, seen

    @pytest.mark.asyncio
    async def test_nudge_buys_one_more_turn_and_its_answer_wins(self):
        seen: list[str | None] = []

        def nudge(response):
            """One question, as a re-ask asks it: None once it has asked."""
            seen.append(response.text)
            return "[system: is that text for the user?]" if len(seen) == 1 else None

        response, messages = await self._run(
            [_end_turn_response("Reads clean."), _end_turn_response("NO_REPLY")], nudge
        )
        assert seen == ["Reads clean.", "NO_REPLY"]
        assert response.text == "NO_REPLY"
        assert response.turns == 2
        assert messages[2] == {
            "role": "user",
            "synthetic": True,
            "content": "[system: is that text for the user?]",
        }

    @pytest.mark.asyncio
    async def test_a_third_content_free_close_ships(self):
        """Two bounces at most, never three — the model keeps the last word."""
        nudge, seen = self._always()
        response, messages = await self._run(
            [_end_turn_response("Reads clean.")], nudge
        )
        assert seen == [
            "Reads clean.",
            "Reads clean.",
        ]  # consulted twice, not three times
        assert response.text == "Reads clean."  # and it goes out
        assert sum(m.get("synthetic", False) for m in messages) == 2

    @pytest.mark.asyncio
    async def test_no_nudge_returns_the_first_close_untouched(self):
        response, messages = await self._run(
            [_end_turn_response("the train leaves at 9:40")], lambda _r: None
        )
        assert response.text == "the train leaves at 9:40"
        assert response.turns == 1
        assert _persisted(messages) == [
            {"role": "user", "content": "hi"},
            {
                "role": "agent",
                "model": "test-model",
                "text": "the train leaves at 9:40",
                "usage": messages[1]["usage"],
            },
        ]

    @pytest.mark.asyncio
    async def test_the_voice_note_survives_the_extra_turn(self):
        """The re-ask must not cost the turn its attachments."""
        reg = _make_registry()
        reg.register(
            ToolSpec(
                name="tts",
                description="speak",
                input_schema={"type": "object"},
                function=lambda text="": {
                    "text": "Voice message delivered.",
                    "attachments": ["/tmp/lucyd-tts-x.mp3"],
                },
            ),
            source="test",
        )
        nudge, _seen = self._always()
        response, _messages = await self._run(
            [
                _tool_use_response("tts", {"text": "hey"}),
                _end_turn_response("Reads clean."),
                _end_turn_response("NO_REPLY"),
            ],
            nudge,
            registry=reg,
        )
        assert response.text == "NO_REPLY"
        assert response.attachments == ["/tmp/lucyd-tts-x.mp3"]

    @pytest.mark.asyncio
    async def test_the_last_turn_is_not_spent_on_a_re_ask(self):
        """No budget for the answer means no question — the close ships as it is."""
        nudge, seen = self._always()
        response, messages = await self._run(
            [_end_turn_response("Reads clean.")], nudge, max_turns=1
        )
        assert seen == []
        assert response.text == "Reads clean."
        assert not any(m.get("synthetic", False) for m in messages)
