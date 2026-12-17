"""On the Anthropic wire a hint the loop writes behind a step's tool results is a ``role: system`` message.

The truncation note, the context hint and the ``LoopGuard`` nudge are hints
the loop writes as rows; as synthetic user rows the wire would send them as
text right after the ``tool_result`` blocks, in the same user turn, which
Anthropic's stop-reasons page names as a cause of empty ``end_turn`` replies,
and which its mid-conversation page replaces with a ``role: system`` message
(the operator's channel, not spoofable). The loop marks such a row
``notice``; the Anthropic wire sends it as a persistent system message after
the user turn it follows, and every other wire reads its text as before. A row
stored without the mark (every hint of a turn before this form) renders as it
was sent, so no stored session's prefix moves. The final re-ask follows the
agent's final reply, an assistant message, after which the API takes no
system message: it stays a user row on every wire.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest

from agentic import LoopConfig, run_agentic_loop
from messages import Message, mark_turn_opener
from providers import LLMResponse, ModelCapabilities, ToolCall, Usage
from providers.anthropic import AnthropicProvider
from providers.openai import OpenAIProvider
from providers.openai_responses import OpenAIResponsesProvider
from tools import ToolRegistry, ToolSpec

MODEL = "claude-fable-5-2"
_TRUNCATION = "Your response was truncated (max output tokens)"
_NUDGE = "identical arguments"
_CONFIG = LoopConfig(timeout=600.0, api_retries=0, api_retry_base_delay=0.0)


def _registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="echo",
            description="echo tool",
            input_schema={"type": "object"},
            function=lambda text="": f"echo:{text}",
        ),
        source="test",
    )
    return reg


def _call(stop: str = "tool_use") -> LLMResponse:
    return LLMResponse(
        text=None,
        tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "same"})],
        stop_reason=stop,
        usage=Usage(input_tokens=100, output_tokens=50),
    )


def _final(text: str = "Done") -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=[],
        stop_reason="end_turn",
        usage=Usage(input_tokens=100, output_tokens=5),
    )


class _Wire:
    """A provider that formats with Anthropic's wire and keeps every request."""

    model = MODEL

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self._wire = AnthropicProvider(
            api_key="k", model=MODEL, cache_control=True, cache_ttl="1h"
        )
        self.requests: list[list[dict[str, Any]]] = []

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities()

    def format_tools(
        self, tools: list[dict[str, Any]], withheld: frozenset[str] = frozenset()
    ) -> list[dict[str, Any]]:
        return tools

    def format_system(self, blocks: Any, **_: object) -> Any:
        return blocks

    def format_messages(self, messages: list[Message], **kw: Any) -> Any:
        return self._wire.format_messages(messages, **kw)

    async def complete(self, system: Any, messages: Any, tools: Any, **_: object):
        self.requests.append(json.loads(json.dumps(messages)))
        return self._responses.pop(0)


async def _run(
    responses: list[LLMResponse],
    *,
    final_nudge: Any = None,  # Any justified: the loop's callback type
    **config: Any,
) -> tuple[_Wire, list[Message]]:
    wire = _Wire(responses)
    reg = _registry()
    messages: list[Message] = [{"role": "user", "content": "go"}]
    await run_agentic_loop(
        provider=wire,  # type: ignore[arg-type]  # a test double with the provider's surface
        system=[],
        messages=messages,
        tools=reg.get_schemas(),
        tool_executor=reg,
        config=replace(_CONFIG, max_turns=5, **config),
        final_nudge=final_nudge,
    )
    return wire, messages


def _text_of(message: dict[str, Any]) -> str:
    content = message["content"]
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if b.get("type") == "text")


def _hint_after_results(request: list[dict[str, Any]], hint: str) -> dict[str, Any]:
    """The message right after the user turn that answers the step's tool_use; that turn carries no text."""
    i = next(
        n
        for n, m in enumerate(request)
        if m["role"] == "user"
        and isinstance(m["content"], list)
        and m["content"][0].get("type") == "tool_result"
    )
    assert [b["type"] for b in request[i]["content"]] == ["tool_result"]
    assert not any(hint in _text_of(m) for m in request if m["role"] == "user"), (
        "the hint rides in a user turn"
    )
    return request[i + 1]


class TestTheLoopMarksItsHintsBehindToolResults:
    @pytest.mark.asyncio
    async def test_the_truncation_note_is_a_notice(self):
        _, messages = await _run([_call("max_tokens"), _final()])
        hint = messages[3]
        assert hint["role"] == "user" and hint.get("synthetic") is True
        assert hint.get("notice") is True
        assert _TRUNCATION in hint["content"]

    @pytest.mark.asyncio
    async def test_the_loop_guards_nudge_is_a_notice(self):
        _, messages = await _run(
            [_call(), _call(), _final("Stuck.")], loop_guard_repeat_limit=2
        )
        hint = messages[5]
        assert _NUDGE in hint["content"]
        assert hint.get("notice") is True

    @pytest.mark.asyncio
    async def test_a_re_ask_after_the_final_reply_is_no_notice(self):
        asked: list[str] = []

        def nudge(_response: LLMResponse) -> str | None:
            asked.append("x")
            return "[system: is that text for the user?]" if len(asked) == 1 else None

        _, messages = await _run(
            [_final("Reads clean."), _final("NO_REPLY")], final_nudge=nudge
        )
        assert messages[2]["content"] == "[system: is that text for the user?]"
        assert "notice" not in messages[2]


class TestTheAnthropicWireSendsANoticeAsASystemMessage:
    @pytest.mark.asyncio
    async def test_the_truncation_note_follows_the_tool_results_as_a_system_message(
        self,
    ):
        wire, _ = await _run([_call("max_tokens"), _final()])
        after = _hint_after_results(wire.requests[1], _TRUNCATION)
        assert after["role"] == "system"
        assert _TRUNCATION in after["content"]
        assert "clear_at" not in after

    @pytest.mark.asyncio
    async def test_the_loop_guards_nudge_follows_the_tool_results_as_a_system_message(
        self,
    ):
        wire, _ = await _run(
            [_call(), _call(), _final("Stuck.")], loop_guard_repeat_limit=2
        )
        after = _hint_after_results(wire.requests[2][3:], _NUDGE)
        assert after["role"] == "system" and _NUDGE in after["content"]

    @pytest.mark.asyncio
    async def test_a_re_ask_after_the_final_reply_stays_a_user_message(self):
        """A system message must follow a user turn: after an assistant reply the API refuses one."""
        asked: list[str] = []

        def nudge(_response: LLMResponse) -> str | None:
            asked.append("x")
            return "[system: is that text for the user?]" if len(asked) == 1 else None

        wire, _ = await _run(
            [_final("Reads clean."), _final("NO_REPLY")], final_nudge=nudge
        )
        assert [m["role"] for m in wire.requests[1]] == ["user", "assistant", "user"]
        assert "is that text for the user?" in _text_of(wire.requests[1][-1])

    def test_in_a_pipeline_turn_it_goes_before_the_turns_note_and_the_next_call_only_appends(
        self,
    ):
        p = AnthropicProvider(api_key="k", model=MODEL, cache_control=True)
        rows: list[Message] = [
            {
                "role": "user",
                "content": "[ts]\ncheck it",
                "turn_note": "recall: x",
                "turn_tools": "T",
            }  # type: ignore[typeddict-item]  # a row as the pipeline keeps it
        ]
        mark_turn_opener(rows)
        rows += [
            {
                "role": "agent",
                "model": MODEL,
                "content_blocks": [
                    {"type": "thinking", "thinking": "t", "signature": "s1"},
                    {"type": "tool_use", "id": "a", "name": "read", "input": {}},
                ],
                "tool_calls": [{"id": "a", "name": "read", "arguments": {}}],
            },
            {
                "role": "tool_result",
                "results": [
                    {"tool_call_id": "a", "tool_name": "read", "content": "ok"}
                ],
            },
            {
                "role": "user",
                "content": f"[system: {_TRUNCATION}.]",
                "synthetic": True,
                "notice": True,
            },
        ]
        first = p.format_messages(rows, cache_scope="conversation")
        assert [(m["role"], "clear_at" in m) for m in first[-3:]] == [
            ("user", False),
            ("system", False),
            ("system", True),
        ]
        assert first[-2]["content"] == f"[system: {_TRUNCATION}.]"
        rows.append(
            {
                "role": "agent",
                "model": MODEL,
                "content_blocks": [
                    {"type": "thinking", "thinking": "u", "signature": "s2"},
                    {"type": "text", "text": "done"},
                ],
                "text": "done",
            }
        )
        second = p.format_messages(rows, cache_scope="conversation")

        def bare(x: Any) -> Any:
            if isinstance(x, dict):
                return {k: bare(v) for k, v in x.items() if k != "cache_control"}
            if isinstance(x, list):
                return [bare(v) for v in x]
            return x

        assert bare(second[: len(first)]) == bare(first)
        assert second[-1]["role"] == "assistant"

    def test_a_hint_stored_before_this_form_renders_as_it_was_sent(self):
        """Hints stored before the mark existed carry none: they stay user text, or every later thinking block of the session would move."""
        p = AnthropicProvider(api_key="k", model=MODEL, cache_control=True)
        rows: list[Message] = [
            {"role": "user", "content": "go"},
            {
                "role": "agent",
                "model": MODEL,
                "tool_calls": [{"id": "a", "name": "read", "arguments": {}}],
            },
            {
                "role": "tool_result",
                "results": [
                    {"tool_call_id": "a", "tool_name": "read", "content": "ok"}
                ],
            },
            {"role": "user", "content": "[system: an old hint]", "synthetic": True},
        ]
        request = p.format_messages(rows)
        assert [m["role"] for m in request] == ["user", "assistant", "user", "user"]
        assert _text_of(request[-1]) == "[system: an old hint]"

    def test_a_notice_then_a_re_ask_puts_no_user_message_after_a_system_message(self):
        """An empty answer to the notice is not kept and a re-ask follows: the notice goes after the re-ask."""
        p = AnthropicProvider(api_key="k", model=MODEL, cache_control=True)
        rows: list[Message] = [
            {"role": "user", "content": "go"},
            {
                "role": "agent",
                "model": MODEL,
                "tool_calls": [{"id": "a", "name": "read", "arguments": {}}],
            },
            {
                "role": "tool_result",
                "results": [
                    {"tool_call_id": "a", "tool_name": "read", "content": "ok"}
                ],
            },
            {
                "role": "user",
                "content": "[system: hint]",
                "synthetic": True,
                "notice": True,
            },
            {"role": "user", "content": "[system: re-ask]", "synthetic": True},
        ]
        request = p.format_messages(rows)
        assert [m["role"] for m in request] == [
            "user",
            "assistant",
            "user",
            "user",
            "system",
        ]
        assert request[-1]["content"] == "[system: hint]"


class TestEveryOtherWireReadsTheNoticesText:
    _ROWS: list[Message] = [
        {"role": "user", "content": "go"},
        {
            "role": "agent",
            "model": "m",
            "tool_calls": [{"id": "a", "name": "read", "arguments": {}}],
        },
        {
            "role": "tool_result",
            "results": [{"tool_call_id": "a", "tool_name": "read", "content": "ok"}],
        },
        {
            "role": "user",
            "content": "[system: hint]",
            "synthetic": True,
            "notice": True,
        },
    ]

    def test_chat_completions(self):
        request = OpenAIProvider(api_key="k", model="m").format_messages(self._ROWS)
        assert request[-1] == {"role": "user", "content": "[system: hint]"}

    def test_responses(self):
        request = OpenAIResponsesProvider(api_key="k", model="m").format_messages(
            self._ROWS
        )
        assert request[-1]["role"] == "user"
        assert "[system: hint]" in json.dumps(request[-1])
