"""The facts a pass's re-ask round itself wrote near are asked about once more before it closes.

The close asks once about the live facts the pass's memory_write results listed
(pipeline._neighbours_check); a write the agent makes in the round that
question buys lists neighbours of its own, and without a second question
nothing asks about them: a round's write can list a stale fact and the pass
closes on it.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from agentic import LoopConfig, run_agentic_loop
from messages import Message
from pipeline import MessagePipeline, _MessageState
from providers import CostContext, LLMResponse, ToolCall, Usage
from session import Session
from tools import ToolRegistry, ToolSpec


class _Provider:
    """Returns the scripted responses in order; the last repeats."""

    model = "test-model"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = responses
        self.calls = 0

    def format_tools(
        self, tools: list[dict[str, Any]], withheld: frozenset[str] = frozenset()
    ) -> list[dict[str, Any]]:
        return tools

    def format_messages(self, messages: list[Message], **_kwargs: Any) -> list[Message]:
        return messages

    async def complete(
        self, system: Any, messages: Any, tools: Any, **kwargs: Any
    ) -> LLMResponse:
        response = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return response


def _end(text: str) -> LLMResponse:
    return LLMResponse(text=text, tool_calls=[], stop_reason="end_turn", usage=Usage())


class TestTheLoopConsultsTheFinalNudgeAtMostTwice:
    @staticmethod
    async def _run(
        responses: list[LLMResponse], nudge: Any, max_turns: int = 6
    ) -> tuple[LLMResponse, list[Message]]:
        messages: list[Message] = [cast(Message, {"role": "user", "content": "go"})]
        response = await run_agentic_loop(
            provider=cast(Any, _Provider(responses)),
            system=[],
            messages=messages,
            tools=[],
            tool_executor=ToolRegistry(),
            config=replace(LoopConfig(), max_turns=max_turns),
            cost=CostContext.none(),
            final_nudge=nudge,
        )
        return response, messages

    @pytest.mark.asyncio
    async def test_the_turn_a_nudge_bought_is_offered_to_it_once_more(self):
        seen: list[str | None] = []

        def nudge(response: LLMResponse) -> str | None:
            seen.append(response.text)
            return "[system: once more?]" if len(seen) == 2 else "[system: first?]"

        response, _ = await self._run(
            [_end("one"), _end("two"), _end("three"), _end("four")], nudge
        )
        assert seen == ["one", "two"]
        assert response.text == "three"

    @pytest.mark.asyncio
    async def test_a_none_on_the_second_consultation_returns_that_reply(self):
        seen: list[str | None] = []

        def nudge(response: LLMResponse) -> str | None:
            seen.append(response.text)
            return "[system: first?]" if len(seen) == 1 else None

        response, messages = await self._run(
            [_end("one"), _end("two"), _end("three")], nudge
        )
        assert seen == ["one", "two"]
        assert response.text == "two"
        assert messages[-1]["role"] == "agent"

    @pytest.mark.asyncio
    async def test_no_consultation_without_a_turn_left_to_answer_it(self):
        seen: list[str | None] = []

        def nudge(response: LLMResponse) -> str | None:
            seen.append(response.text)
            return "[system: again?]"

        response, _ = await self._run(
            [_end("one"), _end("two"), _end("three")], nudge, max_turns=2
        )
        assert seen == ["one"]
        assert response.text == "two"


# --- the pipeline's second question ---------------------------------------

_LIST_HEAD = (
    "Live facts closest to it — any this one makes untrue or out of date, "
    "retire now with memory_forget(ids=[…]); leave the ones still true:\n"
)


def _write(call_id: str, attribute: str) -> dict[str, Any]:
    return {
        "id": call_id,
        "name": "memory_write",
        "arguments": {
            "entity": "acme_corp",
            "attribute": attribute,
            "value": "v",
        },
    }


def _written(call_id: str, row: int, attribute: str, *listed: str) -> dict[str, Any]:
    content = f"Stored [#{row}]: acme_corp.{attribute}"
    if listed:
        content += "\n" + _LIST_HEAD + "\n".join(listed)
    return {"tool_call_id": call_id, "tool_name": "memory_write", "content": content}


_VIDEO = "  acme corp — target video length: 5-10 minutes [#1101, 2026-01-12]"
_STALE = "  acme corp — newsletter status: the issue went out [#2206, 2026-02-03]"
_PLAN = "  acme corp — newsletter plan: one issue a month [#2256, 2026-02-03]"


def _pass_rows() -> list[Message]:
    """A pass that wrote one fact listing #1101, then got the close's question."""
    return [
        cast(Message, {"role": "user", "content": "=== Catch up your memory ==="}),
        cast(Message, {"role": "agent", "tool_calls": [_write("w1", "demo_length")]}),
        cast(
            Message,
            {
                "role": "tool_result",
                "results": [_written("w1", 3320, "demo_length", _VIDEO)],
            },
        ),
        cast(Message, {"role": "agent", "text": "Caught up."}),
    ]


def _round(*results: dict[str, Any], calls: list[dict[str, Any]]) -> list[Message]:
    return [
        cast(Message, {"role": "agent", "tool_calls": calls}),
        cast(Message, {"role": "tool_result", "results": list(results)}),
        cast(Message, {"role": "agent", "text": "Done."}),
    ]


def _pipeline() -> SimpleNamespace:
    fake = SimpleNamespace()
    fake._neighbours_check = lambda c: MessagePipeline._neighbours_check(
        cast(MessagePipeline, fake), c
    )
    fake._round_neighbours_check = lambda c: MessagePipeline._round_neighbours_check(
        cast(MessagePipeline, fake), c
    )
    fake._gone_paths_check = MagicMock(return_value=None)
    fake._diary_refresh_check = MagicMock(return_value=None)
    return fake


class TestThePassAsksOnceMoreAboutWhatItsRoundWroteNear:
    _TRACE = "0a1b2c3d-0000-4000-8000-000000000000"

    def _close(self, fake: SimpleNamespace, ctx: _MessageState) -> str | None:
        return MessagePipeline._final_nudge(cast(MessagePipeline, fake), ctx, _end("x"))

    def _first(
        self, talker: str = "system", sender: str = "maintenance"
    ) -> tuple[SimpleNamespace, _MessageState, str | None]:
        fake = _pipeline()
        ctx = _MessageState(
            text="", sender=sender, talker=cast(Any, talker), trace_id=self._TRACE
        )
        ctx.session = cast(Session, SimpleNamespace(id="s", messages=_pass_rows()))
        ctx.user_msg_idx = 0
        first = self._close(fake, ctx)
        if first is not None:  # the loop appends the cue, then the round runs
            ctx.session.messages.append(
                cast(Message, {"role": "user", "content": first, "synthetic": True})
            )
        return fake, ctx, first

    def test_the_rounds_write_listing_a_new_live_fact_is_asked_about_once_more(self):
        fake, ctx, first = self._first()
        assert first is not None and "#1101" in first
        ctx.session.messages.extend(
            _round(
                _written("w2", 3330, "newsletter_plan", _VIDEO, _STALE),
                calls=[_write("w2", "newsletter_plan")],
            )
        )
        second = self._close(fake, ctx)
        assert second is not None
        assert second.startswith("[system: Your memory_write results this turn listed")
        assert "#2206" in second
        assert "#1101" not in second  # the first question named it

    def test_a_round_without_a_write_closes(self):
        fake, ctx, _ = self._first()
        ctx.session.messages.extend(
            _round(
                {
                    "tool_call_id": "f1",
                    "tool_name": "memory_forget",
                    "content": "Forgotten: #1101",
                },
                calls=[
                    {"id": "f1", "name": "memory_forget", "arguments": {"ids": [1101]}}
                ],
            )
        )
        assert self._close(fake, ctx) is None

    def test_a_fact_the_round_forgot_or_the_turn_wrote_is_not_asked(self):
        fake, ctx, _ = self._first()
        own = "  acme corp — demo length: 12 minutes [#3320, 2026-03-09]"
        ctx.session.messages.extend(
            _round(
                _written("w2", 3330, "newsletter_plan", _STALE, own, _PLAN),
                {
                    "tool_call_id": "f1",
                    "tool_name": "memory_forget",
                    "content": "Forgotten: #2206",
                },
                calls=[
                    _write("w2", "newsletter_plan"),
                    {"id": "f1", "name": "memory_forget", "arguments": {"ids": [2206]}},
                ],
            )
        )
        second = self._close(fake, ctx)
        assert second is not None
        assert "#2256" in second
        assert "#2206" not in second and "#3320" not in second
        assert "#1101" not in second

    def test_the_second_rounds_writes_get_no_third_question(self):
        """The loop consults at most twice; a third consultation would ask nothing either."""
        fake, ctx, _ = self._first()
        ctx.session.messages.extend(
            _round(
                _written("w2", 3330, "newsletter_plan", _STALE),
                calls=[_write("w2", "newsletter_plan")],
            )
        )
        assert self._close(fake, ctx) is not None
        assert self._close(fake, ctx) is None

    def test_a_first_close_that_asked_nothing_asks_nothing_after(self):
        fake = _pipeline()
        ctx = _MessageState(
            text="", sender="maintenance", talker="system", trace_id=self._TRACE
        )
        ctx.session = cast(
            Session,
            SimpleNamespace(
                id="s",
                messages=[
                    cast(Message, {"role": "user", "content": "=== Catch up ==="}),
                    cast(Message, {"role": "agent", "text": "Nothing new."}),
                ],
            ),
        )
        ctx.user_msg_idx = 0
        assert self._close(fake, ctx) is None
        assert self._close(fake, ctx) is None

    def test_a_diary_turn_is_asked_only_once_and_a_voice_turn_not_at_all(self):
        fake = _pipeline()
        fake._diary_refresh_check = MagicMock(
            return_value="[system: refresh CONTEXT.md]"
        )
        diary = _MessageState(
            text="",
            sender="nicolas",
            talker="user",
            trace_id=self._TRACE,
            force_compact=True,
        )
        diary.session = cast(Session, SimpleNamespace(id="s", messages=_pass_rows()))
        assert self._close(fake, diary) is not None
        assert self._close(fake, diary) is None
        voice = _MessageState(
            text="", sender="nicolas", talker="user", trace_id=self._TRACE
        )
        voice.session = cast(Session, SimpleNamespace(id="s", messages=_pass_rows()))
        assert self._close(fake, voice) is None


class TestTheTurnLoopWithTheRealPipelineNudge:
    """End to end through the loop: the pass closes after its second question is answered."""

    @pytest.mark.asyncio
    async def test_a_pass_whose_round_wrote_near_a_stale_fact_is_asked_twice_and_closes(
        self,
    ):
        rows = _pass_rows()[:-1]

        def memory_write(entity: str, attribute: str, value: str) -> str:
            listed = (_VIDEO,) if attribute == "demo_length" else (_VIDEO, _STALE)
            row = 3320 if attribute == "demo_length" else 3330
            return _written("x", row, attribute, *listed)["content"]

        reg = ToolRegistry()
        reg.register(
            ToolSpec(
                name="memory_write",
                description="w",
                input_schema={"type": "object"},
                function=memory_write,
            ),
            source="test",
        )
        responses = [
            LLMResponse(
                text=None,
                tool_calls=[
                    ToolCall(
                        id="w1",
                        name="memory_write",
                        arguments={
                            "entity": "acme_corp",
                            "attribute": "demo_length",
                            "value": "v",
                        },
                    )
                ],
                stop_reason="tool_use",
                usage=Usage(),
            ),
            _end("Caught up."),
            LLMResponse(
                text=None,
                tool_calls=[
                    ToolCall(
                        id="w2",
                        name="memory_write",
                        arguments={
                            "entity": "acme_corp",
                            "attribute": "newsletter_plan",
                            "value": "v",
                        },
                    )
                ],
                stop_reason="tool_use",
                usage=Usage(),
            ),
            _end("Done."),
            _end("Retired nothing more."),
            _end("never reached"),
        ]
        fake = _pipeline()
        ctx = _MessageState(
            text="", sender="maintenance", talker="system", trace_id="t" * 32
        )
        session_rows = [rows[0]]
        ctx.session = cast(Session, SimpleNamespace(id="s", messages=session_rows))
        ctx.user_msg_idx = 0
        response = await run_agentic_loop(
            provider=cast(Any, _Provider(responses)),
            system=[],
            messages=session_rows,
            tools=reg.get_schemas(),
            tool_executor=reg,
            config=replace(LoopConfig(), max_turns=10),
            cost=CostContext.none(),
            final_nudge=lambda r: MessagePipeline._final_nudge(
                cast(MessagePipeline, fake), ctx, r
            ),
        )
        cues = [
            m["content"]
            for m in session_rows
            if m["role"] == "user" and m.get("synthetic")
        ]
        assert len(cues) == 2
        assert "#1101" in cues[0] and "#2206" in cues[1] and "#1101" not in cues[1]
        assert response.text == "Retired nothing more."
