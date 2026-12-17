"""OpenAI's reasoning models on the Responses API (providers/openai_responses.py).

The real SDK client runs over an httpx mock transport: each test reads the JSON
body the SDK put on the wire and answers with a recorded response shape (the
item types, ids, phase and usage details OpenAI returns; the text is made up).
No network, no key.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import openai
import pytest

from agentic import LoopConfig, run_agentic_loop, run_single_shot
from metering import usage_cost
from providers import create_provider
from providers.openai_responses import OpenAIResponsesProvider
from tools import ToolRegistry, ToolSpec

_LOOP = LoopConfig(timeout=60.0, api_retries=0, api_retry_base_delay=0.0)
_BREAKPOINT = {"mode": "explicit"}


def _text(text: str, breakpoint: bool = False) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "input_text", "text": text}
    if breakpoint:
        block["prompt_cache_breakpoint"] = _BREAKPOINT
    return block


def _user(text: str, breakpoint: bool = False) -> dict[str, Any]:
    return {"role": "user", "content": [_text(text, breakpoint)]}


def _developer(text: str) -> dict[str, Any]:
    return {"role": "developer", "content": [_text(text, breakpoint=True)]}


def _breakpoints(items: list[dict[str, Any]]) -> int:
    return json.dumps(items).count('"prompt_cache_breakpoint"')


_REASONING = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [{"type": "summary_text", "text": "Read the note first."}],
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
_CALL = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_1",
    "name": "echo",
    "arguments": '{"text": "hi"}',
    "status": "completed",
}


def _answer(text: str, phase: str = "final_answer") -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_2",
        "role": "assistant",
        "status": "completed",
        "phase": phase,
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _response(
    output: list[dict[str, Any]],
    *,
    status: str = "completed",
    incomplete: str | None = None,
    usage: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "gpt-test",
        "status": status,
        "output": output,
        "incomplete_details": {"reason": incomplete} if incomplete else None,
        "error": None,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": usage
        or {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 10,
            "output_tokens_details": {"reasoning_tokens": 5},
            "total_tokens": 110,
        },
        **extra,
    }


class _Wire:
    """The SDK's HTTP boundary: records each request body, answers in order."""

    def __init__(self, *responses: dict[str, Any]) -> None:
        self.bodies: list[dict[str, Any]] = []
        self._responses = list(responses)

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/responses")
        self.bodies.append(json.loads(request.content))
        return httpx.Response(200, json=self._responses.pop(0))


def _provider(wire: _Wire, **kw: Any) -> OpenAIResponsesProvider:
    p = OpenAIResponsesProvider(api_key="test-key", model="gpt-test", **kw)
    p.client = openai.OpenAI(
        api_key="test-key",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(wire.handler)),
    )
    return p


async def _complete(
    p: OpenAIResponsesProvider, messages: list[Any], scope: Any = "loop"
) -> Any:
    return await p.complete(
        p.format_system([{"text": "persona", "tier": "stable"}], cache_scope=scope),
        p.format_messages(messages, cache_scope=scope),
        [],
    )


def _registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="echo",
            description="echo tool",
            input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
            function=lambda text="": f"echo:{text}",
        ),
        source="test",
    )
    return reg


class TestTheRequest:
    @pytest.mark.asyncio
    async def test_the_effort_and_summary_configured_go_out_in_the_request(self):
        wire = _Wire(_response([_answer("hi")]))
        p = _provider(wire, thinking_effort="medium", thinking_display="auto")
        await _complete(p, [{"role": "user", "content": "hello"}])
        assert wire.bodies[0]["reasoning"] == {"effort": "medium", "summary": "auto"}

    @pytest.mark.asyncio
    async def test_no_reasoning_parameter_goes_out_when_neither_is_configured(self):
        wire = _Wire(_response([_answer("hi")]))
        await _complete(_provider(wire), [{"role": "user", "content": "hello"}])
        assert "reasoning" not in wire.bodies[0]

    @pytest.mark.asyncio
    async def test_every_request_is_stateless_and_asks_for_the_encrypted_reasoning(
        self,
    ):
        wire = _Wire(_response([_answer("hi")]))
        await _complete(
            _provider(wire, max_tokens=128000), [{"role": "user", "content": "hello"}]
        )
        body = wire.bodies[0]
        assert body["store"] is False
        assert body["include"] == ["reasoning.encrypted_content"]
        assert body["max_output_tokens"] == 128000
        assert body["model"] == "gpt-test"

    def test_tools_go_out_flat_and_never_strict(self):
        p = OpenAIResponsesProvider(api_key="k", model="m")
        schema = {"type": "object", "properties": {"x": {"type": "string"}}}
        assert p.format_tools(
            [{"name": "echo", "description": "d", "input_schema": schema}]
        ) == [
            {
                "type": "function",
                "name": "echo",
                "description": "d",
                "parameters": schema,
                "strict": False,
            }
        ]

    def test_images_go_out_as_input_image_data_urls_before_the_text(self):
        p = OpenAIResponsesProvider(api_key="k", model="m")
        items = p.format_messages(
            [
                {
                    "role": "user",
                    "content": "what is this",
                    "_image_blocks": [
                        {"type": "image", "media_type": "image/png", "data": "QUJD"}
                    ],
                }
            ]
        )
        assert items == [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,QUJD",
                        "detail": "auto",
                    },
                    _text("what is this", breakpoint=True),
                ],
            }
        ]

    def test_the_cache_lifetime_is_the_servers_default_retention(self):
        p = OpenAIResponsesProvider(api_key="k", model="m")
        assert [p.cache_lifetime(s) for s in ("conversation", "loop", "none")] == [
            1800.0
        ] * 3

    def test_with_the_12h_retention_a_conversation_entry_lives_12_hours(self):
        p = OpenAIResponsesProvider(api_key="k", model="m", cache_ttl="12h")
        assert [p.cache_lifetime(s) for s in ("conversation", "loop", "none")] == [
            43200.0,
            1800.0,
            1800.0,
        ]

    @pytest.mark.parametrize(
        "scope, sent",
        [
            ("conversation", {"ttl": "12h"}),
            ("loop", None),
            ("none", {"mode": "explicit"}),
        ],
    )
    @pytest.mark.asyncio
    async def test_only_a_conversation_turn_asks_for_the_configured_cache_retention(
        self, scope, sent
    ):
        """The user's reply gaps outlast the 30-minute default; a pass or helper reads
        its own entry within seconds, so the 2x-priced 12h write buys it nothing."""
        wire = _Wire(_response([_answer("hi")]))
        await _complete(
            _provider(wire, cache_ttl="12h"),
            [{"role": "user", "content": "x"}],
            scope=scope,
        )
        assert wire.bodies[0].get("prompt_cache_options") == sent

    @pytest.mark.parametrize("scope", ["conversation", "loop"])
    @pytest.mark.asyncio
    async def test_the_system_prompt_is_the_first_input_item_a_developer_message(
        self, scope
    ):
        """Top-level instructions sit after the input on GPT-6.2 and later,
        beyond every cache breakpoint, and bill uncached on every call."""
        wire = _Wire(_response([_answer("hi")]))
        await _complete(_provider(wire), [{"role": "user", "content": "x"}], scope)
        body = wire.bodies[0]
        assert "instructions" not in body
        assert body["input"][0] == _developer("persona")

    @pytest.mark.asyncio
    async def test_a_compaction_request_writes_nothing_to_the_cache(self):
        """Its transcript is never read back: explicit mode with no breakpoint."""
        wire = _Wire(_response([_answer("summary")]))
        await _complete(
            _provider(wire, cache_ttl="12h"),
            [{"role": "user", "content": "the transcript"}],
            "none",
        )
        body = wire.bodies[0]
        assert body["prompt_cache_options"] == {"mode": "explicit"}
        assert _breakpoints(body["input"]) == 0


class TestReasoningCarriesThroughATurn:
    @pytest.mark.asyncio
    async def test_the_reasoning_that_chose_a_tool_call_reaches_the_call_that_reads_its_result(
        self,
    ):
        wire = _Wire(
            _response([_REASONING, _COMMENTARY, _CALL]),
            _response([_answer("It said hi.")]),
        )
        p = _provider(wire, thinking_effort="medium")
        messages: list[Any] = [{"role": "user", "content": "run echo"}]
        reg = _registry()
        result = await run_agentic_loop(
            p,
            p.format_system([{"text": "persona", "tier": "stable"}]),
            messages,
            reg.get_schemas(),
            reg,
            config=_LOOP,
            trailer="[recall: nothing]",
        )
        assert result.text == "It said hi."
        second = wire.bodies[1]["input"]
        assert [i.get("type", i.get("role")) for i in second] == [
            "developer",
            "user",
            "user",
            "reasoning",
            "message",
            "function_call",
            "function_call_output",
        ]
        assert second[3] == _REASONING
        assert second[4]["phase"] == "commentary"
        assert second[5]["call_id"] == second[6]["call_id"] == "call_1"
        assert second[6]["output"] == "echo:hi"
        assert messages[1]["output_items"] == [_REASONING, _COMMENTARY, _CALL]

    @pytest.mark.asyncio
    async def test_each_call_of_a_turn_begins_with_the_previous_calls_input_unchanged(
        self,
    ):
        """The API drops a replayed reasoning item whose prefix changed
        (prefix_mismatch) and reads a cache entry only at a prefix it has seen:
        the trailer stays right after the turn's opening row on every call, and
        a hint row the loop appends (here the LoopGuard nudge) moves nothing."""
        wire = _Wire(
            _response([_REASONING, _CALL]),
            _response(
                [dict(_REASONING, id="rs_2"), dict(_CALL, id="fc_2", call_id="call_2")]
            ),
            _response([_answer("done")]),
        )
        p = _provider(wire)
        reg = _registry()
        messages: list[Any] = [
            {"role": "user", "content": "earlier"},
            {"role": "agent", "text": "earlier reply"},
            {"role": "user", "content": "run echo twice"},
        ]
        await run_agentic_loop(
            p,
            p.format_system([{"text": "persona", "tier": "stable"}]),
            messages,
            reg.get_schemas(),
            reg,
            config=LoopConfig(
                timeout=60.0,
                api_retries=0,
                api_retry_base_delay=0.0,
                max_turns=4,
                loop_guard_repeat_limit=2,
            ),
            trailer="[recall: nothing]",
        )
        calls = [b["input"] for b in wire.bodies]
        assert len(calls) == 3
        for earlier, later in zip(calls, calls[1:]):
            assert later[: len(earlier)] == earlier
        assert calls[0][-2:] == [
            _user("run echo twice", breakpoint=True),
            _user("[recall: nothing]"),
        ]
        assert sum(i == _user("[recall: nothing]") for i in calls[-1]) == 1
        assert any("identical arguments" in json.dumps(i) for i in calls[-1]), (
            "the hint row the trailer must not follow"
        )

    @pytest.mark.asyncio
    async def test_the_next_turn_reads_the_last_turn_through_its_opening_row(self):
        """The turn's opening row ends with an explicit breakpoint, so the next
        turn, whose input lacks this turn's trailer, still has a cache entry to
        read up to it. Only the current opening row and the system prompt carry
        one: with the implicit write that is three of the four a request may make."""
        wire = _Wire(_response([_answer("one")]), _response([_answer("two")]))
        p = _provider(wire)
        system = p.format_system([{"text": "persona", "tier": "stable"}])
        messages: list[Any] = [{"role": "user", "content": "first"}]
        await run_agentic_loop(
            p, system, messages, [], _registry(), config=_LOOP, trailer="[t1]"
        )
        messages.append({"role": "user", "content": "second"})
        await run_agentic_loop(
            p, system, messages, [], _registry(), config=_LOOP, trailer="[t2]"
        )
        first, second = (b["input"] for b in wire.bodies)
        assert first[1] == _user("first", breakpoint=True)
        assert second[1] == _user("first")
        assert second[-2:] == [_user("second", breakpoint=True), _user("[t2]")]
        assert _breakpoints(first) == _breakpoints(second) == 2

    def test_a_turn_opened_on_a_row_this_provider_wrote_keeps_the_trailer_after_it(
        self,
    ):
        from messages import mark_turn_opener

        p = OpenAIResponsesProvider(api_key="k", model="m")
        messages: list[Any] = [
            {"role": "user", "content": "go"},
            {
                "role": "agent",
                "model": "m",
                "text": "Looking.",
                "output_items": [_REASONING, _COMMENTARY],
            },
        ]
        mark_turn_opener(messages)
        messages.append(
            {"role": "user", "content": "[system: hint]", "synthetic": True}
        )
        items = p.format_messages(messages, trailer="[t]")
        assert items[1:4] == [_REASONING, _COMMENTARY, _user("[t]")]
        assert items[-1] == _user("[system: hint]")

    @pytest.mark.asyncio
    async def test_a_single_shot_after_a_loop_puts_its_trailer_after_its_own_row(self):
        wire = _Wire(_response([_answer("one")]), _response([_answer("two")]))
        p = _provider(wire)
        system = p.format_system([{"text": "persona", "tier": "stable"}])
        messages: list[Any] = [{"role": "user", "content": "first"}]
        await run_agentic_loop(
            p, system, messages, [], _registry(), config=_LOOP, trailer="[t1]"
        )
        messages.append({"role": "user", "content": "second"})
        await run_single_shot(
            p, system, messages, [], _registry(), config=_LOOP, trailer="[t2]"
        )
        assert wire.bodies[1]["input"][-2:] == [
            _user("second", breakpoint=True),
            _user("[t2]"),
        ]

    @pytest.mark.asyncio
    async def test_the_reasoning_summary_is_stored_as_thinking(self):
        wire = _Wire(_response([_REASONING, _answer("hi")]))
        result = await _complete(
            _provider(wire, thinking_display="auto"),
            [{"role": "user", "content": "hello"}],
        )
        assert result.thinking == "Read the note first."
        assert (
            result.to_internal_message("test-model")["thinking"]
            == "Read the note first."
        )

    def test_a_history_another_provider_wrote_replays_its_calls_paired_and_no_thinking(
        self,
    ):
        p = OpenAIResponsesProvider(api_key="k", model="m")
        items = p.format_messages(
            [
                {"role": "user", "content": "check it"},
                {
                    "role": "agent",
                    "text": "On it.",
                    "thinking": "plan",
                    "thinking_block": {
                        "type": "thinking",
                        "thinking": "plan",
                        "signature": "sig",
                    },
                    "tool_calls": [
                        {"id": "toolu_01A", "name": "echo", "arguments": {"text": "x"}}
                    ],
                },
                {
                    "role": "tool_result",
                    "results": [
                        {
                            "tool_call_id": "toolu_01A",
                            "tool_name": "echo",
                            "content": "ok",
                        }
                    ],
                },
                {"role": "agent", "text": "Done."},
            ]
        )
        assert items == [
            _user("check it"),
            {"role": "assistant", "content": "On it."},
            {
                "type": "function_call",
                "call_id": "toolu_01A",
                "name": "echo",
                "arguments": '{"text": "x"}',
            },
            {"type": "function_call_output", "call_id": "toolu_01A", "output": "ok"},
            {"role": "assistant", "content": "Done."},
        ]


class TestTheResponse:
    @pytest.mark.parametrize(
        "output, incomplete",
        [
            (
                [
                    {
                        "type": "message",
                        "id": "msg_r",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "refusal", "refusal": "I can't."}],
                    }
                ],
                None,
            ),
            ([], "content_filter"),
        ],
        ids=["refusal-content", "content-filter"],
    )
    @pytest.mark.asyncio
    async def test_a_declined_request_ends_on_stop_reason_refusal(
        self, output, incomplete
    ):
        status = "incomplete" if incomplete else "completed"
        wire = _Wire(_response(output, status=status, incomplete=incomplete))
        result = await _complete(_provider(wire), [{"role": "user", "content": "x"}])
        assert result.stop_reason == "refusal"

    @pytest.mark.asyncio
    async def test_a_response_cut_at_max_output_tokens_reads_as_max_tokens(self):
        wire = _Wire(
            _response([_REASONING], status="incomplete", incomplete="max_output_tokens")
        )
        result = await _complete(_provider(wire), [{"role": "user", "content": "x"}])
        assert result.stop_reason == "max_tokens"

    @pytest.mark.asyncio
    async def test_a_response_that_failed_raises(self):
        wire = _Wire(
            _response(
                [], status="failed", error={"code": "server_error", "message": "boom"}
            )
        )
        with pytest.raises(RuntimeError, match="failed"):
            await _complete(_provider(wire), [{"role": "user", "content": "x"}])

    @pytest.mark.asyncio
    async def test_cache_reads_and_writes_are_carved_out_of_the_prompt_and_billed_at_their_rates(
        self,
    ):
        usage = {
            "input_tokens": 12000,
            "input_tokens_details": {"cached_tokens": 4000, "cache_write_tokens": 7000},
            "output_tokens": 300,
            "output_tokens_details": {"reasoning_tokens": 200},
            "total_tokens": 12300,
        }
        wire = _Wire(_response([_answer("hi")], usage=usage))
        result = await _complete(_provider(wire), [{"role": "user", "content": "x"}])
        u = result.usage
        assert u.cache_write_1h_tokens == 0
        assert (u.input_tokens, u.cache_read_tokens, u.cache_write_tokens) == (
            1000,
            4000,
            7000,
        )
        assert u.output_tokens == 300
        assert u.context_tokens == 12000
        # $8 in, $40 out, $0.40 cache read, $10 cache write per MTok
        assert usage_cost(u, [8.0, 40.0, 0.4, 10.0]) == pytest.approx(
            (1000 * 8 + 300 * 40 + 4000 * 0.4 + 7000 * 10) / 1e6
        )

    @pytest.mark.asyncio
    async def test_12h_cache_writes_bill_at_the_fifth_rate(self):
        usage = {
            "input_tokens": 10000,
            "input_tokens_details": {
                "cached_tokens": 0,
                "cache_write_tokens": 9000,
                "cache_write_tokens_details": {
                    "ttl_30m_tokens": 1000,
                    "ttl_12h_tokens": 8000,
                },
            },
            "output_tokens": 100,
            "output_tokens_details": {"reasoning_tokens": 50},
            "total_tokens": 10100,
        }
        wire = _Wire(_response([_answer("hi")], usage=usage))
        u = (await _complete(_provider(wire), [{"role": "user", "content": "x"}])).usage
        assert (u.input_tokens, u.cache_write_tokens, u.cache_write_1h_tokens) == (
            1000,
            9000,
            8000,
        )
        # $2 in, $10 out, $0.10 read, $2.50 30-minute write, $5 12-hour write
        assert usage_cost(u, [2.0, 10.0, 0.1, 2.5, 5.0]) == pytest.approx(
            (1000 * 2 + 100 * 10 + 1000 * 2.5 + 8000 * 5) / 1e6
        )

    @pytest.mark.asyncio
    async def test_dropped_replayed_items_are_logged_with_their_reasons(self, caplog):
        wire = _Wire(
            _response(
                [_answer("hi")],
                input_transformations=[
                    {"item_id": "rs_0", "reason": "organization_mismatch"},
                    {"item_id": "rs_9", "reason": "turn_boundary"},
                ],
            )
        )
        with caplog.at_level(logging.INFO, logger="providers.openai_responses"):
            await _complete(_provider(wire), [{"role": "user", "content": "x"}])
        assert (
            "OpenAI dropped 2 replayed input items: organization_mismatch, turn_boundary"
            in caplog.messages
        )


class TestConfiguration:
    def test_api_responses_builds_this_provider_with_its_keys(self):
        p = create_provider(
            {
                "provider": "openai",
                "api": "responses",
                "model": "gpt-test",
                "max_tokens": 128000,
                "thinking_effort": "medium",
                "thinking_display": "auto",
                "cache_ttl": "12h",
                "supports_vision": True,
            },
            api_key="k",
        )
        assert isinstance(p, OpenAIResponsesProvider)
        assert p.cache_ttl == "12h"
        assert (p.model, p.max_tokens, p.thinking_effort, p.thinking_display) == (
            "gpt-test",
            128000,
            "medium",
            "auto",
        )
        assert p.capabilities.supports_vision is True
        assert p.provider_name == "openai"

    def test_an_unknown_api_is_refused(self):
        with pytest.raises(ValueError, match="api = 'respones'"):
            create_provider(
                {"provider": "openai", "api": "respones", "model": "m"}, api_key="k"
            )

    @pytest.mark.parametrize(
        "key, value",
        [
            ("thinking_effort", "maximum"),
            ("thinking_display", "summarized"),
            ("cache_ttl", "1h"),
        ],
    )
    def test_a_value_the_sdk_does_not_name_is_refused(self, key, value):
        with pytest.raises(ValueError, match=key):
            OpenAIResponsesProvider(api_key="k", model="m", **{key: value})

    def test_sdk_backed_sets_come_from_the_sdk(self):
        from typing import get_args

        from openai.types.shared import Reasoning, ReasoningEffort

        from providers import openai_responses as m

        assert m._EFFORT_LEVELS == get_args(get_args(ReasoningEffort)[0])
        assert m._SUMMARY_MODES == get_args(
            get_args(Reasoning.model_fields["summary"].annotation)[0]
        )
