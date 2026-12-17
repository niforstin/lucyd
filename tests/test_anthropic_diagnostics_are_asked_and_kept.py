"""The agent's Anthropic calls ask for the API's own diagnostics and keep what comes back.

Anthropic's cache diagnostics (beta cache-diagnosis-2026-04-07: a request names
the response it extends as ``diagnostics.previous_message_id``, the response's
``diagnostics.cache_miss_reason`` says why its cache missed) and the thinking
binding controls (beta thinking-binding-controls-2026-08-01: the response's
``input_transformations`` lists what the API changed in the request, such as a
thinking block it dropped). Both are read off each response, logged when they
report something, and metered. A beta the API refuses (a 400 naming it) is
dropped inside the same call, which goes again without it, and stays off until
the next start: a diagnostic must never cost a turn. A refusal's category is
kept with the call, not only logged.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

anthropic = pytest.importorskip("anthropic")

from providers import LLMResponse, Usage  # noqa: E402
from providers.anthropic import AnthropicProvider  # noqa: E402

CACHE = "cache-diagnosis-2026-04-07"
BINDING = "thinking-binding-controls-2026-08-01"


def _message(**extra: Any) -> dict[str, Any]:
    return {
        "id": "msg_2",
        "type": "message",
        "role": "assistant",
        "model": "claude-fable-5-2",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 1},
        **extra,
    }


def _sse(message: dict[str, Any]) -> bytes:
    start = dict(message, content=[], stop_reason=None)
    events = [
        ("message_start", {"type": "message_start", "message": start}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "hi"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": message["stop_reason"], "stop_sequence": None},
                "usage": {"output_tokens": 1},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {n}\ndata: {json.dumps(d)}\n\n" for n, d in events).encode()


def _provider(
    answers: list[httpx.Response], seen: list[httpx.Request]
) -> AnthropicProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return answers.pop(0)

    p = AnthropicProvider(
        api_key="k",
        model="claude-fable-5-2",
        cache_control=True,
        cache_ttl="1h",
        thinking_mode="adaptive",
        thinking_effort="low",
    )
    p.client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return p


def _ok(**extra: Any) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=_sse(_message(**extra)),
    )


def _betas(request: httpx.Request) -> set[str]:
    return {
        b.strip()
        for b in request.headers.get("anthropic-beta", "").split(",")
        if b.strip()
    }


@pytest.mark.asyncio
async def test_a_call_asks_for_both_diagnostics_naming_the_response_it_extends():
    seen: list[httpx.Request] = []
    p = _provider([_ok()], seen)
    await p.complete(
        [], [{"role": "user", "content": "hi"}], [], previous_message_id="msg_1"
    )

    assert _betas(seen[0]) == {CACHE, BINDING}
    assert json.loads(seen[0].content)["diagnostics"] == {
        "previous_message_id": "msg_1"
    }


@pytest.mark.asyncio
async def test_the_first_call_of_a_conversation_names_none():
    seen: list[httpx.Request] = []
    p = _provider([_ok()], seen)
    await p.complete([], [{"role": "user", "content": "hi"}], [])

    assert json.loads(seen[0].content)["diagnostics"] == {"previous_message_id": None}


@pytest.mark.asyncio
async def test_the_answers_are_read_off_the_response():
    seen: list[httpx.Request] = []
    p = _provider(
        [
            _ok(
                diagnostics={"cache_miss_reason": {"type": "system_changed"}},
                input_transformations=[
                    {"type": "thinking_block_dropped"},
                    {"type": "x"},
                ],
            )
        ],
        seen,
    )
    r = await p.complete([], [{"role": "user", "content": "hi"}], [])

    assert r.message_id == "msg_2"
    assert r.cache_miss_reason == "system_changed"
    assert r.input_transformations == 2


@pytest.mark.asyncio
async def test_no_divergence_and_a_pending_comparison_read_as_such():
    seen: list[httpx.Request] = []
    p = _provider(
        [_ok(diagnostics=None), _ok(diagnostics={"cache_miss_reason": None})], seen
    )
    first = await p.complete([], [{"role": "user", "content": "hi"}], [])
    second = await p.complete([], [{"role": "user", "content": "hi"}], [])

    assert first.cache_miss_reason == ""
    assert second.cache_miss_reason == "pending"


@pytest.mark.asyncio
async def test_a_refused_beta_is_dropped_in_the_same_call_and_stays_off():
    seen: list[httpx.Request] = []
    refusal = httpx.Response(
        400,
        json={
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": f"Unexpected value(s) `{CACHE}` for the `anthropic-beta` header.",
            },
        },
    )
    p = _provider([refusal, _ok(), _ok()], seen)

    r = await p.complete(
        [], [{"role": "user", "content": "hi"}], [], previous_message_id="msg_1"
    )
    assert r.text == "hi"  # the turn did not pay for it
    assert len(seen) == 2
    assert _betas(seen[1]) == {BINDING}
    assert "diagnostics" not in json.loads(seen[1].content)

    await p.complete([], [{"role": "user", "content": "hi"}], [])
    assert _betas(seen[2]) == {BINDING}  # off until the next start


@pytest.mark.asyncio
async def test_a_refusal_that_names_no_beta_but_passes_without_them_drops_them():
    seen: list[httpx.Request] = []
    unnamed = httpx.Response(
        400,
        json={
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "invalid beta flag"},
        },
    )
    p = _provider([unnamed, _ok(), _ok()], seen)

    r = await p.complete([], [{"role": "user", "content": "hi"}], [])
    assert r.text == "hi"
    assert _betas(seen[1]) == set()
    await p.complete([], [{"role": "user", "content": "hi"}], [])
    assert _betas(seen[2]) == set()


@pytest.mark.asyncio
async def test_any_other_refusal_stays_the_apis_and_keeps_the_diagnostics():
    seen: list[httpx.Request] = []

    def other() -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "messages: roles must alternate",
                },
            },
        )

    p = _provider([other(), other(), _ok()], seen)

    with pytest.raises(anthropic.BadRequestError):
        await p.complete([], [{"role": "user", "content": "hi"}], [])
    assert len(seen) == 2  # once more without the betas, refused the same way
    await p.complete([], [{"role": "user", "content": "hi"}], [])
    assert _betas(seen[2]) == {CACHE, BINDING}


@pytest.mark.asyncio
async def test_a_refusals_category_is_kept_with_the_call():
    seen: list[httpx.Request] = []
    p = _provider(
        [
            _ok(
                stop_reason="refusal",
                stop_details={
                    "type": "refusal",
                    "category": "cyber",
                    "explanation": None,
                },
            )
        ],
        seen,
    )
    r = await p.complete([], [{"role": "user", "content": "hi"}], [])

    assert r.stop_reason == "refusal"
    assert r.refusal_category == "cyber"


def test_a_row_keeps_the_id_of_the_response_that_made_it():
    r = LLMResponse(
        text="hi",
        tool_calls=[],
        stop_reason="end_turn",
        usage=Usage(),
        message_id="msg_9",
    )
    assert r.to_internal_message("claude-fable-5-2")["message_id"] == "msg_9"


class _Provider:
    """A tool-less scripted provider that records each call's keyword arguments."""

    provider_name = "anthropic"
    model = "claude-fable-5-2"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.kwargs: list[dict[str, Any]] = []

    @property
    def capabilities(self) -> Any:
        from providers import ModelCapabilities

        return ModelCapabilities(supports_tools=True, max_context_tokens=200_000)

    def format_tools(
        self, tools: list[dict[str, Any]], withheld: frozenset[str] = frozenset()
    ) -> list[dict[str, Any]]:
        return tools

    def format_messages(self, messages: Any, **_: object) -> Any:
        return list(messages)

    async def complete(
        self, system: Any, messages: Any, tools: Any, **kwargs: Any
    ) -> LLMResponse:
        self.kwargs.append(kwargs)
        return self.responses.pop(0)


class _Metering:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    async def record(self, **kwargs: Any) -> float:
        self.rows.append(kwargs)
        return 0.0


@pytest.mark.asyncio
async def test_the_loop_names_the_last_response_and_meters_the_answers():
    from agentic import LoopConfig, run_agentic_loop
    from providers import CostContext, ToolCall
    from tools import ToolRegistry, ToolSpec

    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="echo",
            description="echo",
            input_schema={"type": "object", "properties": {}},
            function=lambda: "ok",
        ),
        source="test",
    )
    first = LLMResponse(
        text=None,
        tool_calls=[ToolCall(id="t1", name="echo", arguments={})],
        stop_reason="tool_use",
        usage=Usage(input_tokens=1),
        message_id="msg_a",
        cache_miss_reason="tools_changed",
        input_transformations=1,
    )
    second = LLMResponse(
        text="done",
        tool_calls=[],
        stop_reason="end_turn",
        usage=Usage(input_tokens=1),
        message_id="msg_b",
    )
    provider = _Provider([first, second])
    metering = _Metering()
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "earlier"},
        {"role": "agent", "text": "earlier reply", "message_id": "msg_0"},
        {"role": "user", "content": "now"},
    ]
    await run_agentic_loop(
        provider=provider,
        system=[],
        messages=messages,  # type: ignore[arg-type]
        tools=reg.get_schemas(),
        tool_executor=reg,
        config=LoopConfig(max_turns=4),
        cost=CostContext(
            metering=metering,
            session_id="s",
            model_name="m",  # type: ignore[arg-type]
            cost_rates=[1.0, 1.0, 0.1, 1.0, 1.0],
            provider_name="anthropic",
        ),
    )

    assert [k.get("previous_message_id") for k in provider.kwargs] == ["msg_0", "msg_a"]
    assert metering.rows[0]["cache_miss_reason"] == "tools_changed"
    assert metering.rows[0]["input_transformations"] == 1
    assert metering.rows[1]["cache_miss_reason"] == ""


@pytest.mark.asyncio
async def test_a_denial_for_money_is_no_beta_refusal():
    from providers import OutOfCredit

    seen: list[httpx.Request] = []
    denial = httpx.Response(
        402,
        json={
            "type": "error",
            "error": {"type": "billing_error", "message": "credit balance is too low"},
        },
    )
    p = _provider([denial, _ok()], seen)

    with pytest.raises(OutOfCredit):
        await p.complete([], [{"role": "user", "content": "hi"}], [])
    assert len(seen) == 1
    await p.complete([], [{"role": "user", "content": "hi"}], [])
    assert _betas(seen[1]) == {CACHE, BINDING}
