"""A key switch in the middle of a turn: the turn goes on with the next key, and its thinking stays valid.

A key switch does not drop the turn: the denied call goes to key B and the
turn goes on. What B is sent must keep every thinking block B gets
back valid on Claude Fable 5.2, whose prefix check refuses a block whose prefix
changed. Key A's rows of the turn go to B as they were returned without their
thinking, on the retried call and on every later call alike (rows rebuilt from
text and tool calls would differ where a text sits between tool calls or a tool
block carries a ``caller``), and no
request to B carries a block A signed, however it reaches B (a transient error
on B right after the denial resends the request formatted for A).
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any

import pytest

from messages import mark_turn_opener
from providers import LLMResponse, OutOfCredit, ToolCall, Usage
from providers.anthropic import AnthropicProvider
from providers.key_pool import KeyPool, KeyState

MODEL = "claude-fable-5-2"
TRAILER = "[recall: this turn]"


class _Scripted(AnthropicProvider):
    """A pool member answering from a script, recording each request it is sent."""

    def __init__(self, env: str, script: list[Any]) -> None:
        super().__init__(
            api_key="k",
            model=MODEL,
            cache_control=True,
            cache_ttl="1h",
            provider_name="anthropic",
            key_env=env,
        )
        self.script = script
        self.requests: list[list[dict[str, Any]]] = []

    async def complete(
        self, system: Any, messages: Any, tools: Any, **kw: Any
    ) -> LLMResponse:
        self.requests.append(json.loads(json.dumps(messages)))
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        calls = [b for b in step if b["type"] == "tool_use"]
        return LLMResponse(
            text="".join(b["text"] for b in step if b["type"] == "text") or None,
            tool_calls=[
                ToolCall(id=b["id"], name=b["name"], arguments=b["input"])
                for b in calls
            ],
            stop_reason="tool_use" if calls else "end_turn",
            usage=Usage(),
            model=MODEL,
            _content_blocks=step,
        )


def _bare(item: Any) -> Any:
    if isinstance(item, dict):
        return {k: _bare(v) for k, v in item.items() if k != "cache_control"}
    if isinstance(item, list):
        return [_bare(v) for v in item]
    return item


def _thinking_with_prefix(request: list[dict[str, Any]]) -> dict[str, str]:
    out = {}
    for i, m in enumerate(request):
        for j, b in enumerate(m["content"] if isinstance(m["content"], list) else []):
            if b.get("type") == "thinking":
                out[b["signature"]] = json.dumps(
                    _bare(request[:i]) + [_bare(m["content"][:j])], sort_keys=True
                )
    return out


A_ROW = [
    {"type": "thinking", "thinking": "plan", "signature": "sig-a1"},
    {"type": "text", "text": "first"},
    {
        "type": "tool_use",
        "id": "t1",
        "name": "read",
        "input": {"path": "x"},
        "caller": {"type": "direct"},
    },
    {"type": "text", "text": "and then"},
    {"type": "tool_use", "id": "t2", "name": "read", "input": {"path": "y"}},
]
B_ROW = [
    {"type": "thinking", "thinking": "next", "signature": "sig-b1"},
    {"type": "tool_use", "id": "t3", "name": "read", "input": {"path": "z"}},
]
B_END = [
    {"type": "thinking", "thinking": "done", "signature": "sig-b2"},
    {"type": "text", "text": "done"},
]


def _results(*ids: str) -> dict[str, Any]:
    return {
        "role": "tool_result",
        "results": [
            {"tool_call_id": i, "tool_name": "read", "content": "ok"} for i in ids
        ],
    }


async def _turn(tmp_path: Path, b_script: list[Any]) -> tuple[_Scripted, _Scripted]:
    a = _Scripted("KEY_A", [A_ROW, OutOfCredit("402 billing_error", None)])
    b = _Scripted("KEY_B", b_script)
    state = KeyState(tmp_path / "key-pool.json")
    for env in ("KEY_A", "KEY_B"):
        state.load_signed(env, env)
    pool = KeyPool("primary", [("KEY_A", a), ("KEY_B", b)], state)
    system = pool.format_system([{"text": "persona", "tier": "stable"}])
    messages: list[Any] = [{"role": "user", "content": "check three files"}]
    mark_turn_opener(messages)
    for results in (("t1", "t2"), ("t3",), ()):
        request = pool.format_messages(
            messages, cache_scope="conversation", trailer=TRAILER
        )
        try:
            response = await pool.complete(system, request, [])
        except RuntimeError:
            # The loop's retry of a transient error sends the same request again.
            response = await pool.complete(system, request, [])
        messages.append(response.to_internal_message(MODEL))
        if results:
            messages.append(_results(*results))
    return a, b


class TestTheTurnGoesOnWithTheNextKey:
    @pytest.mark.asyncio
    async def test_every_thinking_block_b_gets_back_keeps_its_prefix(self, tmp_path):
        a, b = await _turn(tmp_path, [B_ROW, B_END])
        retried, later = b.requests
        # b1 was returned under the retried request; at the next call it stands
        # behind exactly that request again.
        made = json.dumps(_bare(retried) + [[]], sort_keys=True)
        assert _thinking_with_prefix(later)["sig-b1"] == made
        assert _bare(later[: len(retried)]) == _bare(retried)

    @pytest.mark.asyncio
    async def test_no_request_to_b_carries_a_block_a_signed(self, tmp_path):
        _, b = await _turn(tmp_path, [B_ROW, B_END])
        assert all("sig-a1" not in json.dumps(r) for r in b.requests)
        # A's row of the turn reaches B as returned, without its thinking.
        a_row = b.requests[0][1]["content"]
        assert [x["type"] for x in a_row] == ["text", "tool_use", "text", "tool_use"]
        assert a_row[1]["caller"] == {"type": "direct"}

    @pytest.mark.asyncio
    async def test_a_transient_error_on_b_after_the_denial_resends_without_a_s_thinking(
        self, tmp_path
    ):
        _, b = await _turn(tmp_path, [RuntimeError("overloaded"), B_ROW, B_END])
        first, retried, later = b.requests
        assert "sig-a1" not in json.dumps(first) and "sig-a1" not in json.dumps(retried)
        assert _bare(first) == _bare(retried)
        assert _thinking_with_prefix(later)["sig-b1"] == json.dumps(
            _bare(retried) + [[]], sort_keys=True
        )


def _opener(text: str) -> dict[str, Any]:
    """A turn's row as the pipeline keeps it: earlier turns' thinking goes back."""
    return {"role": "user", "content": text, "turn_note": "", "turn_tools": "T"}


def _blocks(n: int, *calls: str) -> list[dict[str, Any]]:
    return [
        {"type": "thinking", "thinking": f"step {n}", "signature": f"sig-{n}"},
        {"type": "text", "text": f"reply {n}"},
        *({"type": "tool_use", "id": c, "name": "read", "input": {}} for c in calls),
    ]


class TestASwitchAtATurnsFirstCall:
    """A answers a turn; A is out and B answers a turn; A is back, is denied at the next turn's first call and B answers it."""

    @pytest.mark.asyncio
    async def test_every_block_any_key_is_sent_keeps_its_prefix(self, tmp_path):
        a = _Scripted("KEY_A", [_blocks(1), OutOfCredit("402 billing_error", None)])
        b = _Scripted("KEY_B", [_blocks(2), _blocks(3, "t3"), _blocks(4), _blocks(5)])
        state = KeyState(tmp_path / "key-pool.json")
        for env in ("KEY_A", "KEY_B"):
            state.load_signed(env, env)
        pool = KeyPool("primary", [("KEY_A", a), ("KEY_B", b)], state)
        system = pool.format_system([{"text": "persona", "tier": "stable"}])
        made: dict[str, str] = {}
        messages: list[Any] = []

        async def call() -> None:
            request = pool.format_messages(messages, cache_scope="conversation")
            response = await pool.complete(system, request, [])
            got = (a if response.key_env == "KEY_A" else b).requests[-1]
            for sig, prefix in _thinking_with_prefix(got).items():
                assert made[sig] == prefix, f"{sig} moved"
            made[f"sig-{len(made) + 1}"] = json.dumps(_bare(got) + [[]], sort_keys=True)
            messages.append(response.to_internal_message(MODEL))

        now = _dt.datetime.now(_dt.timezone.utc)
        for turn, setup in enumerate(("A in", "A out", "A back", "B")):
            if setup == "A out":
                state.mark_out("KEY_A", now + _dt.timedelta(days=1), now)
            if setup == "A back":
                state.mark_in("KEY_A")
            messages.append(_opener(f"turn {turn}"))
            mark_turn_opener(messages)
            await call()
            if messages[-1].get("tool_calls"):
                messages.append(_results("t3"))
                await call()
        # B's requests after the switch carried every block it signed that a
        # request before them carried, and only those (no 400 on Fable 5.2).
        assert len(b.requests) == 4
        for request in a.requests + b.requests:
            for sig, prefix in _thinking_with_prefix(request).items():
                assert made[sig] == prefix, f"{sig} moved"


class TestARowOfThinkingAlone:
    """A single shot stores a response of thinking alone; the wire leaves such a row out when it sends no thinking."""

    def test_the_switched_call_leaves_it_out_as_every_later_request_does(self):
        from providers.key_pool import _signed_by

        rows: list[Any] = [
            _opener("turn 0"),
            {
                "role": "agent",
                "model": MODEL,
                "key_env": "KEY_A",
                "content_blocks": [
                    {"type": "thinking", "thinking": "t", "signature": "sig-a"}
                ],
            },
            _opener("turn 1"),
        ]
        mark_turn_opener(rows)
        a = AnthropicProvider(api_key="k", model=MODEL, key_env="KEY_A")
        b = AnthropicProvider(api_key="k", model=MODEL, key_env="KEY_B")
        switched = _signed_by(a.format_messages(rows), {})
        assert [m["role"] for m in switched] == [
            m["role"] for m in b.format_messages(rows)
        ]
        assert all(m["content"] for m in switched)


class TestASwitchThroughTheLoopsResend:
    """The loop sends one formatted request again after a transient error, and the keys' state can change between."""

    @pytest.mark.asyncio
    async def test_a_key_that_answers_a_request_made_for_another_marks_its_row(
        self, tmp_path
    ):
        """A answers; A is out and B answers; A is back, is denied, B is overloaded,
        the loop resends the request made for A and B answers it: switched."""
        import anthropic
        import httpx

        from agentic import LoopConfig, _call_provider_with_retry

        overloaded = anthropic.InternalServerError(
            "overloaded",
            response=httpx.Response(529, request=httpx.Request("POST", "https://x")),
            body=None,
        )
        a = _Scripted("KEY_A", [_blocks(1), OutOfCredit("402 billing_error", None)])
        b = _Scripted("KEY_B", [_blocks(2), overloaded, _blocks(3, "t3"), _blocks(4)])
        state = KeyState(tmp_path / "key-pool.json")
        for env in ("KEY_A", "KEY_B"):
            state.load_signed(env, env)
        pool = KeyPool("primary", [("KEY_A", a), ("KEY_B", b)], state)
        made: dict[str, str] = {}
        messages: list[Any] = []
        now = _dt.datetime.now(_dt.timezone.utc)

        async def call() -> Any:
            request = pool.format_messages(messages, cache_scope="conversation")
            response = await _call_provider_with_retry(
                pool,
                [],
                request,
                [],
                cfg=LoopConfig(api_retry_base_delay=0.0),
                trace_id="t",
            )
            got = (a if response.key_env == "KEY_A" else b).requests[-1]
            for sig, prefix in _thinking_with_prefix(got).items():
                assert made[sig] == prefix, f"{sig} moved"
            made[f"sig-{len(made) + 1}"] = json.dumps(_bare(got) + [[]], sort_keys=True)
            messages.append(response.to_internal_message(MODEL))
            return response

        messages.append(_opener("turn 0"))
        mark_turn_opener(messages)
        await call()
        state.mark_out("KEY_A", now + _dt.timedelta(days=1), now)
        messages.append(_opener("turn 1"))
        mark_turn_opener(messages)
        assert not (await call()).key_switched
        state.mark_in("KEY_A")
        messages.append(_opener("turn 2"))
        mark_turn_opener(messages)
        assert (await call()).key_switched
        messages.append(_results("t3"))
        await call()
        for request in b.requests:
            for sig, prefix in _thinking_with_prefix(request).items():
                assert made[sig] == prefix, f"{sig} moved"
