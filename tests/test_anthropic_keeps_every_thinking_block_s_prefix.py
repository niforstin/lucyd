"""A turn on the Anthropic wire sends what its last call sent, then its new rows.

Anthropic's prefix-checks page: a replayed thinking block's
prefix is everything in front of it (system, tools, every earlier message, the
blocks before it in its own message); when it changed, Claude Fable 5.2 answers
a 400 on every account (Fable 5.1, Opus 5.5, Sonnet 5.5, Haiku 5.5: possibly);
leaving out the oldest blocks, the newest or all of them is allowed, one in the
middle is not. So the turn's trailer stays on the row the turn opened on
rather than on each request's last user message, an earlier turn's blocks do
not go back, and a response keeps every thinking block in its place. The rows here are of loops the
pipeline did not open (no ``turn_note``): a sub-agent's, a compaction's. The
pipeline's turns, whose requests only append across turns too, are in
test_anthropic_requests_only_append.py.
"""

from __future__ import annotations

import json
from typing import Any

import anthropic
import pytest

from messages import mark_turn_opener
from providers.anthropic import AnthropicProvider
from providers.key_pool import _signed_by

MODEL = "claude-fable-5-2"


def _p() -> AnthropicProvider:
    return AnthropicProvider(
        api_key="k", model=MODEL, cache_control=True, cache_ttl="1h"
    )


def _response(*blocks: dict[str, Any]) -> list[dict[str, Any]]:
    """Content blocks as the provider keeps them, through the SDK's own model."""
    message = anthropic.types.Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": list(blocks),
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    )
    row = AnthropicProvider._response_to_llm(message).to_internal_message(MODEL)
    return [row]


def _think(n: int) -> dict[str, Any]:
    return {"type": "thinking", "thinking": f"step {n}", "signature": f"sig-{n}"}


def _use(i: str) -> dict[str, Any]:
    return {"type": "tool_use", "id": i, "name": "read", "input": {"path": i}}


def _results(*ids: str) -> dict[str, Any]:
    return {
        "role": "tool_result",
        "results": [
            {"tool_call_id": i, "tool_name": "read", "content": "ok"} for i in ids
        ],
    }


def _bare(item: Any) -> Any:
    if isinstance(item, dict):
        return {k: _bare(v) for k, v in item.items() if k != "cache_control"}
    if isinstance(item, list):
        return [_bare(v) for v in item]
    return item


def _strip(item: Any) -> str:
    """A message or block without its cache markers, which the check does not compare."""
    return json.dumps(_bare(item), sort_keys=True)


def _blocks_with_prefix(request: list[dict[str, Any]]) -> dict[str, str]:
    """Each thinking block's signature with everything in front of it."""
    out = {}
    for i, m in enumerate(request):
        if not isinstance(m["content"], list):
            continue
        for j, b in enumerate(m["content"]):
            if b.get("type") == "thinking":
                out[b["signature"]] = "|".join(
                    [_strip(x) for x in request[:i]]
                    + [_strip(x) for x in m["content"][:j]]
                )
    return out


def _turn() -> list[list[Any]]:
    """The message lists of a three-call turn, as the loop builds them."""
    history: list[Any] = [
        {"role": "user", "content": "yesterday"},
        *[dict(r) for r in _response(_think(0), {"type": "text", "text": "noted"})],
        {"role": "user", "content": "today: check two files"},
    ]
    mark_turn_opener(history)
    call1 = list(history)
    call2 = (
        call1
        + _response(_think(1), {"type": "text", "text": "looking"}, _use("a"))
        + [_results("a")]
    )
    call3 = (
        call2
        + _response(_think(2), _use("b"), _use("c"), _think(3))
        + [_results("b", "c")]
    )
    return [call1, call2, call3]


class TestEveryReplayedBlockKeepsItsPrefix:
    def test_each_block_goes_back_with_the_prefix_it_was_returned_under(self):
        p = _p()
        made: dict[str, str] = {}
        calls = _turn()
        for k, msgs in enumerate(calls):
            request = p.format_messages(msgs, cache_scope="conversation")
            for sig, prefix in _blocks_with_prefix(request).items():
                assert made.setdefault(sig, prefix) == prefix, f"call {k}: {sig} moved"
            # What the next response is returned under: this request.
            if k + 1 < len(calls):
                nxt = calls[k + 1][len(msgs)]
                blocks = nxt["content_blocks"]
                for j, b in enumerate(blocks):
                    if b.get("type") == "thinking":
                        made[b["signature"]] = "|".join(
                            [_strip(x) for x in request]
                            + [_strip(x) for x in blocks[:j]]
                        )

    def test_an_earlier_turns_thinking_is_not_sent(self):
        request = _p().format_messages(_turn()[2], cache_scope="conversation")
        assert "sig-0" not in json.dumps(request)
        assert {"sig-1", "sig-2", "sig-3"} <= set(_blocks_with_prefix(request))


class TestAResponseGoesBackAsItWasReturned:
    def test_every_block_in_its_order(self):
        row = _response(_think(2), _use("b"), _use("c"), _think(3))[0]
        assert [b["type"] for b in row["content_blocks"]] == [
            "thinking",
            "tool_use",
            "tool_use",
            "thinking",
        ]
        assert row["thinking"] == "step 2\n\nstep 3"
        msgs: list[Any] = [{"role": "user", "content": "go"}]
        mark_turn_opener(msgs)
        request = _p().format_messages(msgs + [row, _results("b", "c")])
        assert [b["type"] for b in request[1]["content"]] == [
            "thinking",
            "tool_use",
            "tool_use",
            "thinking",
        ]
        assert request[1]["content"][0]["signature"] == "sig-2"

    def test_a_stored_row_is_not_changed_by_its_request(self):
        row = _response(_think(1), _use("a"))[0]
        msgs: list[Any] = [{"role": "user", "content": "go"}]
        mark_turn_opener(msgs)
        before = json.dumps(row, sort_keys=True)
        _p().format_messages(msgs + [row, _results("a")], cache_scope="conversation")
        _p().format_messages(msgs + [row], cache_scope="conversation")
        assert json.dumps(row, sort_keys=True) == before


class TestRowsTheBlocksCannotGoBackTo:
    def test_rows_the_responses_wire_wrote_are_rebuilt(self):
        msgs: list[Any] = [
            {"role": "user", "content": "go"},
            {
                "role": "agent",
                "model": "gpt-6.2-sol",
                "text": "on it",
                "tool_calls": [
                    {"id": "call_1", "name": "read", "arguments": {"path": "x"}}
                ],
                "output_items": [
                    {"type": "reasoning", "id": "rs_1", "encrypted_content": "e"}
                ],
            },
            _results("call_1"),
            {"role": "user", "content": "and now?"},
        ]
        mark_turn_opener(msgs)
        request = _p().format_messages(msgs)
        assert [b["type"] for b in request[1]["content"]] == ["text", "tool_use"]
        assert "rs_1" not in json.dumps(request)

    def test_a_call_retried_on_the_next_key_carries_no_thinking(self):
        request = _p().format_messages(_turn()[2], cache_scope="conversation")
        retried = _signed_by(request, {})  # the next key signed none of them
        assert not _blocks_with_prefix(retried)
        assert [m["role"] for m in retried] == [m["role"] for m in request]
        assert "tool_use" in json.dumps(retried)


@pytest.mark.parametrize("scope", ["conversation", "loop"])
def test_the_history_breakpoint_is_on_the_last_message(scope):
    request = _p().format_messages(_turn()[2], cache_scope=scope)
    assert "cache_control" in json.dumps(request[-1])
    assert all(
        "cache_control" not in json.dumps(m)
        for m in request[1:-1]
        if m["role"] == "assistant"
    )
