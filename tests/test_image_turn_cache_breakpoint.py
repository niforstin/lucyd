"""An image turn leaves a cache entry that ends before the image, so the next turn reads its history.

The image blocks ride only on the turn they arrive (``pipeline`` sets ``_image_blocks`` on the user row and pops it
when the turn ends), so on the next turn that row differs and every entry the image turn wrote sits behind the
change. When the image turn's first call had to write the history (a cold or partly cold cache), the next turn
would find no entry after the system prefix and write it all again. The image turn also marks the row before the
image, the fourth breakpoint (stable, semi-stable, pre-image, history tail); the next turn sits a few lookback
positions past it, inside the API's 20.
"""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("anthropic")

from providers.anthropic import AnthropicProvider  # noqa: E402

_THINKING = {"type": "thinking", "thinking": "hmm", "signature": "sig"}
_IMAGE = [{"type": "image", "media_type": "image/jpeg", "data": "eA=="}]
_SYSTEM = [
    {"text": "persona", "tier": "stable"},
    {"text": "memory", "tier": "semi_stable"},
    {"text": "now", "tier": "dynamic"},
]


def _provider() -> AnthropicProvider:
    return AnthropicProvider(
        api_key="test-key", model="test-model", cache_control=True, cache_ttl="1h"
    )


def _history() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "hello"},
        {
            "role": "agent",
            "model": "test-model",
            "text": "hi",
            "content_blocks": [dict(_THINKING)],
            "tool_calls": [{"id": "t1", "name": "read", "arguments": {"path": "x"}}],
        },
        {
            "role": "tool_result",
            "results": [{"tool_call_id": "t1", "content": "file text"}],
        },
        {
            "role": "agent",
            "model": "test-model",
            "text": "done",
            "content_blocks": [dict(_THINKING), {"type": "text", "text": "done"}],
        },
    ]


def _marked(messages: list[dict[str, Any]]) -> list[tuple[int, str]]:
    """(message index, block type) of every block that carries cache_control."""
    return [
        (i, b["type"])
        for i, m in enumerate(messages)
        if isinstance(m["content"], list)
        for b in m["content"]
        if isinstance(b, dict) and "cache_control" in b
    ]


def _unmarked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            **m,
            "content": [
                {k: v for k, v in b.items() if k != "cache_control"}
                for b in m["content"]
            ]
            if isinstance(m["content"], list)
            else m["content"],
        }
        for m in messages
    ]


def _breakpoints(system: Any, messages: list[dict[str, Any]]) -> int:
    return sum("cache_control" in b for b in system) + len(_marked(messages))


def test_an_image_turn_marks_the_last_cacheable_block_before_the_image() -> None:
    msgs = [
        *_history(),
        {"role": "user", "content": "look", "_image_blocks": [dict(b) for b in _IMAGE]},
    ]

    out = _provider().format_messages(msgs, cache_scope="conversation")

    assert _marked(out) == [(3, "text"), (4, "text")]
    assert out[3]["content"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    # An earlier turn's thinking is not sent: its row is its text.
    assert [b["type"] for b in out[3]["content"]] == ["text"]


def test_an_image_turns_request_carries_the_four_breakpoints_the_api_allows() -> None:
    p = _provider()
    msgs = [
        *_history(),
        {"role": "user", "content": "look", "_image_blocks": [dict(b) for b in _IMAGE]},
    ]

    assert (
        _breakpoints(
            p.format_system(_SYSTEM, cache_scope="conversation"),
            p.format_messages(msgs, cache_scope="conversation"),
        )
        == 4
    )


def test_a_turn_without_an_image_keeps_its_one_history_breakpoint() -> None:
    p = _provider()
    msgs = [*_history(), {"role": "user", "content": "and now?"}]

    out = p.format_messages(msgs, cache_scope="conversation")

    assert _marked(out) == [(4, "text")]
    assert _breakpoints(p.format_system(_SYSTEM, cache_scope="conversation"), out) == 3


def test_the_next_turn_reads_the_pre_image_entry_byte_for_byte() -> None:
    p = _provider()
    image_turn = p.format_messages(
        [
            *_history(),
            {
                "role": "user",
                "content": "look",
                "_image_blocks": [dict(b) for b in _IMAGE],
            },
        ],
        cache_scope="conversation",
    )
    next_turn = p.format_messages(
        [
            *_history(),
            {"role": "user", "content": "look"},
            {
                "role": "agent",
                "model": "test-model",
                "text": "a cat",
                "thinking_block": dict(_THINKING),
            },
            {"role": "user", "content": "yes"},
        ],
        cache_scope="conversation",
    )

    # The prefix up to the pre-image breakpoint is the same content on both requests (a marker is no content):
    # the next turn's tail breakpoint finds the entry by walking back.
    assert _unmarked(next_turn[:4]) == _unmarked(image_turn[:4])
    assert _marked(image_turn)[0] == (3, "text")


def test_an_image_on_the_first_row_adds_no_breakpoint_and_no_scope_adds_none() -> None:
    p = _provider()
    first = [
        {"role": "user", "content": "look", "_image_blocks": [dict(b) for b in _IMAGE]}
    ]

    assert _marked(p.format_messages(first, cache_scope="conversation")) == [
        (0, "text")
    ]
    msgs = [
        *_history(),
        {"role": "user", "content": "look", "_image_blocks": [dict(b) for b in _IMAGE]},
    ]
    assert _marked(p.format_messages(msgs, cache_scope="none")) == []
