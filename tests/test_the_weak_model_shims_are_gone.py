"""The guards written for weaker models go, and the one repair that stays is counted.

Invalid tool arguments are rare with current models; Anthropic's strict tool
schemas are native; budgeted thinking (type "enabled") is a 400 on Claude Fable 5.2 and every
model since Opus 4.7. What goes: the invalid-argument retry hint
(``[tools] tool_call_retry``), reading a Python list repr as an array argument,
and budgeted thinking. What stays and is now counted: a typed argument a model
sent as a string and the framework parsed (``"92"`` for 92).
"""

from __future__ import annotations

import logging

import pytest

from providers.anthropic import AnthropicProvider
from tools import ToolRegistry, ToolSpec, _coerce_arguments

SCHEMA = {
    "type": "object",
    "properties": {"n": {"type": "integer"}, "topics": {"type": "array"}},
}


def test_a_python_list_repr_is_refused_as_an_array():
    with pytest.raises(ValueError):
        _coerce_arguments({"topics": "['a', 'b']"}, SCHEMA)


def test_a_json_array_string_is_still_read():
    assert _coerce_arguments({"topics": '["a", "b"]'}, SCHEMA) == {"topics": ["a", "b"]}


@pytest.mark.asyncio
async def test_a_repaired_argument_is_counted(caplog):
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="count",
            description="count",
            input_schema=SCHEMA,
            function=lambda n=0, topics=None: f"n={n}",
        ),
        source="test",
    )
    with caplog.at_level(logging.INFO, logger="tools"):
        result = await reg.execute("count", {"n": "92"})

    assert result["text"] == "n=92"
    assert any(
        "argument repaired" in r.getMessage() and "count" in r.getMessage()
        for r in caplog.records
    )


def test_the_loop_has_no_invalid_argument_retry_hint():
    from agentic import LoopConfig

    assert not hasattr(LoopConfig(), "tool_call_retry")


def test_tool_call_retry_is_no_config_key():
    from config import _SCHEMA

    assert "tool_call_retry" not in _SCHEMA


def test_budgeted_thinking_is_refused_at_construction():
    with pytest.raises(ValueError):
        AnthropicProvider(
            api_key="k", model="claude-fable-5-2", thinking_mode="budgeted"
        )


def test_thinking_enabled_without_a_mode_thinks_adaptively():
    p = AnthropicProvider(api_key="k", model="claude-fable-5-2", thinking_enabled=True)
    assert p._build_thinking_param() == {"type": "adaptive", "display": "summarized"}
