"""A helper's system prompt is a short brief; its task reaches it once, as the message it answers.

Anthropic's guidance on sub-agents asks for a clean context, a full brief, a
condensed result, and no tool list in prose, since the tool schemas carry the
tools. So the helper's system prompt does not hold the task a second time, list
every tool again with its description, name the tools it is never offered or
show a turn budget. A deep helper is asked for what its answer rests on, not for "the
reasoning", which a model can decline as a request to write out its thinking.
"""

from __future__ import annotations

from tools.agents import _build_subagent_preamble

TOOLS = [
    {"name": "web_search", "description": "Search the web for a query."},
    {"name": "read", "description": "Read a file."},
]


def test_the_brief_lists_no_tool_and_names_none_withheld():
    brief = _build_subagent_preamble(TOOLS, False)

    assert "Search the web for a query." not in brief
    assert "web_search" not in brief
    assert "send_message" not in brief
    assert "Denied" not in brief


def test_the_brief_shows_no_turn_budget():
    brief = _build_subagent_preamble(TOOLS, False)
    # The clock line carries the current time, which holds "30" at half past
    # and on the 30th: only the rest of the brief may not show a budget.
    without_clock = "\n".join(
        line for line in brief.splitlines() if not line.startswith("Current date/time:")
    )

    assert "Current date/time:" in brief
    assert "30" not in without_clock
    assert "turns" not in without_clock


def test_the_brief_does_not_end_on_the_task_heading():
    brief = _build_subagent_preamble(TOOLS, False)

    assert "## Task" not in brief


def test_a_deep_helper_is_asked_what_its_answer_rests_on():
    brief = _build_subagent_preamble(TOOLS, True)

    assert "what your answer rests on" in brief
    assert "reasoning" not in brief
