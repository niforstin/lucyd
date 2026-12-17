"""The scheduling tools' descriptions say what each tool does, plainly.

``remind_user`` and ``schedule_self_task`` carried six of the framework's seven
capitalised boosters (CRITICAL, MUST, ABSOLUTE, ZERO, NOT …), "do not get this
wrong" and a Bad/Good pair against a timer misuse. The descriptions are
contracts now; what
they guard stays said: a reminder reaches the user only through send_message
when it fires, a self-task's turn sends the user nothing and is no way to
message them at a time, ``when`` is a wall-clock time and not a duration, and a
self-task's instruction is written for a reader who was not in the
conversation.
"""

import re

import pytest

from config import Config
from tests.test_deployment_text import configured  # noqa: F401
from tools import reminder

# A run of two or more capitals is emphasis here; ISO is the one acronym.
_SHOUTED = re.compile(r"\b(?!ISO\b)[A-Z]{2,}\b")
_HEDGES = re.compile(
    r"do not get this wrong|make sure|verify|^(Bad|Good):", re.I | re.M
)


def _texts(spec_name: str) -> str:
    (spec,) = [s for s in reminder.TOOLS if s.name == spec_name]
    fields = [prop["description"] for prop in spec.input_schema["properties"].values()]
    return "\n".join([spec.description, *fields])


@pytest.fixture
def configured_tools(configured: Config) -> None:  # noqa: F811
    reminder.configure(config=configured)


@pytest.mark.parametrize("name", ["remind_user", "schedule_self_task"])
def test_no_word_is_shouted_and_no_rule_is_boosted(
    name: str, configured_tools: None
) -> None:
    text = _texts(name)
    assert _SHOUTED.findall(text) == []
    assert _HEDGES.findall(text) == []


def test_a_reminder_reaches_the_user_only_through_send_message(
    configured_tools: None,
) -> None:
    text = _texts("remind_user")
    assert "reaches him only through send_message" in text
    assert "schedule_self_task" in text  # where work the agent chose goes instead


def test_a_self_task_sends_the_user_nothing_and_is_no_timer_for_messages(
    configured_tools: None,
) -> None:
    text = _texts("schedule_self_task")
    assert "That turn sends him nothing" in text
    assert "no way to message him at a set time" in text
    assert "remind_user" in text
    assert "send_message" not in text


@pytest.mark.parametrize("name", ["remind_user", "schedule_self_task"])
def test_when_is_a_wall_clock_time_not_a_duration(
    name: str, configured_tools: None
) -> None:
    assert "not a duration" in _texts(name)


def test_a_self_tasks_instruction_is_written_for_a_reader_who_was_not_there(
    configured_tools: None,
) -> None:
    text = _texts("schedule_self_task")
    assert "write it for someone who was not here" in text
    assert "compaction" in text
