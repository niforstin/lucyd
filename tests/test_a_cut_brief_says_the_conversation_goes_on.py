"""A pass whose brief carries only the first part of the conversation is told the rest follows.

One pass carries one budget of the unconsolidated span
(``consolidation.serialize_messages``) and the watermark stops where the
carried rows end, so nothing is lost. A brief that showed the first part as the
whole conversation would lead a pass to fill the missing part from memory
search alone. A cut brief ends its conversation block on one sentence saying the
conversation goes on and the next pass or harvest brings the rest; it carries
no number (a limit the framework holds is never shown to the model), and a brief of
an uncut span is unchanged.
"""

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

import operations as ops
from tests.test_maintain import (
    _config,
    _lock_factory,
    _pool,
    _quiesce,
    data_dir,  # noqa: F401
    workspace,  # noqa: F401
)

_GOES_ON = "goes on past the last message above"
# Its brief's budget (a quarter, ``operations._conversation_budget``) holds one
# of _long_day's messages (~5,000 cl100k tokens each) and not two.
_WINDOW = 32_000


async def _brief_of(workspace, data_dir, messages: list[dict[str, Any]]) -> str:  # noqa: F811
    """The brief one maintenance pass over *messages* (the whole span unprocessed) dispatches."""
    _quiesce(workspace, data_dir, age_hours=6)
    pool = _pool()
    pool.fetchrow = AsyncMock(return_value=None)
    session = AsyncMock()
    session.id, session.compaction_count = "sess-user", 0
    session.messages = messages
    mgr = AsyncMock()
    mgr.list_contacts = AsyncMock(return_value=["user:Nicolas"])
    mgr.get_or_create = AsyncMock(return_value=session)
    turn = AsyncMock(return_value=True)
    with (
        patch("operations.run_maintenance", AsyncMock(return_value=({}, []))),
        patch("consolidation.update_consolidation_state", new_callable=AsyncMock),
    ):
        result = await ops.handle_maintain(
            _config(workspace, data_dir, window=_WINDOW),
            pool,
            None,
            mgr,
            turn,
            _lock_factory(),
        )
    assert result["outcome"] == "ran"
    return str(turn.await_args.kwargs["text"])


def _long_day() -> list[dict[str, Any]]:
    """Three of the user's messages, each over half the brief's budget: one pass carries the first only."""
    return [
        {"role": "user", "content": "morning plans " * 2_500 + "first part ends here"},
        {"role": "user", "content": "afternoon talk " * 2_500},
        {"role": "user", "content": "evening walk " * 2_500 + "the day ends here"},
    ]


class TestACutBriefSaysTheConversationGoesOn:
    @pytest.mark.asyncio
    async def test_a_cut_brief_says_the_conversation_goes_on_after_its_last_row(
        self,
        workspace,  # noqa: F811
        data_dir,  # noqa: F811
    ):
        brief = await _brief_of(workspace, data_dir, _long_day())
        assert "the day ends here" not in brief
        assert brief.count(_GOES_ON) == 1
        said = brief.index(_GOES_ON)
        assert (
            brief.index("first part ends here")
            < said
            < brief.index("=== Your maintenance protocol")
        )
        assert "next pass or harvest brings you the rest" in brief

    @pytest.mark.asyncio
    async def test_the_sentence_carries_no_number(
        self,
        workspace,  # noqa: F811
        data_dir,  # noqa: F811
    ):
        brief = await _brief_of(workspace, data_dir, _long_day())
        lines = [line for line in brief.splitlines() if _GOES_ON in line]
        assert len(lines) == 1
        assert not any(ch.isdigit() for ch in lines[0])

    @pytest.mark.asyncio
    async def test_a_brief_that_carries_the_whole_span_says_nothing_of_a_rest(
        self,
        workspace,  # noqa: F811
        data_dir,  # noqa: F811
    ):
        brief = await _brief_of(
            workspace,
            data_dir,
            [
                {"role": "user", "content": "the first act works now"},
                {"role": "agent", "text": "it does"},
            ],
        )
        assert "the first act works now" in brief
        assert _GOES_ON not in brief
