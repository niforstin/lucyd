"""A pass's or harvest's brief carries as much conversation as the model reading it has room for.

A brief's conversation (``consolidation.serialize_messages``) capped at a
fixed 50,000 characters is sized for windows a fraction of a large model's
(1,000,000 tokens): harvests go out in several slices and passes carry only
the first part of the day. The budget is a share of the window of the model the ``maintain`` role runs on
(``operations._conversation_budget``), in cl100k tokens; a model without a
declared window carries the whole span.
"""

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

import operations as ops
from config import Config
from consolidation import serialize_messages
from context import _estimate_tokens, truncate_to_tokens
from tests.test_maintain import (
    _LONG_ROW_CHARS,
    _LONG_ROWS,
    _config,
    _fenced_span,
    _lock_factory,
    _pool,
    _quiesce,
    _rows_carried,
    data_dir,  # noqa: F401
    workspace,  # noqa: F401
)

_WS = Path("/data/workspace")


def _routed(primary_window: int, mind_window: int) -> Config:
    """A config whose maintain role runs on a routed mind section with its own window."""
    model = {"provider": "anthropic", "model": "m", "cost_per_mtok": [1.0] * 4}
    return Config(
        {
            "agent": {"name": "Lucy", "workspace": "/tmp/ws"},
            "user": {"name": "Nicolas"},
            "models": {
                "primary": {**model, "max_context_tokens": primary_window},
                "thinker": {**model, "max_context_tokens": mind_window},
                "routing": {"mind": "thinker"},
            },
        }
    )


class TestTheBudgetFollowsTheWindow:
    def test_a_quarter_of_the_window_of_the_model_the_pass_runs_on(self) -> None:
        assert ops._conversation_budget(_routed(200_000, 1_000_000)) == 250_000
        assert ops._conversation_budget(_routed(1_000_000, 40_000)) == 10_000

    def test_no_declared_window_sets_no_budget(self, tmp_path: Path) -> None:
        assert ops._conversation_budget(_config(tmp_path, tmp_path)) == 0


class TestSerializeCountsTokens:
    def test_a_span_past_fifty_thousand_chars_fits_a_large_budget_whole(self) -> None:
        messages = _fenced_span(_LONG_ROWS, _LONG_ROW_CHARS)
        text, stop = serialize_messages(
            messages, 0, len(messages), max_tokens=250_000, workspace=_WS
        )
        assert len(text) > 50_000
        assert stop == len(messages)
        assert _rows_carried(text, len(messages)) == list(range(len(messages)))

    def test_the_slice_stops_before_the_row_past_the_token_budget(self) -> None:
        messages = [{"role": "user", "content": c * 100} for c in "ABC"]
        first, second = (f"user: {c * 100}" for c in "AB")
        budget = _estimate_tokens(first) + _estimate_tokens(second)
        text, stop = serialize_messages(
            messages, 0, 3, max_tokens=budget, workspace=_WS
        )
        assert (text, stop) == (f"{first}\n{second}", 2)

    def test_a_row_past_the_whole_budget_is_cut_to_it_in_tokens(self) -> None:
        messages = [
            {"role": "user", "content": "A" * 300},
            {"role": "user", "content": "B"},
        ]
        text, stop = serialize_messages(messages, 0, 2, max_tokens=20, workspace=_WS)
        assert stop == 1
        assert text == truncate_to_tokens("user: " + "A" * 300, 20)

    def test_a_budget_of_zero_carries_the_whole_range(self) -> None:
        messages = [{"role": "user", "content": "A" * 60_000}]
        assert serialize_messages(messages, 0, 1, max_tokens=0, workspace=_WS) == (
            "user: " + "A" * 60_000,
            1,
        )


class TestAHarvestOnALargeWindowIsOneSlice:
    @pytest.mark.asyncio
    async def test_the_span_that_took_three_slices_at_fifty_thousand_chars_takes_one(
        self, pool: Any, tmp_path: Path
    ) -> None:
        messages = _fenced_span(_LONG_ROWS, _LONG_ROW_CHARS)
        session = AsyncMock()
        session.id = "sess-long"
        session.contact = "user:Nicolas"
        session.compaction_count = 0
        session.messages = messages
        briefs: list[str] = []

        async def process_message(**kwargs: Any) -> bool:
            briefs.append(kwargs["text"])
            return True

        result = await ops.harvest_conversation(
            session,
            _config(tmp_path, tmp_path, window=1_000_000),
            pool,
            process_message,
            _lock_factory(),
            mid_conversation=False,
        )
        assert result == {"ok_to_compact": True, "harvested": True}
        assert len(briefs) == 1
        assert _rows_carried(briefs[0], len(messages)) == list(range(len(messages)))


class TestAPassOnALargeWindowCarriesTheDay:
    @pytest.mark.asyncio
    async def test_the_pass_carries_every_row_and_says_nothing_of_a_rest(
        self,
        workspace: Path,  # noqa: F811
        data_dir: Path,  # noqa: F811
    ) -> None:
        _quiesce(workspace, data_dir, age_hours=6)
        messages = _fenced_span(_LONG_ROWS, _LONG_ROW_CHARS)
        session = AsyncMock()
        session.id, session.compaction_count = "sess-user", 0
        session.messages = messages
        mgr = AsyncMock()
        mgr.list_contacts = AsyncMock(return_value=["user:Nicolas"])
        mgr.get_or_create = AsyncMock(return_value=session)
        pool = _pool()
        pool.fetchrow = AsyncMock(return_value=None)
        turn = AsyncMock(return_value=True)
        with (
            patch("operations.run_maintenance", AsyncMock(return_value=({}, []))),
            patch(
                "consolidation.update_consolidation_state", new_callable=AsyncMock
            ) as mark,
        ):
            result = await ops.handle_maintain(
                _config(workspace, data_dir, window=1_000_000),
                pool,
                None,
                mgr,
                turn,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        brief = str(turn.await_args.kwargs["text"])
        assert _rows_carried(brief, len(messages)) == list(range(len(messages)))
        assert "goes on past the last message above" not in brief
        assert mark.await_args.args[2] == len(messages)
