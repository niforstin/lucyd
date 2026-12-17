"""An episode carries the day of the conversation it narrates, not the day it was written.

``knowledge.episodes.date`` would take ``DEFAULT CURRENT_DATE`` (UTC) of the
write, and ``record_episode`` calls run in harvest turns: a pass just after
midnight would date the evening before a day late. A harvest turn narrates the
UTC day its span began; any other turn narrates today.
"""

import datetime as _dt
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

import operations as ops
import tools.memory_write as mw
from consolidation import store_episode
from tests.test_maintain import (
    _config,
    _lock_factory,
    _pool,
    _quiesce,
    data_dir,  # noqa: F401
    workspace,  # noqa: F401
)

_OCT8 = _dt.date(2026, 10, 8)
_OCT8_EVENING = _dt.datetime(2026, 10, 8, 21, 15, tzinfo=_dt.timezone.utc)


def _today() -> _dt.date:
    return _dt.datetime.now(_dt.timezone.utc).date()


class TestStoredDay:
    @pytest.mark.asyncio
    async def test_store_episode_stores_the_day_it_is_given(self, pool):
        eid = await store_episode(
            {
                "episode": {
                    "topics": ["talk"],
                    "summary": "We went over the talk.",
                    "decisions": [],
                    "emotional_tone": "warm",
                }
            },
            "user:nicolas",
            pool,
            day=_OCT8,
        )
        assert (
            await pool.fetchval(
                "SELECT date FROM knowledge.episodes WHERE id = $1", eid
            )
            == _OCT8
        )

    @pytest.mark.asyncio
    async def test_record_episode_inside_a_harvest_of_the_evening_before_stores_that_day(
        self, pool
    ):
        mw.configure(pool=pool)
        with mw.narrating(_OCT8):
            out = await mw.handle_record_episode(
                summary="The user walked me through the plan's first step.",
                topics=["talk"],
            )
        assert "recorded" in out
        assert (
            await pool.fetchval(
                "SELECT date FROM knowledge.episodes ORDER BY id DESC LIMIT 1"
            )
            == _OCT8
        )

    @pytest.mark.asyncio
    async def test_record_episode_outside_a_harvest_stores_today(self, pool):
        mw.configure(pool=pool)
        with mw.narrating(_OCT8):
            pass
        out = await mw.handle_record_episode(
            summary="We closed the evening on the album.",
            topics=["album"],
        )
        assert "recorded" in out
        assert (
            await pool.fetchval(
                "SELECT date FROM knowledge.episodes ORDER BY id DESC LIMIT 1"
            )
            == _today()
        )


def _recording_turn(seen: list[_dt.date | None]) -> AsyncMock:
    """process_message stand-in: the day a record_episode of this turn would store."""

    async def turn(**_: Any) -> bool:
        seen.append(mw.narrated_day())
        return True

    return AsyncMock(side_effect=turn)


class TestHarvestTurnsNarrateTheirSpan:
    @pytest.mark.asyncio
    async def test_a_pass_after_midnight_narrates_the_day_its_span_began(
        self,
        workspace,  # noqa: F811
        data_dir,  # noqa: F811
    ):
        _quiesce(workspace, data_dir, age_hours=6)
        pool = _pool()
        pool.fetchrow = AsyncMock(return_value=None)  # the whole span unprocessed
        session = AsyncMock()
        session.id, session.compaction_count = "sess-user", 0
        session.messages = [
            {
                "role": "user",
                "content": "the first act works now",
                "_created_at": _OCT8_EVENING,
            },
            {"role": "agent", "text": "it does"},
        ]
        mgr = AsyncMock()
        mgr.list_contacts = AsyncMock(return_value=["user:Nicolas"])
        mgr.get_or_create = AsyncMock(return_value=session)
        seen: list[_dt.date | None] = []
        with (
            patch("operations.run_maintenance", AsyncMock(return_value=({}, []))),
            patch("consolidation.update_consolidation_state", new_callable=AsyncMock),
        ):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                mgr,
                _recording_turn(seen),
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        assert seen == [_OCT8]
        assert mw.narrated_day() == _today()

    @pytest.mark.asyncio
    async def test_a_pre_destructive_harvest_narrates_the_day_its_span_began(
        self, tmp_path
    ):
        session = AsyncMock()
        session.id, session.contact, session.compaction_count = (
            "sess-user",
            "user:Nicolas",
            0,
        )
        session.messages = [
            {
                "role": "user",
                "content": "the first act works now",
                "_created_at": _OCT8_EVENING,
            },
            {"role": "agent", "text": "it does"},
        ]
        pool = _pool()
        pool.fetchrow = AsyncMock(return_value=None)
        seen: list[_dt.date | None] = []
        with patch("consolidation.update_consolidation_state", new_callable=AsyncMock):
            result = await ops.harvest_conversation(
                session,
                _config(tmp_path, tmp_path),
                pool,
                _recording_turn(seen),
                _lock_factory(),
                mid_conversation=False,
            )
        assert result == {"ok_to_compact": True, "harvested": True}
        assert seen == [_OCT8]
        assert mw.narrated_day() == _today()
