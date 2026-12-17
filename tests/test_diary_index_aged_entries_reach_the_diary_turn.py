"""The Rolling Diary Index entries the nightly prune takes are shown to the diary turn.

``diary_index.prune`` deletes every index entry past
``[behavior.compaction] diary_index_days`` before the diary turn. Returning only
the tags would let an entry go that held a rule the agent still keeps, without
the agent ever seeing it go: each night could delete one entry unseen.
"""

from __future__ import annotations

import datetime as _dt
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import diary_index
import operations as ops

_RULE = (
    "Quiet day, but settled a working rule I still hold: a draft sent "
    "isn't the same as a draft approved."
)


def _index(tmp_path: Path, text: str) -> Path:
    path = tmp_path / diary_index.RELPATH
    path.write_text(text, encoding="utf-8")
    return path


def _config(
    workspace: Path, days: int, prompt: str = "[AUTOMATED DAILY MAINTENANCE] {date}"
) -> SimpleNamespace:
    return SimpleNamespace(
        user_name="testuser",
        diary_prompt=prompt,
        diary_index_days=days,
        user_tz=_dt.timezone.utc,
        workspace=workspace,
    )


def _sessions() -> MagicMock:
    mgr = MagicMock()
    mgr.has_session = AsyncMock(return_value=True)
    mgr.get_or_create = AsyncMock(
        return_value=SimpleNamespace(id="s1", messages=[], compaction_count=0)
    )
    return mgr


def _lock(_key: str) -> MagicMock:
    return MagicMock(__aenter__=AsyncMock(), __aexit__=AsyncMock(return_value=False))


class TestThePruneReturnsTheEntriesItDeleted:
    def test_each_deleted_entry_comes_back_whole(self, tmp_path):
        path = _index(
            tmp_path,
            (
                "## Rolling Diary Index\n\n"
                "[2026-08-12] kept\n[Source: /d/2026-08-12.md]\n\n"
                f"[2026-07-09] {_RULE}\n[Source: /d/2026-07-09.md]\n\n"
            ),
        )
        assert diary_index.prune(path, _dt.date(2026, 8, 11)) == [
            f"[2026-07-09] {_RULE}"
        ]


class TestTheDiaryTurnSeesWhatAgedOut:
    async def _night(
        self, tmp_path: Path, index: str, days: int = 90, prompt: str | None = None
    ) -> list[str]:
        _index(tmp_path, index)
        texts: list[str] = []

        async def _turn(**kwargs: object) -> bool:
            texts.append(str(kwargs["text"]))
            return True

        config = (
            _config(tmp_path, days)
            if prompt is None
            else _config(tmp_path, days, prompt)
        )
        await ops.handle_compact(config, _sessions(), _turn, _lock, AsyncMock())
        return texts

    @staticmethod
    def _dated(days_ago: int) -> str:
        return (
            _dt.datetime.now(_dt.timezone.utc).date() - _dt.timedelta(days=days_ago)
        ).isoformat()

    @pytest.mark.asyncio
    async def test_the_aged_entries_follow_the_diary_prompt_verbatim(self, tmp_path):
        old, new = self._dated(90), self._dated(89)
        texts = await self._night(
            tmp_path,
            (
                f"## Rolling Diary Index\n\n[{new}] kept\n[Source: /d/{new}.md]\n"
                f"[{old}] {_RULE}\n[Source: /d/{old}.md]\n"
            ),
        )
        assert len(texts) == 1
        text = texts[0]
        assert text.startswith("[AUTOMATED DAILY MAINTENANCE] ")
        assert f"[{old}] {_RULE}" in text
        assert f"[{new}] kept" not in text
        assert "MEMORY.md" in text and "90 days" in text
        assert (
            "What I've Learned" not in text
        )  # a deployment's own heading, not the framework's

    @pytest.mark.asyncio
    async def test_a_night_that_prunes_nothing_sends_the_prompt_alone(self, tmp_path):
        new = self._dated(10)
        texts = await self._night(
            tmp_path, f"## Rolling Diary Index\n\n[{new}] kept\n[Source: /d/{new}.md]\n"
        )
        today = _dt.datetime.now(_dt.timezone.utc).date().isoformat()  # user_tz
        assert texts == [f"[AUTOMATED DAILY MAINTENANCE] {today}"]

    @pytest.mark.asyncio
    async def test_the_log_names_the_tags_and_never_the_entry_text(
        self, tmp_path, caplog
    ):
        old = self._dated(95)
        with caplog.at_level(logging.INFO, logger="lucyd"):
            await self._night(
                tmp_path,
                f"## Rolling Diary Index\n\n[{old}] {_RULE}\n[Source: /d/{old}.md]\n",
            )
        line = next(
            r.getMessage()
            for r in caplog.records
            if "Diary index: deleted" in r.getMessage()
        )
        assert f"[{old}]" in line
        assert "working rule" not in caplog.text
