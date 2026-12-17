"""The nightly pass deletes diary index entries past ``diary_index_days``.

``diary_index.prune`` does the date arithmetic and the block delete in code
rather than asking the model for it, which can leave the step undone. The
fixture ``memory_md_diary_index.md`` is a MEMORY.md in the layout a deployment
grows, with placeholder prose and every structural line a prune meets: the
PROTECTED block, the headings, the blank-line separators of the older entries,
and the 2026-09-19 entry that lost its ``[Source: …]`` line.
"""

import datetime as _dt
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import diary_index
import operations as ops
from config import ConfigError, load_config

_FIXTURE = Path(__file__).parent / "fixtures" / "memory_md_diary_index.md"


def _tags(entries: list[str]) -> list[str]:
    """The ``[YYYY-MM-DD]`` tags of the entry lines ``prune`` returns."""
    return [entry[: entry.index("]") + 1] for entry in entries]


def _index_file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "MEMORY.md"
    path.write_text(text, encoding="utf-8")
    return path


class TestPruneDiaryIndexOnAGrownLayout:
    def test_only_the_entries_past_the_window_leave_and_every_other_byte_stays(
        self, tmp_path
    ):
        original = _FIXTURE.read_text(encoding="utf-8")
        path = _index_file(tmp_path, original)
        lines = original.splitlines(keepends=True)
        # The two oldest entries, each: date line, source line, one blank.
        gone = set()
        for tag in ("[2026-07-03]", "[2026-07-04]"):
            i = next(n for n, line in enumerate(lines) if line.startswith(tag))
            assert lines[i + 1].startswith("[Source:") and lines[i + 2] == "\n"
            gone.update({i, i + 1, i + 2})
        expected = "".join(line for n, line in enumerate(lines) if n not in gone)

        deleted = diary_index.prune(path, _dt.date(2026, 7, 4))

        assert _tags(deleted) == ["[2026-07-04]", "[2026-07-03]"]
        assert path.read_text(encoding="utf-8") == expected

    def test_the_protected_block_is_byte_identical_after_a_prune(self, tmp_path):
        original = _FIXTURE.read_text(encoding="utf-8")
        path = _index_file(tmp_path, original)
        end = original.index("<!-- /PROTECTED -->")

        diary_index.prune(path, _dt.date(2026, 8, 1))

        assert path.read_text(encoding="utf-8")[:end] == original[:end]

    def test_pruning_the_last_entry_does_not_grow_the_trailing_blank_run(
        self, tmp_path
    ):
        """The fixture ends in a run of blank lines, as a prompt-driven delete leaves behind."""

        def trailing_blanks(text: str) -> int:
            lines = text.splitlines()
            return len(lines) - len("\n".join(lines).rstrip("\n").splitlines())

        original = _FIXTURE.read_text(encoding="utf-8")
        path = _index_file(tmp_path, original)

        assert _tags(diary_index.prune(path, _dt.date(2026, 7, 3))) == ["[2026-07-03]"]
        assert trailing_blanks(path.read_text(encoding="utf-8")) == trailing_blanks(
            original
        )

    def test_nothing_past_the_window_leaves_the_file_unwritten(self, tmp_path):
        path = _index_file(tmp_path, _FIXTURE.read_text(encoding="utf-8"))
        before = path.stat().st_mtime_ns

        assert diary_index.prune(path, _dt.date(2026, 6, 29)) == []
        assert path.stat().st_mtime_ns == before


class TestPruneDiaryIndexRules:
    _HEAD = "# MEMORY.md\n\n<!-- PROTECTED -->\n[2020-01-01] a dated line in the protected block\n<!-- /PROTECTED -->\n\n## Rolling Diary Index\n\n"

    def test_every_entry_the_age_or_older_goes_not_only_the_boundary_date(
        self, tmp_path
    ):
        """A night that missed its prune is repaired by the next one."""
        path = _index_file(
            tmp_path,
            self._HEAD
            + (
                "[2026-06-30] new\n[Source: /d/2026-06-30.md]\n"
                "[2026-06-29] at the boundary\n[Source: /d/2026-06-29.md]\n"
                "[2026-06-28] a missed night\n[Source: /d/2026-06-28.md]\n"
            ),
        )

        assert _tags(diary_index.prune(path, _dt.date(2026, 6, 29))) == [
            "[2026-06-29]",
            "[2026-06-28]",
        ]
        assert (
            path.read_text(encoding="utf-8")
            == self._HEAD + "[2026-06-30] new\n[Source: /d/2026-06-30.md]\n"
        )

    def test_an_entry_without_its_source_line_goes_alone(self, tmp_path):
        """An entry can lack its ``[Source: …]`` line (as the fixture's 2026-09-19 one does): the line under it is the next entry."""
        path = _index_file(
            tmp_path,
            self._HEAD
            + (
                "[2026-06-01] lost its source line\n"
                "[2026-07-01] kept\n[Source: /d/2026-07-01.md]\n"
            ),
        )

        assert _tags(diary_index.prune(path, _dt.date(2026, 6, 29))) == ["[2026-06-01]"]
        assert (
            path.read_text(encoding="utf-8")
            == self._HEAD + "[2026-07-01] kept\n[Source: /d/2026-07-01.md]\n"
        )

    def test_a_dated_line_outside_the_index_section_is_never_touched(self, tmp_path):
        text = self._HEAD + (
            "[2026-06-01] old\n[Source: /d/2026-06-01.md]\n"
            "\n## Later section\n\n[2020-02-02] a dated line under another heading\n"
        )
        path = _index_file(tmp_path, text)

        assert _tags(diary_index.prune(path, _dt.date(2026, 6, 29))) == ["[2026-06-01]"]
        after = path.read_text(encoding="utf-8")
        assert "[2020-01-01] a dated line in the protected block" in after
        assert "[2020-02-02] a dated line under another heading" in after

    def test_a_tag_that_is_not_a_calendar_date_is_left_and_logged(
        self, tmp_path, caplog
    ):
        text = self._HEAD + "[2026-02-30] no such day\n[Source: /d/x.md]\n"
        path = _index_file(tmp_path, text)

        with caplog.at_level(logging.WARNING, logger="lucyd"):
            assert diary_index.prune(path, _dt.date(2026, 6, 29)) == []
        assert path.read_text(encoding="utf-8") == text
        assert "not a calendar date" in caplog.text

    def test_a_file_without_the_index_heading_is_left_and_logged(
        self, tmp_path, caplog
    ):
        text = "# MEMORY.md\n\n[2020-01-01] old\n[Source: /d/x.md]\n"
        path = _index_file(tmp_path, text)

        with caplog.at_level(logging.WARNING, logger="lucyd"):
            assert diary_index.prune(path, _dt.date(2026, 6, 29)) == []
        assert path.read_text(encoding="utf-8") == text
        assert "Rolling Diary Index" in caplog.text

    def test_a_missing_file_prunes_nothing(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING, logger="lucyd"):
            assert (
                diary_index.prune(tmp_path / "MEMORY.md", _dt.date(2026, 6, 29)) == []
            )
        assert "does not exist" in caplog.text


def _compact_config(workspace: Path, days: int) -> SimpleNamespace:
    return SimpleNamespace(
        user_name="testuser",
        diary_prompt="[AUTOMATED DAILY MAINTENANCE] {date}",
        diary_index_days=days,
        user_tz=_dt.timezone.utc,
        workspace=workspace,
    )


def _session_mgr() -> MagicMock:
    mgr = MagicMock()
    mgr.has_session = AsyncMock(return_value=True)
    mgr.get_or_create = AsyncMock(
        return_value=SimpleNamespace(id="s1", messages=[], compaction_count=0)
    )
    return mgr


class TestNightlyPassPrunesBeforeTheDiaryTurn:
    @pytest.mark.asyncio
    async def test_the_diary_turn_reads_a_file_with_the_aged_entries_already_gone(
        self, tmp_path
    ):
        today = _dt.datetime.now(_dt.timezone.utc).date()
        old = (today - _dt.timedelta(days=90)).isoformat()
        new = (today - _dt.timedelta(days=89)).isoformat()
        path = _index_file(
            tmp_path,
            (
                f"## Rolling Diary Index\n\n[{new}] kept\n[Source: /d/{new}.md]\n"
                f"[{old}] gone\n[Source: /d/{old}.md]\n"
            ),
        )
        seen: list[str] = []

        async def _turn(**_: object) -> bool:
            seen.append(path.read_text(encoding="utf-8"))
            return True

        result = await ops.handle_compact(
            _compact_config(tmp_path, 90),
            _session_mgr(),
            _turn,
            lambda _key: MagicMock(
                __aenter__=AsyncMock(), __aexit__=AsyncMock(return_value=False)
            ),
            AsyncMock(),
        )

        assert result["status"] == "completed"
        assert seen == [
            f"## Rolling Diary Index\n\n[{new}] kept\n[Source: /d/{new}.md]\n"
        ]

    @pytest.mark.asyncio
    async def test_a_window_of_zero_leaves_the_index_to_the_deployment(self, tmp_path):
        text = "## Rolling Diary Index\n\n[2000-01-01] ancient\n[Source: /d/x.md]\n"
        path = _index_file(tmp_path, text)

        await ops.handle_compact(
            _compact_config(tmp_path, 0),
            _session_mgr(),
            AsyncMock(return_value=True),
            lambda _key: MagicMock(
                __aenter__=AsyncMock(), __aexit__=AsyncMock(return_value=False)
            ),
            AsyncMock(),
        )

        assert path.read_text(encoding="utf-8") == text


class TestDiaryIndexDaysConfig:
    def test_the_default_is_no_pruning(self, tmp_path):
        toml = tmp_path / "lucyd.toml"
        toml.write_text(
            '[agent]\nname = "a"\nworkspace = "ws"\n[user]\nname = "u"\n'
            '[models.primary]\nprovider = "anthropic"\nmodel = "m"\n',
            encoding="utf-8",
        )
        assert load_config(str(toml)).diary_index_days == 0

    @pytest.mark.parametrize("value", ["-1", '"90"', "true"])
    def test_a_negative_or_non_integer_window_fails_startup(self, tmp_path, value):
        toml = tmp_path / "lucyd.toml"
        toml.write_text(
            '[agent]\nname = "a"\nworkspace = "ws"\n[user]\nname = "u"\n'
            '[models.primary]\nprovider = "anthropic"\nmodel = "m"\n'
            f"[behavior.compaction]\ndiary_index_days = {value}\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigError, match="diary_index_days"):
            load_config(str(toml))
