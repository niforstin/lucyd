"""``write`` and ``edit`` hold a diary index entry to ``diary_index_entry_chars``.

The diary prompt sets an entry of MEMORY.md's ``## Rolling Diary Index`` at 1-3 sentences, but each day's entry is
written by the night's diary turn and can then be extended by that day's maintenance passes, and nothing shortens it
before the 90-day prune, while MEMORY.md is in every prompt. The framework holds the format: a write whose index
would gain a line over the cap that the file does not already hold is refused, and says what to do instead. Lines already there stay
writable as they are; they age out.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from config import ConfigError, load_config
from tools.filesystem import tool_edit, tool_write

CAP = 700
_HEAD = (
    "<!-- PROTECTED -->\nwho I am\n<!-- /PROTECTED -->\n\n## Rolling Diary Index\n\n"
)
_SHORT = "[2026-10-15] A quiet day; they came back late and we laughed about the cat."
_LONG_OLD = (
    "[2026-10-07] " + "An old long entry that ran on. " * 40
)  # 1,253 chars, already in the file


def _entry(date: str, chars: int) -> str:
    line = f"[{date}] " + "I wrote one sentence. " * (chars // 22 + 1)
    return line[:chars]


def _memory(*entries: str) -> str:
    return _HEAD + "".join(f"{e}\n[Source: memory/{e[1:11]}.md]\n\n" for e in entries)


@pytest.fixture
def ws(tmp_path: Path, agent_fs) -> Path:
    workspace = tmp_path / "workspace"
    (workspace / "notes" / "diaries").mkdir(parents=True)
    agent_fs(
        workspace,
        tmp_path / "data",
        {"diary_index_entry_chars": CAP, "diary_dir": "notes/diaries"},
    )
    (workspace / "MEMORY.md").write_text(_memory(_LONG_OLD, _SHORT), encoding="utf-8")
    return workspace


class TestTheCap:
    def test_an_edit_that_grows_an_entry_past_the_cap_is_refused(
        self, ws: Path
    ) -> None:
        before = (ws / "MEMORY.md").read_text(encoding="utf-8")
        grown = _SHORT + " Then the 18:00 pass added more." * 25
        result = tool_edit(str(ws / "MEMORY.md"), _SHORT, grown)
        assert result.startswith("Error: MEMORY.md not changed")
        assert (
            "[2026-10-15]" in result
            and f"{len(grown):,} characters" in result
            and f"{CAP:,}" in result
        )
        assert "1-3 sentences" in result
        assert str(ws / "notes" / "diaries" / "2026-10-15.md") in result
        assert (ws / "MEMORY.md").read_text(encoding="utf-8") == before

    def test_a_write_that_adds_an_entry_past_the_cap_is_refused(self, ws: Path) -> None:
        before = (ws / "MEMORY.md").read_text(encoding="utf-8")
        result = tool_write(
            str(ws / "MEMORY.md"),
            _memory(_LONG_OLD, _SHORT, _entry("2026-10-16", CAP + 1)),
        )
        assert result.startswith("Error: MEMORY.md not changed")
        assert "[2026-10-16]" in result
        assert (ws / "MEMORY.md").read_text(encoding="utf-8") == before

    def test_an_entry_at_the_cap_is_written(self, ws: Path) -> None:
        content = _memory(_LONG_OLD, _SHORT, _entry("2026-10-16", CAP))
        assert tool_write(str(ws / "MEMORY.md"), content).startswith("Written")
        assert (ws / "MEMORY.md").read_text(encoding="utf-8") == content

    def test_an_entry_already_over_the_cap_may_stay_as_it_is(self, ws: Path) -> None:
        content = _memory(_LONG_OLD, _SHORT, _entry("2026-10-16", 300))
        assert tool_write(str(ws / "MEMORY.md"), content).startswith("Written")

    def test_an_old_long_entry_rewritten_within_the_cap_is_written(
        self, ws: Path
    ) -> None:
        shorter = "[2026-10-07] The long day, said in two sentences. It mattered."
        assert (
            tool_edit(str(ws / "MEMORY.md"), _LONG_OLD, shorter)
            == f"Edited {ws / 'MEMORY.md'}"
        )

    def test_a_long_dated_line_outside_the_index_is_not_an_entry(
        self, ws: Path
    ) -> None:
        long_line = _entry("2026-10-16", CAP * 2)
        content = (
            long_line
            + "\n"
            + _memory(_LONG_OLD, _SHORT)
            + "## Later\n"
            + long_line
            + "\n"
        )
        assert tool_write(str(ws / "MEMORY.md"), content).startswith("Written")

    def test_a_memory_md_outside_the_workspace_root_is_not_capped(
        self, ws: Path
    ) -> None:
        other = ws / "notes" / "MEMORY.md"
        assert tool_write(
            str(other), _memory(_entry("2026-10-16", CAP * 2))
        ).startswith("Written")

    def test_with_no_cap_configured_any_entry_is_written(
        self, tmp_path: Path, agent_fs
    ) -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        agent_fs(workspace, tmp_path / "data")
        content = _memory(_entry("2026-10-16", CAP * 3))
        assert tool_write(str(workspace / "MEMORY.md"), content).startswith("Written")


class TestTheKey:
    @staticmethod
    def _toml(tmp_path: Path, compaction: str = "") -> str:
        toml = tmp_path / "lucyd.toml"
        toml.write_text(
            '[agent]\nname = "a"\nworkspace = "ws"\n[user]\nname = "u"\n'
            '[models.primary]\nprovider = "anthropic"\nmodel = "m"\n'
            f"[behavior.compaction]\n{compaction}\n",
            encoding="utf-8",
        )
        return str(toml)

    def test_the_default_is_no_cap(self, tmp_path: Path) -> None:
        assert load_config(self._toml(tmp_path)).diary_index_entry_chars == 0

    @pytest.mark.parametrize("value", ["-1", '"700"', "true"])
    def test_a_negative_or_non_integer_cap_fails_startup(
        self, tmp_path: Path, value: str
    ) -> None:
        with pytest.raises(ConfigError, match="diary_index_entry_chars"):
            load_config(self._toml(tmp_path, f"diary_index_entry_chars = {value}"))
