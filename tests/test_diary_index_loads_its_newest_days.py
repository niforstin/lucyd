"""``[agent.context] diary_index_load_days``: the prompt carries the diary index's newest days only.

MEMORY.md is a semi-stable file, read whole into every call; its ``## Rolling Diary Index`` can grow to most of its
tokens, mostly entries older than any day the user's turns name. The key keeps the prompt's copy to the entries
within N days of the newest entry the file holds (never of the clock, so the copy changes only when the file does),
says in the file's boundary marker what it left out, and ``write`` refuses to drop an entry the copy left out, since
the agent was never shown it. 0, the default, is the file whole: byte-identical to before. The file, the 90-day
prune and every other byte stay as they are.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from config import Config, ConfigError
from context import ContextBuilder

_HEAD = "# Memory\n\n## What I've Learned\n\n- a rule the agent keeps\n\n## Rolling Diary Index\n\n"
_DAYS = [
    "2026-08-13",
    "2026-09-01",
    "2026-10-10",
    "2026-10-11",
    "2026-10-12",
    "2026-11-01",
    "2026-11-10",
]


def _entry(day: str) -> str:
    return f"[{day}] We talked about the day {day} and the cat.\n[Source: notes/diaries/{day}.md]\n"


def _memory(days: list[str], tail: str = "") -> str:
    # One blank line between most entries, none between two of them, as a real file can have it.
    body = "".join(_entry(d) + ("" if d == "2026-10-11" else "\n") for d in days)
    return _HEAD + body + tail


def _semi(workspace: Path, days: int, semi_stable: list[str] | None = None) -> str:
    builder = ContextBuilder(
        workspace=workspace,
        stable_files=[],
        semi_stable_files=semi_stable or ["MEMORY.md"],
        self_writes=workspace / "self-writes.json",
        diary_index_load_days=days,
    )
    (block,) = [b for b in builder.build() if b["tier"] == "semi_stable"]
    return block["text"]


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "MEMORY.md").write_text(_memory(_DAYS), encoding="utf-8")
    return workspace


class TestThePromptCopy:
    def test_at_zero_the_block_is_the_file_whole_byte_for_byte(self, ws: Path) -> None:
        assert _semi(ws, 0) == f"--- MEMORY.md ---\n{_memory(_DAYS)}"

    def test_at_30_the_entries_older_than_the_newest_minus_30_days_are_left_out(
        self, ws: Path
    ) -> None:
        """Newest entry 2026-11-10: 2026-10-12 is inside 30 days, 2026-10-11 and older are not. Each left-out
        entry goes with its [Source: …] line and the blank line after it, as diary_index.prune takes one; every
        other byte is the file's."""
        text = _semi(ws, 30)
        body = text.split("\n", 1)[1]
        assert (
            body
            == _HEAD
            + _entry("2026-10-12")
            + "\n"
            + _entry("2026-11-01")
            + "\n"
            + _entry("2026-11-10")
            + "\n"
        )

    def test_the_marker_says_what_was_left_out_and_where_it_is(self, ws: Path) -> None:
        marker = _semi(ws, 30).split("\n", 1)[0]
        assert marker == (
            "--- MEMORY.md (its Rolling Diary Index shows the entries of the newest 30 days here; "
            "4 older ones, 2026-08-13 to 2026-10-11, stay in the file: read it for them) ---"
        )

    def test_the_window_counts_from_the_newest_entry_not_the_clock(
        self, tmp_path: Path
    ) -> None:
        """An index whose newest entry is years old still shows its newest 30 days."""
        workspace = tmp_path / "w"
        workspace.mkdir()
        (workspace / "MEMORY.md").write_text(
            _memory(["2019-01-01", "2019-03-01", "2019-03-20"]), encoding="utf-8"
        )
        body = _semi(workspace, 30).split("\n", 1)[1]
        assert (
            "[2019-03-01]" in body
            and "[2019-03-20]" in body
            and "[2019-01-01]" not in body
        )

    def test_an_index_inside_the_window_is_the_file_whole(self, ws: Path) -> None:
        assert _semi(ws, 365) == _semi(ws, 0)

    def test_text_after_the_index_section_stays(self, tmp_path: Path) -> None:
        workspace = tmp_path / "w"
        workspace.mkdir()
        tail = "## Later\n\n[2020-01-01] a dated line under another heading stays\n"
        (workspace / "MEMORY.md").write_text(_memory(_DAYS, tail), encoding="utf-8")
        body = _semi(workspace, 30).split("\n", 1)[1]
        assert body.endswith("\n" + tail) and "[2026-08-13]" not in body

    def test_a_file_without_the_index_heading_is_whole(self, tmp_path: Path) -> None:
        workspace = tmp_path / "w"
        workspace.mkdir()
        text = _memory(_DAYS).replace("## Rolling Diary Index", "## Something else")
        (workspace / "MEMORY.md").write_text(text, encoding="utf-8")
        assert _semi(workspace, 30) == f"--- MEMORY.md ---\n{text}"

    def test_another_file_is_never_cut(self, ws: Path) -> None:
        (ws / "CONTEXT.md").write_text(_memory(_DAYS), encoding="utf-8")
        text = _semi(ws, 30, ["CONTEXT.md"])
        assert text == f"--- CONTEXT.md ---\n{_memory(_DAYS)}"

    def test_the_daemon_passes_the_key_to_its_context_builder(
        self, tmp_path: Path
    ) -> None:
        from lucyd import LucydDaemon

        workspace = tmp_path / "workspace"
        workspace.mkdir()
        (workspace / "MEMORY.md").write_text(_memory(_DAYS), encoding="utf-8")
        daemon = LucydDaemon(
            Config(
                {
                    "agent": {
                        "name": "Mira",
                        "workspace": str(workspace),
                        "context": {
                            "semi_stable": ["MEMORY.md"],
                            "diary_index_load_days": 30,
                        },
                    },
                    "user": {"name": "Alex Doe"},
                    "models": {"primary": {"provider": "anthropic", "model": "m"}},
                    "paths": {"data_dir": str(tmp_path / "data")},
                },
                config_dir=tmp_path,
            )
        )
        daemon.session_mgr = MagicMock()
        daemon._init_context()
        (semi,) = [
            b["text"]
            for b in daemon.context_builder.build()
            if b["tier"] == "semi_stable"
        ]
        assert "[2026-08-13]" not in semi and "[2026-10-12]" in semi


class TestAWriteKeepsWhatSheWasNotShown:
    @staticmethod
    def _wire(workspace: Path, data_dir: Path, days: int) -> None:
        from tools import filesystem

        filesystem.configure(
            config=Config(
                {
                    "agent": {
                        "name": "Lucy",
                        "workspace": str(workspace),
                        "context": {
                            "semi_stable": ["MEMORY.md"],
                            "diary_index_load_days": days,
                        },
                    },
                    "user": {"name": "nicolas"},
                    "models": {"primary": {"provider": "anthropic", "model": "m"}},
                    "paths": {"data_dir": str(data_dir)},
                    "tools": {"filesystem": {"allowed_paths": [str(workspace.parent)]}},
                }
            )
        )

    def test_a_write_that_drops_a_left_out_entry_is_refused(
        self, ws: Path, tmp_path: Path, agent_fs
    ) -> None:
        from tools.filesystem import tool_write

        self._wire(ws, tmp_path / "data", 30)
        before = (ws / "MEMORY.md").read_text(encoding="utf-8")
        result = tool_write(
            str(ws / "MEMORY.md"),
            _memory(["2026-10-12", "2026-11-01", "2026-11-10", "2026-11-11"]),
        )
        assert result.startswith("Error: MEMORY.md not changed")
        assert "4 of its Rolling Diary Index entries" in result
        assert "[2026-08-13]" in result and "[2026-10-11]" in result
        assert "edit" in result
        assert (ws / "MEMORY.md").read_text(encoding="utf-8") == before

    def test_a_write_that_keeps_them_is_written(
        self, ws: Path, tmp_path: Path, agent_fs
    ) -> None:
        from tools.filesystem import tool_write

        self._wire(ws, tmp_path / "data", 30)
        after = _memory([*_DAYS, "2026-11-11"])
        assert tool_write(str(ws / "MEMORY.md"), after).startswith("Written")
        assert (ws / "MEMORY.md").read_text(encoding="utf-8") == after

    def test_at_zero_a_write_is_not_checked_for_them(
        self, ws: Path, tmp_path: Path, agent_fs
    ) -> None:
        from tools.filesystem import tool_write

        self._wire(ws, tmp_path / "data", 0)
        after = _memory(["2026-11-10"])
        assert tool_write(str(ws / "MEMORY.md"), after).startswith("Written")

    def test_an_edit_names_what_it_removes_and_is_not_checked(
        self, ws: Path, tmp_path: Path, agent_fs
    ) -> None:
        from tools.filesystem import tool_edit

        self._wire(ws, tmp_path / "data", 30)
        result = tool_edit(str(ws / "MEMORY.md"), _entry("2026-08-13") + "\n", "")
        assert not result.startswith("Error"), result
        assert "[2026-08-13]" not in (ws / "MEMORY.md").read_text(encoding="utf-8")


class TestTheKey:
    def test_its_default_is_zero(self, minimal_toml_data) -> None:
        assert Config(minimal_toml_data).diary_index_load_days == 0

    @pytest.mark.parametrize("value", [-1, 1.5, "30", True])
    def test_anything_but_an_integer_of_zero_or_more_is_refused(
        self, minimal_toml_data, value
    ) -> None:
        minimal_toml_data["agent"]["context"]["diary_index_load_days"] = value
        with pytest.raises(
            ConfigError,
            match=r"\[agent\.context\] diary_index_load_days must be an integer >= 0",
        ):
            Config(minimal_toml_data)
