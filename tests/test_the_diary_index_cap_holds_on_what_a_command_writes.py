"""The diary index cap holds on what an ``exec`` or ``run_script`` child writes into MEMORY.md, as on write and edit.

``write`` and ``edit`` refuse an index entry over ``[behavior.compaction] diary_index_entry_chars``
(``diary_index.refuse_long_entry``), but a maintenance pass may write MEMORY.md through ``exec``, one batched write
of several files, where nothing else would hold the cap: an entry could grow past it pass by pass, unannounced.
After an agent's child ran, on every turn, an index entry it left longer than the cap that the file did not already
hold is put back as it stood before the call (an entry the call added is left out), what the child wrote is kept
under the held directory, the rest of the call's writes stay, and the result tells the agent in edit's words what to
do instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from config import DEFAULT_PRONOUNS
from tools import set_dispatching_talker, shell
from tools.filesystem import ChildWriteGuard

CAP = 700
_HEAD = "# Memory\n\n## Facts\n- the cat is called Mia\n\n## Rolling Diary Index\n\n"
_TAIL = "## Later\n- nothing yet\n"
_SHORT = (
    "[2026-10-15] A quiet day; the user came back late and we laughed about the cat."
)
_LONG_OLD = "[2026-10-07] " + "An old long entry that ran on. " * 40


def _memory(*entries: str, head: str = _HEAD) -> str:
    return (
        head
        + "".join(f"{e}\n[Source: notes/diaries/{e[1:11]}.md]\n\n" for e in entries)
        + _TAIL
    )


def _grown(entry: str, chars: int) -> str:
    return (entry + " Then the pass added more." * (chars // 26 + 1))[:chars]


@pytest.fixture
def ws(tmp_path: Path, agent_fs, monkeypatch):
    workspace = tmp_path / "workspace"
    (workspace / "notes" / "diaries").mkdir(parents=True)
    agent_fs(
        workspace,
        tmp_path / "data",
        {"diary_index_entry_chars": CAP, "diary_dir": "notes/diaries"},
    )
    (workspace / "MEMORY.md").write_text(_memory(_LONG_OLD, _SHORT), encoding="utf-8")
    (workspace / "CONTEXT.md").write_text("# Context\n", encoding="utf-8")
    monkeypatch.setattr(
        shell,
        "_guard",
        ChildWriteGuard(
            workspace=workspace,
            held=tmp_path / "held",
            display_name="nicolas",
            pronouns=DEFAULT_PRONOUNS,
            watched=(),
            self_writes=tmp_path / "self-writes.json",
        ),
    )
    yield workspace
    set_dispatching_talker("")


async def _agent_batch(ws: Path, memory: str, tmp_path: Path) -> str:
    """One exec call of the agent writing MEMORY.md, CONTEXT.md and the day's diary file, as its passes do."""
    staged = tmp_path / "staged-memory.md"
    staged.write_text(memory, encoding="utf-8")
    return await shell.tool_exec(
        f"cp {staged} {ws}/MEMORY.md; "
        f"printf '# Context\\n- holding: the date\\n' > {ws}/CONTEXT.md; "
        f"printf 'the day, whole\\n' > {ws}/notes/diaries/2026-10-15.md; echo done"
    )


class TestAnEntryACommandGrowsPastTheCap:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("who", ["system", "user", "agent"])
    async def test_is_put_back_as_it_stood_and_the_calls_other_writes_stay(
        self, ws: Path, tmp_path: Path, who: str
    ) -> None:
        set_dispatching_talker(who)
        grown = _grown(_SHORT, 810)
        head = _HEAD.replace("Mia\n", "Mia\n- the user likes tea\n")
        result = await _agent_batch(ws, _memory(_LONG_OLD, grown, head=head), tmp_path)

        assert (ws / "MEMORY.md").read_text(encoding="utf-8") == _memory(
            _LONG_OLD, _SHORT, head=head
        )
        assert (ws / "CONTEXT.md").read_text() == "# Context\n- holding: the date\n"
        diary = ws / "notes" / "diaries" / "2026-10-15.md"
        assert diary.read_text() == "the day, whole\n"
        assert result.startswith("done\n")
        assert (
            "[2026-10-15]" in result and "back as it stood before this call" in result
        )
        assert "810 characters" in result and f"{CAP:,}" in result
        assert "Write that entry whole again in 1-3 sentences" in result
        assert str(diary) in result
        (kept,) = (tmp_path / "held").rglob("MEMORY.md")
        assert grown in kept.read_text(encoding="utf-8")

    @pytest.mark.asyncio
    async def test_that_it_adds_is_left_out(self, ws: Path, tmp_path: Path) -> None:
        set_dispatching_talker("system")
        new = _grown("[2026-10-16] A new day.", CAP + 1)
        result = await _agent_batch(ws, _memory(_LONG_OLD, _SHORT, new), tmp_path)

        assert (ws / "MEMORY.md").read_text(encoding="utf-8") == _memory(
            _LONG_OLD, _SHORT
        )
        assert "[2026-10-16]" in result and "not kept" in result
        assert "Write that entry whole again in 1-3 sentences" in result


class TestWhatTheCapLeavesAlone:
    @pytest.mark.asyncio
    async def test_an_entry_within_the_cap(self, ws: Path, tmp_path: Path) -> None:
        set_dispatching_talker("system")
        grown = _grown(_SHORT, CAP)
        result = await _agent_batch(ws, _memory(_LONG_OLD, grown), tmp_path)

        assert (ws / "MEMORY.md").read_text(encoding="utf-8") == _memory(
            _LONG_OLD, grown
        )
        assert result == "done\n"
        assert not (tmp_path / "held").exists()

    @pytest.mark.asyncio
    async def test_an_entry_the_file_already_held_as_it_is(
        self, ws: Path, tmp_path: Path
    ) -> None:
        set_dispatching_talker("system")
        result = await _agent_batch(ws, _memory(_LONG_OLD, _SHORT), tmp_path)

        assert _LONG_OLD in (ws / "MEMORY.md").read_text(encoding="utf-8")
        assert result == "done\n"
