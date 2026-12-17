"""A live fact naming a path in the agent's workspace that is gone says so, and a pass asks about it once.

Shown as stored, such a fact is found out only by trying the path, and the
turns that try cannot retire it (the diary turn has no memory_forget), so the
diary turn would probe the gone path night after night and the facts would
stay live indefinitely.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

import maintain_state
from memory import facts_shown, names_a_gone_path, recall
from messages import Message
from pipeline import MessagePipeline, _MessageState
from providers import LLMResponse, Usage
from session import Session


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    (ws / "notes" / "nicolas").mkdir(parents=True)
    (ws / "notes" / "nicolas" / "Trip Ideas.md").write_text("x")
    (ws / "notes" / "nicolas" / "plan.md").write_text("x")
    return ws


class TestNamesAGonePath:
    def test_a_missing_directory_level_is_gone(self, workspace: Path) -> None:
        value = f"read {workspace}/notes/daily-log/ each night for the day's log"
        assert names_a_gone_path(value, workspace)

    def test_a_missing_file_in_a_present_directory_is_gone(
        self, workspace: Path
    ) -> None:
        assert names_a_gone_path(f"see {workspace}/notes/nicolas/old.md.", workspace)

    def test_an_existing_file_is_not_gone(self, workspace: Path) -> None:
        value = f"the plan lives in `{workspace}/notes/nicolas/plan.md`, read it first"
        assert not names_a_gone_path(value, workspace)

    def test_a_name_with_a_space_cut_short_by_the_prose_is_not_gone(
        self, workspace: Path
    ) -> None:
        value = (
            f"the user's ideas: {workspace}/notes/nicolas/Trip Ideas.md (keep adding)"
        )
        assert not names_a_gone_path(value, workspace)

    def test_a_path_outside_the_workspace_is_never_judged(
        self, workspace: Path
    ) -> None:
        assert not names_a_gone_path(
            "the shared docs are in /mnt/archive/docs", workspace
        )
        assert not names_a_gone_path(
            f"https://example.com{workspace}/notes/gone.md", workspace
        )

    def test_a_glob_is_not_a_path(self, workspace: Path) -> None:
        assert not names_a_gone_path(f"index {workspace}/notes/*.md", workspace)


class TestRecallMarksIt:
    @pytest.mark.asyncio
    async def test_recall_stamps_a_gone_path_and_leaves_a_present_one(
        self, pool: Any, workspace: Path
    ) -> None:
        gone = await pool.fetchval(
            "INSERT INTO knowledge.facts (entity, attribute, value) VALUES "
            "('nicolas', 'daily_log', $1) RETURNING id",
            f"the user's day log is in {workspace}/notes/daily-log/",
        )
        kept = await pool.fetchval(
            "INSERT INTO knowledge.facts (entity, attribute, value) VALUES "
            "('nicolas', 'plan_file', $1) RETURNING id",
            f"the user's plan is in {workspace}/notes/nicolas/plan.md",
        )
        memory = AsyncMock(vector_enabled=False)
        memory.search.return_value = []
        config = SimpleNamespace(
            recall_max_facts=20, recall_max_episodes=3, workspace=workspace
        )

        blocks = await recall("what does nicolas log?", pool, memory, config)

        (facts,) = [b for b in blocks if b.section == "[Known facts]"]
        (gone_line,) = [e for e in facts.entries if f"[#{gone}," in e]
        (kept_line,) = [e for e in facts.entries if f"[#{kept}," in e]
        assert gone_line.endswith(", path gone]")
        assert "path gone" not in kept_line

    def test_a_whole_line_with_the_mark_still_counts_as_shown(self) -> None:
        line = (
            "  nicolas — daily log: the user's day log is in /data/workspace/notes/x/ "
            "[#4242, 2026-05-02, path gone]"
        )
        rows = [
            cast(
                Message,
                {
                    "role": "tool_result",
                    "results": [
                        {
                            "tool_call_id": "m1",
                            "tool_name": "memory_search",
                            "content": "[Known facts]\n" + line,
                        }
                    ],
                },
            )
        ]
        assert facts_shown(rows) == frozenset({4242})


def _pipeline(data_dir: Path, workspace: Path, pool: Any = None) -> SimpleNamespace:
    fake = SimpleNamespace(
        _config=SimpleNamespace(data_dir=data_dir, workspace=workspace), _pool=pool
    )
    fake._neighbours_check = MagicMock(return_value=None)
    fake._diary_refresh_check = MagicMock(return_value=None)
    fake._gone_paths_check = lambda c: MessagePipeline._gone_paths_check(
        cast(MessagePipeline, fake), c
    )
    return fake


def _ctx(
    sender: str = "maintenance", rows: list[Message] | None = None
) -> _MessageState:
    ctx = _MessageState(
        text="",
        sender=sender,
        talker="system",
        trace_id="4242aaaa-0000-4000-8000-000000000000",
        session_key=f"system:{sender}",
    )
    ctx.session = cast(
        Session,
        SimpleNamespace(
            id="s",
            messages=rows
            or [cast(Message, {"role": "user", "content": "=== Catch up ==="})],
        ),
    )
    return ctx


def _close(fake: SimpleNamespace, ctx: _MessageState) -> str | None:
    response = LLMResponse(
        text="Caught up.", tool_calls=[], stop_reason="end_turn", usage=Usage()
    )
    return MessagePipeline._final_nudge(cast(MessagePipeline, fake), ctx, response)


class TestThePassAsksOnce:
    @staticmethod
    async def _facts(pool: Any, workspace: Path) -> tuple[int, int, int]:
        gone = await pool.fetchval(
            "INSERT INTO knowledge.facts (entity, attribute, value) VALUES "
            "('nicolas', 'daily_log', $1) RETURNING id",
            f"the user's day log is in {workspace}/notes/daily-log/",
        )
        present = await pool.fetchval(
            "INSERT INTO knowledge.facts (entity, attribute, value) VALUES "
            "('nicolas', 'plan_file', $1) RETURNING id",
            f"the user's plan is in {workspace}/notes/nicolas/plan.md",
        )
        retired = await pool.fetchval(
            "INSERT INTO knowledge.facts (entity, attribute, value, invalidated_at) "
            "VALUES ('nicolas', 'old_log', $1, now()) RETURNING id",
            f"the user's old log is in {workspace}/notes/old-daily/",
        )
        return gone, present, retired

    @pytest.mark.asyncio
    async def test_the_close_lists_each_gone_path_fact_whole_and_asks_once(
        self, pool: Any, tmp_path: Path, workspace: Path
    ) -> None:
        gone, present, retired = await self._facts(pool, workspace)
        fake = _pipeline(tmp_path, workspace, pool)
        ctx = _ctx()

        await MessagePipeline._carry_gone_paths(cast(MessagePipeline, fake), ctx)
        cue = _close(fake, ctx)

        assert cue is not None
        assert f"[#{gone}, " in cue and ", path gone]" in cue
        assert "daily-log" in cue
        assert f"#{present}" not in cue and f"#{retired}" not in cue
        assert "memory_forget" in cue and "memory_write" in cue
        asked = maintain_state.load_fact_ids(
            maintain_state.gone_paths_asked_path(tmp_path)
        )
        assert asked == [gone]

        again = _ctx()
        await MessagePipeline._carry_gone_paths(cast(MessagePipeline, fake), again)
        assert _close(fake, again) is None, "a fact asked once is not asked again"

    @pytest.mark.asyncio
    async def test_a_fact_the_turn_forgot_is_not_asked(
        self, pool: Any, tmp_path: Path, workspace: Path
    ) -> None:
        gone, _, _ = await self._facts(pool, workspace)
        rows = [
            cast(Message, {"role": "user", "content": "=== Catch up ==="}),
            cast(
                Message,
                {
                    "role": "agent",
                    "tool_calls": [
                        {
                            "id": "f1",
                            "name": "memory_forget",
                            "arguments": {"ids": [gone]},
                        }
                    ],
                },
            ),
            cast(
                Message,
                {
                    "role": "tool_result",
                    "results": [
                        {
                            "tool_call_id": "f1",
                            "tool_name": "memory_forget",
                            "content": f"Forgotten: #{gone}",
                        }
                    ],
                },
            ),
        ]
        fake = _pipeline(tmp_path, workspace, pool)
        ctx = _ctx(rows=rows)
        await MessagePipeline._carry_gone_paths(cast(MessagePipeline, fake), ctx)
        assert _close(fake, ctx) is None

    @pytest.mark.asyncio
    async def test_only_a_maintenance_turn_takes_them_up(
        self, pool: Any, tmp_path: Path, workspace: Path
    ) -> None:
        await self._facts(pool, workspace)
        fake = _pipeline(tmp_path, workspace, pool)
        smoke = _ctx(sender="automation")
        await MessagePipeline._carry_gone_paths(cast(MessagePipeline, fake), smoke)
        assert _close(fake, smoke) is None
