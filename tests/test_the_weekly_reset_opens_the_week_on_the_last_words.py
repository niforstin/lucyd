"""The weekly reset opens the next session on the closed one's last words.

The Monday reset (``operations.handle_session_reset``) closes ``user:<name>``.
With no successor opened, the user's first message of the week would meet an
empty history: the agent's first reply would take its register from its files'
prose alone, and the session would keep it. The reset opens the successor on
the closed session's rows after its compaction rows (the verbatim tail the
last compaction kept, and what came after it), cleaned as a compaction cleans
the rows it keeps and each under its own time; the summary stays behind with
the week's drift.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
from pathlib import Path
from typing import Any

import pytest

import operations as ops
from config import Config
from maintain_state import idle_minutes_since_user
from messages import Message, mark_turn_opener
from providers.anthropic import AnthropicProvider
from session import Session, SessionManager

DIARY_DIR = "notes/diaries"

USER_KEY = "user:Nicolas"


def _config(workspace: Path) -> Config:
    return Config(
        {
            "agent": {"name": "Lucy", "workspace": str(workspace)},
            "user": {"name": "Nicolas", "timezone": "Europe/Vienna"},
            "models": {
                "primary": {
                    "provider": "anthropic",
                    "model": "m",
                    "cost_per_mtok": [1.0, 1.0, 1.0, 1.0],
                }
            },
            "session": {"auto_reset": {"enabled": True, "idle_minutes": 60}},
            "behavior": {"compaction": {"diary_dir": DIARY_DIR}},
        }
    )


@pytest.fixture
def config(tmp_path: Path) -> Config:
    ws = tmp_path / "workspace"
    diary = ws / DIARY_DIR
    diary.mkdir(parents=True)
    cfg = _config(ws)
    (diary / f"{_dt.datetime.now(cfg.user_tz).date()}.md").write_text("# diary")
    return cfg


def _lock_factory() -> Any:
    locks: dict[str, asyncio.Lock] = {}

    def factory(key: str) -> asyncio.Lock:
        return locks.setdefault(key, asyncio.Lock())

    return factory


_SUMMARY: list[Message] = [
    {
        "role": "user",
        "content": "[Previous conversation summary, written Sun 22:00]\na week",
        "synthetic": True,
        "compaction": True,
    },
    {
        "role": "user",
        "content": "[system: This conversation was compacted.]",
        "synthetic": True,
        "compaction": True,
    },
]


def _turn(tools: str = "T", compaction: int = 0) -> list[Message]:
    """The user's voice note and the agent's voice reply, as the pipeline keeps a turn."""
    return [
        {
            "role": "user",
            "content": "[Sun 21:40] hey, still up?",
            "system_cue": "[voice message: reply with tts]",
            "turn_note": "Recall: nothing",
            "turn_tools": tools,
            "turn_compaction": compaction,
            "turn_changes": "AGENTS.md changed: a line",
        },  # type: ignore[list-item]  # a row as the pipeline keeps it
        {
            "role": "agent",
            "model": "claude-fable-5-2",
            "key_env": "K",
            "message_id": "msg_1",
            "content_blocks": [
                {
                    "type": "thinking",
                    "thinking": "the user is tired",
                    "signature": "sig-1",
                },
                {
                    "type": "tool_use",
                    "id": "tts_1",
                    "name": "tts",
                    "input": {"text": "yeah. barely.", "ends_turn": True},
                },
            ],
            "thinking": "the user is tired",
            "tool_calls": [
                {
                    "id": "tts_1",
                    "name": "tts",
                    "arguments": {"text": "yeah. barely.", "ends_turn": True},
                }
            ],
            "usage": {"context_tokens": 51000, "input_tokens": 10},
        },
        {
            "role": "tool_result",
            "results": [
                {"tool_call_id": "tts_1", "tool_name": "tts", "content": "rendered"}
            ],
        },
        {
            "role": "agent",
            "model": "claude-fable-5-2",
            "key_env": "K",
            "text": "NO_REPLY",
            "usage": {"context_tokens": 51100, "input_tokens": 12},
        },
    ]


async def _last_week(pool: Any, rows: list[Message]) -> str:
    """A session opened 9 days ago whose rows were written 3 hours ago; returns its id."""
    mgr = SessionManager(pool, agent_name="Lucy")
    session = await mgr.get_or_create(USER_KEY, model="claude-fable-5-2")
    session.messages = [dict(m) for m in rows]  # type: ignore[misc]  # copies of the rows
    await session.save_state()
    await pool.execute(
        "UPDATE sessions.sessions SET created_at = now() - interval '9 days' WHERE id = $1",
        session.id,
    )
    await pool.execute(
        "UPDATE sessions.messages SET created_at = now() - interval '3 hours' "
        "- (interval '1 minute' * (100 - ordinal)) WHERE session_id = $1",
        session.id,
    )
    return session.id


async def _rows(pool: Any, session_id: str) -> list[tuple[str, _dt.datetime]]:
    return [
        (r["content"], r["created_at"])
        for r in await pool.fetch(
            "SELECT content::text AS content, created_at FROM sessions.messages "
            "WHERE session_id = $1 ORDER BY ordinal",
            session_id,
        )
    ]


@pytest.mark.asyncio
async def test_the_successor_opens_on_the_rows_after_the_summary(
    pool: Any, config: Config
) -> None:
    old_id = await _last_week(pool, _SUMMARY + _turn())
    old_rows = await _rows(pool, old_id)
    idle_before = await idle_minutes_since_user(pool, USER_KEY, include_synthetic=True)
    mgr = SessionManager(pool, agent_name="Lucy")
    harvested: list[tuple[str, int]] = []
    mgr.on_close(lambda s: harvested.append((s.id, len(s.messages))))

    result = await ops.handle_session_reset(config, mgr, pool, _lock_factory())

    assert result["outcome"] == "reset"
    assert result["closed_session"] == old_id
    assert result["carried_rows"] == 4
    new_id = result["opened_session"]
    open_ids = await pool.fetch(
        "SELECT id FROM sessions.sessions WHERE contact = $1 AND closed_at IS NULL",
        USER_KEY,
    )
    assert [r["id"] for r in open_ids] == [new_id]
    assert harvested == [(old_id, 6)], (
        "the pre-close harvest reads the whole closed session"
    )

    successor = Session(new_id, pool)
    assert await successor.load()
    rows = [
        {k: v for k, v in m.items() if k != "_created_at"} for m in successor.messages
    ]
    assert not any(m.get("compaction") for m in rows), "no summary is carried"
    assert rows[0] == {
        "role": "user",
        "content": "[Sun 21:40] hey, still up?",
        "system_cue": "[voice message: reply with tts]",
    }, "the compaction's clean-up: no turn field of the old session goes on"
    assert [m["role"] for m in rows] == ["user", "agent", "tool_result", "agent"]
    assert rows[1]["tool_calls"][0]["name"] == "tts"  # type: ignore[typeddict-item]
    assert not any("usage" in m for m in rows)
    # each row under its own time: the idle gate, held lines and report stamps read it
    assert [at for _, at in await _rows(pool, new_id)] == [at for _, at in old_rows[2:]]
    idle_after = await idle_minutes_since_user(pool, USER_KEY, include_synthetic=True)
    assert idle_before is not None and idle_after is not None
    assert abs(idle_after - idle_before) < 1.0


@pytest.mark.asyncio
async def test_no_thinking_block_of_a_carried_row_goes_back(
    pool: Any, config: Config
) -> None:
    """A session that never compacted kept its turn fields at count 0; the
    successor's first turn opens at count 0 under the same tools, so without the
    clean-up the wire would send last week's thinking under a new prompt (Fable
    5.2 answers that with a 400)."""
    await _last_week(pool, _turn(tools="T", compaction=0))
    mgr = SessionManager(pool, agent_name="Lucy")
    result = await ops.handle_session_reset(config, mgr, pool, _lock_factory())
    successor = await mgr.get_or_create(USER_KEY)
    assert successor.id == result["opened_session"]

    request: list[Message] = [dict(m) for m in successor.messages]  # type: ignore[misc]
    request.append(
        {
            "role": "user",
            "content": "[Mon 09:12] morning",
            "turn_note": "",
            "turn_tools": "T",
            "turn_compaction": successor.compaction_count,
        }  # type: ignore[typeddict-item]  # a row as the pipeline keeps it
    )
    mark_turn_opener(request)
    wire = AnthropicProvider(
        api_key="k",
        model="claude-fable-5-2",
        cache_control=True,
        cache_ttl="1h",
        key_env="K",  # the key that signed the carried row's thinking
    ).format_messages(request, cache_scope="conversation")

    blocks = [b for m in wire if isinstance(m["content"], list) for b in m["content"]]
    assert not [b for b in blocks if b.get("type") in ("thinking", "redacted_thinking")]
    assert [b["name"] for b in blocks if b.get("type") == "tool_use"] == ["tts"]


@pytest.mark.asyncio
async def test_a_session_folded_to_its_summary_leaves_no_successor(
    pool: Any, config: Config
) -> None:
    old_id = await _last_week(pool, _SUMMARY)
    mgr = SessionManager(pool, agent_name="Lucy")

    result = await ops.handle_session_reset(config, mgr, pool, _lock_factory())

    assert result == {
        "outcome": "reset",
        "closed_session": old_id,
        "opened_session": None,
        "carried_rows": 0,
    }
    assert not await mgr.has_session(USER_KEY)


@pytest.mark.asyncio
async def test_the_successor_is_left_alone_by_the_mornings_retries(
    pool: Any, config: Config
) -> None:
    await _last_week(pool, _SUMMARY + _turn())
    mgr = SessionManager(pool, agent_name="Lucy")
    first = await ops.handle_session_reset(config, mgr, pool, _lock_factory())

    again = await ops.handle_session_reset(config, mgr, pool, _lock_factory())

    assert again["outcome"] == "already_reset_this_week"
    successor = await mgr.get_or_create(USER_KEY)
    assert successor.id == first["opened_session"]
    assert len(successor.messages) == 4
