"""The nightly summary continues the diary turn's request, so it reads the history from the cache.

The diary turn runs in the user's session minutes before the nightly
compaction and leaves the agent's prompt in the provider's cache (its 5-minute
loop entries); the summary call used to send its own request (the stable
block, the older turns rendered as text) and paid the history as plain input.
Now, while that entry lives, it sends the diary's last request and its answer
again with one more message asking for the summary; anything else (an entry
too old, another compaction model, an answer that is no summary) makes the
call it always made.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

import maintain_state
from config import Config
from context import ContextBuilder
from lucyd import PriorityMessageQueue
from pipeline import MessagePipeline
from providers import (
    CacheScope,
    CostContext,
    LLMResponse,
    ModelCapabilities,
    SystemPrompt,
    ToolCall,
    Usage,
)
from providers.smoke_local import SmokeLocalProvider
from session import SessionManager, SummaryContinuation
from tools import ToolRegistry

STAMP = "[Tue, 01. Dec 2026 - 21:{:02d} CET]"


class _Model(SmokeLocalProvider):
    """An offline model that records every request and answers each with a summary."""

    def __init__(self, loop_lifetime: float = 300.0) -> None:
        super().__init__(
            model="persona-model",
            reply_text="the summary",
            capabilities=ModelCapabilities(supports_tools=False),
        )
        self.loop_lifetime = loop_lifetime
        self.calls: list[dict[str, Any]] = []
        self.answers: list[LLMResponse] = []

    def cache_lifetime(self, scope: CacheScope) -> float:
        return self.loop_lifetime if scope == "loop" else 0.0

    def format_system(
        self, blocks: list[dict[str, str]], *, cache_scope: CacheScope = "loop"
    ) -> SystemPrompt:
        return [dict(b) for b in blocks]

    def format_messages(
        self, messages: Any, *, cache_scope: CacheScope = "loop", trailer: str = ""
    ) -> list[dict[str, Any]]:
        return [
            {"role": m["role"], "content": m.get("content", m.get("text", ""))}
            for m in messages
        ]

    async def complete(
        self,
        system: SystemPrompt,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        self.calls.append({"system": system, "messages": list(messages)})
        if self.answers:
            return self.answers.pop(0)
        return LLMResponse(
            text="the summary",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(input_tokens=5, output_tokens=5, cache_read_tokens=900),
            model=self.model,
        )


def _history(turns: int = 4) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for n in range(turns):
        rows.append({"role": "user", "content": f"{STAMP.format(n)} message {n}"})
        rows.append({"role": "agent", "text": f"reply {n}"})
    return rows


def _continuation(model: _Model, made_at: float | None = None) -> SummaryContinuation:
    diary = _history() + [
        {"role": "user", "content": f"{STAMP.format(50)} write the diary"},
        {"role": "agent", "text": "diary written"},
    ]
    return SummaryContinuation(
        provider=model,
        system=[{"text": "the whole system prompt", "tier": "stable"}],
        tools=[{"name": "read"}],
        messages=model.format_messages(diary),
        made_at=time.monotonic() if made_at is None else made_at,
        diary_stamp=STAMP.format(50),
    )


async def _compact(
    pool: Any, model: _Model, continuation: SummaryContinuation | None
) -> Any:
    mgr = SessionManager(pool)
    session = await mgr.get_or_create("user:testuser")
    session.messages.extend(_history())  # type: ignore[arg-type]  # rows of the test's own shape
    await mgr.compact_session(
        session,
        model,
        "Summarize this conversation in your voice.",
        keep_recent_pct=0.5,
        min_messages=4,
        system_blocks=[{"text": "persona only", "tier": "stable"}],
        cost=CostContext.none(),
        continuation=continuation,
    )
    return session


class TestTheSummaryContinuesTheDiary:
    @pytest.mark.asyncio
    async def test_it_sends_the_diarys_request_then_one_message_asking_for_it(
        self, pool
    ):
        model = _Model()
        cont = _continuation(model)
        session = await _compact(pool, model, cont)

        assert len(model.calls) == 1
        call = model.calls[0]
        assert call["system"] == cont.system
        assert call["messages"][: len(cont.messages)] == cont.messages
        assert len(call["messages"]) == len(cont.messages) + 1
        ask = call["messages"][-1]
        assert ask["role"] == "user"
        assert "Summarize this conversation in your voice." in ask["content"]
        # the span: everything before the kept tail's first message, without the diary
        assert STAMP.format(2) in ask["content"]
        assert STAMP.format(50) in ask["content"]
        assert "the summary" in session.messages[0]["content"]

    @pytest.mark.asyncio
    async def test_the_old_rows_are_folded_and_the_tail_kept_as_today(self, pool):
        today = await _compact(pool, _Model(), None)
        rows_today = [
            (m["role"], m.get("content", m.get("text"))) for m in today.messages[2:]
        ]
        await pool.execute("TRUNCATE sessions.sessions CASCADE")
        model = _Model()
        continued = await _compact(pool, model, _continuation(model))
        rows = [
            (m["role"], m.get("content", m.get("text"))) for m in continued.messages[2:]
        ]
        assert rows == rows_today


class TestItMakesTodaysCall:
    @staticmethod
    def _today(call: dict[str, Any]) -> bool:
        return call["system"] == [{"text": "persona only", "tier": "stable"}]

    @pytest.mark.asyncio
    async def test_when_the_diarys_cache_entry_is_too_old(self, pool):
        model = _Model(loop_lifetime=300.0)
        await _compact(
            pool, model, _continuation(model, made_at=time.monotonic() - 290)
        )

        assert len(model.calls) == 1 and self._today(model.calls[0])

    @pytest.mark.asyncio
    async def test_when_the_compaction_runs_on_another_model(self, pool):
        diary_model, compaction_model = _Model(), _Model()
        await _compact(pool, compaction_model, _continuation(diary_model))

        assert diary_model.calls == []
        assert len(compaction_model.calls) == 1 and self._today(
            compaction_model.calls[0]
        )

    @pytest.mark.asyncio
    async def test_when_the_continued_answer_is_no_summary(self, pool):
        model = _Model()
        model.answers = [
            LLMResponse(
                text="",
                tool_calls=[ToolCall(id="t1", name="read", arguments={"path": "x"})],
                stop_reason="tool_use",
                usage=Usage(),
                model=model.model,
            )
        ]
        session = await _compact(pool, model, _continuation(model))

        assert len(model.calls) == 2 and self._today(model.calls[1])
        assert "the summary" in session.messages[0]["content"]

    @pytest.mark.asyncio
    async def test_without_a_continuation(self, pool):
        model = _Model()
        await _compact(pool, model, None)

        assert len(model.calls) == 1 and self._today(model.calls[0])


class _Harness:
    def __init__(self, pool: Any, tmp_path: Path, ws: Path, data: Any) -> None:
        data["agent"]["workspace"] = str(ws)
        data["paths"] = {"data_dir": str(tmp_path / "data")}
        data.setdefault("behavior", {}).setdefault("compaction", {})
        data["behavior"]["compaction"]["prompt"] = "Summarize in your voice."
        self.config = Config(data)
        self.model = _Model()
        self.sessions = SessionManager(pool)
        self.pipeline = MessagePipeline(
            config=self.config,
            get_provider=lambda role: self.model,
            cost_context_for=lambda role, sid, ct: CostContext.none(),
            session_mgr=self.sessions,
            context_builder=ContextBuilder(
                workspace=ws,
                stable_files=self.config.context_stable,
                semi_stable_files=self.config.context_semi_stable,
                self_writes=maintain_state.self_writes_path(self.config.data_dir),
            ),
            tool_registry=ToolRegistry(),
            skill_loader=None,
            pool=pool,
            memory_interface=None,
            preprocessors=[],
            queue=PriorityMessageQueue(),
        )

    async def turn(self, text: str, force_compact: bool = False) -> None:
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        await self.pipeline.process_message(
            text=text,
            sender="testuser",
            talker="user",
            response_future=future,
            force_compact=force_compact,
            reply_to="silent" if force_compact else "",
        )


@pytest.mark.asyncio
async def test_the_forced_nightly_path_hands_the_diary_turn_to_the_summary(
    pool, tmp_path, tmp_workspace, minimal_toml_data, monkeypatch
):
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)
    h = _Harness(pool, tmp_path, tmp_workspace, minimal_toml_data)
    for n in range(4):
        await h.turn(f"message {n}")
    await h.turn("write the diary", force_compact=True)

    diary, summary = h.model.calls[-2], h.model.calls[-1]
    assert summary["system"] == diary["system"]
    # the diary's request, its answer, then the ask for the summary
    assert summary["messages"][: len(diary["messages"])] == diary["messages"]
    assert summary["messages"][len(diary["messages"])]["role"] == "agent"
    assert "Summarize in your voice." in summary["messages"][-1]["content"]
    session = await h.sessions.get_or_create("user:testuser")
    assert session.compaction_count == 1
    assert all(
        "write the diary" not in str(m.get("content", "")) for m in session.messages
    )
