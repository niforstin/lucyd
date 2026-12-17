"""A session sends the system prompt it was rendered with; a changed file is told as an appended message.

A system prompt read from the workspace files again on every turn lets a file
edited between two turns change the first bytes of every later request. On
Anthropic's thinking models that is the first cause of a refused thinking block
(the vendor's preserved-thinking page), and on every model it re-writes the
session's whole cache entry; a semi-stable hold covers only part of it, and
only while the cache is warm. So the prompt is rendered once per session and
stored with it (``sessions.sessions.prompt_sent``), a restart sends the stored
bytes, and a file changed since the session last saw it goes out once, at the
next turn, as that turn's ``turn_changes``: on the Anthropic wire a persistent
``role: system`` message after the turn's opening row, on every other wire the
opening row's text. A new session and a compaction render the prompt again.

Everything below the provider is real: ``SessionManager`` on the test
database, ``ContextBuilder`` on a temporary workspace.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

import maintain_state
from config import Config
from context import ContextBuilder
from lucyd import PriorityMessageQueue
from messages import Message, provider_text, tools_fingerprint
from pipeline import MessagePipeline
from providers import CacheScope, CostContext, LLMResponse, ModelCapabilities
from providers.anthropic import AnthropicProvider
from providers.smoke_local import SmokeLocalProvider
from session import SessionManager
from tools import ToolRegistry

MARK = "- holding: the livestream date (asked: 2026-11-10)"
RULE = "A new rule."


class _RecordingProvider(SmokeLocalProvider):
    """The offline provider, recording the system and the rows of each request."""

    def __init__(self) -> None:
        super().__init__(
            model="test-model",
            reply_text="done",
            capabilities=ModelCapabilities(supports_tools=False),
        )
        self.systems: list[list[dict[str, str]]] = []
        self.fail_next = False

    def format_system(
        self, blocks: list[dict[str, str]], *, cache_scope: CacheScope = "loop"
    ) -> Any:
        self.systems.append([dict(b) for b in blocks])
        return super().format_system(blocks, cache_scope=cache_scope)

    async def complete(
        self,
        system: Any,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        if self.fail_next:
            self.fail_next = False
            raise ValueError("the provider refused this call")
        return await super().complete(system, messages, tools, **kwargs)


class _Harness:
    def __init__(self, pool: Any, config: Config, workspace: Any) -> None:
        self.pool = pool
        self.config = config
        self.workspace = workspace
        self.provider = _RecordingProvider()
        self.user_key = f"user:{config.user_name}"
        self.start()

    def start(self) -> None:
        """A daemon start: a new session manager and pipeline on the same store."""
        self.sessions = SessionManager(self.pool)
        self.pipeline = MessagePipeline(
            config=self.config,
            get_provider=lambda _role: self.provider,
            cost_context_for=lambda _r, _s, _c: CostContext.none(),
            session_mgr=self.sessions,
            context_builder=ContextBuilder(
                workspace=self.workspace,
                stable_files=self.config.context_stable,
                semi_stable_files=self.config.context_semi_stable,
                self_writes=maintain_state.self_writes_path(self.config.data_dir),
            ),
            tool_registry=ToolRegistry(),
            skill_loader=None,
            pool=self.pool,
            memory_interface=None,
            preprocessors=[],
            queue=PriorityMessageQueue(),
        )

    async def send(self, text: str) -> bool:
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        done = await self.pipeline.process_message(
            text=text, sender="testuser", talker="user", response_future=future
        )
        assert future.done()
        return done

    def edit(self, name: str, append: str) -> None:
        path = self.workspace / name
        path.write_text(path.read_text() + append)

    async def openers(self) -> list[Message]:
        session = await self.sessions.get_or_create(self.user_key)
        return [m for m in session.messages if m["role"] == "user"]


@pytest.fixture
def make_harness(pool, tmp_path, tmp_workspace, minimal_toml_data, monkeypatch):
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)

    def _make() -> _Harness:
        data = minimal_toml_data
        data["agent"]["workspace"] = str(tmp_workspace)
        data["agent"]["context"]["semi_stable"] = ["MEMORY.md", "CONTEXT.md"]
        (tmp_workspace / "CONTEXT.md").write_text(
            "# Context\n- holding: the livestream date\n"
        )
        data["paths"] = {
            "data_dir": str(tmp_path / "data"),
            "state_dir": str(tmp_path / "state"),
            "log_file": str(tmp_path / "lucyd.log"),
        }
        return _Harness(pool, Config(data), tmp_workspace)

    return _make


def _text(system: list[dict[str, str]]) -> str:
    return "\n".join(b["text"] for b in system)


class TestTheSessionKeepsItsPrompt:
    @pytest.mark.asyncio
    async def test_a_later_turn_sends_the_prompt_the_session_opened_with(
        self, make_harness
    ):
        h = make_harness()
        await h.send("hello")
        h.edit("CONTEXT.md", MARK + "\n")
        h.edit("AGENTS.md", "\n" + RULE)
        await h.send("and the date?")
        await h.send("thanks")

        assert h.provider.systems[1] == h.provider.systems[0]
        assert h.provider.systems[2] == h.provider.systems[0]
        assert MARK not in _text(h.provider.systems[2])

    @pytest.mark.asyncio
    async def test_a_restart_sends_the_stored_prompt(self, make_harness):
        h = make_harness()
        await h.send("hello")
        h.edit("CONTEXT.md", MARK + "\n")
        h.start()
        await h.send("and the date?")

        assert h.provider.systems[1] == h.provider.systems[0]
        assert "CONTEXT.md:" in (await h.openers())[-1].get("turn_changes", "")

    @pytest.mark.asyncio
    async def test_a_new_session_renders_the_prompt_again(self, make_harness):
        h = make_harness()
        await h.send("hello")
        await h.sessions.close_session(h.user_key)
        h.edit("CONTEXT.md", MARK + "\n")
        await h.send("and the date?")

        assert MARK in _text(h.provider.systems[-1])
        assert "turn_changes" not in (await h.openers())[-1]

    @pytest.mark.asyncio
    async def test_a_closed_session_keeps_no_prompt(self, make_harness):
        h = make_harness()
        await h.send("hello")
        session = await h.sessions.get_or_create(h.user_key)
        await h.sessions.close_session(h.user_key)
        row = await h.pool.fetchrow(
            "SELECT prompt_sent, prompt_seen FROM sessions.sessions WHERE id = $1",
            session.id,
        )
        assert row["prompt_sent"] is None and row["prompt_seen"] is None


class TestAChangedFileIsToldOnce:
    @pytest.mark.asyncio
    async def test_the_turn_after_the_edit_carries_the_changed_lines(
        self, make_harness
    ):
        h = make_harness()
        await h.send("hello")
        h.edit("CONTEXT.md", MARK + "\n")
        h.edit("AGENTS.md", "\n" + RULE)
        await h.send("and the date?")

        changes = (await h.openers())[-1].get("turn_changes", "")
        assert "CONTEXT.md:" in changes and f"+ {MARK}" in changes
        assert "AGENTS.md:" in changes and f"+ {RULE}" in changes

    @pytest.mark.asyncio
    async def test_the_turn_after_that_carries_nothing(self, make_harness):
        h = make_harness()
        await h.send("hello")
        h.edit("CONTEXT.md", MARK + "\n")
        await h.send("and the date?")
        await h.send("thanks")

        assert "turn_changes" not in (await h.openers())[-1]

    @pytest.mark.asyncio
    async def test_a_second_edit_is_told_against_what_the_first_told(
        self, make_harness
    ):
        h = make_harness()
        await h.send("hello")
        h.edit("CONTEXT.md", MARK + "\n")
        await h.send("and the date?")
        h.edit("CONTEXT.md", "- settled: the livestream date\n")
        await h.send("done")

        changes = (await h.openers())[-1].get("turn_changes", "")
        assert "+ - settled: the livestream date" in changes
        assert MARK not in changes

    @pytest.mark.asyncio
    async def test_the_change_survives_in_the_store(self, make_harness):
        h = make_harness()
        await h.send("hello")
        h.edit("CONTEXT.md", MARK + "\n")
        await h.send("and the date?")
        h.start()

        assert f"+ {MARK}" in (await h.openers())[-1].get("turn_changes", "")
        session = await h.sessions.get_or_create(h.user_key)
        events = await h.pool.fetch(
            "SELECT payload FROM sessions.events WHERE session_id = $1 "
            "AND event_type = 'message' ORDER BY id",
            session.id,
        )
        assert f"+ {MARK}" in json.loads(events[-2]["payload"])["turn_changes"]

    @pytest.mark.asyncio
    async def test_a_failed_turn_leaves_the_change_to_the_next_one(self, make_harness):
        h = make_harness()
        await h.send("hello")
        h.edit("CONTEXT.md", MARK + "\n")
        h.provider.fail_next = True
        assert not await h.send("and the date?")
        await h.send("and the date?")

        assert f"+ {MARK}" in (await h.openers())[-1].get("turn_changes", "")

    @pytest.mark.asyncio
    async def test_a_compaction_renders_again_and_drops_what_the_kept_rows_told(
        self, make_harness
    ):
        h = make_harness()
        await h.send("hello")
        h.edit("CONTEXT.md", MARK + "\n")
        await h.send("and the date?")
        await h.send("thanks")
        session = await h.sessions.get_or_create(h.user_key)
        await h.sessions.compact_session(
            session, h.provider, "Summarize.", keep_recent_pct=0.7, min_messages=2
        )
        assert session.compaction_count == 1
        await h.send("and now?")

        assert MARK in _text(h.provider.systems[-1])
        assert not any("turn_changes" in m for m in await h.openers())


class TestTheChangesOnTheWire:
    CHANGES = "Changed: CONTEXT.md:\n+ - a line"

    @staticmethod
    def _anthropic() -> AnthropicProvider:
        return AnthropicProvider(
            api_key="k", model="claude-fable-5-2", cache_control=True, cache_ttl="1h"
        )

    def _rows(self) -> list[Message]:
        return [
            {"role": "user", "content": "[ts]\nhello"},
            {"role": "agent", "text": "hi", "model": "claude-fable-5-2"},
            {"role": "user", "content": "[ts]\nand?", "turn_changes": self.CHANGES},
        ]

    def test_anthropic_sends_them_as_a_system_message_after_the_turns_row(self):
        request = self._anthropic().format_messages(
            self._rows(), cache_scope="conversation"
        )
        assert request[-1] == {"role": "system", "content": self.CHANGES}
        assert request[-2]["role"] == "user"
        assert self.CHANGES not in json.dumps(request[-2])

    def test_the_cache_mark_stays_on_the_last_message_before_it(self):
        request = self._anthropic().format_messages(
            self._rows(), cache_scope="conversation"
        )
        assert "cache_control" in request[-2]["content"][-1]
        assert "cache_control" not in request[-1]

    def test_on_later_calls_it_stays_where_the_first_call_sent_it(self):
        rows = self._rows() + [
            {
                "role": "agent",
                "model": "claude-fable-5-2",
                "tool_calls": [{"id": "t1", "name": "read", "arguments": {}}],
            },
            {
                "role": "tool_result",
                "results": [
                    {"tool_call_id": "t1", "tool_name": "read", "content": "x"}
                ],
            },
        ]
        request = self._anthropic().format_messages(rows, cache_scope="conversation")
        roles = [m["role"] for m in request]
        assert roles == ["user", "assistant", "user", "system", "assistant", "user"]
        assert request[3] == {"role": "system", "content": self.CHANGES}

    def test_a_row_added_before_any_answer_keeps_it_last_among_the_turns_rows(self):
        rows = self._rows() + [
            {"role": "user", "content": "[system: re-ask]", "synthetic": True}
        ]
        request = self._anthropic().format_messages(rows, cache_scope="conversation")
        assert [m["role"] for m in request][-2:] == ["user", "system"]

    def test_every_other_wire_reads_them_in_the_turns_row(self):
        row = self._rows()[-1]
        assert row["role"] == "user"
        assert provider_text(row).endswith(self.CHANGES)


class TestAnthropicCacheLifetime:
    @staticmethod
    def _provider(**kw: Any) -> AnthropicProvider:
        return AnthropicProvider(api_key="test-key", model="claude-opus-5-5", **kw)

    def test_a_conversation_entry_lives_the_configured_ttl(self):
        assert (
            self._provider(cache_control=True, cache_ttl="1h").cache_lifetime(
                "conversation"
            )
            == 3600
        )
        assert (
            self._provider(cache_control=True, cache_ttl="5m").cache_lifetime(
                "conversation"
            )
            == 300
        )
        assert self._provider(cache_control=True).cache_lifetime("conversation") == 300

    def test_a_loop_entry_lives_the_api_default(self):
        assert (
            self._provider(cache_control=True, cache_ttl="1h").cache_lifetime("loop")
            == 300
        )

    def test_no_breakpoints_no_entry(self):
        assert (
            self._provider(cache_control=True, cache_ttl="1h").cache_lifetime("none")
            == 0
        )
        assert self._provider(cache_ttl="1h").cache_lifetime("conversation") == 0


class TestTheTurnsRowKeepsWhatItWasSentWith:
    """The note and the tools of a turn stay on its row (``Session.record_turn``)."""

    @pytest.mark.asyncio
    async def test_the_row_keeps_its_note_and_tools_across_a_restart(
        self, make_harness
    ):
        h = make_harness()
        await h.send("hello")
        h.start()

        row = (await h.openers())[-1]
        assert row.get("turn_note") == ""
        assert row.get("turn_tools") == tools_fingerprint([])
        assert row.get("turn_compaction") == 0
        session = await h.sessions.get_or_create(h.user_key)
        kinds = await h.pool.fetch(
            "SELECT event_type FROM sessions.events WHERE session_id = $1", session.id
        )
        assert "turn_note" in [k["event_type"] for k in kinds]

    @pytest.mark.asyncio
    async def test_a_compaction_drops_them_from_the_rows_it_keeps(self, make_harness):
        h = make_harness()
        for text in ("one", "two", "three"):
            await h.send(text)
        session = await h.sessions.get_or_create(h.user_key)
        await h.sessions.compact_session(
            session, h.provider, "Summarize.", keep_recent_pct=0.7, min_messages=2
        )
        assert not any(
            key in m
            for m in await h.openers()
            for key in ("turn_note", "turn_tools", "turn_compaction")
        )
