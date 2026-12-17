"""While the user is away, a refresh keeps the prompt cache the user's next message reads from expiring.

``[behavior] cache_keep_warm_hours``: after a live user turn the pipeline sends
again the request the session's next turn will begin with: the history as the
next turn formats it, through its last user-role message, trailing system
messages dropped (``pipeline._resume_request``), the system as sent and the
tools, with ``max_tokens = 0`` (Anthropic's pre-warm form). A cache read
restarts the entry's lifetime (Anthropic's prompt-caching page), so the user's
next message reads the history instead of writing it again. On the append-only wire
the next turn extends the request the turn's last call sent: the refresh reads
the entry that call left and goes out a tenth of the entry's lifetime before it
would end, counted from that call's send (4.5 of Anthropic's 5 minutes, 54 of
its hour). A turn that ended on its note never sent its last row and result,
and a picture turn's picture leaves its row when the turn ends: the first
refresh writes those once and keep-warm goes on; a later refresh that had to
write ends it (the entry was gone). The refresh writes no row, delivers
nothing, is metered as ``cache_refresh`` and stops at the user's next message, at any
change to the session, when the session closes (the weekly or a manual reset)
and after the configured hours.
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import maintain_state
import pipeline as pipeline_mod
from attachments import Attachment
from config import Config
from context import ContextBuilder
from lucyd import PriorityMessageQueue
from messages import Message, mark_turn_opener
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
from providers.anthropic import AnthropicProvider
from providers.smoke_local import SmokeLocalProvider
from session import SessionManager
from tools import ToolRegistry, ToolSpec

MODEL = "claude-fable-5-2"
# Test time: the entry lives 0.5 s; a refresh goes out a tenth of that before
# it would end, counted from the send of the request that last read or wrote it.
LIFETIME = 0.5
EVERY = 0.9 * LIFETIME


class _Model(SmokeLocalProvider):
    """An offline model with a cache lifetime that records every request.

    *writes*: the tokens each refresh in turn writes (0 after the list).
    """

    def __init__(
        self, lifetime: float = LIFETIME, writes: tuple[int, ...] = ()
    ) -> None:
        super().__init__(
            model="persona-model",
            reply_text="done",
            capabilities=ModelCapabilities(supports_tools=False),
        )
        self.lifetime = lifetime
        self.writes = writes
        self.calls: list[dict[str, Any]] = []

    def cache_lifetime(self, scope: CacheScope) -> float:
        return self.lifetime if scope == "conversation" else 0.0

    def format_system(
        self, blocks: list[dict[str, str]], *, cache_scope: CacheScope = "loop"
    ) -> SystemPrompt:
        return [dict(b) for b in blocks]

    async def complete(
        self,
        system: SystemPrompt,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        refresh = kwargs.get("max_tokens") == 0
        n = len(self.refreshes())
        self.calls.append(
            {
                "system": system,
                "messages": [dict(m) for m in messages],
                "tools": tools,
                "kwargs": kwargs,
            }
        )
        written = (self.writes[n] if n < len(self.writes) else 0) if refresh else 10
        return LLMResponse(
            text="" if refresh else "done",
            tool_calls=[],
            stop_reason="max_tokens" if refresh else "end_turn",
            usage=Usage(
                input_tokens=3,
                output_tokens=1,
                cache_read_tokens=1000,
                cache_write_tokens=written,
            ),
            model=self.model,
        )

    def refreshes(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["kwargs"].get("max_tokens") == 0]


class _Claude(AnthropicProvider):
    """The Anthropic wire's own formatting, the network call replaced by a script.

    Each turn asks for the ``lookup`` tool *tool_steps* times, then replies;
    every answer carries a signed thinking block, as Fable's do.
    """

    def __init__(self, tool_steps: int = 0) -> None:
        super().__init__(
            api_key="k",
            model=MODEL,
            cache_control=True,
            cache_ttl="1h",
            capabilities=ModelCapabilities(supports_vision=True),
        )
        self.tool_steps = tool_steps
        self.calls: list[dict[str, Any]] = []
        self._step = 0

    def cache_lifetime(self, scope: CacheScope) -> float:
        return LIFETIME if scope == "conversation" else 0.0

    async def complete(
        self,
        system: SystemPrompt,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": copy.deepcopy(list(messages)),
                "kwargs": kwargs,
                "at": time.monotonic(),
            }
        )
        usage = Usage(input_tokens=3, output_tokens=1, cache_read_tokens=1000)
        if kwargs.get("max_tokens") == 0:
            return LLMResponse(
                text="", tool_calls=[], stop_reason="max_tokens", usage=usage
            )
        n = len(self.calls)
        thinking = {
            "type": "thinking",
            "thinking": f"step {n}",
            "signature": f"sig-{n}",
        }
        if self._step < self.tool_steps:
            self._step += 1
            call = ToolCall(id=f"call-{n}", name="lookup", arguments={})
            return LLMResponse(
                text=None,
                tool_calls=[call],
                stop_reason="tool_use",
                usage=usage,
                model=self.model,
                _content_blocks=[
                    thinking,
                    {"type": "tool_use", "id": call.id, "name": "lookup", "input": {}},
                ],
            )
        self._step = 0
        return LLMResponse(
            text="done",
            tool_calls=[],
            stop_reason="end_turn",
            usage=usage,
            model=self.model,
            _content_blocks=[thinking, {"type": "text", "text": "done"}],
        )

    def requests(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["kwargs"].get("max_tokens") != 0]

    def refreshes(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["kwargs"].get("max_tokens") == 0]


def _lookup_tool(delay: float) -> ToolRegistry:
    async def lookup() -> str:
        await asyncio.sleep(delay)
        return "found"

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="lookup",
            description="Look it up.",
            input_schema={"type": "object", "properties": {}},
            function=lookup,
        ),
        source="test",
    )
    return registry


class _Harness:
    def __init__(
        self,
        pool: Any,
        tmp_path: Path,
        ws: Path,
        data: Any,
        hours: float,
        provider: _Model | _Claude,
        tool_delay: float,
    ) -> None:
        data["agent"]["workspace"] = str(ws)
        data["agent"]["context"]["semi_stable"] = ["MEMORY.md", "CONTEXT.md"]
        data["behavior"]["cache_keep_warm_hours"] = hours
        (ws / "CONTEXT.md").write_text("# Context\n- holding: the date\n")
        data["paths"] = {"data_dir": str(tmp_path / "data")}
        self.config = Config(data)
        self.tmp_path = tmp_path
        self.model = provider
        self.billed: list[str] = []
        self.sessions = SessionManager(pool)
        self.pipeline = MessagePipeline(
            config=self.config,
            get_provider=lambda role: self.model,
            cost_context_for=self._bill,
            session_mgr=self.sessions,
            context_builder=ContextBuilder(
                workspace=ws,
                stable_files=self.config.context_stable,
                semi_stable_files=self.config.context_semi_stable,
                self_writes=maintain_state.self_writes_path(self.config.data_dir),
            ),
            tool_registry=_lookup_tool(tool_delay),
            skill_loader=None,
            pool=pool,
            memory_interface=None,
            preprocessors=[],
            queue=PriorityMessageQueue(),
        )

    def _bill(self, role: str, _session: str, call_type: str) -> CostContext:
        self.billed.append(call_type)
        return CostContext.none()

    async def turn(
        self,
        text: str,
        talker: str = "user",
        force_compact: bool = False,
        attachments: list[Attachment] | None = None,
    ) -> None:
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        await self.pipeline.process_message(
            text=text,
            sender="testuser",
            talker=talker,  # type: ignore[arg-type]  # the test names valid talkers
            attachments=attachments,
            response_future=future,
            force_compact=force_compact,
        )
        assert future.done()

    def picture(self) -> Attachment:
        path = self.tmp_path / "picture.png"
        Image.new("RGB", (4, 4), (200, 30, 60)).save(path)
        return Attachment(
            content_type="image/png",
            filename=path.name,
            local_path=str(path),
            size=path.stat().st_size,
        )

    async def rows(self) -> int:
        return len((await self.sessions.get_or_create("user:testuser")).messages)


@pytest.fixture
def make(pool, tmp_path, tmp_workspace, minimal_toml_data, monkeypatch):
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)
    minimal_toml_data.setdefault("behavior", {})

    def _make(
        hours: float = 1.0,
        provider: _Model | _Claude | None = None,
        tool_delay: float = 0.0,
    ) -> _Harness:
        return _Harness(
            pool,
            tmp_path,
            tmp_workspace,
            minimal_toml_data,
            hours,
            provider or _Model(),
            tool_delay,
        )

    return _make


def _bare(item: Any) -> Any:
    if isinstance(item, dict):
        return {k: _bare(v) for k, v in item.items() if k != "cache_control"}
    if isinstance(item, list):
        return [_bare(v) for v in item]
    return item


def _blocks(request: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [b for m in request if isinstance(m["content"], list) for b in m["content"]]


def _without_trailing_system(request: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = list(request)
    while out and out[-1]["role"] == "system":
        out.pop()
    return out


class TestTheRefresh:
    @pytest.mark.asyncio
    async def test_it_resends_the_history_through_the_turns_last_user_row(self, make):
        h = make()
        await h.turn("hello")
        first = h.model.calls[0]
        await asyncio.sleep(EVERY + 0.15)

        refreshes = h.model.refreshes()
        assert len(refreshes) == 1
        assert refreshes[0]["system"] == first["system"]
        assert refreshes[0]["tools"] == first["tools"]
        # the reply after it follows the breakpoint: the next turn writes it
        session = await h.sessions.get_or_create("user:testuser")
        last_user = max(
            i for i, m in enumerate(session.messages) if m["role"] == "user"
        )
        assert [m.get("content") for m in refreshes[0]["messages"]] == [
            m.get("content") for m in session.messages[: last_user + 1]
        ]
        await h.pipeline.stop_keep_warm()

    @pytest.mark.asyncio
    async def test_it_writes_no_row_and_is_metered_as_a_cache_refresh(self, make):
        h = make()
        await h.turn("hello")
        rows = await h.rows()
        await asyncio.sleep(EVERY + 0.15)

        assert len(h.model.refreshes()) == 1
        assert await h.rows() == rows
        assert h.billed.count("cache_refresh") == 1
        await h.pipeline.stop_keep_warm()

    @pytest.mark.asyncio
    async def test_it_repeats_before_each_lifetime_ends_and_stops_after_its_hours(
        self, make
    ):
        # two refreshes fit in 2.5 refresh intervals, a third does not
        h = make(hours=2.5 * EVERY / 3600)
        await h.turn("hello")
        await asyncio.sleep(4 * EVERY)

        assert len(h.model.refreshes()) == 2

    @pytest.mark.asyncio
    async def test_it_goes_out_a_tenth_of_the_entrys_life_after_the_turns_last_call(
        self, make
    ):
        # the entry the next turn reads is the one the turn's last call left,
        # and it lives from that call's send: a 5-minute entry gets its
        # refresh 4.5 minutes after it, an hour's 54 minutes after it
        claude = _Claude(tool_steps=1)
        h = make(provider=claude, tool_delay=0.2)
        await h.turn("hello")
        first, last = claude.requests()[0]["at"], claude.requests()[-1]["at"]
        assert last - first >= 0.2
        await asyncio.sleep(LIFETIME + 0.1)

        refreshes = claude.refreshes()
        assert refreshes
        assert EVERY - 0.05 <= refreshes[0]["at"] - last < LIFETIME
        await h.pipeline.stop_keep_warm()


class TestTheRequestTheNextTurnExtends:
    @pytest.mark.asyncio
    async def test_after_a_tool_turn_it_is_the_turns_last_request_byte_for_byte(
        self, make
    ):
        # an earlier turn's rows, marks and thinking stand in front of it
        claude = _Claude(tool_steps=1)
        h = make(provider=claude)
        await h.turn("hello")
        await h.turn("again")
        last = claude.requests()[-1]
        await asyncio.sleep(EVERY + 0.15)

        refreshes = claude.refreshes()
        assert len(refreshes) == 1
        # through the tool results the last call sent; the turn's note after
        # them follows the breakpoint, and so does the reply
        sent = _without_trailing_system(last["messages"])
        assert last["messages"][-1].get("clear_at") == "next_user_message"
        assert sent[-1]["content"][0]["type"] == "tool_result"
        assert refreshes[0]["messages"] == sent
        await h.pipeline.stop_keep_warm()

    @pytest.mark.asyncio
    async def test_it_is_where_the_next_turn_begins(self, make):
        claude = _Claude(tool_steps=2)
        h = make(provider=claude)
        await h.turn("hello")
        await asyncio.sleep(EVERY + 0.15)
        refreshes = claude.refreshes()
        n = len(claude.requests())
        await h.turn("again")

        assert len(refreshes) == 1
        refresh = refreshes[0]["messages"]
        following = claude.requests()[n]["messages"]
        assert refresh[-1]["role"] == "user"
        assert "cache_control" in refresh[-1]["content"][-1]
        assert _bare(following[: len(refresh)]) == _bare(refresh)

    @pytest.mark.asyncio
    async def test_a_picture_turn_is_kept_warm_without_its_picture(self, make):
        claude = _Claude(tool_steps=1)
        h = make(provider=claude)
        await h.turn("hello")
        before = len(claude.calls)
        await h.turn("look", attachments=[h.picture()])
        assert any(
            b["type"] == "image" for b in _blocks(claude.requests()[-1]["messages"])
        )
        # the signatures of the picture turn's answers (_Claude signs call n "sig-n")
        picture_turn = {f"sig-{n}" for n in range(before + 1, len(claude.calls) + 1)}
        await asyncio.sleep(EVERY + 0.15)
        refreshes = claude.refreshes()
        n = len(claude.requests())
        await h.turn("and now")

        # its picture has left the row and its own calls go back without
        # their thinking, as the next turn sends them: the first refresh
        # writes that once, the later ones read it
        assert len(refreshes) == 1
        refresh = refreshes[0]["messages"]
        blocks = _blocks(refresh)
        assert not any(b["type"] == "image" for b in blocks)
        assert not {b.get("signature") for b in blocks} & picture_turn
        assert {"sig-1", "sig-2"} <= {b.get("signature") for b in blocks}
        assert _bare(claude.requests()[n]["messages"][: len(refresh)]) == _bare(refresh)
        await h.pipeline.stop_keep_warm()

    def test_a_turn_that_ended_on_its_note_sends_its_last_row_and_result(self):
        # the loop ended on the note's tool result: no call sent that row and
        # its result, so the refresh writes them once
        p = AnthropicProvider(
            api_key="k", model=MODEL, cache_control=True, cache_ttl="1h"
        )
        rows: list[Message] = [
            {"role": "user", "content": "hello", "turn_note": "note", "turn_tools": "T"}  # type: ignore[typeddict-unknown-key]  # a row as the pipeline keeps it
        ]
        mark_turn_opener(rows)
        first = _without_trailing_system(
            p.format_messages(rows, cache_scope="conversation")
        )
        rows.append(
            {
                "role": "agent",
                "model": MODEL,
                "tool_calls": [
                    {
                        "id": "v1",
                        "name": "tts",
                        "arguments": {"text": "hi", "ends_turn": True},
                    }
                ],
                "content_blocks": [
                    {"type": "thinking", "thinking": "a thought", "signature": "sig-v"},
                    {
                        "type": "tool_use",
                        "id": "v1",
                        "name": "tts",
                        "input": {"text": "hi", "ends_turn": True},
                    },
                ],
            }  # type: ignore[typeddict-item]  # a response as the loop keeps it
        )
        rows.append(
            {
                "role": "tool_result",
                "results": [
                    {"tool_call_id": "v1", "tool_name": "tts", "content": "sent"}
                ],
            }
        )  # type: ignore[typeddict-item]  # a result as the loop keeps it

        refresh = pipeline_mod._resume_request(p, rows)

        assert _bare(refresh[: len(first)]) == _bare(first)
        assert refresh[-1]["content"][0]["type"] == "tool_result"
        assert "cache_control" in refresh[-1]["content"][-1]
        assert any(b.get("signature") == "sig-v" for b in _blocks(refresh))
        rows.append(
            {
                "role": "user",
                "content": "again",
                "turn_note": "note 2",
                "turn_tools": "T",
            }
        )  # type: ignore[typeddict-unknown-key]  # a row as the pipeline keeps it
        mark_turn_opener(rows)
        following = p.format_messages(rows, cache_scope="conversation")
        assert json.dumps(_bare(following[: len(refresh)])) == json.dumps(
            _bare(refresh)
        )


class TestItStops:
    @pytest.mark.asyncio
    async def test_at_the_users_next_message(self, make):
        h = make()
        await h.turn("hello")
        await asyncio.sleep(EVERY / 2)
        await h.turn("again")
        await asyncio.sleep(EVERY + 0.15)

        refreshes = h.model.refreshes()
        assert len(refreshes) == 1  # the second turn's, never the first's
        assert refreshes[0]["messages"][-1]["content"].endswith("again")
        await h.pipeline.stop_keep_warm()

    @pytest.mark.asyncio
    async def test_not_when_its_first_refresh_writes_what_the_turn_never_sent(
        self, make
    ):
        h = make(provider=_Model(writes=(500,)))
        await h.turn("hello")
        await asyncio.sleep(2 * EVERY + 0.15)

        assert len(h.model.refreshes()) == 2
        await h.pipeline.stop_keep_warm()

    @pytest.mark.asyncio
    async def test_when_a_later_refresh_had_to_write(self, make):
        h = make(provider=_Model(writes=(500, 500)))
        await h.turn("hello")
        await asyncio.sleep(4 * EVERY)

        assert len(h.model.refreshes()) == 2

    @pytest.mark.asyncio
    async def test_when_the_session_changed(self, make):
        h = make()
        await h.turn("hello")
        session = await h.sessions.get_or_create("user:testuser")
        session.messages.append({"role": "agent", "text": "an outbound of the agent's"})  # type: ignore[typeddict-item]  # a row the session gained meanwhile
        await asyncio.sleep(EVERY + 0.15)

        assert h.model.refreshes() == []

    @pytest.mark.asyncio
    async def test_when_the_session_was_compacted(self, make):
        h = make()
        await h.turn("hello")
        session = await h.sessions.get_or_create("user:testuser")
        session.compaction_count += 1
        await asyncio.sleep(EVERY + 0.15)

        assert h.model.refreshes() == []

    @pytest.mark.asyncio
    async def test_when_its_session_closes(self, make):
        h = make()
        await h.turn("hello")
        assert await h.sessions.close_session("user:testuser")
        await asyncio.sleep(EVERY + 0.15)

        assert h.model.refreshes() == []

    @pytest.mark.asyncio
    async def test_when_the_weekly_reset_rolls_its_session_over(self, make):
        # the successor is another session object: the closed one never
        # changes again
        h = make()
        await h.turn("hello")
        assert await h.sessions.roll_over("user:testuser") is not None
        await asyncio.sleep(EVERY + 0.15)

        assert h.model.refreshes() == []


class TestNoRefresh:
    @pytest.mark.asyncio
    async def test_with_keep_warm_off(self, make):
        h = make(hours=0.0)
        await h.turn("hello")
        await asyncio.sleep(EVERY + 0.15)

        assert h.model.refreshes() == []

    @pytest.mark.asyncio
    async def test_after_a_turn_that_is_not_a_live_conversation(self, make):
        h = make()
        await h.turn("write the diary", force_compact=True)
        await h.turn("a webhook", talker="system")
        await asyncio.sleep(EVERY + 0.15)

        assert h.model.refreshes() == []

    @pytest.mark.asyncio
    async def test_on_a_model_whose_cache_outlives_the_hours(self, make):
        h = make(hours=1.0, provider=_Model(lifetime=2 * 3600.0))
        await h.turn("hello")
        await asyncio.sleep(LIFETIME)

        assert h.model.refreshes() == []
        await h.pipeline.stop_keep_warm()
