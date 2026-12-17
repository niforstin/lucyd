"""A restart does not end keep-warm: the next daemon refreshes the entry the user's last turn left until their next turn.

If keep-warm lived only in a task of the daemon, a deploy after the user's last
turn of the night would let their history's cache entry end within the hour,
and the nightly diary would write it all again. Keep-warm writes what it needs
to go on (``<data_dir>/keep-warm.json``) when it starts and after each refresh, and forgets it when it ends for any
reason but the daemon's shutdown; at its start the daemon resumes each one
whose session is the same open session as the turn left it and whose entry
still lives (``MessagePipeline.resume_keep_warm``): the same request, from the
entry's last read on, to the end the turn set. With the record of the thinking
each key signed kept too (``KeyState.load_signed``), the request is the one the
daemon before the restart sent, thinking included.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from providers import LLMResponse, SystemPrompt
from providers.key_pool import KeyPool, KeyState
from tools import ToolSpec
from tests import (
    test_a_live_turns_cache_is_kept_warm_while_the_user_is_away as kept_warm,
)
from tests.test_a_live_turns_cache_is_kept_warm_while_the_user_is_away import (
    EVERY,
    LIFETIME,
    _Claude,
    _Model,
)

make = kept_warm.make  # the fixture of the keep-warm tests, used by name


def _pool(tmp_path, claude: _Claude) -> KeyPool:
    """*claude* as the daemon builds a pooled key at a start: its record read first."""
    state = KeyState(tmp_path / "data" / "key-pool.json")
    state.load_signed("KEY_A", "a")
    claude.key_env = "KEY_A"
    return KeyPool("primary", [("KEY_A", claude)], state)


class TestARestart:
    @pytest.mark.asyncio
    async def test_resumes_it_with_the_request_the_daemon_before_sent(
        self, make, tmp_path
    ):
        before = _Claude()
        h = make(provider=_pool(tmp_path, before))
        await h.turn("hello")
        await h.turn("and again")
        await asyncio.sleep(EVERY + 0.15)
        await h.pipeline.stop_keep_warm()
        (sent,) = before.refreshes()
        assert '"signature": "sig-1"' in json.dumps(sent["messages"])

        after = _Claude()
        restarted = make(provider=_pool(tmp_path, after))
        await restarted.pipeline.resume_keep_warm()
        await asyncio.sleep(EVERY + 0.15)
        await restarted.pipeline.stop_keep_warm()
        assert [_wire(r["messages"]) for r in after.refreshes()] == [
            _wire(sent["messages"])
        ]

    @pytest.mark.asyncio
    async def test_its_refresh_goes_out_before_the_entry_ends_counted_from_its_last_read(
        self, make
    ):
        h = make()
        await h.turn("hello")
        await h.pipeline.stop_keep_warm()
        await asyncio.sleep(EVERY / 2)

        restarted = make(provider=_Model())
        await restarted.pipeline.resume_keep_warm()
        await asyncio.sleep(EVERY / 2 + 0.1)
        assert len(restarted.model.refreshes()) == 1
        await restarted.pipeline.stop_keep_warm()

    @pytest.mark.asyncio
    async def test_not_when_the_entry_ended_while_the_daemon_was_down(self, make):
        h = make()
        await h.turn("hello")
        await h.pipeline.stop_keep_warm()
        await asyncio.sleep(LIFETIME + 0.05)

        restarted = make(provider=_Model())
        await restarted.pipeline.resume_keep_warm()
        await asyncio.sleep(EVERY + 0.15)
        assert restarted.model.refreshes() == []

    @pytest.mark.asyncio
    async def test_not_when_the_session_closed_while_the_daemon_was_down(self, make):
        h = make()
        await h.turn("hello")
        await h.pipeline.stop_keep_warm()
        assert await h.sessions.close_session("user:testuser")

        restarted = make(provider=_Model())
        await restarted.pipeline.resume_keep_warm()
        await asyncio.sleep(EVERY + 0.15)
        assert restarted.model.refreshes() == []

    @pytest.mark.asyncio
    async def test_not_when_the_users_next_turn_had_begun(self, make):
        h = make()
        await h.turn("hello")
        h.pipeline._cancel_keep_warm(
            "user:testuser"
        )  # what the user's next turn does first
        await h.pipeline.stop_keep_warm()

        restarted = make(provider=_Model())
        await restarted.pipeline.resume_keep_warm()
        await asyncio.sleep(EVERY + 0.15)
        assert restarted.model.refreshes() == []

    @pytest.mark.asyncio
    async def test_not_when_the_restart_changed_the_tool_list(self, make):
        h = make(provider=_Claude())
        await h.turn("hello")
        await h.pipeline.stop_keep_warm()

        after = _Claude()
        restarted = make(provider=after)
        restarted.pipeline._tool_registry.register(
            ToolSpec(
                name="another",
                description="A tool the deploy added.",
                input_schema={"type": "object", "properties": {}},
                function=lambda: "ok",
            ),
            source="test",
        )
        await restarted.pipeline.resume_keep_warm()
        await asyncio.sleep(EVERY + 0.15)
        assert after.refreshes() == []


# A tool call's arguments as a model writes them: in its schema's order, which
# is not the order the session store (jsonb: shorter keys first) keeps.
_ARGS = {"entity": "the cat", "attribute": "name", "value": "Mia"}


class _Writer(_Claude):
    """``_Claude`` whose tool call carries *_ARGS* in the order the model wrote them."""

    async def complete(
        self,
        system: SystemPrompt,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        response = await super().complete(system, messages, tools, **kwargs)
        for call in response.tool_calls:
            call.arguments = dict(_ARGS)
        for block in response._content_blocks or []:
            if block["type"] == "tool_use":
                block["input"] = dict(_ARGS)
        return response


def _wire(request: list[dict[str, Any]]) -> list[str]:
    """Each message as it goes out on the wire: JSON in its own key order, breakpoints aside."""
    return [json.dumps(kept_warm._bare(m), ensure_ascii=False) for m in request]


class TestTheRequestAfterARestart:
    """The store keeps a tool call's arguments in another key order, so a first refresh after a restart that sent
    them as stored would count the same tokens as the one before it, read none of the user's history and write all
    of it again."""

    @pytest.mark.asyncio
    async def test_the_resumed_refresh_sends_a_tool_calls_arguments_as_the_daemon_before_sent_them(
        self, make, tmp_path
    ):
        before = _Writer(tool_steps=1)
        h = make(provider=_pool(tmp_path, before))
        await h.turn("hello")
        await asyncio.sleep(EVERY + 0.15)
        await h.pipeline.stop_keep_warm()
        (sent,) = before.refreshes()

        after = _Writer(tool_steps=1)
        restarted = make(provider=_pool(tmp_path, after))
        await restarted.pipeline.resume_keep_warm()
        await asyncio.sleep(EVERY + 0.15)
        await restarted.pipeline.stop_keep_warm()
        assert [_wire(r["messages"]) for r in after.refreshes()] == [
            _wire(sent["messages"])
        ]

    @pytest.mark.asyncio
    async def test_the_users_first_turn_after_it_begins_with_the_request_the_daemon_before_sent(
        self, make, tmp_path
    ):
        before = _Writer(tool_steps=1)
        h = make(provider=_pool(tmp_path, before))
        await h.turn("hello")
        await asyncio.sleep(EVERY + 0.15)
        await h.pipeline.stop_keep_warm()
        sent = _wire(before.refreshes()[0]["messages"])

        after = _Writer(tool_steps=1)
        restarted = make(provider=_pool(tmp_path, after))
        await restarted.turn("and again")
        first = _wire(after.requests()[0]["messages"])
        assert first[: len(sent)] == sent
