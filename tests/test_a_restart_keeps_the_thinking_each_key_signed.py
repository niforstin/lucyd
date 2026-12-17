"""After a restart a key is sent the thinking it signed before it, and nothing another key signed.

If the record of which thinking blocks each key signed (``KeyState.signed``)
were empty at each start of the daemon, the first request of the user's session
after a restart would leave every earlier block out and write the whole history
to the cache again, at many times the cost of the turns beside it. The record is
kept in a file per key beside
``key-pool.json`` (``key-signed/<env>``), appended as each response brings a
block and read when the daemon builds the key's pool
(``KeyState.load_signed``), under the key's fingerprint: a key whose value
changed (a rotation, maybe to another organization) starts with none.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import pytest

from messages import mark_turn_opener
from providers import LLMResponse, Usage
from providers.anthropic import AnthropicProvider
from providers.key_pool import KeyPool, KeyState

MODEL = "claude-fable-5-2"
# Every block of a test gets a signature of its own, across restarts.
_SIGNATURES = itertools.count(1)


class _Scripted(AnthropicProvider):
    """A pool member whose every answer carries the next signed thinking block."""

    def __init__(self, env: str) -> None:
        super().__init__(
            api_key="k",
            model=MODEL,
            cache_control=True,
            cache_ttl="1h",
            provider_name="anthropic",
            key_env=env,
        )
        self.env = env
        self.requests: list[list[dict[str, Any]]] = []

    async def complete(
        self, system: Any, messages: Any, tools: Any, **kw: Any
    ) -> LLMResponse:
        self.requests.append(json.loads(json.dumps(messages)))
        n = next(_SIGNATURES)
        return LLMResponse(
            text=f"reply {n}",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(),
            model=MODEL,
            _content_blocks=[
                {"type": "thinking", "thinking": "t", "signature": f"{self.env}-{n}"},
                {"type": "text", "text": f"reply {n}"},
            ],
        )


def _pool(tmp_path: Path, keys: dict[str, str]) -> tuple[KeyPool, dict[str, _Scripted]]:
    """A pool as the daemon builds it at a start: each key's record read first."""
    state = KeyState(tmp_path / "key-pool.json")
    members = {env: _Scripted(env) for env in keys}
    for env, key in keys.items():
        state.load_signed(env, key)
    return KeyPool("primary", list(members.items()), state), members


def _opener(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text, "turn_note": "", "turn_tools": "T"}


async def _turn(pool: KeyPool, rows: list[Any], text: str) -> list[dict[str, Any]]:
    rows.append(_opener(text))
    mark_turn_opener(rows)
    system = pool.format_system([{"text": "persona", "tier": "stable"}])
    request = pool.format_messages(rows, cache_scope="conversation")
    response = await pool.complete(system, request, [])
    rows.append(response.to_internal_message(MODEL))
    return request


def _signatures(request: Any) -> list[str]:
    """The thinking blocks' signatures of *request*, or of rows' ``content_blocks``."""
    return [
        b["signature"]
        for m in request
        for b in m.get("content_blocks") or m.get("content") or []
        if isinstance(b, dict) and b.get("type") == "thinking"
    ]


class TestARestart:
    @pytest.mark.asyncio
    async def test_the_next_request_sends_back_what_the_key_signed_before_it(
        self, tmp_path
    ):
        rows: list[Any] = []
        before, _ = _pool(tmp_path, {"KEY_A": "a", "KEY_B": "b"})
        await _turn(before, rows, "one")
        await _turn(before, rows, "two")
        after, members = _pool(tmp_path, {"KEY_A": "a", "KEY_B": "b"})
        await _turn(after, rows, "three")
        assert _signatures(members["KEY_A"].requests[0]) == _signatures(rows[:4])
        assert len(_signatures(rows[:4])) == 2

    @pytest.mark.asyncio
    async def test_it_is_the_request_the_same_daemon_would_have_sent(self, tmp_path):
        rows: list[Any] = []
        running, members = _pool(tmp_path, {"KEY_A": "a"})
        await _turn(running, rows, "one")
        await _turn(running, rows, "two")
        restarted, _ = _pool(tmp_path, {"KEY_A": "a"})
        await _turn(restarted, list(rows), "three")
        await _turn(running, rows, "three")
        sent = members["KEY_A"].requests[-1]
        assert restarted._members[0][1].requests[0] == sent  # type: ignore[attr-defined]  # the scripted member

    @pytest.mark.asyncio
    async def test_a_key_whose_value_changed_is_sent_none_signed_before(self, tmp_path):
        rows: list[Any] = []
        before, _ = _pool(tmp_path, {"KEY_A": "a"})
        await _turn(before, rows, "one")
        rotated, members = _pool(tmp_path, {"KEY_A": "another a"})
        await _turn(rotated, rows, "two")
        assert _signatures(members["KEY_A"].requests[0]) == []
        again, members = _pool(tmp_path, {"KEY_A": "another a"})
        await _turn(again, rows, "three")
        assert _signatures(members["KEY_A"].requests[0]) == _signatures(rows[2:4])
        assert len(_signatures(rows[2:4])) == 1

    @pytest.mark.asyncio
    async def test_no_key_is_sent_a_block_another_key_signed(self, tmp_path):
        rows: list[Any] = []
        before, _ = _pool(tmp_path, {"KEY_A": "a"})
        await _turn(before, rows, "one")
        after, members = _pool(tmp_path, {"KEY_B": "b"})
        await _turn(after, rows, "two")
        assert _signatures(members["KEY_B"].requests[0]) == []

    @pytest.mark.asyncio
    async def test_the_file_keeps_the_newest_signatures_the_record_keeps(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr("providers.key_pool._SIGNED_KEPT", 2)
        rows: list[Any] = []
        before, _ = _pool(tmp_path, {"KEY_A": "a"})
        for text in ("one", "two", "three"):
            await _turn(before, rows, text)
        _pool(tmp_path, {"KEY_A": "a"})
        kept = (tmp_path / "key-signed" / "KEY_A").read_text().splitlines()
        assert kept[1:] == _signatures(rows[2:])
        assert len(kept[0]) == 16 and kept[0] != "a"
