"""Every section on a key sends back the thinking that key signed, whichever section's call it came from.

The daemon builds one ``KeyPool`` per ``[models.<name>]`` section: the user's
turns can run on ``[models.primary]``'s and the diary on another section's,
the same model on the same two keys. A pool sends a request carrying only the
thinking its key signed. If each pool kept its own list of those signatures,
the diary pool would leave out every block the user's turns got under the same
key, so the diary's request would match the user's last request only up to
its first thinking block and write that history to the cache again every
night. A signature belongs to the key: every pool of the daemon reads one list
per key (``KeyState``). What stays: a block goes back only under the key that
signed it. The list outlives a restart (``KeyState.load_signed`` when the
daemon builds a pool), and a key whose value changed starts with none.

The pools are the daemon's own (``LucydDaemon.get_provider``); each key's
member answers from a script instead of the network. Made-up rows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from config import Config
from lucyd import LucydDaemon
from messages import Message, mark_turn_opener
from providers import LLMProvider, LLMResponse, OutOfCredit, ToolCall, Usage
from providers.key_pool import KeyPool

MODEL = "claude-fable-5-2"
SEND = "send_message"


def _daemon(data: dict[str, Any], tmp_path: Path, monkeypatch: Any) -> LucydDaemon:
    """A daemon on a config of two sections on one model and the same two keys."""
    monkeypatch.setenv("TEST_KEY_A", "a")
    monkeypatch.setenv("TEST_KEY_B", "b")
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)
    data["paths"] = {"data_dir": str(tmp_path / "data")}
    primary = data["models"]["primary"]
    primary.update(
        model=MODEL,
        api_key_env="TEST_KEY_A",
        pool_key_envs=["TEST_KEY_B"],
        thinking_mode="adaptive",
        thinking_effort="low",
        cache_ttl="1h",
    )
    data["models"]["primary_medium"] = dict(primary, thinking_effort="medium")
    data["models"]["routing"] = {"diary": "primary_medium"}
    daemon = LucydDaemon(Config(data))
    daemon._init_provider()
    return daemon


def _pool(daemon: LucydDaemon, role: str) -> KeyPool:
    provider = daemon.get_provider(role)
    assert isinstance(provider, KeyPool)
    return provider


def _script(pool: KeyPool, answers: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Each key's member answers from *answers*; returns the requests each was sent."""
    sent: dict[str, list[Any]] = {env: [] for env in pool.key_envs}
    for env, member in pool._members:

        async def complete(
            system: Any, messages: Any, tools: Any, *, _env: str = env, **_: object
        ) -> LLMResponse:
            sent[_env].append(json.loads(json.dumps(messages)))
            step = answers[_env].pop(0)
            if isinstance(step, BaseException):
                raise step
            calls = [b for b in step if b["type"] == "tool_use"]
            return LLMResponse(
                text="".join(b["text"] for b in step if b["type"] == "text") or None,
                tool_calls=[
                    ToolCall(id=b["id"], name=b["name"], arguments=b["input"])
                    for b in calls
                ],
                stop_reason="tool_use" if calls else "end_turn",
                usage=Usage(),
                model=MODEL,
                _content_blocks=step,
            )

        member.complete = complete  # type: ignore[method-assign]  # the network, scripted
    return sent


def _thinking(signature: str, *rest: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"type": "thinking", "thinking": "t", "signature": signature}, *rest]


def _opener(text: str, effort: str, withheld: list[str] | None = None) -> Message:
    row: dict[str, Any] = {
        "role": "user",
        "content": text,
        "turn_note": "",
        "turn_tools": "T",
        "turn_compaction": 0,
        "turn_effort": effort,
    }
    if withheld:
        row["turn_withheld"] = withheld
    return row  # type: ignore[return-value]  # a row as the pipeline keeps it


def _signatures(request: list[dict[str, Any]]) -> list[str]:
    return [
        b["signature"]
        for m in request
        if isinstance(m["content"], list)
        for b in m["content"]
        if b.get("type") == "thinking"
    ]


def _bare(item: Any) -> Any:
    if isinstance(item, dict):
        return {k: _bare(v) for k, v in item.items() if k != "cache_control"}
    if isinstance(item, list):
        return [_bare(v) for v in item]
    return item


async def _call(provider: LLMProvider, rows: list[Message], scope: Any) -> LLMResponse:
    return await provider.complete(
        [], provider.format_messages(rows, cache_scope=scope), []
    )


async def _user_turn(daemon: LucydDaemon) -> tuple[list[Message], list[Any]]:
    """A user turn of two calls on the primary pool: its rows, and the request its last call sent."""
    user_pool = _pool(daemon, "primary")
    sent = _script(
        user_pool,
        {
            "TEST_KEY_A": [
                _thinking(
                    "sig-user-1",
                    {"type": "tool_use", "id": "t1", "name": "read", "input": {}},
                ),
                _thinking("sig-user-2", {"type": "text", "text": "the answer"}),
            ],
            "TEST_KEY_B": [],
        },
    )
    rows: list[Message] = [_opener("[ts] a question", "low")]
    mark_turn_opener(rows)
    rows.append(
        (await _call(user_pool, rows, "conversation")).to_internal_message(MODEL)
    )
    rows.append(
        {
            "role": "tool_result",
            "results": [{"tool_call_id": "t1", "tool_name": "read", "content": "ok"}],
        }
    )
    rows.append(
        (await _call(user_pool, rows, "conversation")).to_internal_message(MODEL)
    )
    assert _signatures(sent["TEST_KEY_A"][1]) == ["sig-user-1"]
    return rows, sent["TEST_KEY_A"][1]


def _with_diary(rows: list[Message]) -> list[Message]:
    rows = [*rows, _opener("[ts] the diary", "medium", [SEND])]
    mark_turn_opener(rows)
    return rows


@pytest.mark.asyncio
async def test_the_diary_sends_back_the_thinking_the_user_turns_got_under_the_same_key(
    minimal_toml_data, tmp_path, monkeypatch
):
    daemon = _daemon(minimal_toml_data, tmp_path, monkeypatch)
    rows, user_last = await _user_turn(daemon)
    diary = _pool(daemon, "diary")
    assert diary is not _pool(daemon, "primary")
    sent = _script(
        diary,
        {"TEST_KEY_A": [_thinking("sig-diary", {"type": "text", "text": "ok"})]},
    )
    await _call(diary, _with_diary(rows), "loop")
    (request,) = sent["TEST_KEY_A"]
    assert _signatures(request) == ["sig-user-1", "sig-user-2"]
    # so the diary's first call reads the entry the user turn's last call wrote
    assert _bare(request[: len(user_last)]) == _bare(user_last)


@pytest.mark.asyncio
async def test_a_key_never_gets_a_block_another_key_signed_whichever_section_asks(
    minimal_toml_data, tmp_path, monkeypatch
):
    daemon = _daemon(minimal_toml_data, tmp_path, monkeypatch)
    rows, _ = await _user_turn(daemon)
    diary = _pool(daemon, "diary")
    sent = _script(
        diary,
        {
            "TEST_KEY_A": [OutOfCredit("402 billing_error", None)],
            "TEST_KEY_B": [_thinking("sig-diary-b", {"type": "text", "text": "ok"})],
        },
    )
    response = await _call(diary, _with_diary(rows), "loop")
    assert response.key_env == "TEST_KEY_B"
    assert _signatures(sent["TEST_KEY_A"][0]) == ["sig-user-1", "sig-user-2"]
    assert _signatures(sent["TEST_KEY_B"][0]) == []


@pytest.mark.asyncio
async def test_after_a_restart_every_section_sends_back_what_the_key_signed_before(
    minimal_toml_data, tmp_path, monkeypatch
):
    rows, _ = await _user_turn(_daemon(minimal_toml_data, tmp_path, monkeypatch))
    restarted = _daemon(minimal_toml_data, tmp_path, monkeypatch)
    for role in ("primary", "diary"):
        pool = _pool(restarted, role)
        sent = _script(
            pool,
            {"TEST_KEY_A": [_thinking(f"sig-{role}", {"type": "text", "text": "ok"})]},
        )
        await _call(pool, _with_diary(rows), "loop")
        assert _signatures(sent["TEST_KEY_A"][0]) == ["sig-user-1", "sig-user-2"]


@pytest.mark.asyncio
async def test_after_a_restart_on_another_key_value_no_earlier_thinking_goes_back(
    minimal_toml_data, tmp_path, monkeypatch
):
    rows, _ = await _user_turn(_daemon(minimal_toml_data, tmp_path, monkeypatch))
    monkeypatch.setenv("TEST_KEY_A", "a rotated")
    restarted = LucydDaemon(Config(minimal_toml_data))
    restarted._init_provider()
    for role in ("primary", "diary"):
        pool = _pool(restarted, role)
        sent = _script(
            pool,
            {"TEST_KEY_A": [_thinking(f"sig-{role}", {"type": "text", "text": "ok"})]},
        )
        await _call(pool, _with_diary(rows), "loop")
        assert _signatures(sent["TEST_KEY_A"][0]) == []
