"""A voice note the model marks as its whole answer ends the turn once it is rendered.

Without the mark, a voice turn renders the note and then spends one more call
on the whole prompt to say nothing (the silent close). ``tts`` takes ``ends_turn``: the model says the note is its
whole answer, and the loop ends the turn on it without another call; the
reply is the note, with no text, as after that silent close. A call beside the
note in the same step runs first (a ``memory_write`` beside the marked note
is otherwise followed by nothing but a silent close). A call beside it that failed, a render that failed or was refused, a
reading, or a turn with nowhere to deliver goes on as before.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from agentic import LoopConfig, run_agentic_loop
from tools import ToolRegistry, ToolSpec
from tests.test_interim_messages import _end_turn, _ScriptedProvider, _tool_use

pytestmark = pytest.mark.asyncio


def _tools(audio: Path, fail: bool = False) -> ToolRegistry:
    reg = ToolRegistry()

    def tts(text: str = "", ends_turn: bool = False, reading: bool = False) -> Any:
        if fail:
            return "Error: the voice could not be rendered"
        return {"text": f"Voice file written to {audio}", "attachments": [str(audio)]}

    def echo(text: str = "") -> str:
        return f"echo:{text}"

    def boom(text: str = "") -> str:
        return "Error: the fact could not be stored"

    schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "ends_turn": {"type": "boolean"},
            "reading": {"type": "boolean"},
        },
    }
    for name, fn in (("tts", tts), ("echo", echo), ("boom", boom)):
        reg.register(
            ToolSpec(name=name, description=name, input_schema=schema, function=fn),
            source="test",
        )
    return reg


async def _run(
    tmp_path: Path,
    first: Any,
    *,
    fail: bool = False,
    deliverable: bool = True,
) -> tuple[Any, _ScriptedProvider, list[dict[str, Any]]]:
    audio = tmp_path / "note.mp3"
    audio.write_bytes(b"id3")
    reg = _tools(audio, fail=fail)
    provider = _ScriptedProvider([first, _end_turn("NO_REPLY")])
    messages: list[dict[str, Any]] = [{"role": "user", "content": "hey"}]
    resp = await run_agentic_loop(
        provider=provider,
        system=[],
        messages=messages,  # type: ignore[arg-type]
        tools=reg.get_schemas(),
        tool_executor=reg,
        config=LoopConfig(max_turns=5),
        delivered_paths=(lambda: []) if deliverable else None,
    )
    return resp, provider, messages


async def test_a_rendered_note_marked_ends_turn_ends_the_turn_on_it(tmp_path):
    resp, provider, messages = await _run(
        tmp_path, _tool_use(("t1", "tts", {"text": "hi there", "ends_turn": True}))
    )

    assert len(provider.requests) == 1  # no silent close
    assert resp.attachments == [str(tmp_path / "note.mp3")]
    assert not resp.text
    assert resp.tool_calls == []
    assert resp.stop_reason == "end_turn"
    # the note's call and its result stay; no close row follows
    assert [m["role"] for m in messages] == ["user", "agent", "tool_result"]


async def test_the_note_goes_out_once(tmp_path):
    resp, _, _ = await _run(
        tmp_path,
        _tool_use(("t1", "tts", {"text": "hi there", "ends_turn": True}), text="hm"),
    )

    assert resp.attachments.count(str(tmp_path / "note.mp3")) == 1
    assert not resp.text  # text beside the call stays preamble, as before


async def test_without_the_flag_the_turn_goes_on_to_its_close(tmp_path):
    resp, provider, _ = await _run(
        tmp_path, _tool_use(("t1", "tts", {"text": "hi there"}))
    )

    assert len(provider.requests) == 2
    assert resp.text == "NO_REPLY"


async def test_a_call_beside_the_note_runs_and_the_turn_ends_on_the_note(tmp_path):
    resp, provider, messages = await _run(
        tmp_path,
        _tool_use(
            ("t1", "tts", {"text": "hi there", "ends_turn": True}),
            ("t2", "echo", {"text": "x"}),
        ),
    )

    assert len(provider.requests) == 1  # no silent close
    assert resp.attachments == [str(tmp_path / "note.mp3")]
    assert not resp.text
    results = messages[-1]["results"]
    assert [r["content"] for r in results if r["tool_name"] == "echo"] == ["echo:x"]


async def test_a_failed_call_beside_the_note_keeps_the_turn_going(tmp_path):
    _, provider, _ = await _run(
        tmp_path,
        _tool_use(
            ("t1", "tts", {"text": "hi there", "ends_turn": True}),
            ("t2", "boom", {"text": "x"}),
        ),
    )

    assert len(provider.requests) == 2  # the model reads the failure


async def test_an_unmarked_note_beside_a_marked_one_keeps_the_turn_going(tmp_path):
    _, provider, _ = await _run(
        tmp_path,
        _tool_use(
            ("t1", "tts", {"text": "hi there", "ends_turn": True}),
            ("t2", "tts", {"text": "and one more thing"}),
        ),
    )

    assert len(provider.requests) == 2


async def test_a_failed_render_keeps_the_turn_going(tmp_path):
    resp, provider, _ = await _run(
        tmp_path,
        _tool_use(("t1", "tts", {"text": "hi there", "ends_turn": True})),
        fail=True,
    )

    assert len(provider.requests) == 2
    assert resp.attachments == []


async def test_a_reading_keeps_the_turn_going(tmp_path):
    _, provider, _ = await _run(
        tmp_path,
        _tool_use(
            ("t1", "tts", {"text": "a long text", "reading": True, "ends_turn": True})
        ),
    )

    assert len(provider.requests) == 2


async def test_a_turn_with_nowhere_to_deliver_goes_on(tmp_path):
    _, provider, _ = await _run(
        tmp_path,
        _tool_use(("t1", "tts", {"text": "hi there", "ends_turn": True})),
        deliverable=False,
    )

    assert len(provider.requests) == 2


@pytest.mark.parametrize("plugin", ["elevenlabs", "mistral_tts"])
async def test_both_voice_plugins_offer_and_accept_ends_turn(plugin):
    import importlib.util
    import inspect

    # Loaded once per process under the name the plugin's own tests use: a
    # second load would register its metrics twice.
    name = f"{plugin}_plugin"
    if name not in sys.modules:
        path = Path(__file__).resolve().parent.parent / "plugins.d" / f"{plugin}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec and spec.loader
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    mod = sys.modules[name]
    tts = next(t for t in mod.TOOLS if t.name == "tts")
    assert tts.input_schema["properties"]["ends_turn"]["type"] == "boolean"
    assert "ends_turn" in inspect.signature(tts.function).parameters
    assert "ends_turn" in tts.description
