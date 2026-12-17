"""A text's closing tl;dr line is read, never spoken.

A deployment's persona can ask that a text over a length end on one last line
``tl;dr: …``, the text beside a voice note included, and nothing spoken
carries one. Two paths turn text into voice. The voice backstop speaks a
text answer to a voice turn (the final reply and a mid-turn send_message,
``MessagePipeline._voice_backstop``): it keeps a closing tl;dr line on the
screen and out of the voice. The tts plugins cut every tl;dr line from a
script before it renders, so a script that holds one is never spoken with
it, whatever the model remembered.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest

import plugins
from config import Talker
from pipeline import MessagePipeline, _MessageState
from plugins import PluginInvalidInput
from providers import LLMResponse, Usage
from session import Session
from tests.test_elevenlabs import _raw_convert
from tools import set_dispatching_session, set_dispatching_talker

_root = Path(__file__).parent.parent


def _plugin(name: str, module: str) -> types.ModuleType:
    """The plugin file as a module, shared with its own test file."""
    if module not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            module, _root / "plugins.d" / name
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module] = mod
        spec.loader.exec_module(mod)
    return sys.modules[module]


elevenlabs_plugin = _plugin("elevenlabs.py", "elevenlabs_plugin")
mistral_tts_plugin = _plugin("mistral_tts.py", "mistral_tts_plugin")

_AUDIO = "/tmp/lucyd-tts-backstop.mp3"


# ─── The voice backstop ─────────────────────────────────────────


class _Registry:
    """The tts tool as the backstop calls it: records each script it is handed."""

    def __init__(self) -> None:
        self.scripts: list[str] = []

    def __contains__(self, name: str) -> bool:
        return name == "tts"

    async def execute(
        self, name: str, arguments: dict[str, object]
    ) -> dict[str, object]:
        self.scripts.append(str(arguments["text"]))
        return {"text": "Voice file written.", "attachments": [_AUDIO]}


def _voice_turn() -> _MessageState:
    return _MessageState(
        text="", sender="nicolas", talker="user", trace_id="trace", inbound_voice=True
    )


async def _backstop(reply: str) -> tuple[_Registry, tuple[str, list[str]]]:
    registry = _Registry()
    fake = SimpleNamespace(
        _tool_registry=registry, _config=SimpleNamespace(bridges_exit_socket="")
    )
    out = await MessagePipeline._voice_backstop(
        cast(MessagePipeline, fake), _voice_turn(), reply, []
    )
    return registry, out


class TestTheBackstopKeepsAClosingTldrOnScreen:
    async def test_a_tldr_on_its_own_last_block_stays_on_screen_unspoken(self) -> None:
        registry, out = await _backstop(
            "late night clarity again, huh.\n\ngo to bed on this one.\n\ntl;dr: bed."
        )
        assert registry.scripts == [
            "late night clarity again, huh. go to bed on this one."
        ]
        assert out == ("tl;dr: bed.", [_AUDIO])

    async def test_a_tldr_closing_a_prose_block_stays_on_screen_unspoken(self) -> None:
        registry, out = await _backstop("go to bed on this one.\ntl;dr: bed.")
        assert registry.scripts == ["go to bed on this one."]
        assert out == ("tl;dr: bed.", [_AUDIO])

    @pytest.mark.parametrize(
        "line",
        [
            "TL;DR: bed.",
            "**tl;dr:** bed.",
            "tldr - bed.",
            "tl; dr: bed.",
            "TL DR — bed.",
            "> tl;dr: bed.",
            "_tl;dr_: bed.",
            "  tl;dr: bed.",
        ],
    )
    async def test_every_spelling_of_a_closing_tldr_stays_unspoken(
        self, line: str
    ) -> None:
        registry, out = await _backstop(f"go to bed on this one.\n\n{line}\n")
        assert registry.scripts == ["go to bed on this one."]
        assert out == (line, [_AUDIO])

    async def test_a_list_reply_speaks_its_list_and_never_its_tldr(self) -> None:
        """A voice turn answered with nothing but a list still gets a voice
        reply; it says the list, and the screen keeps the whole text."""
        for reply in (
            "- the hook\n- the story\n- the ask\n\ntl;dr: three boxes.",
            "- the hook\n- the story\ntl;dr: two boxes.",
        ):
            registry, out = await _backstop(reply)
            assert len(registry.scripts) == 1
            assert "tl;dr" not in registry.scripts[0].casefold(), reply
            assert registry.scripts[0].startswith("the hook the story")
            assert out == (reply, [_AUDIO])

    async def test_a_reply_that_is_only_a_tldr_is_not_spoken(self) -> None:
        registry, out = await _backstop("tl;dr: bed.")
        assert registry.scripts == []
        assert out == ("tl;dr: bed.", [])

    async def test_prose_lists_and_links_split_as_before_beside_a_closing_tldr(
        self,
    ) -> None:
        registry, out = await _backstop(
            "read [the review](https://x.io/r) first.\n\n1. hook\n2. ask\n\n"
            "tl;dr: read it, then https://y.io/s."
        )
        assert registry.scripts == ["read the review first."]
        assert out == (
            "https://x.io/r\n\n1. hook\n2. ask\n\ntl;dr: read it, then https://y.io/s.",
            [_AUDIO],
        )

    async def test_a_tldr_that_is_not_the_last_line_is_spoken_as_before(self) -> None:
        """Only a closing line is the tl;dr; a mention in the prose is speech."""
        registry, out = await _backstop(
            "you asked for the tl;dr, so here it is.\n\ngo to bed."
        )
        assert registry.scripts == [
            "you asked for the tl;dr, so here it is. go to bed."
        ]
        assert out == ("", [_AUDIO])

    async def test_the_final_reply_the_user_reads_ends_on_the_tldr(self) -> None:
        registry = _Registry()
        fake = SimpleNamespace(
            _config=SimpleNamespace(silent_tokens=["NO_REPLY"], bridges_exit_socket=""),
            _tool_registry=registry,
        )
        fake._voice_backstop = lambda c, r, a: MessagePipeline._voice_backstop(
            cast(MessagePipeline, fake), c, r, a
        )
        ctx = _voice_turn()
        ctx.session = cast(Session, SimpleNamespace(id="sess-1"))
        ctx.response = LLMResponse(
            text="[sighs] okay… that one stung.\n\ntl;dr: it stung.",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(),
            attachments=[],
        )
        resolved: list[dict[str, Any]] = []
        await MessagePipeline._deliver_reply(
            cast(MessagePipeline, fake), ctx, resolved.append
        )
        assert registry.scripts == ["[sighs] okay… that one stung."]
        assert resolved[0]["reply"] == "tl;dr: it stung."
        assert resolved[0]["attachments"] == [_AUDIO]


# ─── The tts plugins ────────────────────────────────────────────


@pytest.fixture
def eleven(tmp_path: Path) -> Any:  # Any: the kwargs the SDK's convert was handed
    """A configured ElevenLabs plugin whose SDK call records its arguments."""
    captured: dict[str, object] = {}

    async def _convert(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
        captured.update(kwargs)
        yield b"audio"

    client = MagicMock()
    client.text_to_speech.with_raw_response.convert = _raw_convert(_convert)
    saved = (
        elevenlabs_plugin._client,
        elevenlabs_plugin._default_voice_id,
        elevenlabs_plugin._default_model_id,
        elevenlabs_plugin._output_dir,
        elevenlabs_plugin._max_words,
        elevenlabs_plugin._silent_token,
    )
    elevenlabs_plugin._client = client
    elevenlabs_plugin._default_voice_id = "voice-1"
    elevenlabs_plugin._default_model_id = "eleven_v3"
    elevenlabs_plugin._output_dir = str(tmp_path)
    elevenlabs_plugin._max_words = 0
    elevenlabs_plugin._silent_token = "NO_REPLY"
    elevenlabs_plugin._sent_back_sessions.clear()
    yield captured
    (
        elevenlabs_plugin._client,
        elevenlabs_plugin._default_voice_id,
        elevenlabs_plugin._default_model_id,
        elevenlabs_plugin._output_dir,
        elevenlabs_plugin._max_words,
        elevenlabs_plugin._silent_token,
    ) = saved
    elevenlabs_plugin._sent_back_sessions.clear()
    set_dispatching_session("")
    set_dispatching_talker("")


class TestElevenLabsNeverRendersATldr:
    async def test_a_tldr_line_is_cut_from_the_script_before_it_renders(
        self, eleven: dict[str, object], caplog: pytest.LogCaptureFixture
    ) -> None:
        set_dispatching_talker(cast(Talker, "user"))
        with caplog.at_level(logging.INFO):
            result = await elevenlabs_plugin.tool_tts(
                text="[sighs] go to bed on this one.\nTL;DR: bed."
            )
        assert eleven["text"] == "[sighs] go to bed on this one."
        assert "ElevenLabs: cut 1 tl;dr line(s) from the script" in caplog.text
        assert "tl;dr line was cut" in result["text"]

    async def test_a_script_that_is_only_a_tldr_renders_nothing_and_says_so(
        self, eleven: dict[str, object]
    ) -> None:
        with pytest.raises(PluginInvalidInput, match="tl;dr"):
            await elevenlabs_plugin.tool_tts(text="tl;dr: bed.")
        assert eleven == {}

    async def test_the_length_check_counts_the_script_without_its_tldr(
        self, eleven: dict[str, object]
    ) -> None:
        elevenlabs_plugin._max_words = 5
        set_dispatching_session("sess-1")
        await elevenlabs_plugin.tool_tts(text="one two three four five\ntl;dr: six")
        assert eleven["text"] == "one two three four five"

    async def test_a_script_without_a_tldr_renders_as_written(
        self, eleven: dict[str, object]
    ) -> None:
        set_dispatching_talker(cast(Talker, "user"))
        result = await elevenlabs_plugin.tool_tts(
            text="you asked for the tl;dr, so: bed."
        )
        assert eleven["text"] == "you asked for the tl;dr, so: bed."
        assert "tl;dr line was cut" not in result["text"]

    async def test_the_user_turn_result_keeps_a_closing_tldr_with_the_text_beside_the_note(
        self, eleven: dict[str, object]
    ) -> None:
        """Text beside the note carries distinct content only, and "a closing
        remark is never that"; a tl;dr closing such a text is part of it."""
        set_dispatching_talker(cast(Talker, "user"))
        result = await elevenlabs_plugin.tool_tts(text="hey")
        carve_out = result["text"].split("Put text alongside voice")[1]
        assert "a tl;dr line closing such a text is part of it" in carve_out

    def test_the_description_says_a_tldr_line_is_not_spoken(self) -> None:
        description = next(
            t for t in elevenlabs_plugin.TOOLS if t.name == "tts"
        ).description
        assert "tl;dr line" in description


class TestMistralNeverRendersATldr:
    async def test_a_tldr_line_is_cut_from_the_posted_script(
        self, tmp_path: Path
    ) -> None:
        bodies: list[dict[str, Any]] = []

        def _post(url: str, **kwargs: Any) -> MagicMock:
            bodies.append(kwargs["json"])
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            resp.json.return_value = {"audio_data": "YXVkaW8="}
            return resp

        saved = (
            mistral_tts_plugin._api_key,
            mistral_tts_plugin._default_voice,
            mistral_tts_plugin._output_dir,
        )
        mistral_tts_plugin._api_key = "sk-test-123"
        mistral_tts_plugin._default_voice = "voice-1"
        mistral_tts_plugin._output_dir = str(tmp_path)
        try:
            with patch("httpx.post", new=_post):
                result = await mistral_tts_plugin.tool_tts(
                    text="go to bed on this one.\ntl;dr: bed."
                )
            with patch("httpx.post", new=_post), pytest.raises(PluginInvalidInput):
                await mistral_tts_plugin.tool_tts(text="tl;dr: bed.")
        finally:
            (
                mistral_tts_plugin._api_key,
                mistral_tts_plugin._default_voice,
                mistral_tts_plugin._output_dir,
            ) = saved
        assert [b["input"] for b in bodies] == ["go to bed on this one."]
        assert "tl;dr line was cut" in result["text"]


# ─── One rule, held by each plugin ──────────────────────────────


class TestEachTtsPluginHoldsTheRuleItself:
    """A plugin can be synced into an agent from the repo and probed under an
    older image during a rollback: a plugin importing a framework symbol that
    image lacks fails to load there, so its tool is gone and the rollback
    cannot plan. Each tts plugin holds the
    framework's tl;dr rule as its own copy, equal to it."""

    @pytest.mark.parametrize("plugin", [elevenlabs_plugin, mistral_tts_plugin])
    def test_the_plugin_imports_no_tldr_helper_and_holds_the_same_rule(
        self, plugin: types.ModuleType
    ) -> None:
        tree = ast.parse(Path(str(plugin.__file__)).read_text())
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "plugins"
            for alias in node.names
        }
        assert not {name for name in imported if "tldr" in name.casefold()}
        assert plugin._TLDR_LINE_RE.pattern == plugins._TLDR_LINE_RE.pattern
        assert plugin._TLDR_LINE_RE.flags == plugins._TLDR_LINE_RE.flags
