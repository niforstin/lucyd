"""An English voice script can mark a German word or name.

A user can talk with the agent in English full of German words and
names, and the Eleven v3 voice says them as English. A language mark directs
it: ``[german]`` right before the word, ``[english]`` right after it where
English goes on, or the accent form ElevenLabs documents for v3,
``[strong German accent]``. A plugin that cut every bracket outside the
emotion tags would let no mark reach the voice. A mark is an audio tag in every rule: kept in an Eleven v3 script,
cut for any other model and by the Mistral plugin, never in a text the user
reads.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from plugins import strip_audio_tags
from tests.test_elevenlabs import _raw_convert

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

# An English script with a German name in it, marked in the language form.
_MARKED = (
    "[sighs] okay, so we drove out past [german] Bahnhofstraße [english] again, "
    "no deep thoughts, just the lake."
)

_MARK_FORMS = [
    "[german]",
    "[German]",
    "[GERMAN]",
    "[ german ]",
    "[english]",
    "[English]",
    "[strong German accent]",
    "[strong  german\taccent]",
    "[German accent]",
]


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
    )
    elevenlabs_plugin._client = client
    elevenlabs_plugin._default_voice_id = "voice-1"
    elevenlabs_plugin._default_model_id = "eleven_v3"
    elevenlabs_plugin._output_dir = str(tmp_path)
    elevenlabs_plugin._max_words = 0
    yield captured
    (
        elevenlabs_plugin._client,
        elevenlabs_plugin._default_voice_id,
        elevenlabs_plugin._default_model_id,
        elevenlabs_plugin._output_dir,
        elevenlabs_plugin._max_words,
    ) = saved


class TestTheV3VoiceGetsTheMarks:
    def test_language_marks_reach_the_v3_script_byte_for_byte(self) -> None:
        assert elevenlabs_plugin._voice_script(_MARKED, "eleven_v3") == _MARKED

    @pytest.mark.parametrize("mark", _MARK_FORMS)
    def test_every_form_of_a_mark_is_kept_for_v3(self, mark: str) -> None:
        script = f"we drove past {mark} Bahnhofstraße again"
        assert elevenlabs_plugin._voice_script(script, "eleven_v3") == script

    async def test_the_request_carries_the_marks_and_drops_nothing(
        self, eleven: dict[str, object], caplog: pytest.LogCaptureFixture
    ) -> None:
        accent = _MARKED.replace("[german]", "[strong German accent]")
        with caplog.at_level(logging.INFO):
            await elevenlabs_plugin.tool_tts(text=_MARKED)
            first = eleven["text"]
            await elevenlabs_plugin.tool_tts(text=accent)
        assert first == _MARKED
        assert eleven["text"] == accent
        assert "dropped" not in caplog.text

    def test_another_accent_or_language_is_still_cut(self) -> None:
        script = "so [strong British accent] fine [french] merci"
        assert elevenlabs_plugin._voice_script(script, "eleven_v3") == "so  fine  merci"

    def test_a_model_without_tags_gets_no_mark(self) -> None:
        script = elevenlabs_plugin._voice_script(_MARKED, "eleven_multilingual_v2")
        assert "[" not in script
        assert "Bahnhofstraße" in script

    async def test_marks_are_not_words_for_the_length_check(
        self, eleven: dict[str, object]
    ) -> None:
        from tools import set_dispatching_session

        elevenlabs_plugin._max_words = 4
        set_dispatching_session("sess-1")
        try:
            await elevenlabs_plugin.tool_tts(
                text="past [german] Bahnhofstraße [english] again, friend"
            )
        finally:
            set_dispatching_session("")
            elevenlabs_plugin._sent_back_sessions.clear()
        assert eleven["text"] == "past [german] Bahnhofstraße [english] again, friend"


class TestNoTextTheUserReadsShowsAMark:
    @pytest.mark.parametrize("mark", _MARK_FORMS)
    def test_a_mark_is_stripped_from_text(self, mark: str) -> None:
        assert (
            strip_audio_tags(f"we drove past {mark} Bahnhofstraße again")
            == "we drove past Bahnhofstraße again"
        )

    def test_the_v3_voice_keeps_exactly_the_marks_the_users_text_loses(self) -> None:
        for mark in _MARK_FORMS:
            text = f"so {mark} fine"
            kept_by_voice = elevenlabs_plugin._voice_script(text, "eleven_v3") == text
            lost_from_text = strip_audio_tags(text) != text
            assert kept_by_voice and lost_from_text, mark

    async def test_the_mistral_voice_gets_no_mark(self, tmp_path: Path) -> None:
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
                await mistral_tts_plugin.tool_tts(text=_MARKED)
        finally:
            (
                mistral_tts_plugin._api_key,
                mistral_tts_plugin._default_voice,
                mistral_tts_plugin._output_dir,
            ) = saved
        assert bodies[0]["input"] == (
            "okay, so we drove out past Bahnhofstraße again, no deep thoughts, "
            "just the lake."
        )


class TestTheToolTellsTheModelWhenAndHow:
    @staticmethod
    def _description() -> str:
        return next(t for t in elevenlabs_plugin.TOOLS if t.name == "tts").description

    def test_the_description_names_the_language_form_first_then_the_accent_form(
        self,
    ) -> None:
        description = self._description()
        german = description.index("[german]")
        english = description.index("[english]")
        accent = description.index("[strong German accent]")
        assert german < english < accent

    def test_the_description_says_when_a_mark_goes_in(self) -> None:
        description = self._description()
        assert "German word or name" in description
        assert "right before it" in description
        assert "right after it" in description
