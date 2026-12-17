"""Tests for mistral_tts.py — Mistral Voxtral TTS plugin."""

from __future__ import annotations

import base64
import importlib.util
import logging
import re
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from plugins import PluginInvalidInput, PluginTransient, plugin_health
from tools import set_dispatching_session, set_dispatching_talker

# ─── Import the plugin as a module ──────────────────────────────

_root = Path(__file__).parent.parent
_plugin_path = _root / "plugins.d" / "mistral_tts.py"
if "mistral_tts_plugin" not in sys.modules and _plugin_path.exists():
    _spec = importlib.util.spec_from_file_location("mistral_tts_plugin", _plugin_path)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["mistral_tts_plugin"] = _mod
    _spec.loader.exec_module(_mod)

import mistral_tts_plugin  # noqa: E402


# ─── Fixtures ───────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _reset_globals() -> Iterator[None]:
    """Reset plugin globals between tests."""
    mistral_tts_plugin._api_key = ""
    mistral_tts_plugin._api_url = "https://api.mistral.ai/v1/audio/speech"
    mistral_tts_plugin._default_voice = ""
    mistral_tts_plugin._default_model = "voxtral-mini-tts-2603"
    mistral_tts_plugin._timeout = 60
    mistral_tts_plugin._output_dir = ""
    mistral_tts_plugin._cost_per_1k_chars = 0.0
    mistral_tts_plugin._cost_currency = "USD"
    mistral_tts_plugin._metering = None
    mistral_tts_plugin._converter = None
    mistral_tts_plugin._silent_token = ""
    set_dispatching_talker("")
    yield
    set_dispatching_session("")
    set_dispatching_talker("")


class _RecordingMetering:
    """Captures MeteringDB.record kwargs instead of writing to Postgres."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def record(self, **kwargs: Any) -> float:
        self.calls.append(kwargs)
        return 0.0


def _configured(tmp_path: Path) -> None:
    """A plugin ready to synthesize, writing its audio under *tmp_path*."""
    mistral_tts_plugin._api_key = "sk-test-123"
    mistral_tts_plugin._default_voice = "gb_jane_sarcasm"
    mistral_tts_plugin._output_dir = str(tmp_path)
    mistral_tts_plugin._silent_token = "NO_REPLY"


def _fake_post(bodies: list[dict[str, Any]]) -> Callable[..., MagicMock]:
    """An httpx.post stand-in that records each JSON body it is handed."""

    def _post(url: str, **kwargs: Any) -> MagicMock:
        bodies.append(kwargs["json"])
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "audio_data": base64.b64encode(b"audio").decode(),
        }
        return resp

    return _post


async def _speak(text: str) -> list[dict[str, Any]]:
    """Run one tts call against a stubbed endpoint; return the bodies posted."""
    bodies: list[dict[str, Any]] = []
    with patch("httpx.post", new=_fake_post(bodies)):
        await mistral_tts_plugin.tool_tts(text=text)
    return bodies


# ─── The script that reaches the voice ──────────────────────────


class TestMistralTtsVoiceScript:
    """Audio tags are stripped: Voxtral's tag support is unverified.

    An unsupported tag is read aloud ("open bracket sighs close bracket"),
    which is a worse failure than a lost nuance. ``elevenlabs.py`` keeps its
    tags because they were measured in that voice.
    """

    async def test_audio_tags_are_stripped_from_the_posted_script(
        self,
        tmp_path: Path,
    ) -> None:
        _configured(tmp_path)

        bodies = await _speak("[sighs] okay [laughs softly] fine")

        assert len(bodies) == 1
        assert bodies[0]["input"] == "okay fine"

    async def test_a_tag_free_script_is_posted_unchanged(
        self,
        tmp_path: Path,
    ) -> None:
        _configured(tmp_path)
        script = "Guten Morgen. Die Zahlen für [Q3](https://x.io) liegen bereit."

        bodies = await _speak(script)

        assert len(bodies) == 1
        assert bodies[0]["input"] == script

    async def test_a_script_of_only_tags_is_rejected(
        self,
        tmp_path: Path,
    ) -> None:
        """Stripping can empty a script; an empty POST is not a request worth
        making, so it is refused the way ``elevenlabs.py`` refuses it."""
        _configured(tmp_path)
        bodies: list[dict[str, Any]] = []

        with (
            patch("httpx.post", new=_fake_post(bodies)),
            pytest.raises(PluginInvalidInput),
        ):
            await mistral_tts_plugin.tool_tts(text="[sighs] [giggles]")

        assert bodies == []


# ─── Metering ───────────────────────────────────────────────────


class TestMistralTtsMetering:
    """The cost row names the session of the turn that called tts."""

    async def test_cost_bills_to_the_dispatching_session(
        self,
        tmp_path: Path,
    ) -> None:
        _configured(tmp_path)
        metering = _RecordingMetering()
        mistral_tts_plugin._metering = metering
        mistral_tts_plugin._cost_per_1k_chars = 0.20

        set_dispatching_session("sess-abc")
        await _speak("Hello")

        assert len(metering.calls) == 1
        assert metering.calls[0]["session_id"] == "sess-abc"

    async def test_cost_outside_a_turn_has_no_session(
        self,
        tmp_path: Path,
    ) -> None:
        _configured(tmp_path)
        metering = _RecordingMetering()
        mistral_tts_plugin._metering = metering
        mistral_tts_plugin._cost_per_1k_chars = 0.20

        await _speak("Hello")

        assert len(metering.calls) == 1
        assert metering.calls[0]["session_id"] == ""


# ─── What the result tells the agent ────────────────────────────


# A result that says the audio already went out: "sent", "delivered".
_DELIVERY_CLAIM = re.compile(r"\b(sent|delivered)\b", re.IGNORECASE)


async def _result_on(
    talker: str, tmp_path: Path, *, silent_token: str = "NO_REPLY"
) -> tuple[str, str]:
    """Run one tts call dispatched by *talker*; return its text and its file."""
    _configured(tmp_path)
    mistral_tts_plugin._silent_token = silent_token
    set_dispatching_talker(talker)
    with patch("httpx.post", new=_fake_post([])):
        result = await mistral_tts_plugin.tool_tts(text="Hello")
    return str(result["text"]), str(result["attachments"][0])


class TestMistralTtsResultPerTalker:
    """The result says what this turn does with the audio.

    Only a user turn's reply carries an attachment to the user
    (pipeline._deliver_reply). An agent turn replies silently but is offered
    send_message; a system turn replies silently, an operator turn answers the
    agentctl console and a call outside a turn has no reply. A result that
    says "sent" on those turns tells the agent a voice note reached the user
    when nothing did.
    """

    async def test_user_turn_result_says_the_audio_goes_out_with_the_final_reply(
        self,
        tmp_path: Path,
    ) -> None:
        text, path = await _result_on("user", tmp_path)

        assert (
            "The framework sends it with your final reply when this turn ends" in text
        )
        assert path in text

    async def test_user_turn_result_neither_claims_delivery_nor_makes_the_silent_close_the_only_option(
        self,
        tmp_path: Path,
    ) -> None:
        """The note goes out with the final reply, and one that is the whole
        answer closes on the token; send_message is named only to say the agent
        does not send the note itself."""
        text, _ = await _result_on("user", tmp_path)

        assert not _DELIVERY_CLAIM.search(text)
        assert (
            "The framework sends it with your final reply when this turn ends" in text
        )
        assert "you do not send it yourself" in text
        assert "single token NO_REPLY" in text
        assert "send_message(" not in text

    async def test_user_turn_result_without_a_token_asks_for_nothing_further(
        self,
        tmp_path: Path,
    ) -> None:
        text, _ = await _result_on("user", tmp_path, silent_token="")

        assert "single token" not in text
        assert "writing nothing further" in text

    async def test_agent_turn_result_claims_no_delivery_and_names_send_message(
        self,
        tmp_path: Path,
    ) -> None:
        text, path = await _result_on("agent", tmp_path)

        assert not _DELIVERY_CLAIM.search(text)
        assert "Nothing has gone out" in text
        assert f'send_message(text="", attachments=["{path}"])' in text

    @pytest.mark.parametrize("talker", ["system", "operator", ""])
    async def test_a_turn_without_a_carrier_says_nothing_went_out(
        self,
        tmp_path: Path,
        talker: str,
    ) -> None:
        """send_message is not offered here, so naming it as the way out would
        point the agent at a tool the loop refuses to run on this turn."""
        text, path = await _result_on(talker, tmp_path)

        assert not _DELIVERY_CLAIM.search(text)
        assert "Nothing has gone out" in text
        assert path in text
        assert "send_message(" not in text
        assert "offered on agent and user turns only" in text

    def test_send_message_is_offered_where_this_plugin_says_it_is(self) -> None:
        """The carrier the description and the agent-turn result name is
        send_message's own talker gate; moving that gate without these texts
        is how they start lying."""
        from tools.send_message import TOOLS as SEND_MESSAGE_TOOLS

        spec = next(t for t in SEND_MESSAGE_TOOLS if t.name == "send_message")
        assert spec.talkers == mistral_tts_plugin._CARRIER_TALKERS

    def test_description_states_the_rule_for_every_talker(self) -> None:
        """tts is offered on every talker and they all read the one description,
        so it covers the silent turns too — and the sub-agent, whose talker is
        the spawning turn's while tool_sessions_spawn drops its attachments, so
        no result can tell it apart."""
        (spec,) = mistral_tts_plugin.TOOLS
        assert "send_message" in spec.description
        for turn in ("agent", "system", "operator", "sub-agent"):
            assert turn in spec.description, turn


# ─── Tool schema ────────────────────────────────────────────────


class TestMistralTtsSchema:
    """Every parameter the function takes is advertised, as ElevenLabs does."""

    def test_output_file_is_advertised(self) -> None:
        (spec,) = mistral_tts_plugin.TOOLS
        assert "output_file" in spec.input_schema["properties"]


# ─── TOML value types ───────────────────────────────────────────


def _configure_with(
    body: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Run configure() against a TOML of our making; return its path."""
    monkeypatch.setenv("TEST_MISTRAL_KEY", "sk-test-123")
    toml_file = tmp_path / "mistral_tts.toml"
    toml_file.write_text(body)
    with patch.object(mistral_tts_plugin, "__file__", str(tmp_path / "mistral_tts.py")):
        mistral_tts_plugin.configure()
    return toml_file


class TestMistralTtsApiUrlCleartext:
    """The API key rides every request: an api_url over http:// to a host
    that is not loopback sends it unencrypted."""

    @staticmethod
    def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
        return [
            r.getMessage()
            for r in caplog.records
            if r.name == mistral_tts_plugin.log.name and r.levelname == "WARNING"
        ]

    def test_a_cleartext_api_url_to_a_remote_host_is_warned_about(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING):
            _configure_with(
                'api_key_env = "TEST_MISTRAL_KEY"\n'
                'api_url = "http://tts.example/v1/audio/speech"\n',
                tmp_path,
                monkeypatch,
            )

        warnings = self._warnings(caplog)
        assert len(warnings) == 1, warnings
        assert "to tts.example," in warnings[0]
        assert "API key" in warnings[0]
        assert "https://" in warnings[0]

    @pytest.mark.parametrize(
        "api_url",
        [
            "http://localhost:8080/v1/audio/speech",
            "http://127.0.0.1:8080/v1/audio/speech",
            "https://api.mistral.ai/v1/audio/speech",
        ],
    )
    def test_a_loopback_or_https_api_url_logs_no_warning(
        self,
        api_url: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING):
            _configure_with(
                f'api_key_env = "TEST_MISTRAL_KEY"\napi_url = "{api_url}"\n',
                tmp_path,
                monkeypatch,
            )

        assert self._warnings(caplog) == []


class TestMistralTtsConfigTypes:
    """A value of the wrong TOML type is named at startup. ``timeout = "60"``
    used to reach httpx.post, which raises TypeError after the tool is already
    running — the agent read that as its own invalid arguments."""

    def test_a_string_timeout_leaves_the_plugin_inactive(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING):
            toml_file = _configure_with(
                'api_key_env = "TEST_MISTRAL_KEY"\n'
                'default_voice = "gb_jane_sarcasm"\n'
                'timeout = "60"\n',
                tmp_path,
                monkeypatch,
            )

        assert mistral_tts_plugin._api_key == ""
        assert plugin_health("mistral_tts") == {
            "name": "mistral_tts",
            "configured": False,
            "backend": "",
            "tools": [],
            "preprocessors": [],
        }
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert len(warnings) == 1
        assert "timeout" in warnings[0]
        assert str(toml_file) in warnings[0]
        assert "expected a number" in warnings[0]
        assert "'60'" in warnings[0]

    def test_a_string_cost_leaves_the_plugin_inactive(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING):
            _configure_with(
                'api_key_env = "TEST_MISTRAL_KEY"\n\n[cost]\nper_1k_chars = "0.2"\n',
                tmp_path,
                monkeypatch,
            )

        assert plugin_health("mistral_tts")["configured"] is False
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert len(warnings) == 1
        assert "cost.per_1k_chars" in warnings[0]
        assert "expected a number" in warnings[0]

    def test_a_config_of_the_right_types_configures_the_plugin(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING):
            _configure_with(
                'api_key_env = "TEST_MISTRAL_KEY"\n'
                'default_voice = "gb_jane_sarcasm"\n'
                'default_model = "voxtral-mini-tts-2603"\n'
                "timeout = 60\n"
                "\n[cost]\n"
                "per_1k_chars = 0.2\n"
                'currency = "USD"\n',
                tmp_path,
                monkeypatch,
            )

        assert [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ] == []
        assert plugin_health("mistral_tts")["configured"] is True
        assert mistral_tts_plugin._api_key == "sk-test-123"
        assert mistral_tts_plugin._timeout == 60
        assert mistral_tts_plugin._cost_per_1k_chars == 0.2

    def test_the_silent_token_comes_from_the_config_not_from_its_token_list(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``Config.silent_token`` is where "the first of ``[behavior]
        silent_tokens``, ``""`` when there is none" lives; the plugin reads it
        rather than re-deriving it, the same as elevenlabs."""
        monkeypatch.setenv("TEST_MISTRAL_KEY", "sk-test-123")
        (tmp_path / "mistral_tts.toml").write_text('api_key_env = "TEST_MISTRAL_KEY"\n')
        config = MagicMock(http_download_dir=str(tmp_path), silent_token="HUSH")
        with patch.object(
            mistral_tts_plugin, "__file__", str(tmp_path / "mistral_tts.py")
        ):
            mistral_tts_plugin.configure(config=config)

        assert mistral_tts_plugin._silent_token == "HUSH"


# ─── A call that never gets audio ───────────────────────────────


class TestMistralTtsFailedCall:
    """The output file is created once the audio is in hand: a failed call
    leaves nothing behind, not one empty file per attempt."""

    async def test_a_failed_call_leaves_no_file_behind(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _configured(tmp_path)
        monkeypatch.setattr("plugins.asyncio.sleep", AsyncMock())
        attempts: list[str] = []

        def _post(url: str, **kwargs: Any) -> MagicMock:
            attempts.append(url)
            raise httpx.ConnectError("connection refused")

        with patch("httpx.post", new=_post), pytest.raises(PluginTransient):
            await mistral_tts_plugin.tool_tts(text="Hello")

        assert len(attempts) == 3  # the call and run_plugin_op's two retries
        assert list(tmp_path.iterdir()) == []
