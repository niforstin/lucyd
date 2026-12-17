"""Tests for mistral_stt.py — Mistral Voxtral STT plugin."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from attachments import Attachment
from pipeline import _VOICE_INBOUND_RE, MessagePipeline
from plugins import PluginEmptyOutput
from tools import set_dispatching_session

# ─── Import the plugin as a module ──────────────────────────────

_root = Path(__file__).parent.parent
_plugin_path = _root / "plugins.d" / "mistral_stt.py"
if "mistral_stt_plugin" not in sys.modules and _plugin_path.exists():
    _spec = importlib.util.spec_from_file_location("mistral_stt_plugin", _plugin_path)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["mistral_stt_plugin"] = _mod
    _spec.loader.exec_module(_mod)

import mistral_stt_plugin  # noqa: E402


# ─── Fixtures ───────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _reset_globals() -> None:  # type: ignore[misc]
    """Reset plugin globals between tests."""
    mistral_stt_plugin._client = None
    mistral_stt_plugin._model = "voxtral-mini-latest"
    mistral_stt_plugin._timeout = 60
    mistral_stt_plugin._cost_per_minute = 0.0
    mistral_stt_plugin._cost_currency = "USD"
    mistral_stt_plugin._metering = None
    mistral_stt_plugin._converter = None
    yield


def _write_toml(tmp_path: Path, body: str) -> Path:
    toml = tmp_path / "mistral_stt.toml"
    toml.write_text(body)
    return toml


def _configure_with(toml_file: Path) -> MagicMock:
    """Run configure() against a tmp toml with the SDK class mocked out."""
    mock_cls = MagicMock(return_value=MagicMock(name="mistral_client"))
    with (
        patch.object(
            mistral_stt_plugin,
            "__file__",
            str(toml_file.parent / "mistral_stt.py"),
        ),
        patch.object(mistral_stt_plugin, "Mistral", mock_cls),
    ):
        mistral_stt_plugin.configure()
    return mock_cls


# ─── Configure applies the timeout ──────────────────────────────


class TestMistralConfigureTimeout:
    """The configured `timeout` (seconds) reaches the SDK client in ms."""

    def test_default_timeout_is_applied_to_the_client(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("TEST_MISTRAL_KEY", "sk-test-123")
        toml = _write_toml(tmp_path, 'api_key_env = "TEST_MISTRAL_KEY"\n')

        mock_cls = _configure_with(toml)

        assert mistral_stt_plugin._timeout == 60
        mock_cls.assert_called_once()
        assert mock_cls.call_args.kwargs["timeout_ms"] == 60_000

    def test_configured_timeout_reaches_the_client(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("TEST_MISTRAL_KEY", "sk-test-123")
        toml = _write_toml(
            tmp_path,
            'api_key_env = "TEST_MISTRAL_KEY"\ntimeout = 15\n',
        )

        mock_cls = _configure_with(toml)

        assert mistral_stt_plugin._timeout == 15
        mock_cls.assert_called_once()
        assert mock_cls.call_args.kwargs["timeout_ms"] == 15_000
        assert mistral_stt_plugin._client is not None


# ─── STT failure still reads as a voice turn ────────────────────


class TestMistralSttFailureIsStillAVoiceTurn:
    """A failed transcription must reach the agent as a voice turn.

    Without a ``critical`` spec the dispatch applies no fallback, and a
    voice note whose transcription failed arrives carrying only the
    attachment label — which ``_VOICE_INBOUND_RE`` does not match, so the
    reply-modality cue and the voice backstop are both skipped. The turn the
    user spoke but the agent could not read is the one where a voice reply
    matters most. ``whisper.py`` registers the same shape.
    """

    def test_spec_registers_critical_with_fallback_text(self) -> None:
        (spec,) = mistral_stt_plugin.PREPROCESSORS
        assert spec.name == "stt"
        assert spec.critical is True
        assert spec.fallback_text

    async def test_failed_transcription_matches_the_voice_inbound_regex(
        self,
        tmp_path: Path,
    ) -> None:
        """Drive the real dispatch and assert on the real regex.

        The audio file is absent, so ``_transcribe_impl`` raises
        ``PluginInvalidInput`` — a real, non-retryable failure path.
        """
        mistral_stt_plugin._client = MagicMock()
        att = Attachment(
            content_type="audio/ogg",
            local_path=str(tmp_path / "v1.oga"),  # deliberately never written
            filename="v1.oga",
            size=4096,
            is_voice=True,
        )
        pipeline = SimpleNamespace(
            _preprocessors=list(mistral_stt_plugin.PREPROCESSORS),
            _config=None,
        )

        text, remaining = await MessagePipeline._run_preprocessors(
            pipeline,
            "",
            [att],
        )

        assert _VOICE_INBOUND_RE.search(text), repr(text)
        assert remaining is None


# ─── Metering runs off the reported audio seconds ───────────────


class _RecordingMetering:
    """Captures MeteringDB.record kwargs instead of writing to Postgres."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def record(self, **kwargs: Any) -> float:
        self.calls.append(kwargs)
        return 0.0


_PER_MINUTE = 0.6  # USD/min — an arbitrary non-zero rate
_AUDIO_BYTES = 40_000  # file size the size-estimate path divides


async def _transcribe_returning(
    tmp_path: Path,
    usage: object,
) -> _RecordingMetering:
    """Transcribe one file whose SDK response carries *usage*."""
    audio = tmp_path / "v1.oga"
    audio.write_bytes(b"\0" * _AUDIO_BYTES)

    client = MagicMock()
    client.audio.transcriptions.complete.return_value = SimpleNamespace(
        text="hallo du",
        usage=usage,
    )
    metering = _RecordingMetering()
    mistral_stt_plugin._client = client
    mistral_stt_plugin._metering = metering
    mistral_stt_plugin._cost_per_minute = _PER_MINUTE

    assert await mistral_stt_plugin.transcribe(str(audio), "audio/ogg") == "hallo du"
    return metering


class TestMistralSttMetering:
    """Cost comes from the response's audio seconds; size is the fallback."""

    async def test_uses_prompt_audio_seconds_when_reported(
        self,
        tmp_path: Path,
    ) -> None:
        metering = await _transcribe_returning(
            tmp_path,
            SimpleNamespace(prompt_audio_seconds=120),
        )

        assert len(metering.calls) == 1
        assert metering.calls[0]["cost_override"] == pytest.approx(
            (120 / 60) * _PER_MINUTE,
        )

    async def test_falls_back_to_the_size_estimate_without_usage(
        self,
        tmp_path: Path,
    ) -> None:
        metering = await _transcribe_returning(tmp_path, None)

        estimated = _AUDIO_BYTES / mistral_stt_plugin._OGG_VOICE_BYTES_PER_SECOND
        assert len(metering.calls) == 1
        assert metering.calls[0]["cost_override"] == pytest.approx(
            (estimated / 60) * _PER_MINUTE,
        )

    async def test_empty_stt_output_is_metered(self, tmp_path: Path) -> None:
        """A recording with no words in it was still billed: meter, then raise."""
        audio = tmp_path / "v1.oga"
        audio.write_bytes(b"\0" * _AUDIO_BYTES)
        client = MagicMock()
        client.audio.transcriptions.complete.return_value = SimpleNamespace(
            text="",
            usage=SimpleNamespace(prompt_audio_seconds=66),
        )
        metering = _RecordingMetering()
        mistral_stt_plugin._client = client
        mistral_stt_plugin._metering = metering
        mistral_stt_plugin._cost_per_minute = _PER_MINUTE

        with pytest.raises(PluginEmptyOutput):
            await mistral_stt_plugin.transcribe(str(audio), "audio/ogg")

        assert len(metering.calls) == 1
        assert metering.calls[0]["cost_override"] == pytest.approx(
            (66 / 60) * _PER_MINUTE,
        )

    async def test_cost_bills_to_the_turns_session(
        self,
        tmp_path: Path,
    ) -> None:
        """A transcription row names the turn whose voice note paid for it.

        Transcription runs in a preprocessor, before the agentic loop — the
        pipeline opens the session ahead of them so the id is already
        published (``MessagePipeline._resolve_session``).
        """
        set_dispatching_session("sess-voice")
        try:
            metering = await _transcribe_returning(
                tmp_path,
                SimpleNamespace(prompt_audio_seconds=120),
            )
        finally:
            set_dispatching_session("")

        assert len(metering.calls) == 1
        assert metering.calls[0]["session_id"] == "sess-voice"

    async def test_cost_outside_a_turn_has_no_session(
        self,
        tmp_path: Path,
    ) -> None:
        """No turn, no session to bill — the row carries an empty id, not a stale one."""
        metering = await _transcribe_returning(
            tmp_path,
            SimpleNamespace(prompt_audio_seconds=120),
        )

        assert len(metering.calls) == 1
        assert metering.calls[0]["session_id"] == ""

    async def test_falls_back_when_usage_reports_no_audio_seconds(
        self,
        tmp_path: Path,
    ) -> None:
        # mistralai leaves an unreported OptionalNullable field as its own
        # `Unset` sentinel — neither None nor a number — so the real model
        # object is what makes this test meaningful.
        pytest.importorskip("mistralai")
        from mistralai.models import UsageInfo

        metering = await _transcribe_returning(tmp_path, UsageInfo())

        estimated = _AUDIO_BYTES / mistral_stt_plugin._OGG_VOICE_BYTES_PER_SECOND
        assert len(metering.calls) == 1
        assert metering.calls[0]["cost_override"] == pytest.approx(
            (estimated / 60) * _PER_MINUTE,
        )
