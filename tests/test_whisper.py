"""Tests for whisper.py — Whisper STT plugin."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types.audio import Transcription, TranscriptionVerbose

from attachments import Attachment
from pipeline import MessagePipeline
from plugins import (
    PluginEmptyOutput,
    PluginInvalidInput,
    PluginNotConfigured,
    PluginTransient,
    PluginUpstream,
    plugin_health,
)
from tools import set_dispatching_session

# ─── Import the plugin as a module ──────────────────────────────

_root = Path(__file__).parent.parent
_plugin_path = _root / "plugins.d" / "whisper.py"
if "whisper_plugin" not in sys.modules and _plugin_path.exists():
    _spec = importlib.util.spec_from_file_location("whisper_plugin", _plugin_path)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["whisper_plugin"] = _mod
    _spec.loader.exec_module(_mod)

import whisper_plugin  # noqa: E402


# ─── Fixtures ───────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _reset_globals() -> None:  # type: ignore[misc]
    """Reset plugin globals between tests."""
    whisper_plugin._backend = ""
    whisper_plugin._client = None
    whisper_plugin._api_key = ""
    whisper_plugin._api_url = ""
    whisper_plugin._model = "gpt-transcribe"
    whisper_plugin._timeout = 60
    whisper_plugin._retries = 2
    whisper_plugin._local_endpoint = ""
    whisper_plugin._local_language = "auto"
    whisper_plugin._local_ffmpeg_timeout = 30
    whisper_plugin._local_request_timeout = 60
    whisper_plugin._cost_per_minute = 0.0
    whisper_plugin._cost_input_mtok = 0.0
    whisper_plugin._cost_output_mtok = 0.0
    whisper_plugin._cost_currency = "USD"
    whisper_plugin._metering = None
    whisper_plugin._converter = None
    yield


@pytest.fixture
def audio_file(tmp_path: Path) -> str:
    """Create a minimal audio file for testing."""
    audio = tmp_path / "test_audio.ogg"
    audio.write_bytes(b"OggS" + b"\x00" * 100)
    return str(audio)


class FakeFfmpeg:
    """A scripted ``ffmpeg`` on PATH: a real child process, really executed."""

    def __init__(self, calls: Path, pid_file: Path, args_file: Path) -> None:
        self._calls = calls
        self._pid_file = pid_file
        self._args_file = args_file

    @property
    def call_count(self) -> int:
        """How many times the shim was executed."""
        if not self._calls.exists():
            return 0
        return len(self._calls.read_text().split())

    @property
    def pid(self) -> int:
        """PID of the last run (the shim's own, so ``exec`` keeps it)."""
        return int(self._pid_file.read_text().strip())

    @property
    def args(self) -> list[str]:
        """The argument list the last run received, argv[0] excluded."""
        return self._args_file.read_text().split()


@pytest.fixture
def fake_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[str], FakeFfmpeg]:
    """Return an installer that puts a scripted ``ffmpeg`` first on PATH.

    The shim is found by the ordinary PATH lookup, so the test exercises
    whichever spawn mechanism the plugin uses instead of a stand-in for it,
    and the child is a real process the test can ask the kernel about.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    calls = tmp_path / "ffmpeg.calls"
    pid_file = tmp_path / "ffmpeg.pid"
    args_file = tmp_path / "ffmpeg.args"
    fake = FakeFfmpeg(calls=calls, pid_file=pid_file, args_file=args_file)

    def install(body: str) -> FakeFfmpeg:
        script = bin_dir / "ffmpeg"
        script.write_text(
            "#!/bin/sh\n"
            f'echo "$$" >> "{calls}"\n'
            f'echo "$$" > "{pid_file}"\n'
            f'echo "$@" > "{args_file}"\n'
            f"{body}\n",
        )
        script.chmod(0o755)
        return fake

    return install


@pytest.fixture
def mock_metering() -> MagicMock:
    m = MagicMock()
    m.record = AsyncMock(return_value=0.001)
    return m


@pytest.fixture
def toml_file(tmp_path: Path) -> Path:
    """Write a minimal whisper.toml and return its path."""
    toml = tmp_path / "whisper.toml"
    toml.write_text("""\
backend = "openai"

[openai]
api_key_env = "TEST_WHISPER_KEY"
api_url = "https://api.openai.com/v1/audio/transcriptions"
model = "whisper-1"
timeout = 30
retries = 1

[local]
endpoint = "http://whisper:8082/inference"
language = "de"
ffmpeg_timeout = 15
request_timeout = 45

[cost]
per_minute = 0.006
currency = "USD"
""")
    return toml


# ─── Configure tests ────────────────────────────────────────────


class TestWhisperConfigure:
    def test_configure_loads_toml(
        self,
        toml_file: Path,
        mock_metering: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("TEST_WHISPER_KEY", "sk-test-123")
        with (
            patch.object(
                whisper_plugin, "__file__", str(toml_file.parent / "whisper.py")
            ),
            patch.object(whisper_plugin, "openai_sdk") as mock_sdk,
        ):
            mock_sdk.AsyncOpenAI = MagicMock(return_value=MagicMock())
            whisper_plugin.configure(metering=mock_metering)

        assert whisper_plugin._backend == "openai"
        assert whisper_plugin._model == "whisper-1"
        assert whisper_plugin._timeout == 30
        assert whisper_plugin._retries == 1
        assert whisper_plugin._local_endpoint == "http://whisper:8082/inference"
        assert whisper_plugin._local_language == "de"
        assert whisper_plugin._cost_per_minute == 0.006
        assert whisper_plugin._metering is mock_metering

    def test_openai_backend_without_model_transcribes_with_gpt_transcribe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # OpenAI removes whisper-1 and the gpt-4o transcribe models on 2027-02-26;
        # a whisper.toml that names no model must keep transcribing after that.
        toml = tmp_path / "whisper.toml"
        toml.write_text(
            'backend = "openai"\n\n[openai]\napi_key_env = "TEST_WHISPER_KEY"\n'
        )
        monkeypatch.setenv("TEST_WHISPER_KEY", "sk-test-123")
        with (
            patch.object(whisper_plugin, "__file__", str(tmp_path / "whisper.py")),
            patch.object(whisper_plugin, "openai_sdk") as mock_sdk,
        ):
            mock_sdk.AsyncOpenAI = MagicMock(return_value=MagicMock())
            whisper_plugin.configure()
        assert whisper_plugin._model == "gpt-transcribe"

    def test_configure_missing_toml_is_inert(self, tmp_path: Path) -> None:
        with patch.object(whisper_plugin, "__file__", str(tmp_path / "whisper.py")):
            whisper_plugin.configure()
        assert whisper_plugin._backend == ""
        assert whisper_plugin._client is None

    def test_configure_creates_async_openai_client(
        self,
        toml_file: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("TEST_WHISPER_KEY", "sk-test-123")
        mock_cls = MagicMock(return_value=MagicMock(name="async_client"))
        with (
            patch.object(
                whisper_plugin, "__file__", str(toml_file.parent / "whisper.py")
            ),
            patch.object(whisper_plugin, "openai_sdk") as mock_sdk,
        ):
            mock_sdk.AsyncOpenAI = mock_cls
            whisper_plugin.configure()
        mock_cls.assert_called_once()
        assert whisper_plugin._client is not None

    def test_configure_local_with_ffmpeg_present_is_configured(
        self,
        tmp_path: Path,
    ) -> None:
        toml = tmp_path / "whisper.toml"
        toml.write_text('backend = "local"\n')
        with (
            patch.object(whisper_plugin, "__file__", str(tmp_path / "whisper.py")),
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        ):
            whisper_plugin.configure()
        assert plugin_health("whisper") == {
            "name": "whisper",
            "configured": True,
            "backend": "local",
            "tools": [],
            "preprocessors": [],
        }

    def test_configure_sdk_missing_logs_warning(
        self,
        toml_file: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("TEST_WHISPER_KEY", "sk-test-123")
        with (
            patch.object(
                whisper_plugin, "__file__", str(toml_file.parent / "whisper.py")
            ),
            patch.object(whisper_plugin, "openai_sdk", None),
        ):
            whisper_plugin.configure()
        assert whisper_plugin._client is None


# ─── Backend dispatch ────────────────────────────────────────────


class TestBackendDispatch:
    @pytest.mark.asyncio
    async def test_unknown_backend_raises(self, audio_file: str) -> None:
        whisper_plugin._backend = "nonexistent"
        with pytest.raises(PluginNotConfigured, match="not configured"):
            await whisper_plugin.transcribe(audio_file, "audio/ogg")

    @pytest.mark.asyncio
    async def test_empty_backend_raises(self, audio_file: str) -> None:
        whisper_plugin._backend = ""
        with pytest.raises(PluginNotConfigured, match="not configured"):
            await whisper_plugin.transcribe(audio_file, "audio/ogg")


# ─── OpenAI backend ─────────────────────────────────────────────


class TestOpenAIBackend:
    @pytest.mark.asyncio
    async def test_successful_transcription(self, audio_file: str) -> None:
        whisper_plugin._backend = "openai"
        mock_response = MagicMock()
        mock_response.text = "Hello, how are you?"
        mock_response.duration = 3.5

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(
            return_value=mock_response,
        )
        whisper_plugin._client = mock_client

        result = await whisper_plugin.transcribe(audio_file, "audio/ogg")

        assert result == "Hello, how are you?"
        mock_client.audio.transcriptions.create.assert_called_once()
        call_kwargs = mock_client.audio.transcriptions.create.call_args[1]
        assert call_kwargs["model"] == "gpt-transcribe"
        assert call_kwargs["response_format"] == "json"

    @pytest.mark.parametrize(
        ("model", "expected_format"),
        [
            ("whisper-1", "verbose_json"),
            ("gpt-transcribe", "json"),
            ("gpt-4o-transcribe", "json"),
            ("gpt-4o-mini-transcribe", "json"),
        ],
    )
    @pytest.mark.asyncio
    async def test_only_whisper1_requests_verbose_json(
        self,
        audio_file: str,
        model: str,
        expected_format: str,
    ) -> None:
        # Every model but whisper-1 rejects verbose_json with a 400; gpt-transcribe
        # names itself "gpt-transcribe-api-ev3" in that error and accepts json|text.
        whisper_plugin._backend = "openai"
        whisper_plugin._model = model
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(
            return_value=Transcription(text="Hello"),
        )
        whisper_plugin._client = mock_client

        await whisper_plugin.transcribe(audio_file, "audio/ogg")

        call_kwargs = mock_client.audio.transcriptions.create.call_args[1]
        assert call_kwargs["model"] == model
        assert call_kwargs["response_format"] == expected_format

    @pytest.mark.asyncio
    async def test_sdk_not_installed_raises(self, audio_file: str) -> None:
        whisper_plugin._backend = "openai"
        whisper_plugin._client = None
        with patch.object(whisper_plugin, "openai_sdk", None):
            with pytest.raises(PluginNotConfigured, match="not initialized"):
                await whisper_plugin.transcribe(audio_file, "audio/ogg")

    @pytest.mark.asyncio
    async def test_client_not_configured_raises(self, audio_file: str) -> None:
        whisper_plugin._backend = "openai"
        whisper_plugin._client = None
        with pytest.raises(PluginNotConfigured, match="not initialized"):
            await whisper_plugin.transcribe(audio_file, "audio/ogg")

    @pytest.mark.asyncio
    async def test_empty_text_raises(self, audio_file: str) -> None:
        whisper_plugin._backend = "openai"
        mock_response = MagicMock()
        mock_response.text = ""
        mock_response.duration = 1.0

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(
            return_value=mock_response,
        )
        whisper_plugin._client = mock_client

        with pytest.raises(PluginEmptyOutput, match="empty transcription"):
            await whisper_plugin.transcribe(audio_file, "audio/ogg")

    @pytest.mark.asyncio
    async def test_unexpected_error_propagates(self, audio_file: str) -> None:
        """Non-SDK RuntimeError propagates — framework wrapper only catches PluginError."""
        whisper_plugin._backend = "openai"
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(
            side_effect=RuntimeError("unexpected internal error"),
        )
        whisper_plugin._client = mock_client

        with pytest.raises(RuntimeError, match="unexpected internal error"):
            await whisper_plugin.transcribe(audio_file, "audio/ogg")


# ─── Local backend ──────────────────────────────────────────────


class TestLocalBackend:
    @pytest.mark.asyncio
    async def test_successful_transcription(
        self,
        audio_file: str,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
    ) -> None:
        whisper_plugin._backend = "local"
        whisper_plugin._local_endpoint = "http://whisper:8082/inference"
        whisper_plugin._local_language = "de"

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json = MagicMock(return_value={"text": "Guten Morgen"})

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        fake = fake_ffmpeg("exit 0")
        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await whisper_plugin.transcribe(audio_file, "audio/ogg")

        assert result == "Guten Morgen"
        assert fake.call_count == 1
        assert fake.args[:6] == ["-i", audio_file, "-ar", "16000", "-ac", "1"]
        mock_client.post.assert_called_once()
        call_args = mock_client.post.call_args
        assert call_args[0][0] == "http://whisper:8082/inference"
        assert call_args[1]["data"]["language"] == "de"

    @pytest.mark.asyncio
    async def test_whisper_http_error_raises_upstream(
        self,
        audio_file: str,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
    ) -> None:
        """5xx response from local whisper is translated to PluginUpstream."""
        import httpx

        whisper_plugin._backend = "local"
        whisper_plugin._local_endpoint = "http://whisper:8082/inference"

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError(
                "Server Error",
                request=MagicMock(),
                response=MagicMock(status_code=500),
            ),
        )

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        fake_ffmpeg("exit 0")
        with patch("httpx.AsyncClient", return_value=mock_client):
            with pytest.raises(PluginUpstream, match="HTTP 500"):
                await whisper_plugin.transcribe(audio_file, "audio/ogg")

    @pytest.mark.asyncio
    async def test_empty_text_raises(
        self,
        audio_file: str,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
    ) -> None:
        whisper_plugin._backend = "local"
        whisper_plugin._local_endpoint = "http://whisper:8082/inference"

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json = MagicMock(return_value={"text": ""})

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        fake_ffmpeg("exit 0")
        with patch("httpx.AsyncClient", return_value=mock_client):
            with pytest.raises(PluginEmptyOutput, match="empty transcription"):
                await whisper_plugin.transcribe(audio_file, "audio/ogg")

    @pytest.mark.asyncio
    async def test_wav_cleanup_on_success(
        self,
        audio_file: str,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
    ) -> None:
        whisper_plugin._backend = "local"
        whisper_plugin._local_endpoint = "http://whisper:8082/inference"

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json = MagicMock(return_value={"text": "test"})

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        wav_paths: list[str] = []
        original_mkstemp = __import__("tempfile").mkstemp

        def track_mkstemp(**kwargs: object) -> tuple[int, str]:
            fd, path = original_mkstemp(**kwargs)
            wav_paths.append(path)
            return fd, path

        fake_ffmpeg("exit 0")
        with (
            patch("httpx.AsyncClient", return_value=mock_client),
            patch("tempfile.mkstemp", side_effect=track_mkstemp),
        ):
            await whisper_plugin.transcribe(audio_file, "audio/ogg")

        assert len(wav_paths) == 1
        assert not Path(wav_paths[0]).exists()

    @pytest.mark.asyncio
    async def test_wav_cleanup_on_error(
        self,
        audio_file: str,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
    ) -> None:
        import httpx

        whisper_plugin._backend = "local"
        whisper_plugin._local_endpoint = "http://whisper:8082/inference"

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError(
                "Error",
                request=MagicMock(),
                response=MagicMock(status_code=500),
            ),
        )

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        wav_paths: list[str] = []
        original_mkstemp = __import__("tempfile").mkstemp

        def track_mkstemp(**kwargs: object) -> tuple[int, str]:
            fd, path = original_mkstemp(**kwargs)
            wav_paths.append(path)
            return fd, path

        fake_ffmpeg("exit 0")
        with (
            patch("httpx.AsyncClient", return_value=mock_client),
            patch("tempfile.mkstemp", side_effect=track_mkstemp),
            patch("plugins.asyncio.sleep", new=AsyncMock()),
            pytest.raises(PluginUpstream),
        ):
            await whisper_plugin.transcribe(audio_file, "audio/ogg")

        # Framework may retry retryable errors; every attempt must clean up.
        assert wav_paths, "expected at least one temp wav"
        for path in wav_paths:
            assert not Path(path).exists(), f"{path} was not cleaned up"


# ─── Cost tracking ───────────────────────────��──────────────────


class TestWhisperCostTracking:
    @pytest.mark.asyncio
    async def test_per_minute_cost_recorded_for_whisper1(
        self,
        audio_file: str,
        mock_metering: MagicMock,
    ) -> None:
        # whisper-1 verbose_json returns a duration and no token usage →
        # per-minute billing path (cost_override).
        whisper_plugin._backend = "openai"
        whisper_plugin._model = "whisper-1"
        whisper_plugin._metering = mock_metering
        whisper_plugin._cost_per_minute = 0.006

        mock_response = MagicMock()
        mock_response.text = "Hello"
        mock_response.duration = 30.0  # 30 seconds = 0.5 min → $0.003
        mock_response.usage = None
        mock_response.segments = []

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(
            return_value=mock_response,
        )
        whisper_plugin._client = mock_client

        await whisper_plugin.transcribe(audio_file, "audio/ogg")

        mock_metering.record.assert_called_once()
        call_kwargs = mock_metering.record.call_args[1]
        assert call_kwargs["provider"] == "openai"
        assert call_kwargs["call_type"] == "transcription"
        assert abs(call_kwargs["cost_override"] - 0.003) < 0.0001

    @pytest.mark.asyncio
    async def test_token_cost_recorded_for_gpt4o_transcribe(
        self,
        audio_file: str,
        mock_metering: MagicMock,
    ) -> None:
        # gpt-4o-transcribe returns token usage and no duration → token
        # billing path (input/output per-Mtok rates, no cost_override).
        whisper_plugin._backend = "openai"
        whisper_plugin._model = "gpt-4o-transcribe"
        whisper_plugin._metering = mock_metering
        whisper_plugin._cost_input_mtok = 2.5
        whisper_plugin._cost_output_mtok = 10.0

        mock_usage = MagicMock()
        mock_usage.input_tokens = 100
        mock_usage.output_tokens = 20

        mock_response = MagicMock()
        mock_response.text = "Hello"
        mock_response.usage = mock_usage
        mock_response.duration = 0.0
        mock_response.segments = []

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(
            return_value=mock_response,
        )
        whisper_plugin._client = mock_client

        await whisper_plugin.transcribe(audio_file, "audio/ogg")

        mock_metering.record.assert_called_once()
        call_kwargs = mock_metering.record.call_args[1]
        assert call_kwargs["provider"] == "openai"
        assert call_kwargs["call_type"] == "transcription"
        assert call_kwargs["cost_rates"] == [2.5, 10.0, 0.0, 0.0]
        assert "cost_override" not in call_kwargs

    @pytest.mark.asyncio
    async def test_per_minute_cost_recorded_for_gpt_transcribe_duration_usage(
        self,
        audio_file: str,
        mock_metering: MagicMock,
    ) -> None:
        # gpt-transcribe answers json with no top-level duration and bills per
        # minute: the audio length arrives as usage {type: "duration", seconds}.
        whisper_plugin._backend = "openai"
        whisper_plugin._model = "gpt-transcribe"
        whisper_plugin._metering = mock_metering
        whisper_plugin._cost_per_minute = 0.0045

        response = Transcription.model_validate(
            {
                "text": "Hello",
                "usage": {"type": "duration", "seconds": 40},
            }
        )
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(return_value=response)
        whisper_plugin._client = mock_client

        await whisper_plugin.transcribe(audio_file, "audio/ogg")

        mock_metering.record.assert_called_once()
        call_kwargs = mock_metering.record.call_args[1]
        assert call_kwargs["model"] == "gpt-transcribe"
        assert call_kwargs["call_type"] == "transcription"
        assert call_kwargs["cost_rates"] == []
        # 40 s = 2/3 min at $0.0045/min → $0.003
        assert abs(call_kwargs["cost_override"] - 0.003) < 1e-9

    @pytest.mark.asyncio
    async def test_empty_stt_output_is_metered_when_usage_reported(
        self,
        audio_file: str,
        mock_metering: MagicMock,
    ) -> None:
        # A silent voice note is billed like any other: the provider hears
        # a minute of audio and finds no words. The row is
        # written before PluginEmptyOutput is raised, or the call is billed
        # and never metered.
        whisper_plugin._backend = "openai"
        whisper_plugin._model = "gpt-transcribe"
        whisper_plugin._metering = mock_metering
        whisper_plugin._cost_per_minute = 0.0045

        response = Transcription.model_validate(
            {
                "text": "",
                "usage": {"type": "duration", "seconds": 66},
            }
        )
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(return_value=response)
        whisper_plugin._client = mock_client

        with pytest.raises(PluginEmptyOutput, match="empty transcription"):
            await whisper_plugin.transcribe(audio_file, "audio/ogg")

        mock_metering.record.assert_called_once()
        call_kwargs = mock_metering.record.call_args[1]
        assert call_kwargs["call_type"] == "transcription"
        assert abs(call_kwargs["cost_override"] - 66 / 60 * 0.0045) < 1e-9

    @pytest.mark.asyncio
    async def test_whisper1_meters_verbose_json_duration_over_usage_seconds(
        self,
        audio_file: str,
        mock_metering: MagicMock,
    ) -> None:
        # whisper-1 verbose_json carries both the exact duration and a usage
        # object with whole seconds; the exact duration stays the metered figure.
        whisper_plugin._backend = "openai"
        whisper_plugin._model = "whisper-1"
        whisper_plugin._metering = mock_metering
        whisper_plugin._cost_per_minute = 0.006

        response = TranscriptionVerbose.model_validate(
            {
                "text": "Hello",
                "language": "english",
                "duration": 30.0,
                "usage": {"type": "duration", "seconds": 31},
            }
        )
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(return_value=response)
        whisper_plugin._client = mock_client

        await whisper_plugin.transcribe(audio_file, "audio/ogg")

        call_kwargs = mock_metering.record.call_args[1]
        assert abs(call_kwargs["cost_override"] - 0.003) < 1e-9

    @pytest.mark.parametrize("model", ["whisper-1", "gpt-4o-transcribe"])
    @pytest.mark.asyncio
    async def test_cost_bills_to_the_turns_session(
        self,
        audio_file: str,
        mock_metering: MagicMock,
        model: str,
    ) -> None:
        """A transcription row names the turn whose voice note paid for it.

        Transcription runs in a preprocessor, before the agentic loop — the
        pipeline opens the session ahead of them so the id is already
        published (``MessagePipeline._resolve_session``). Both billing paths
        write their own row, so both are asserted.
        """
        whisper_plugin._backend = "openai"
        whisper_plugin._model = model
        whisper_plugin._metering = mock_metering
        whisper_plugin._cost_per_minute = 0.006
        whisper_plugin._cost_input_mtok = 2.5
        whisper_plugin._cost_output_mtok = 10.0

        mock_usage = MagicMock()
        mock_usage.input_tokens = 100
        mock_usage.output_tokens = 20
        mock_response = MagicMock()
        mock_response.text = "Hello"
        mock_response.segments = []
        per_minute = model == "whisper-1"
        mock_response.duration = 30.0 if per_minute else 0.0
        mock_response.usage = None if per_minute else mock_usage

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(
            return_value=mock_response,
        )
        whisper_plugin._client = mock_client

        set_dispatching_session("sess-voice")
        try:
            await whisper_plugin.transcribe(audio_file, "audio/ogg")
        finally:
            set_dispatching_session("")

        assert mock_metering.record.call_args[1]["session_id"] == "sess-voice"

    @pytest.mark.asyncio
    async def test_cost_outside_a_turn_has_no_session(
        self,
        audio_file: str,
        mock_metering: MagicMock,
    ) -> None:
        """No turn, no session to bill — the row carries an empty id, not a stale one."""
        whisper_plugin._backend = "openai"
        whisper_plugin._model = "whisper-1"
        whisper_plugin._metering = mock_metering
        whisper_plugin._cost_per_minute = 0.006

        mock_response = MagicMock()
        mock_response.text = "Hello"
        mock_response.duration = 30.0
        mock_response.usage = None
        mock_response.segments = []

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(
            return_value=mock_response,
        )
        whisper_plugin._client = mock_client

        await whisper_plugin.transcribe(audio_file, "audio/ogg")

        assert mock_metering.record.call_args[1]["session_id"] == ""

    @pytest.mark.asyncio
    async def test_no_cost_for_local_backend(
        self,
        audio_file: str,
        mock_metering: MagicMock,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
    ) -> None:
        whisper_plugin._backend = "local"
        whisper_plugin._local_endpoint = "http://whisper:8082/inference"
        whisper_plugin._metering = mock_metering

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json = MagicMock(return_value={"text": "test"})

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        fake_ffmpeg("exit 0")
        with patch("httpx.AsyncClient", return_value=mock_client):
            await whisper_plugin.transcribe(audio_file, "audio/ogg")

        mock_metering.record.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_cost_on_failure(
        self,
        audio_file: str,
        mock_metering: MagicMock,
    ) -> None:
        whisper_plugin._backend = "openai"
        whisper_plugin._metering = mock_metering
        whisper_plugin._cost_per_minute = 0.006

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(
            side_effect=RuntimeError("API error"),
        )
        whisper_plugin._client = mock_client

        with pytest.raises(RuntimeError):
            await whisper_plugin.transcribe(audio_file, "audio/ogg")

        mock_metering.record.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_crash_without_metering(self, audio_file: str) -> None:
        whisper_plugin._backend = "openai"
        whisper_plugin._metering = None
        whisper_plugin._cost_per_minute = 0.006

        mock_response = MagicMock()
        mock_response.text = "Hello"
        mock_response.duration = 5.0

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(
            return_value=mock_response,
        )
        whisper_plugin._client = mock_client

        result = await whisper_plugin.transcribe(audio_file, "audio/ogg")
        assert result == "Hello"


# ─── Preprocessor ───────────────────────────────────────────────


class TestPreprocessAudio:
    @pytest.mark.asyncio
    async def test_audio_attachment_transcribed(self) -> None:
        whisper_plugin._backend = "openai"

        att = MagicMock()
        att.content_type = "audio/ogg"
        att.is_voice = True
        att.local_path = "/tmp/test.ogg"

        with patch.object(
            whisper_plugin, "transcribe", new=AsyncMock(return_value="Hello world")
        ):
            text, remaining = await whisper_plugin.preprocess_audio(
                "",
                [att],
                MagicMock(),
            )

        assert "Hello world" in text
        assert "voice message" in text
        assert remaining == []

    @pytest.mark.asyncio
    async def test_non_audio_passes_through(self) -> None:
        whisper_plugin._backend = "openai"

        att = MagicMock()
        att.content_type = "image/png"

        text, remaining = await whisper_plugin.preprocess_audio(
            "original",
            [att],
            MagicMock(),
        )

        assert text == "original"
        assert remaining == [att]

    @pytest.mark.asyncio
    async def test_an_unconfigured_plugin_refuses_audio_as_not_configured(self) -> None:
        """The loader registers an unconfigured whisper's critical ``stt``
        when no configured plugin serves the name; the refusal is what makes
        the dispatch append the fallback text instead of passing the voice
        note through untranscribed."""
        whisper_plugin._backend = ""

        att = MagicMock()
        att.content_type = "audio/ogg"
        att.is_voice = True
        att.local_path = "/tmp/test.ogg"

        with pytest.raises(PluginNotConfigured, match="not configured"):
            await whisper_plugin.preprocess_audio("original", [att], MagicMock())

    @pytest.mark.asyncio
    async def test_an_unconfigured_plugin_passes_non_audio_through(self) -> None:
        whisper_plugin._backend = ""

        att = MagicMock()
        att.content_type = "image/png"

        text, remaining = await whisper_plugin.preprocess_audio(
            "original",
            [att],
            MagicMock(),
        )

        assert text == "original"
        assert remaining == [att]

    @pytest.mark.asyncio
    async def test_transcription_failure_is_absorbed_into_its_own_envelope(
        self,
    ) -> None:
        """One backend failure costs one attachment, not the batch.

        Whatever else the message carried — another voice note already
        transcribed and billed, a photo — is still there afterwards.
        """
        whisper_plugin._backend = "openai"

        att = MagicMock()
        att.content_type = "audio/ogg"
        att.is_voice = False
        att.local_path = "/tmp/test.ogg"

        with patch.object(
            whisper_plugin,
            "transcribe",
            new=AsyncMock(side_effect=PluginUpstream("boom")),
        ):
            text, remaining = await whisper_plugin.preprocess_audio(
                "",
                [att],
                MagicMock(),
            )

        assert (
            text
            == "[audio transcription, saved: /tmp/test.ogg]: transcription unavailable"
        )
        assert remaining == []

    @pytest.mark.asyncio
    async def test_an_unconfigured_backend_propagates(self) -> None:
        """A plugin that was never set up is not this attachment's failure.

        It is the same verdict for every attachment, so it propagates and
        the dispatch layer applies the registered ``fallback_text``.
        """
        whisper_plugin._backend = "openai"

        att = MagicMock()
        att.content_type = "audio/ogg"
        att.is_voice = True
        att.local_path = "/tmp/test.ogg"

        with (
            patch.object(
                whisper_plugin,
                "transcribe",
                new=AsyncMock(
                    side_effect=PluginNotConfigured("client not initialized")
                ),
            ),
            pytest.raises(PluginNotConfigured, match="client not initialized"),
        ):
            await whisper_plugin.preprocess_audio("", [att], MagicMock())


# ─── Unreadable local file ──────────────────────────────────────


class TestUnreadableAudioFileIsAPluginError:
    """Reading the audio off disk is the plugin's failure too, not the OS's.

    The residual case: ``plugins.transcribe_audio_attachments`` absorbs
    a :class:`plugins.PluginError` into that attachment's own envelope so
    the batch goes on. A raw ``OSError`` is not one — it unwound the whole
    batch into the dispatch's ``(TimeoutError, RuntimeError, OSError)`` arm,
    which applies the message-wide fallback and so discards a transcript
    whisper.py had already made and metered.
    """

    @pytest.mark.asyncio
    async def test_a_missing_file_raises_plugin_invalid_input(
        self,
        tmp_path: Path,
    ) -> None:
        whisper_plugin._backend = "openai"
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock()
        whisper_plugin._client = mock_client

        missing = str(tmp_path / "gone.oga")
        with pytest.raises(PluginInvalidInput, match="gone.oga"):
            await whisper_plugin.transcribe(missing, "audio/ogg")

        mock_client.audio.transcriptions.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_an_unreadable_file_names_the_file_and_the_os_error(
        self,
        tmp_path: Path,
    ) -> None:
        whisper_plugin._backend = "openai"
        whisper_plugin._client = MagicMock()

        blocked = tmp_path / "locked.oga"
        blocked.write_bytes(b"OggS" + b"\x00" * 100)

        # The OSError is raised, not provoked by chmod: root ignores file
        # permissions, so a 0o000 file is readable in CI's container and the
        # test passed locally while failing there (runs 132/133). What is
        # under test is the mapping OSError -> PluginInvalidInput, and
        # patching the read states that directly in every environment.
        with patch.object(
            Path,
            "read_bytes",
            side_effect=PermissionError(13, "Permission denied", str(blocked)),
        ):
            with pytest.raises(PluginInvalidInput) as excinfo:
                await whisper_plugin.transcribe(str(blocked), "audio/ogg")

        assert "locked.oga" in str(excinfo.value)
        assert "Permission denied" in str(excinfo.value)
        assert isinstance(excinfo.value.__cause__, PermissionError)

    @pytest.mark.asyncio
    async def test_a_second_unreadable_voice_note_keeps_the_first_transcript(
        self,
        tmp_path: Path,
    ) -> None:
        """The batch-level property: one bad file costs one attachment.

        Runs the real critical-preprocessor dispatch over whisper.py's own
        registered spec, so this is the path a two-voice album takes.
        """
        whisper_plugin._backend = "openai"
        good = tmp_path / "v1.oga"
        good.write_bytes(b"OggS" + b"\x00" * 100)
        missing = tmp_path / "v2.oga"  # never written

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create = AsyncMock(
            return_value=Transcription(text="guten morgen"),
        )
        whisper_plugin._client = mock_client

        def _att(path: Path) -> Attachment:
            return Attachment(
                content_type="audio/ogg",
                local_path=str(path),
                filename=path.name,
                size=104,
                is_voice=True,
            )

        pipeline = SimpleNamespace(
            _preprocessors=list(whisper_plugin.PREPROCESSORS),
            _config=None,
        )
        text, remaining = await MessagePipeline._run_preprocessors(
            pipeline,
            "",
            [_att(good), _att(missing)],
        )

        assert text == (
            f"[voice message, saved: {good}]: guten morgen\n"
            f"[voice message, saved: {missing}]: transcription unavailable"
        )
        assert whisper_plugin.PREPROCESSORS[0].fallback_text not in text
        assert mock_client.audio.transcriptions.create.await_count == 1
        assert remaining is None


# ─── Local backend: the ffmpeg child ────────────────────


def _proc_state(pid: int) -> str | None:
    """Return the process state letter for ``pid``, or None once it is gone.

    Reads ``/proc`` (the deployment and CI are Linux) because it tells a
    reaped process (no entry) from a zombie (state ``Z``) — ``os.kill(pid, 0)``
    succeeds for both.
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return stat.rsplit(") ", 1)[1].split(" ", 1)[0]


class TestLocalFfmpegChild:
    """The daemon has one message loop, and ffmpeg is a foreign program.

    Three properties of that pairing: the loop stays free while ffmpeg runs,
    a file ffmpeg cannot decode is answered once rather than three times, and
    a timed-out child is killed and reaped instead of left holding the temp
    wav the caller is about to delete.
    """

    @staticmethod
    def _mock_whisper_server() -> AsyncMock:
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json = MagicMock(return_value={"text": "Guten Morgen"})
        client = AsyncMock()
        client.post = AsyncMock(return_value=resp)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        return client

    @pytest.mark.asyncio
    async def test_a_slow_ffmpeg_leaves_the_event_loop_free(
        self,
        audio_file: str,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
    ) -> None:
        """A ticker keeps ticking while ffmpeg works.

        Run synchronously, ffmpeg owns the only thread that serves every
        other session, timer and bridge callback for the whole conversion.
        A 0.5 s conversion against a 10 ms ticker is ~50 ticks when the loop
        is free and single digits when it is not.
        """
        whisper_plugin._backend = "local"
        whisper_plugin._local_endpoint = "http://whisper:8082/inference"
        fake_ffmpeg("sleep 0.5\nexit 0")

        ticks = 0

        async def ticker() -> None:
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        beat = asyncio.create_task(ticker())
        try:
            with patch("httpx.AsyncClient", return_value=self._mock_whisper_server()):
                result = await whisper_plugin.transcribe(audio_file, "audio/ogg")
        finally:
            beat.cancel()

        assert result == "Guten Morgen"
        assert ticks >= 25, (
            f"the loop served {ticks} of the ~50 ticks a free loop manages "
            "during a 0.5 s conversion — ffmpeg is blocking it"
        )

    @pytest.mark.asyncio
    async def test_an_undecodable_file_is_answered_once_not_three_times(
        self,
        audio_file: str,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
    ) -> None:
        """Bad input is a verdict, not a hiccup: one run, no retry.

        ``PluginUpstream`` is retryable, so a file ffmpeg cannot decode used
        to cost three conversions and two backoffs to reach the answer the
        first one already had.
        """
        whisper_plugin._backend = "local"
        whisper_plugin._local_endpoint = "http://whisper:8082/inference"
        fake = fake_ffmpeg(
            'echo "Invalid data found when processing input" >&2\nexit 1',
        )

        with pytest.raises(PluginInvalidInput) as excinfo:
            await whisper_plugin.transcribe(audio_file, "audio/ogg")

        assert fake.call_count == 1, "a deterministic failure was retried"
        assert Path(audio_file).name in str(excinfo.value)
        assert "Invalid data found" in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_a_timed_out_ffmpeg_is_killed_and_reaped(
        self,
        audio_file: str,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
    ) -> None:
        """The timeout ends the child, not just the wait for it.

        Calls the backend directly: through ``transcribe`` the retry policy
        would spawn three children and only the last one's PID is on file.
        """
        whisper_plugin._backend = "local"
        whisper_plugin._local_endpoint = "http://whisper:8082/inference"
        whisper_plugin._local_ffmpeg_timeout = 0.25
        # exec, so the shim's PID is the sleeping process the test watches.
        fake = fake_ffmpeg("exec sleep 30")

        start = time.monotonic()
        with pytest.raises(PluginTransient):
            await whisper_plugin._transcribe_local(audio_file)
        elapsed = time.monotonic() - start

        assert elapsed < 5, f"waited {elapsed:.1f}s for a 0.25 s timeout"
        deadline = time.monotonic() + 5
        while _proc_state(fake.pid) is not None and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert _proc_state(fake.pid) is None, (
            f"ffmpeg (pid {fake.pid}) is still "
            f"{_proc_state(fake.pid)!r} after the timeout"
        )

    @pytest.mark.asyncio
    async def test_ffmpeg_gets_none_of_the_daemons_secrets(
        self,
        audio_file: str,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """ffmpeg parses a file from outside: a decoder exploit must find no key in its environment."""
        secrets = {"LUCYD_PROBE", "PROBE_API_KEY", "PROBE_BOT_TOKEN"}
        for name in secrets:
            monkeypatch.setenv(name, "secret")
        names_file = tmp_path / "ffmpeg.env"
        fake_ffmpeg(
            f"awk 'BEGIN {{ for (k in ENVIRON) print k }}' > \"{names_file}\"\nexit 0"
        )

        await whisper_plugin._run_ffmpeg(audio_file, str(tmp_path / "out.wav"))

        names = set(names_file.read_text().split())
        assert "PATH" in names, "ffmpeg did not run, or ran with no environment"
        assert not names & secrets, f"ffmpeg inherited {sorted(names & secrets)}"


class TestConfigureWithoutFfmpeg:
    """Missing ffmpeg is an unusable config, like a missing API key.

    Raising out of ``configure()`` took whisper out of the plugin registry
    and out of the preprocessor list with no health record behind it, so
    ``/api/v1/plugins`` could not say whether whisper was absent or broken.
    """

    def test_configure_marks_unconfigured_and_says_why(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        toml = tmp_path / "whisper.toml"
        toml.write_text('backend = "local"\n')

        with (
            patch.object(whisper_plugin, "__file__", str(tmp_path / "whisper.py")),
            patch("shutil.which", return_value=None),
            caplog.at_level("WARNING"),
        ):
            whisper_plugin.configure()

        assert plugin_health("whisper") == {
            "name": "whisper",
            "configured": False,
            "backend": "local",
            "tools": [],
            "preprocessors": [],
        }
        warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert any("ffmpeg" in w for w in warnings), warnings


class TestOpenaiApiUrlIsJudgedAtConfigure:
    """The API key rides every transcription request: an ``[openai] api_url``
    over http:// to a host that is not loopback sends it unencrypted, and a
    value that is no http(s) URL is refused as the ``[local] endpoint`` is."""

    @staticmethod
    def _configure(
        tmp_path: Path, api_url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "whisper.toml").write_text(
            'backend = "openai"\n\n[openai]\napi_key_env = "TEST_WHISPER_KEY"\n'
            f'api_url = "{api_url}"\n'
        )
        monkeypatch.setenv("TEST_WHISPER_KEY", "sk-test-123")
        with (
            patch.object(whisper_plugin, "__file__", str(tmp_path / "whisper.py")),
            patch.object(whisper_plugin, "openai_sdk") as mock_sdk,
        ):
            mock_sdk.AsyncOpenAI = MagicMock(return_value=MagicMock())
            whisper_plugin.configure()

    @staticmethod
    def _plugin_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
        return [
            r.getMessage()
            for r in caplog.records
            if r.name == whisper_plugin.log.name and r.levelname == "WARNING"
        ]

    def test_a_cleartext_api_url_to_a_remote_host_is_warned_about(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level("WARNING"):
            self._configure(
                tmp_path, "http://stt.example/v1/audio/transcriptions", monkeypatch
            )

        warnings = self._plugin_warnings(caplog)
        assert len(warnings) == 1, warnings
        assert "to stt.example," in warnings[0]
        assert "API key" in warnings[0]
        assert "https://" in warnings[0]
        health = plugin_health("whisper")
        assert health is not None and health["configured"] is True

    @pytest.mark.parametrize(
        "api_url",
        [
            "http://localhost:8000/v1/audio/transcriptions",
            "http://127.0.0.1:8000/v1",
            "https://api.openai.com/v1/audio/transcriptions",
        ],
    )
    def test_a_loopback_or_https_api_url_logs_no_warning(
        self,
        api_url: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level("WARNING"):
            self._configure(tmp_path, api_url, monkeypatch)

        assert self._plugin_warnings(caplog) == []

    @pytest.mark.parametrize(
        "api_url", ["stt.example/v1", "ftp://stt.example/v1", "http://[::1/v1"]
    )
    def test_an_api_url_that_is_no_http_url_leaves_the_openai_backend_unconfigured(
        self,
        api_url: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level("WARNING"):
            self._configure(tmp_path, api_url, monkeypatch)

        warnings = self._plugin_warnings(caplog)
        assert len(warnings) == 1, warnings
        assert "api_url" in warnings[0]
        health = plugin_health("whisper")
        assert health is not None and health["configured"] is False


class TestLocalEndpointIsJudgedOnceAtConfigure:
    """The ``[local] endpoint`` is judged once, when the plugin is configured.

    The cleartext check ran on every transcription attempt — three warnings
    per retried call, for the shipped default ``http://whisper-server…`` as
    well — and decided "loopback" by substring, so
    ``http://localhost.evil.example`` passed for local. A value that is no
    http(s) URL at all went unnoticed until the first voice note failed on it.
    """

    _DEFAULT_LOCAL = 'backend = "local"\n'

    @staticmethod
    def _configure(tmp_path: Path, toml_text: str) -> None:
        toml = tmp_path / "whisper.toml"
        toml.write_text(toml_text)
        with patch.object(whisper_plugin, "__file__", str(tmp_path / "whisper.py")):
            whisper_plugin.configure()

    @staticmethod
    def _local_toml(endpoint_literal: str) -> str:
        return f'backend = "local"\n\n[local]\nendpoint = {endpoint_literal}\n'

    @staticmethod
    def _plugin_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
        return [
            r.getMessage()
            for r in caplog.records
            if r.name == whisper_plugin.log.name and r.levelname == "WARNING"
        ]

    def test_the_default_endpoint_is_warned_about_once_at_configure(
        self,
        tmp_path: Path,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        fake_ffmpeg("exit 0")
        with caplog.at_level("WARNING"):
            self._configure(tmp_path, self._DEFAULT_LOCAL)

        warnings = self._plugin_warnings(caplog)
        assert len(warnings) == 1, warnings
        assert "whisper-server" in warnings[0]
        assert "private network" in warnings[0]
        assert "https://" in warnings[0]
        health = plugin_health("whisper")
        assert health is not None and health["configured"] is True

    @pytest.mark.asyncio
    async def test_a_retried_transcription_logs_no_endpoint_warning(
        self,
        tmp_path: Path,
        audio_file: str,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        import httpx

        fake = fake_ffmpeg("exit 0")
        self._configure(tmp_path, self._DEFAULT_LOCAL)
        caplog.clear()

        resp = MagicMock()
        resp.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError(
                "Server Error",
                request=MagicMock(),
                response=MagicMock(status_code=500),
            ),
        )
        client = AsyncMock()
        client.post = AsyncMock(return_value=resp)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("httpx.AsyncClient", return_value=client),
            patch("plugins.asyncio.sleep", new=AsyncMock()),
            caplog.at_level("WARNING"),
            pytest.raises(PluginUpstream),
        ):
            await whisper_plugin.transcribe(audio_file, "audio/ogg")

        assert fake.call_count == 3, "expected the call and its two retries"
        assert self._plugin_warnings(caplog) == []

    @pytest.mark.parametrize(
        ("endpoint", "host"),
        [
            ("http://localhost.evil.example/inference", "localhost.evil.example"),
            ("http://127.0.0.1.evil.example/inference", "127.0.0.1.evil.example"),
            ("http://evil.example/localhost/inference", "evil.example"),
            ("http://evil.example/inference?via=::1", "evil.example"),
        ],
    )
    def test_a_host_that_only_contains_a_loopback_name_is_warned_about(
        self,
        endpoint: str,
        host: str,
        tmp_path: Path,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        fake_ffmpeg("exit 0")
        with caplog.at_level("WARNING"):
            self._configure(tmp_path, self._local_toml(f'"{endpoint}"'))

        warnings = self._plugin_warnings(caplog)
        assert len(warnings) == 1, warnings
        assert f"to {host}," in warnings[0]

    @pytest.mark.parametrize(
        "endpoint",
        [
            "http://localhost:8082/inference",
            "http://LOCALHOST:8082/inference",
            "http://127.0.0.1:8082/inference",
            "http://127.8.9.10/inference",
            "http://[::1]:8082/inference",
            "https://whisper.example/inference",
        ],
    )
    def test_a_loopback_or_https_endpoint_logs_no_warning(
        self,
        endpoint: str,
        tmp_path: Path,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        fake_ffmpeg("exit 0")
        with caplog.at_level("WARNING"):
            self._configure(tmp_path, self._local_toml(f'"{endpoint}"'))

        assert self._plugin_warnings(caplog) == []
        health = plugin_health("whisper")
        assert health is not None and health["configured"] is True

    @pytest.mark.parametrize(
        ("endpoint_literal", "value"),
        [
            ("8082", 8082),
            ('"http://[::1:8082/inference"', "http://[::1:8082/inference"),
            ('"whisper-server:8082/inference"', "whisper-server:8082/inference"),
            ('"ftp://whisper-server/inference"', "ftp://whisper-server/inference"),
            ('""', ""),
        ],
    )
    def test_an_unusable_endpoint_marks_the_local_backend_unconfigured(
        self,
        endpoint_literal: str,
        value: object,
        tmp_path: Path,
        fake_ffmpeg: Callable[[str], FakeFfmpeg],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        fake_ffmpeg("exit 0")
        with caplog.at_level("WARNING"):
            self._configure(tmp_path, self._local_toml(endpoint_literal))

        assert plugin_health("whisper") == {
            "name": "whisper",
            "configured": False,
            "backend": "local",
            "tools": [],
            "preprocessors": [],
        }
        warnings = self._plugin_warnings(caplog)
        assert len(warnings) == 1, warnings
        assert "[local] endpoint" in warnings[0]
        assert repr(value) in warnings[0]

    @pytest.mark.parametrize(
        "endpoint_literal",
        [
            '"http://whisper-server:8082/inference"',
            '"http://localhost.evil.example/inference"',
            '"http://[::1:8082/inference"',
            "8082",
        ],
    )
    def test_the_openai_backend_never_judges_the_local_endpoint(
        self,
        endpoint_literal: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setenv("TEST_WHISPER_KEY", "sk-test-123")
        toml_text = (
            'backend = "openai"\n\n[openai]\napi_key_env = "TEST_WHISPER_KEY"\n\n'
            f"[local]\nendpoint = {endpoint_literal}\n"
        )
        with (
            patch.object(whisper_plugin, "openai_sdk") as mock_sdk,
            caplog.at_level("WARNING"),
        ):
            mock_sdk.AsyncOpenAI = MagicMock(return_value=MagicMock())
            self._configure(tmp_path, toml_text)

        assert self._plugin_warnings(caplog) == []
        assert plugin_health("whisper") == {
            "name": "whisper",
            "configured": True,
            "backend": "openai",
            "tools": [],
            "preprocessors": [],
        }
