"""Tests for elevenlabs.py — ElevenLabs TTS plugin."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import logging
import re
import sys
import types
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from elevenlabs.client import AsyncElevenLabs
from elevenlabs.core.api_error import ApiError
from elevenlabs.errors import UnprocessableEntityError

import metrics
from plugins import (
    AUDIO_TAGS,
    PluginAuth,
    PluginError,
    PluginInvalidInput,
    PluginNotConfigured,
    PluginQuota,
    PluginTransient,
    PluginUpstream,
    plugin_health,
    strip_audio_tags,
)
from tools import set_dispatching_session, set_dispatching_talker, voicing_reply

# ─── Import the plugin as a module ──────────────────────────────

_root = Path(__file__).parent.parent
_plugin_path = _root / "plugins.d" / "elevenlabs.py"
if "elevenlabs_plugin" not in sys.modules and _plugin_path.exists():
    _spec = importlib.util.spec_from_file_location("elevenlabs_plugin", _plugin_path)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["elevenlabs_plugin"] = _mod
    _spec.loader.exec_module(_mod)

import elevenlabs_plugin  # noqa: E402


# ─── The SDK's raw convert ──────────────────────────────────────


def _raw_convert(
    convert: Callable[..., AsyncIterator[bytes]],
    headers: Mapping[str, str] | None = None,
) -> Callable[..., contextlib.AbstractAsyncContextManager[types.SimpleNamespace]]:
    """A stand-in for the SDK's ``text_to_speech.with_raw_response.convert``
    around a stub of its streaming ``convert``: the response carries *headers*
    (none by default) and the stub's chunks as its ``data``, so whatever the
    stub raises comes while the audio is read."""

    @contextlib.asynccontextmanager
    async def _response(**kwargs: object) -> AsyncIterator[types.SimpleNamespace]:
        yield types.SimpleNamespace(headers=dict(headers or {}), data=convert(**kwargs))

    return _response


# ─── Fixtures ───────────────────────────────────────────────────


# The tts result on a user turn, byte for byte — five bytes of audio, with
# and without a configured silent token; ``{path}`` is the file's own path.
# The wording says what the framework does with the file and what a
# send_message would add, because a model told only that "nothing has gone out
# yet" tends to send the note itself. Each wording is measured on replays
# before it ships; it may not drift silently.
_USER_RESULT_WITH_TOKEN = (
    "Voice file written to {path} (5 bytes). The framework sends it with your final "
    "reply when this turn ends; you do not send it yourself — passing it to "
    "send_message adds a call and sends nothing new. If that voice note is the whole answer, "
    "then after any quiet bookkeeping (memory, logging) end the turn by replying with "
    "the single token NO_REPLY and nothing else — the framework drops that whole "
    "message, so it never reaches the user. Any other closing text goes to the user verbatim under the voice, so a status line "
    "('turn complete', 'awaiting a reply'), a goodnight, a sign-off, or any "
    "restatement all land on the user's screen as junk beneath the audio — write none of "
    "them. Put text alongside voice ONLY when it carries distinct content the user will scroll "
    "back to: a list, a link, a number, a file, code — your final text reply is that "
    "message, under the voice note; no tool sends it (run_script and exec only print "
    "back to you), and it must not carry NO_REPLY, which would drop it. A closing "
    "remark is never that; a tl;dr line closing such a text is part of it."
)
_USER_RESULT_WITHOUT_TOKEN = (
    "Voice file written to {path} (5 bytes). The framework sends it with your final "
    "reply when this turn ends; you do not send it yourself — passing it to "
    "send_message adds a call and sends nothing new. If that voice note is the whole answer, "
    "then after any quiet bookkeeping (memory, logging) end the turn by writing nothing "
    "further. Any other closing text goes to the user verbatim under the voice, so a status line "
    "('turn complete', 'awaiting a reply'), a goodnight, a sign-off, or any "
    "restatement all land on the user's screen as junk beneath the audio — write none of "
    "them. Put text alongside voice ONLY when it carries distinct content the user will scroll "
    "back to: a list, a link, a number, a file, code. A closing remark is never that; "
    "a tl;dr line closing such a text is part of it."
)
# A result that says the audio already went out: "sent", "delivered".
_DELIVERY_CLAIM = re.compile(r"\b(sent|delivered)\b", re.IGNORECASE)


@pytest.fixture
def user_turn() -> Iterator[None]:
    """A call dispatched by a user turn — the one whose reply is delivered."""
    set_dispatching_talker("user")
    yield
    set_dispatching_talker("")


@pytest.fixture(autouse=True)
def _reset_globals():
    """Reset plugin globals between tests."""
    elevenlabs_plugin._client = None
    elevenlabs_plugin._api_url = ""
    elevenlabs_plugin._default_voice_id = ""
    elevenlabs_plugin._default_model_id = ""
    elevenlabs_plugin._timeout = 60
    elevenlabs_plugin._voice_speed = 1.0
    elevenlabs_plugin._voice_stability = 0.5
    elevenlabs_plugin._voice_similarity_boost = 0.75
    elevenlabs_plugin._output_dir = ""
    elevenlabs_plugin._cost_per_1k_credits = 0.0
    elevenlabs_plugin._credits_per_char = {}
    elevenlabs_plugin._cost_currency = "USD"
    elevenlabs_plugin._silent_token = ""
    elevenlabs_plugin._metering = None
    elevenlabs_plugin._converter = None
    elevenlabs_plugin._max_words = 0
    elevenlabs_plugin._max_request_chars = 5000
    elevenlabs_plugin._max_reading_chars = 0
    elevenlabs_plugin._sent_back_sessions.clear()
    set_dispatching_talker("")
    yield
    set_dispatching_talker("")


@pytest.fixture
def mock_config(tmp_path: Path) -> MagicMock:
    cfg = MagicMock()
    cfg.http_download_dir = str(tmp_path)
    cfg.silent_token = "NO_REPLY"
    return cfg


@pytest.fixture
def mock_metering() -> MagicMock:
    m = MagicMock()
    m.record = AsyncMock(return_value=0.01)
    return m


@pytest.fixture
def toml_file(tmp_path: Path) -> Path:
    """Write a minimal elevenlabs.toml and return its path."""
    toml = tmp_path / "elevenlabs.toml"
    toml.write_text("""\
api_key_env = "TEST_ELEVENLABS_KEY"
api_url = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
default_voice_id = "voice-abc"
default_model_id = "eleven_v3"
timeout = 30

[voice]
speed = 1.2
stability = 0.8
similarity_boost = 0.9

[cost]
per_1k_credits = 0.16794
currency = "USD"

[cost.credits_per_char]
eleven_v3 = 0.44
""")
    return toml


# ─── Configure tests ────────────────────────────────────────────


class TestElevenlabsConfigure:
    def test_configure_loads_toml(
        self,
        toml_file: Path,
        mock_config: MagicMock,
        mock_metering: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("TEST_ELEVENLABS_KEY", "sk-test-123")
        with patch.object(
            elevenlabs_plugin, "__file__", str(toml_file.parent / "elevenlabs.py")
        ):
            with patch.object(elevenlabs_plugin, "AsyncElevenLabs") as mock_sdk:
                mock_sdk.return_value = MagicMock()
                elevenlabs_plugin.configure(
                    config=mock_config,
                    metering=mock_metering,
                )
        assert elevenlabs_plugin._default_voice_id == "voice-abc"
        assert elevenlabs_plugin._default_model_id == "eleven_v3"
        assert elevenlabs_plugin._timeout == 30
        assert elevenlabs_plugin._voice_speed == 1.2
        assert elevenlabs_plugin._voice_stability == 0.8
        assert elevenlabs_plugin._voice_similarity_boost == 0.9
        assert elevenlabs_plugin._cost_per_1k_credits == 0.16794
        assert elevenlabs_plugin._credits_per_char == {"eleven_v3": 0.44}
        assert elevenlabs_plugin._cost_currency == "USD"
        assert elevenlabs_plugin._metering is mock_metering

    def test_configure_missing_toml_is_inert(
        self,
        tmp_path: Path,
        mock_config: MagicMock,
    ) -> None:
        # Point __file__ to a dir without elevenlabs.toml
        with patch.object(
            elevenlabs_plugin, "__file__", str(tmp_path / "elevenlabs.py")
        ):
            elevenlabs_plugin.configure(config=mock_config)
        assert elevenlabs_plugin._client is None

    def test_configure_creates_sdk_client(
        self,
        toml_file: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("TEST_ELEVENLABS_KEY", "sk-test-123")
        mock_sdk_cls = MagicMock()
        mock_sdk_cls.return_value = MagicMock(name="sdk_client")
        with (
            patch.object(
                elevenlabs_plugin, "__file__", str(toml_file.parent / "elevenlabs.py")
            ),
            patch.object(elevenlabs_plugin, "AsyncElevenLabs", mock_sdk_cls),
        ):
            elevenlabs_plugin.configure(config=mock_config)
        mock_sdk_cls.assert_called_once()
        assert elevenlabs_plugin._client is not None

    def test_configure_sdk_missing_logs_warning(
        self,
        toml_file: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("TEST_ELEVENLABS_KEY", "sk-test-123")
        with (
            patch.object(
                elevenlabs_plugin, "__file__", str(toml_file.parent / "elevenlabs.py")
            ),
            patch.object(elevenlabs_plugin, "AsyncElevenLabs", None),
        ):
            elevenlabs_plugin.configure(config=mock_config)
        assert elevenlabs_plugin._client is None

    def test_configure_stores_metering_and_converter(
        self,
        toml_file: Path,
        mock_config: MagicMock,
        mock_metering: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("TEST_ELEVENLABS_KEY", "sk-test-123")
        converter = MagicMock()
        with (
            patch.object(
                elevenlabs_plugin, "__file__", str(toml_file.parent / "elevenlabs.py")
            ),
            patch.object(elevenlabs_plugin, "AsyncElevenLabs", MagicMock()),
        ):
            elevenlabs_plugin.configure(
                config=mock_config,
                metering=mock_metering,
                converter=converter,
            )
        assert elevenlabs_plugin._metering is mock_metering
        assert elevenlabs_plugin._converter is converter

    def test_configure_reads_silent_token(
        self,
        toml_file: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mock_config.silent_token = "HUSH"
        monkeypatch.setenv("TEST_ELEVENLABS_KEY", "sk-test-123")
        with (
            patch.object(
                elevenlabs_plugin, "__file__", str(toml_file.parent / "elevenlabs.py")
            ),
            patch.object(elevenlabs_plugin, "AsyncElevenLabs", MagicMock()),
        ):
            elevenlabs_plugin.configure(config=mock_config)
        assert elevenlabs_plugin._silent_token == "HUSH"

    def test_configure_without_silent_tokens(
        self,
        toml_file: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mock_config.silent_token = ""
        monkeypatch.setenv("TEST_ELEVENLABS_KEY", "sk-test-123")
        with (
            patch.object(
                elevenlabs_plugin, "__file__", str(toml_file.parent / "elevenlabs.py")
            ),
            patch.object(elevenlabs_plugin, "AsyncElevenLabs", MagicMock()),
        ):
            elevenlabs_plugin.configure(config=mock_config)
        assert elevenlabs_plugin._silent_token == ""


# ─── TOML value types ───────────────────────────────────────────


# A complete elevenlabs.toml as a deployment writes it (max_concurrent a
# Creator plan's 5), with api_key_env pointed at this suite's variable. The
# type checks are a no-op for a valid config, and this is the file that says so.
_FULL_TOML = """\
api_key_env = "TEST_ELEVENLABS_KEY"
api_url = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
default_voice_id = "AbCdEfGhIjKlMnOpQrSt"
default_model_id = "eleven_v3"
timeout = 60
max_words = 180
max_concurrent = 5
max_reading_chars = 15000

[voice]
speed = 1.1
stability = 0.5
similarity_boost = 0.85

[cost]
per_1k_credits = 0.16794
currency = "USD"

[cost.credits_per_char]
eleven_v3 = 0.44
"""


def _configure_with(
    body: str,
    tmp_path: Path,
    mock_config: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Run configure() against a TOML of our making; return its path."""
    monkeypatch.setenv("TEST_ELEVENLABS_KEY", "sk-test-123")
    toml_file = tmp_path / "elevenlabs.toml"
    toml_file.write_text(body)
    with (
        patch.object(elevenlabs_plugin, "__file__", str(tmp_path / "elevenlabs.py")),
        patch.object(elevenlabs_plugin, "AsyncElevenLabs", MagicMock()),
    ):
        elevenlabs_plugin.configure(config=mock_config)
    return toml_file


class TestElevenlabsConfigTypes:
    """A value of the wrong TOML type is an operator's typo. It is named at
    startup, rather than raising a TypeError after the audio is generated,
    written and paid for — which reached the agent as "Invalid arguments for
    'tts'", blaming the model for the typo."""

    def test_a_string_where_a_number_belongs_leaves_the_plugin_inactive(
        self,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING):
            toml_file = _configure_with(
                'api_key_env = "TEST_ELEVENLABS_KEY"\n'
                'default_voice_id = "voice-abc"\n'
                "\n[cost]\n"
                'per_1k_credits = "0.2"\n',
                tmp_path,
                mock_config,
                monkeypatch,
            )

        assert elevenlabs_plugin._client is None
        assert plugin_health("elevenlabs") == {
            "name": "elevenlabs",
            "configured": False,
            "backend": "",
            "tools": [],
            "preprocessors": [],
        }
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert len(warnings) == 1
        assert "cost.per_1k_credits" in warnings[0]
        assert str(toml_file) in warnings[0]
        assert "expected a number" in warnings[0]
        assert "'0.2'" in warnings[0]

    def test_the_warning_names_every_key_that_is_wrong(
        self,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING):
            _configure_with(
                'api_key_env = "TEST_ELEVENLABS_KEY"\n'
                'timeout = "60"\n'
                "default_voice_id = 12345\n"
                "\n[voice]\n"
                'speed = "fast"\n',
                tmp_path,
                mock_config,
                monkeypatch,
            )

        warnings = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert len(warnings) == 1
        for key, expected in (
            ("timeout", "expected a number"),
            ("default_voice_id", "expected a string"),
            ("voice.speed", "expected a number"),
        ):
            assert key in warnings[0]
            assert expected in warnings[0]

    def test_a_key_that_should_be_a_table_is_named_without_its_children(
        self,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING):
            _configure_with(
                'api_key_env = "TEST_ELEVENLABS_KEY"\nvoice = "AbCdEfGhIjKlMnOpQrSt"\n',
                tmp_path,
                mock_config,
                monkeypatch,
            )

        warnings = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert len(warnings) == 1
        assert "voice = " in warnings[0]
        assert "expected a table" in warnings[0]
        assert "voice.speed" not in warnings[0]

    def test_a_complete_config_passes_every_check(
        self,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING):
            _configure_with(_FULL_TOML, tmp_path, mock_config, monkeypatch)

        assert [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ] == []
        assert plugin_health("elevenlabs") == {
            "name": "elevenlabs",
            "configured": True,
            "backend": "elevenlabs",
            "tools": [],
            "preprocessors": [],
        }
        assert elevenlabs_plugin._timeout == 60
        assert elevenlabs_plugin._max_words == 180
        assert elevenlabs_plugin._default_voice_id == "AbCdEfGhIjKlMnOpQrSt"
        assert elevenlabs_plugin._default_model_id == "eleven_v3"
        assert elevenlabs_plugin._voice_speed == 1.1
        assert elevenlabs_plugin._voice_stability == 0.5
        assert elevenlabs_plugin._voice_similarity_boost == 0.85
        assert elevenlabs_plugin._max_reading_chars == 15000
        assert elevenlabs_plugin._cost_per_1k_credits == 0.16794
        assert elevenlabs_plugin._credits_per_char == {"eleven_v3": 0.44}
        assert elevenlabs_plugin._cost_currency == "USD"

    def test_a_missing_key_is_not_an_error(
        self,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Every key is optional; the plugin's own default stands in."""
        with caplog.at_level(logging.WARNING):
            _configure_with(
                'api_key_env = "TEST_ELEVENLABS_KEY"\n',
                tmp_path,
                mock_config,
                monkeypatch,
            )

        assert [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ] == []
        assert elevenlabs_plugin._default_model_id == "eleven_v3"
        assert elevenlabs_plugin._timeout == 60
        assert elevenlabs_plugin._max_words == 0


# ─── api_url → SDK base URL ─────────────────────────────────────


# The api_url of _FULL_TOML: the production endpoint.
_PRODUCTION_API_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"


class TestElevenlabsApiUrl:
    """api_url names the server; the SDK appends /v1/text-to-speech/<voice_id>
    itself, so the base URL it gets is the part before the /v1 segment, and
    only the production host itself leaves the SDK on its own endpoint."""

    @staticmethod
    def _configure(
        api_url: str,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> tuple[MagicMock, list[httpx.Request]]:
        """configure() over the complete TOML with ``api_url`` in place of its own.

        Returns the SDK class as configure() called it — the real one, over a
        transport that records every request and answers with audio — and the
        recorded requests.
        """
        production_line = f'api_url = "{_PRODUCTION_API_URL}"'
        assert production_line in _FULL_TOML
        requests: list[httpx.Request] = []

        def _answer(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, content=b"audio")

        sdk = MagicMock(
            side_effect=lambda **kwargs: AsyncElevenLabs(
                **kwargs,
                httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(_answer)),
            )
        )
        monkeypatch.setenv("TEST_ELEVENLABS_KEY", "sk-test-123")
        (tmp_path / "elevenlabs.toml").write_text(
            _FULL_TOML.replace(production_line, f'api_url = "{api_url}"')
        )
        with (
            patch.object(
                elevenlabs_plugin, "__file__", str(tmp_path / "elevenlabs.py")
            ),
            patch.object(elevenlabs_plugin, "AsyncElevenLabs", sdk),
        ):
            elevenlabs_plugin.configure(config=mock_config)
        return sdk, requests

    @pytest.mark.asyncio
    async def test_the_production_api_url_leaves_the_sdk_on_its_production_endpoint(
        self,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sdk, requests = self._configure(
            _PRODUCTION_API_URL, tmp_path, mock_config, monkeypatch
        )

        assert "base_url" not in sdk.call_args.kwargs
        await elevenlabs_plugin.tool_tts(text="Hello")
        assert [str(r.url.copy_with(query=None)) for r in requests] == [
            "https://api.elevenlabs.io/v1/text-to-speech/AbCdEfGhIjKlMnOpQrSt"
        ]

    @pytest.mark.parametrize(
        "api_url",
        [
            "",
            "https://api.elevenlabs.io",
            "https://API.ElevenLabs.io/v1/",
        ],
    )
    def test_the_production_host_gets_no_base_url(
        self,
        api_url: str,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sdk, _ = self._configure(api_url, tmp_path, mock_config, monkeypatch)

        assert "base_url" not in sdk.call_args.kwargs

    @pytest.mark.parametrize(
        ("api_url", "base_url"),
        [
            ("https://proxy.example/v1", "https://proxy.example"),
            (
                "https://proxy.example/v1/text-to-speech/{voice_id}",
                "https://proxy.example",
            ),
            ("https://proxy.example/prefix/v1/", "https://proxy.example/prefix"),
            ("https://proxy.example", "https://proxy.example"),
            ("https://proxy.example/", "https://proxy.example"),
            ("https://proxy.example/v10/", "https://proxy.example/v10"),
            ("https://proxy.example/v1beta", "https://proxy.example/v1beta"),
            (
                "https://api.elevenlabs.io.evil.example/v1",
                "https://api.elevenlabs.io.evil.example",
            ),
        ],
    )
    def test_any_other_host_is_the_base_url_up_to_the_v1_segment(
        self,
        api_url: str,
        base_url: str,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sdk, _ = self._configure(api_url, tmp_path, mock_config, monkeypatch)

        assert sdk.call_args.kwargs["base_url"] == base_url

    def test_a_cleartext_api_url_to_a_remote_host_is_warned_about(
        self,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The API key rides every request: over http:// to a host that is
        not loopback it crosses the network unencrypted."""
        with caplog.at_level("WARNING"):
            sdk, _ = self._configure(
                "http://proxy.example/v1", tmp_path, mock_config, monkeypatch
            )

        warnings = [
            r.getMessage()
            for r in caplog.records
            if r.name == elevenlabs_plugin.log.name and r.levelname == "WARNING"
        ]
        assert len(warnings) == 1, warnings
        assert "to proxy.example," in warnings[0]
        assert "API key" in warnings[0]
        assert "https://" in warnings[0]
        assert sdk.call_args.kwargs["base_url"] == "http://proxy.example"

    @pytest.mark.parametrize(
        "api_url",
        [
            "http://localhost:8080/v1",
            "http://127.0.0.1:8080/v1",
            "http://[::1]:8080/v1",
            "https://proxy.example/v1",
            _PRODUCTION_API_URL,
        ],
    )
    def test_a_loopback_or_https_api_url_logs_no_warning(
        self,
        api_url: str,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level("WARNING"):
            self._configure(api_url, tmp_path, mock_config, monkeypatch)

        assert [
            r.getMessage()
            for r in caplog.records
            if r.name == elevenlabs_plugin.log.name and r.levelname == "WARNING"
        ] == []

    @pytest.mark.asyncio
    async def test_a_proxy_url_ending_in_v1_is_requested_with_one_v1(
        self,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _, requests = self._configure(
            "https://proxy.example/v1", tmp_path, mock_config, monkeypatch
        )

        await elevenlabs_plugin.tool_tts(text="Hello")
        assert [str(r.url.copy_with(query=None)) for r in requests] == [
            "https://proxy.example/v1/text-to-speech/AbCdEfGhIjKlMnOpQrSt"
        ]

    @pytest.mark.asyncio
    async def test_a_lookalike_of_the_production_host_is_the_host_requested(
        self,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _, requests = self._configure(
            "https://api.elevenlabs.io.evil.example/v1/text-to-speech/{voice_id}",
            tmp_path,
            mock_config,
            monkeypatch,
        )

        await elevenlabs_plugin.tool_tts(text="Hello")
        assert [r.url.host for r in requests] == ["api.elevenlabs.io.evil.example"]

    @pytest.mark.parametrize(
        "api_url",
        [
            "proxy.example/v1",
            "ftp://proxy.example/v1",
            "https:///v1",
            "https://[::1/v1",
        ],
    )
    def test_an_api_url_that_is_no_http_url_leaves_the_plugin_inactive(
        self,
        api_url: str,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A typo in api_url is named at startup; it never falls back to the
        production host, which would send the key where the operator did not
        point it."""
        with caplog.at_level(logging.WARNING):
            sdk, _ = self._configure(api_url, tmp_path, mock_config, monkeypatch)

        sdk.assert_not_called()
        assert elevenlabs_plugin._client is None
        assert plugin_health("elevenlabs") == {
            "name": "elevenlabs",
            "configured": False,
            "backend": "",
            "tools": [],
            "preprocessors": [],
        }
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert len(warnings) == 1
        assert f"api_url = {api_url!r}" in warnings[0]
        assert str(tmp_path / "elevenlabs.toml") in warnings[0]


# ─── Tool function tests ────────────────────────────────────────


class TestToolTts:
    @pytest.mark.asyncio
    async def test_successful_generation(self, tmp_path: Path) -> None:
        audio_data = b"fake-mp3-audio-bytes"
        mock_client = MagicMock()

        async def _fake_convert(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            yield audio_data

        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(
            _fake_convert
        )
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "voice-1"
        elevenlabs_plugin._default_model_id = "eleven_v3"
        elevenlabs_plugin._output_dir = str(tmp_path)

        result = await elevenlabs_plugin.tool_tts(text="Hello world")

        assert "attachments" in result
        assert len(result["attachments"]) == 1
        output_path = Path(result["attachments"][0])
        assert output_path.exists()
        assert output_path.read_bytes() == audio_data
        assert "20 bytes" in result["text"]

    @pytest.mark.asyncio
    async def test_result_names_the_silent_token(
        self,
        tmp_path: Path,
        user_turn: None,
    ) -> None:
        """The tool result must tell the agent the token that suppresses a closing text.

        Without it the model improvises a sign-off, which the bridge delivers as
        a caption under the voice note.
        """

        async def _gen(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            yield b"audio"

        mock_client = MagicMock()
        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(_gen)
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "v1"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._silent_token = "NO_REPLY"

        result = await elevenlabs_plugin.tool_tts(text="Hi")
        assert "NO_REPLY" in result["text"]

    @pytest.mark.asyncio
    async def test_result_keeps_distinct_content_off_the_token(
        self,
        tmp_path: Path,
        user_turn: None,
    ) -> None:
        """The distinct-content carve-out must warn against appending the token.

        pipeline._is_silent drops the WHOLE message when it ends with a silent
        token, and a model often writes text in front of the token. Naming the
        token without this clause turns the carve-out (a list, a
        link, a number) into silent content loss.
        """

        async def _gen(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            yield b"audio"

        mock_client = MagicMock()
        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(_gen)
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "v1"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._silent_token = "NO_REPLY"

        text = (await elevenlabs_plugin.tool_tts(text="Hi"))["text"]
        carve_out = text.split("Put text alongside voice")[1]
        assert "must not carry NO_REPLY" in carve_out
        assert "drops that whole message" in text

    @pytest.mark.asyncio
    async def test_result_names_the_reply_as_the_carrier_of_that_text(
        self,
        tmp_path: Path,
        user_turn: None,
    ) -> None:
        """The carve-out must say the final text reply IS the message, sent by no tool.

        Naming the text without naming its carrier sends the model looking for
        a send tool: it calls `send_file` and then print-only `run_script`
        before writing the text as its reply anyway.
        """

        async def _gen(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            yield b"audio"

        mock_client = MagicMock()
        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(_gen)
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "v1"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._silent_token = "NO_REPLY"

        carve_out = (await elevenlabs_plugin.tool_tts(text="Hi"))["text"].split(
            "Put text alongside voice"
        )[1]
        assert "your final text reply is that message" in carve_out
        assert "no tool sends it" in carve_out

    @pytest.mark.asyncio
    async def test_result_omits_token_when_unconfigured(
        self,
        tmp_path: Path,
        user_turn: None,
    ) -> None:
        """No silent token configured → no instruction naming one, and no carrier clause."""

        async def _gen(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            yield b"audio"

        mock_client = MagicMock()
        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(_gen)
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "v1"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._silent_token = ""

        result = await elevenlabs_plugin.tool_tts(text="Hi")
        assert "single token" not in result["text"]
        assert "writing nothing further" in result["text"]
        carve_out = result["text"].split("Put text alongside voice")[1]
        assert carve_out.endswith(
            "code. A closing remark is never that; a tl;dr line closing such a text "
            "is part of it."
        )

    @pytest.mark.asyncio
    async def test_user_turn_result_is_the_shipped_text_byte_for_byte(
        self,
        tmp_path: Path,
        user_turn: None,
    ) -> None:
        """The user-turn wording is pinned: each wording is measured on replays
        before it ships, so it may not drift silently.
        """
        for token, expected in (
            ("NO_REPLY", _USER_RESULT_WITH_TOKEN),
            ("", _USER_RESULT_WITHOUT_TOKEN),
        ):

            async def _gen(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
                yield b"audio"

            mock_client = MagicMock()
            mock_client.text_to_speech.with_raw_response.convert = _raw_convert(_gen)
            elevenlabs_plugin._client = mock_client
            elevenlabs_plugin._default_voice_id = "v1"
            elevenlabs_plugin._output_dir = str(tmp_path)
            elevenlabs_plugin._silent_token = token

            result = await elevenlabs_plugin.tool_tts(text="Hi")
            assert result["text"] == expected.replace(
                "{path}", result["attachments"][0]
            )

    @pytest.mark.asyncio
    async def test_user_turn_result_neither_claims_delivery_nor_makes_the_silent_close_the_only_option(
        self,
        tmp_path: Path,
        user_turn: None,
    ) -> None:
        """On a user turn the note goes out with the final reply; an older text
        said it was already delivered and told the agent to stop. send_message is
        named only to say the agent does not send the note itself: a note sent
        that way goes out after the work, which reaches the user no sooner than
        the reply, and its empty-text recipe is the agent turn's alone."""
        self._stub_tts(tmp_path)

        result = await elevenlabs_plugin.tool_tts(text="Hi")

        text = str(result["text"])
        assert not _DELIVERY_CLAIM.search(text)
        assert (
            "The framework sends it with your final reply when this turn ends" in text
        )
        assert "you do not send it yourself" in text
        assert "nothing has gone out yet" not in text
        assert "single token NO_REPLY" in text
        assert "send_message(" not in text

    @staticmethod
    def _stub_tts(tmp_path: Path) -> None:
        """Wire the plugin to a stub that returns one chunk of audio."""

        async def _gen(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            yield b"audio"

        mock_client = MagicMock()
        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(_gen)
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "v1"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._silent_token = "NO_REPLY"

    @pytest.mark.asyncio
    async def test_agent_turn_result_claims_no_delivery_and_names_the_carrier(
        self,
        tmp_path: Path,
    ) -> None:
        """An agent turn is silent but offered send_message, so it has a way out.

        _deliver_reply forces a silent reply for the agent talker, so the audio
        goes nowhere unless send_message carries it. Telling the agent it was
        "delivered" is the -006 failure class.
        """
        self._stub_tts(tmp_path)

        set_dispatching_talker("agent")
        try:
            result = await elevenlabs_plugin.tool_tts(text="Hi")
        finally:
            set_dispatching_talker("")

        text = str(result["text"])
        path = str(result["attachments"][0])
        assert "delivered" not in text.lower()
        assert path in text
        assert f'send_message(text="", attachments=["{path}"])' in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("talker", ["system", "operator", ""])
    async def test_a_turn_with_no_carrier_says_the_audio_cannot_be_sent(
        self,
        tmp_path: Path,
        talker: str,
    ) -> None:
        """Only an agent turn is offered send_message; the rest have no carrier.

        A system turn replies silently, an operator turn answers the agentctl
        console (which renders no attachment) and a call outside a turn has no
        reply at all. Naming send_message as the carrier there would point the
        agent at a tool this turn does not offer, and the loop refuses a tool it
        did not offer.
        """
        self._stub_tts(tmp_path)

        set_dispatching_talker(talker)
        try:
            result = await elevenlabs_plugin.tool_tts(text="Hi")
        finally:
            set_dispatching_talker("")

        text = str(result["text"])
        path = str(result["attachments"][0])
        assert "delivered" not in text.lower()
        assert path in text
        assert f'send_message(text="", attachments=["{path}"])' not in text
        assert "agent and user turns only" in text

    def test_send_message_is_offered_where_this_plugin_says_it_is(self) -> None:
        """The plugin's carrier claim is send_message's own talker gate.

        The tool description and the agent-turn result tell the agent that on
        an agent turn the file reaches the user only through send_message. That is only true while
        send_message is gated to exactly the talker the plugin names; widening
        or moving that gate without the texts is how a text starts lying.
        """
        from tools.send_message import TOOLS as SEND_MESSAGE_TOOLS

        spec = next(t for t in SEND_MESSAGE_TOOLS if t.name == "send_message")
        assert spec.talkers == elevenlabs_plugin._CARRIER_TALKERS

    @pytest.mark.asyncio
    async def test_sdk_not_installed_raises(self) -> None:
        elevenlabs_plugin._client = None
        with patch.object(elevenlabs_plugin, "AsyncElevenLabs", None):
            with pytest.raises(PluginNotConfigured, match="not configured"):
                await elevenlabs_plugin.tool_tts(text="Hello")

    @pytest.mark.asyncio
    async def test_not_configured_raises(self) -> None:
        elevenlabs_plugin._client = None
        with patch.object(elevenlabs_plugin, "AsyncElevenLabs", MagicMock()):
            with pytest.raises(PluginNotConfigured, match="not configured"):
                await elevenlabs_plugin.tool_tts(text="Hello")

    @pytest.mark.asyncio
    async def test_missing_voice_id_raises(self) -> None:
        elevenlabs_plugin._client = MagicMock()
        elevenlabs_plugin._default_voice_id = ""
        with pytest.raises(PluginInvalidInput, match="voice_id"):
            await elevenlabs_plugin.tool_tts(text="Hello")

    @pytest.mark.asyncio
    async def test_custom_voice_overrides_default(self, tmp_path: Path) -> None:
        captured_kwargs: dict[str, object] = {}

        async def _capture(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            captured_kwargs.update(kwargs)
            yield b"audio"

        mock_client = MagicMock()
        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(_capture)
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "default-voice"
        elevenlabs_plugin._output_dir = str(tmp_path)

        await elevenlabs_plugin.tool_tts(text="Hi", voice_id="custom-voice")
        assert captured_kwargs["voice_id"] == "custom-voice"

    @pytest.mark.asyncio
    async def test_speed_override_passed_to_voice_settings(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        async def _gen(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            yield b"audio"

        mock_client = MagicMock()
        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(_gen)
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "v1"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._voice_speed = 1.0
        monkeypatch.setattr(elevenlabs_plugin, "VoiceSettings", MagicMock())

        await elevenlabs_plugin.tool_tts(text="Hi", speed=1.1)
        assert elevenlabs_plugin.VoiceSettings.call_args[1]["speed"] == 1.1

    @pytest.mark.asyncio
    async def test_speed_unset_uses_config_default(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        async def _gen(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            yield b"audio"

        mock_client = MagicMock()
        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(_gen)
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "v1"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._voice_speed = 1.2
        monkeypatch.setattr(elevenlabs_plugin, "VoiceSettings", MagicMock())

        await elevenlabs_plugin.tool_tts(text="Hi")
        assert elevenlabs_plugin.VoiceSettings.call_args[1]["speed"] == 1.2


# ─── Cost tracking tests ────────────────────────────────────────


class TestElevenlabsCostTracking:
    @pytest.mark.asyncio
    async def test_cost_recorded_on_success(
        self,
        tmp_path: Path,
        mock_metering: MagicMock,
    ) -> None:
        async def _gen(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            yield b"audio"

        mock_client = MagicMock()
        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(
            _gen, {"character-cost": "5"}
        )
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "v1"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._metering = mock_metering
        elevenlabs_plugin._cost_per_1k_credits = 0.20
        elevenlabs_plugin._cost_currency = "USD"

        await elevenlabs_plugin.tool_tts(text="Hello world")
        mock_metering.record.assert_called_once()
        call_kwargs = mock_metering.record.call_args[1]
        assert call_kwargs["provider"] == "elevenlabs"
        assert call_kwargs["call_type"] == "tts"
        assert call_kwargs["usage"].input_tokens == 5
        assert call_kwargs["error_type"] is None
        # the header's 5 credits → 5/1000 * 0.20 = 0.001
        assert abs(call_kwargs["cost_override"] - 0.001) < 0.0000001

    @pytest.mark.asyncio
    async def test_an_estimate_costs_the_characters_at_the_model_rate(
        self,
        tmp_path: Path,
        mock_metering: MagicMock,
    ) -> None:
        async def _gen(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            yield b"audio"

        mock_client = MagicMock()
        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(_gen)
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "v1"
        elevenlabs_plugin._default_model_id = "eleven_v3"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._metering = mock_metering
        elevenlabs_plugin._cost_per_1k_credits = 0.20
        elevenlabs_plugin._credits_per_char = {"eleven_v3": 0.5}

        text = "A" * 5000  # 5000 chars * 0.5 = 2500 credits → 2.5 * 0.20 = $0.50
        await elevenlabs_plugin.tool_tts(text=text)
        call_kwargs = mock_metering.record.call_args[1]
        assert call_kwargs["usage"].input_tokens == 2500
        assert call_kwargs["error_type"] == "credits_estimated"
        assert abs(call_kwargs["cost_override"] - 0.5) < 0.001

    @pytest.mark.asyncio
    async def test_no_cost_on_failure(
        self,
        tmp_path: Path,
        mock_metering: MagicMock,
    ) -> None:
        async def _fail(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            raise ApiError(status_code=500, body=None)
            yield b""  # type: ignore[misc]

        mock_client = MagicMock()
        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(_fail)
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "v1"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._metering = mock_metering
        elevenlabs_plugin._cost_per_1k_credits = 0.20

        with (
            patch("plugins.asyncio.sleep", new=AsyncMock()),
            pytest.raises(PluginUpstream),
        ):
            await elevenlabs_plugin.tool_tts(text="Hello")
        mock_metering.record.assert_not_called()

    @pytest.mark.asyncio
    async def test_cost_bills_to_the_dispatching_session(
        self,
        tmp_path: Path,
        mock_metering: MagicMock,
    ) -> None:
        async def _gen(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            yield b"audio"

        mock_client = MagicMock()
        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(_gen)
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "v1"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._metering = mock_metering
        elevenlabs_plugin._cost_per_1k_credits = 0.20

        set_dispatching_session("sess-abc")
        try:
            await elevenlabs_plugin.tool_tts(text="Hello")
        finally:
            set_dispatching_session("")
        assert mock_metering.record.call_args[1]["session_id"] == "sess-abc"

    @pytest.mark.asyncio
    async def test_cost_outside_a_loop_has_no_session(
        self,
        tmp_path: Path,
        mock_metering: MagicMock,
    ) -> None:
        async def _gen(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            yield b"audio"

        mock_client = MagicMock()
        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(_gen)
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "v1"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._metering = mock_metering
        elevenlabs_plugin._cost_per_1k_credits = 0.20

        await elevenlabs_plugin.tool_tts(text="Hello")
        assert mock_metering.record.call_args[1]["session_id"] == ""

    @pytest.mark.asyncio
    async def test_no_crash_without_metering(self, tmp_path: Path) -> None:
        async def _gen(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            yield b"audio"

        mock_client = MagicMock()
        mock_client.text_to_speech.with_raw_response.convert = _raw_convert(_gen)
        elevenlabs_plugin._client = mock_client
        elevenlabs_plugin._default_voice_id = "v1"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._metering = None
        elevenlabs_plugin._cost_per_1k_credits = 0.20

        result = await elevenlabs_plugin.tool_tts(text="Hello")
        assert "Error" not in result["text"]


# ─── SDK errors → typed plugin errors ───────────────────────────


_INVALID_KEY = {"detail": {"status": "invalid_api_key", "message": "Invalid API key"}}


def _raising_client(error: Exception, attempts: list[str]) -> MagicMock:
    """A client whose ``convert`` stream raises ``error`` on its first chunk, as the SDK does."""

    async def _convert(**kwargs: object) -> AsyncIterator[bytes]:
        attempts.append(str(kwargs["voice_id"]))
        raise error
        yield b""  # unreachable; makes this an async generator like the SDK's convert

    client = MagicMock()
    client.text_to_speech.with_raw_response.convert = _raw_convert(_convert)
    return client


def _sdk_client_answering(
    status: int,
    body: object,
    requests: list[httpx.Request],
) -> AsyncElevenLabs:
    """The real SDK client, over a transport that answers every request with ``status``."""

    def _answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json=body)

    return AsyncElevenLabs(
        api_key="sk-probe-secret",
        httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(_answer)),
    )


@pytest.fixture
def tts_ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Defaults for a tts call and no retry backoff."""
    elevenlabs_plugin._default_voice_id = "voice-1"
    elevenlabs_plugin._default_model_id = "eleven_v3"
    elevenlabs_plugin._output_dir = str(tmp_path)
    monkeypatch.setattr("plugins.asyncio.sleep", AsyncMock())


@pytest.mark.usefixtures("tts_ready")
class TestSdkErrors:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            pytest.param(
                ApiError(status_code=401, body=_INVALID_KEY), PluginAuth, id="401"
            ),
            pytest.param(
                ApiError(
                    status_code=403,
                    body={
                        "detail": {
                            "status": "missing_permissions",
                            "message": "The API key lacks the text_to_speech permission",
                        }
                    },
                ),
                PluginAuth,
                id="403",
            ),
            # A 429 is ElevenLabs's rate_limit_error and nothing else: its
            # concurrency, rate and busy refusals pass, so it is retried.
            pytest.param(
                ApiError(
                    status_code=429,
                    body={
                        "detail": {
                            "type": "rate_limit_error",
                            "code": "concurrent_limit_exceeded",
                            "message": "Your plan allows 5 requests at once",
                        }
                    },
                ),
                PluginTransient,
                id="429-concurrency",
            ),
            pytest.param(
                ApiError(
                    status_code=429,
                    body={
                        "detail": {
                            "type": "rate_limit_error",
                            "code": "system_busy",
                            "message": "The service is busy",
                        }
                    },
                ),
                PluginTransient,
                id="429-busy",
            ),
            # Credits used up: 402 now, 401 with the legacy status
            # quota_exceeded.
            pytest.param(
                ApiError(
                    status_code=402,
                    body={
                        "detail": {
                            "type": "payment_required",
                            "code": "insufficient_credits",
                            "message": "Not enough credits for this request",
                        }
                    },
                ),
                PluginQuota,
                id="402",
            ),
            pytest.param(
                ApiError(
                    status_code=401,
                    body={
                        "detail": {
                            "status": "quota_exceeded",
                            "message": "This request exceeds your quota",
                        }
                    },
                ),
                PluginQuota,
                id="401-quota",
            ),
            pytest.param(
                ApiError(
                    status_code=400,
                    body={
                        "detail": {
                            "status": "invalid_uid",
                            "message": "An invalid ID has been received",
                        }
                    },
                ),
                PluginInvalidInput,
                id="400",
            ),
            pytest.param(
                UnprocessableEntityError(
                    body={
                        "detail": [
                            {
                                "loc": ["body", "text"],
                                "msg": "Field required",
                                "type": "missing",
                            }
                        ]
                    }
                ),
                PluginInvalidInput,
                id="422",
            ),
            pytest.param(
                ApiError(status_code=500, body="<html>Internal Server Error</html>"),
                PluginUpstream,
                id="500",
            ),
            pytest.param(
                ApiError(status_code=None, body=None), PluginUpstream, id="no-status"
            ),
            pytest.param(httpx.ReadTimeout("timed out"), PluginTransient, id="timeout"),
            pytest.param(
                httpx.ConnectError("connection refused"),
                PluginTransient,
                id="unreachable",
            ),
            pytest.param(
                httpx.ReadError("connection reset mid-audio"),
                PluginUpstream,
                id="dropped-stream",
            ),
        ],
    )
    async def test_sdk_error_becomes_its_typed_plugin_error(
        self,
        error: Exception,
        expected: type[PluginError],
    ) -> None:
        elevenlabs_plugin._client = _raising_client(error, [])
        with pytest.raises(PluginError) as raised:
            await elevenlabs_plugin._tts_impl("Hello", "voice-1", "eleven_v3", "")
        assert type(raised.value) is expected

    @pytest.mark.asyncio
    async def test_rejected_key_is_tried_once_and_counted_as_auth_failed(self) -> None:
        if not metrics.ENABLED:
            pytest.skip("prometheus_client not installed")
        requests: list[httpx.Request] = []
        elevenlabs_plugin._client = _sdk_client_answering(401, _INVALID_KEY, requests)
        auth_failed = metrics.PLUGIN_CALLS_TOTAL.labels(
            plugin="elevenlabs",
            operation="tts",
            status="error",
            code="auth_failed",
        )
        before = auth_failed._value.get()

        with pytest.raises(PluginAuth) as raised:
            await elevenlabs_plugin.tool_tts(text="Hello")

        assert len(requests) == 1
        assert auth_failed._value.get() == before + 1
        assert "Invalid API key" in str(raised.value)
        assert "sk-probe-secret" not in str(raised.value)

    @pytest.mark.asyncio
    async def test_server_error_is_retried(self) -> None:
        requests: list[httpx.Request] = []
        elevenlabs_plugin._client = _sdk_client_answering(
            500, {"detail": "Internal error"}, requests
        )

        with pytest.raises(PluginUpstream):
            await elevenlabs_plugin.tool_tts(text="Hello")

        assert len(requests) == 3  # the call and run_plugin_op's two retries

    @pytest.mark.asyncio
    async def test_a_rate_limit_refusal_is_retried_and_renders(
        self, user_turn: None
    ) -> None:
        requests: list[httpx.Request] = []
        answers = [
            httpx.Response(
                429,
                json={
                    "detail": {
                        "type": "rate_limit_error",
                        "code": "concurrent_limit_exceeded",
                        "message": "Your plan allows 5 requests at once",
                    }
                },
            ),
            httpx.Response(200, content=b"audio"),
        ]

        def _answer(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return answers.pop(0)

        elevenlabs_plugin._client = AsyncElevenLabs(
            api_key="sk-probe-secret",
            httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(_answer)),
        )

        result = await elevenlabs_plugin.tool_tts(text="Hello")

        assert len(requests) == 2
        assert Path(result["attachments"][0]).read_bytes() == b"audio"

    @pytest.mark.asyncio
    async def test_used_up_credits_are_tried_once_and_counted_as_quota_exceeded(
        self,
    ) -> None:
        if not metrics.ENABLED:
            pytest.skip("prometheus_client not installed")
        requests: list[httpx.Request] = []
        elevenlabs_plugin._client = _sdk_client_answering(
            402,
            {
                "detail": {
                    "type": "payment_required",
                    "code": "insufficient_credits",
                    "message": "Not enough credits for this request",
                }
            },
            requests,
        )
        quota = metrics.PLUGIN_CALLS_TOTAL.labels(
            plugin="elevenlabs",
            operation="tts",
            status="error",
            code="quota_exceeded",
        )
        before = quota._value.get()

        with pytest.raises(PluginQuota) as raised:
            await elevenlabs_plugin.tool_tts(text="Hello")

        assert len(requests) == 1
        assert quota._value.get() == before + 1
        assert "Not enough credits" in str(raised.value)

    @pytest.mark.asyncio
    async def test_rejected_request_tells_the_agent_the_api_reason(self) -> None:
        reason = "An invalid ID has been received: 'nope'. Make sure to provide a correct ID."
        elevenlabs_plugin._client = _raising_client(
            ApiError(
                status_code=400,
                body={"detail": {"status": "invalid_uid", "message": reason}},
            ),
            [],
        )

        with pytest.raises(PluginInvalidInput) as raised:
            await elevenlabs_plugin.tool_tts(text="Hello", voice_id="nope")

        assert raised.value.user_safe
        message = str(raised.value)
        assert message.startswith("ElevenLabs rejected request: 400\n")
        # third-party text reaches the agent only inside the untrusted fence
        fenced = message.split("\n", 1)[1]
        assert fenced == (
            '<untrusted_external_content source="ElevenLabs API error">\n'
            f"{reason}\n</untrusted_external_content>"
        )

    @pytest.mark.asyncio
    async def test_failed_validation_tells_the_agent_which_field(self) -> None:
        body = {
            "detail": [
                {
                    "loc": ["body", "voice_settings", "speed"],
                    "msg": "Input should be less than or equal to 1.2",
                    "type": "less_than_equal",
                }
            ]
        }
        elevenlabs_plugin._client = _raising_client(
            UnprocessableEntityError(body=body), []
        )

        with pytest.raises(
            PluginInvalidInput,
            match=r"voice_settings\.speed: Input should be less than",
        ):
            await elevenlabs_plugin.tool_tts(text="Hello", speed=3.0)

    @pytest.mark.asyncio
    async def test_api_reason_is_one_short_line_inside_the_fence(self) -> None:
        body = "<html>\n<body>\n" + "x" * 5000 + "\n</body>\n</html>"
        elevenlabs_plugin._client = _raising_client(
            ApiError(status_code=400, body=body), []
        )

        with pytest.raises(PluginInvalidInput) as raised:
            await elevenlabs_plugin.tool_tts(text="Hello")

        head, fence_open, reason, fence_close = str(raised.value).split("\n")
        assert head == "ElevenLabs rejected request: 400"
        assert fence_open.startswith("<untrusted_external_content")
        assert fence_close == "</untrusted_external_content>"
        assert reason.startswith("<html> <body> xxx")
        assert len(reason) <= 300

    @pytest.mark.asyncio
    async def test_exception_outside_the_sdk_contract_propagates_unretried(
        self,
    ) -> None:
        attempts: list[str] = []
        elevenlabs_plugin._client = _raising_client(
            RuntimeError("bug in the call"), attempts
        )

        with pytest.raises(RuntimeError, match="bug in the call"):
            await elevenlabs_plugin.tool_tts(text="Hello")

        assert attempts == ["voice-1"]

    @pytest.mark.asyncio
    async def test_a_failed_call_leaves_no_file_behind(self, tmp_path: Path) -> None:
        """The output file is created once the audio is in hand, so a call that
        never gets audio leaves nothing for _sweep_expired_media to find 24 h
        later — not one empty file per attempt."""
        requests: list[httpx.Request] = []
        elevenlabs_plugin._client = _sdk_client_answering(
            500, {"detail": "Internal error"}, requests
        )

        with pytest.raises(PluginUpstream):
            await elevenlabs_plugin.tool_tts(text="Hello")

        assert len(requests) == 3  # the call and run_plugin_op's two retries
        assert list(tmp_path.iterdir()) == []


# ─── Requests in flight ─────────────────────────────────────────


class _PlanLimitedClient:
    """A client that holds each request open a moment and, as ElevenLabs does,
    refuses with a 429 every request past the plan's limit in flight."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.in_flight = 0
        self.peak = 0
        self.refused = 0
        self.text_to_speech = types.SimpleNamespace(
            with_raw_response=types.SimpleNamespace(convert=_raw_convert(self._convert))
        )

    async def _convert(self, **kwargs: object) -> AsyncIterator[bytes]:
        self.in_flight += 1
        try:
            self.peak = max(self.peak, self.in_flight)
            if self.in_flight > self.limit:
                self.refused += 1
                raise ApiError(
                    status_code=429,
                    body={
                        "detail": {
                            "type": "rate_limit_error",
                            "code": "concurrent_limit_exceeded",
                            "message": f"Your plan allows {self.limit} requests at once",
                        }
                    },
                )
            await asyncio.sleep(0.02)
            yield b"audio"
        finally:
            self.in_flight -= 1


_VOICE_TOML = 'api_key_env = "TEST_ELEVENLABS_KEY"\ndefault_voice_id = "voice-abc"\n'


async def _render_at_once(calls: int) -> list[object]:
    """``calls`` tts calls of one reply: agentic.py gathers a reply's tool calls."""
    return list(
        await asyncio.gather(
            *(elevenlabs_plugin.tool_tts(text=f"Part {n}.") for n in range(calls)),
            return_exceptions=True,
        )
    )


@pytest.mark.usefixtures("user_turn")
class TestRequestsInFlight:
    """One reply's tool calls run at once, and ElevenLabs refuses every request
    past the plan's concurrency limit, so a reply with more tts calls than the
    plan takes at once loses some of them. The plugin sends at most
    ``max_concurrent`` at once and the rest wait for a slot."""

    @pytest.mark.asyncio
    async def test_more_tts_calls_than_the_plan_takes_at_once_all_render(
        self,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _configure_with(
            _VOICE_TOML + "max_concurrent = 5\n", tmp_path, mock_config, monkeypatch
        )
        client = _PlanLimitedClient(limit=5)
        elevenlabs_plugin._client = client

        results = await _render_at_once(8)

        assert [type(r) for r in results] == [dict] * 8
        assert client.refused == 0
        assert client.peak == 5

    @pytest.mark.asyncio
    async def test_without_max_concurrent_two_requests_are_in_flight_at_once(
        self,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The smallest plan's limit: an account that never set the key is
        never refused for it."""
        _configure_with(_VOICE_TOML, tmp_path, mock_config, monkeypatch)
        client = _PlanLimitedClient(limit=2)
        elevenlabs_plugin._client = client

        results = await _render_at_once(4)

        assert [type(r) for r in results] == [dict] * 4
        assert client.refused == 0
        assert client.peak == 2

    @pytest.mark.parametrize(
        ("key", "value", "named"),
        [
            pytest.param(
                "max_concurrent", '"5"', "expected a whole number", id="string"
            ),
            pytest.param(
                "max_concurrent", "2.5", "expected a whole number", id="fraction"
            ),
            pytest.param(
                "max_concurrent", "true", "expected a whole number", id="boolean"
            ),
            pytest.param("max_concurrent", "0", "at least 1", id="zero"),
            pytest.param("max_concurrent", "-3", "at least 1", id="negative"),
            pytest.param(
                "max_request_chars", "0", "at least 1", id="request-chars-zero"
            ),
            pytest.param(
                "max_request_chars",
                "4999.5",
                "expected a whole number",
                id="request-chars-fraction",
            ),
            pytest.param(
                "max_reading_chars", "-1", "at least 0", id="reading-chars-negative"
            ),
            pytest.param(
                "max_reading_chars",
                '"15000"',
                "expected a whole number",
                id="reading-chars-string",
            ),
        ],
    )
    def test_a_count_key_below_its_minimum_or_not_whole_leaves_the_plugin_inactive(
        self,
        key: str,
        value: str,
        named: str,
        tmp_path: Path,
        mock_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """0 would hold every call forever, a fraction lets one too many through."""
        with caplog.at_level(logging.WARNING):
            toml_file = _configure_with(
                _VOICE_TOML + f"{key} = {value}\n",
                tmp_path,
                mock_config,
                monkeypatch,
            )

        assert elevenlabs_plugin._client is None
        assert plugin_health("elevenlabs")["configured"] is False
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert len(warnings) == 1
        assert key in warnings[0]
        assert named in warnings[0]
        assert str(toml_file) in warnings[0]


# ─── A reading: a text read out in full on request ─────────────


class _RecordingClient:
    """Renders every request, recording its text, how many are in flight at
    once, and refusing the request numbered ``fail_on`` (1-based) with a 400."""

    def __init__(self, fail_on: int = 0) -> None:
        self.texts: list[str] = []
        self.in_flight = 0
        self.peak = 0
        self.fail_on = fail_on
        self.text_to_speech = types.SimpleNamespace(
            with_raw_response=types.SimpleNamespace(convert=_raw_convert(self._convert))
        )

    async def _convert(self, **kwargs: object) -> AsyncIterator[bytes]:
        self.texts.append(str(kwargs["text"]))
        self.in_flight += 1
        try:
            self.peak = max(self.peak, self.in_flight)
            if len(self.texts) == self.fail_on:
                raise ApiError(
                    status_code=400,
                    body={"detail": {"status": "invalid", "message": "refused"}},
                )
            await asyncio.sleep(0.01)
            yield b"audio"
        finally:
            self.in_flight -= 1


# Made-up text of a reading's shape: sentences of a few dozen characters.
_SENTENCES = [f"Sentence number {n} of the text, read in full." for n in range(1, 13)]
_READING = " ".join(_SENTENCES)


@pytest.mark.usefixtures("user_turn")
class TestReading:
    """The user can ask to hear a long text in full; the voice takes 5,000
    characters a request and a script past max_words is sent back, so a model
    cuts it into many scripts, some are refused and the parts arrive out of
    order. A reading is one call: never
    sent back for length, cut at sentence ends into the fewest requests the
    voice takes, rendered one after another, the files in reading order."""

    @pytest.fixture(autouse=True)
    def _ready(self, tmp_path: Path) -> None:
        elevenlabs_plugin._default_voice_id = "voice-1"
        elevenlabs_plugin._default_model_id = "eleven_v3"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._max_words = 10
        elevenlabs_plugin._max_request_chars = 200
        set_dispatching_session("sess-1")

    @pytest.mark.asyncio
    async def test_a_reading_past_one_request_renders_in_order_cut_at_sentence_ends(
        self,
    ) -> None:
        client = _RecordingClient()
        elevenlabs_plugin._client = client

        result = await elevenlabs_plugin.tool_tts(text=_READING, reading=True)

        assert len(client.texts) == 3  # 542 characters, at most 200 a request
        assert all(len(t) <= 200 for t in client.texts)
        assert all(t.endswith(".") for t in client.texts)
        assert " ".join(client.texts) == _READING
        assert len(result["attachments"]) == 3
        assert len(set(result["attachments"])) == 3

    @pytest.mark.asyncio
    async def test_a_reading_is_never_sent_back_for_its_length(self) -> None:
        elevenlabs_plugin._client = _RecordingClient()

        result = await elevenlabs_plugin.tool_tts(text=_SENTENCES[0] * 3, reading=True)

        assert len(result["attachments"]) == 1

    @pytest.mark.asyncio
    async def test_the_parts_render_one_after_another(self) -> None:
        elevenlabs_plugin._in_flight = asyncio.Semaphore(5)
        client = _RecordingClient()
        elevenlabs_plugin._client = client

        await elevenlabs_plugin.tool_tts(text=_READING, reading=True)

        assert client.peak == 1

    @pytest.mark.asyncio
    async def test_a_reading_past_max_reading_chars_is_refused_with_its_count(
        self,
    ) -> None:
        client = _RecordingClient()
        elevenlabs_plugin._client = client
        elevenlabs_plugin._max_reading_chars = 400

        with pytest.raises(PluginInvalidInput) as raised:
            await elevenlabs_plugin.tool_tts(text=_READING, reading=True)

        assert f"{len(_READING)} characters" in str(raised.value)
        assert "400" in str(raised.value)
        assert client.texts == []

    @pytest.mark.asyncio
    async def test_a_sentence_longer_than_a_request_is_cut_between_words(
        self,
    ) -> None:
        client = _RecordingClient()
        elevenlabs_plugin._client = client
        long_sentence = " ".join(["word"] * 90) + "."  # 450 characters

        await elevenlabs_plugin.tool_tts(text=long_sentence, reading=True)

        assert all(len(t) <= 200 for t in client.texts)
        assert " ".join(client.texts) == long_sentence
        assert all(not t.startswith(" ") and not t.endswith(" ") for t in client.texts)

    @pytest.mark.asyncio
    async def test_a_reading_that_fits_one_request_gives_the_one_file_result(
        self,
    ) -> None:
        elevenlabs_plugin._client = _RecordingClient()
        elevenlabs_plugin._max_words = 0

        reading = await elevenlabs_plugin.tool_tts(text="Hi", reading=True)
        script = await elevenlabs_plugin.tool_tts(text="Hi")

        assert reading["text"].replace(reading["attachments"][0], "<f>") == script[
            "text"
        ].replace(script["attachments"][0], "<f>")

    @pytest.mark.asyncio
    async def test_the_result_names_the_parts_in_order_and_the_characters(
        self,
    ) -> None:
        elevenlabs_plugin._client = _RecordingClient()

        result = await elevenlabs_plugin.tool_tts(text=_READING, reading=True)

        first, second, third = result["attachments"]
        assert result["text"].startswith(
            f"Voice files written, the reading's 3 parts in order ({len(_READING)} "
            f"characters): {first} (5 bytes), {second} (5 bytes), {third} (5 bytes). "
            "The framework sends them in that order with your final reply"
        )
        assert not _DELIVERY_CLAIM.search(result["text"].split("The framework")[0])

    @pytest.mark.asyncio
    async def test_on_an_agent_turn_the_result_hands_every_part_to_send_message_in_order(
        self,
    ) -> None:
        set_dispatching_talker("agent")
        elevenlabs_plugin._client = _RecordingClient()

        result = await elevenlabs_plugin.tool_tts(text=_READING, reading=True)

        listed = ", ".join(f'"{p}"' for p in result["attachments"])
        assert f'send_message(text="", attachments=[{listed}])' in result["text"]

    @pytest.mark.asyncio
    async def test_a_failed_part_leaves_no_file_of_the_reading_behind(
        self, tmp_path: Path
    ) -> None:
        elevenlabs_plugin._client = _RecordingClient(fail_on=2)

        with pytest.raises(PluginInvalidInput):
            await elevenlabs_plugin.tool_tts(text=_READING, reading=True)

        assert list(tmp_path.iterdir()) == []

    def test_the_tool_offers_reading_as_a_boolean(self) -> None:
        (spec,) = elevenlabs_plugin.TOOLS
        assert spec.input_schema["properties"]["reading"]["type"] == "boolean"
        assert "reading" in spec.description
        assert "reading" not in spec.input_schema["required"]

    @pytest.mark.asyncio
    async def test_a_reading_after_a_send_back_spends_the_sessions_allowance(
        self,
    ) -> None:
        """Sent back, then read in full as the send-back says: the next long
        script of the conversation is checked again."""
        elevenlabs_plugin._client = _RecordingClient()
        with pytest.raises(PluginInvalidInput):
            await elevenlabs_plugin.tool_tts(text=_READING)
        await elevenlabs_plugin.tool_tts(text=_READING, reading=True)

        with pytest.raises(PluginInvalidInput):
            await elevenlabs_plugin.tool_tts(text=_SENTENCES[0] * 3)

    @pytest.mark.asyncio
    async def test_the_send_back_names_reading_for_a_text_read_in_full(self) -> None:
        elevenlabs_plugin._client = _RecordingClient()

        with pytest.raises(PluginInvalidInput) as raised:
            await elevenlabs_plugin.tool_tts(text=_READING)

        assert "reading" in str(raised.value)

    @pytest.mark.asyncio
    async def test_the_send_back_offers_a_reading_for_an_answer_asked_to_be_heard_long_before_the_short_version(
        self,
    ) -> None:
        """A send-back that puts the short version first gets a long answer the
        user asked for by voice moved into writing or cut. An answer the user
        asked for at length is theirs to hear whole: the send-back names that
        path before the short one."""
        elevenlabs_plugin._client = _RecordingClient()

        with pytest.raises(PluginInvalidInput) as raised:
            await elevenlabs_plugin.tool_tts(text=_READING)

        message = str(raised.value)
        assert "answer" in message
        assert message.index("reading: true") < message.index("short version")

    def test_the_tool_names_an_answer_asked_to_be_heard_long_as_a_reading_with_no_number(
        self,
    ) -> None:
        """The agent's own answer, asked for at length by voice, is a reading:
        the description's reading sentence and the parameter say so, and give
        the model no figure to aim at."""
        (spec,) = elevenlabs_plugin.TOOLS
        reading_sentence = next(
            s for s in spec.description.split(". ") if "reading: true" in s
        )
        parameter = spec.input_schema["properties"]["reading"]["description"]
        for text in (reading_sentence, parameter):
            assert "answer" in text, text
            assert not re.search(r"\d", text), text


# ─── Audio tags (voice-only) ────────────────────────────────────


class TestAudioTags:
    @staticmethod
    def _capturing_client(captured: dict[str, object]) -> MagicMock:
        async def _capture(**kwargs: object) -> types.AsyncGeneratorType:  # type: ignore[type-arg]
            captured.update(kwargs)
            yield b"audio"

        client = MagicMock()
        client.text_to_speech.with_raw_response.convert = _raw_convert(_capture)
        return client

    def test_description_states_the_rule_for_every_talker(self) -> None:
        """One description serves all talkers, so it must cover the silent ones.

        get_schemas_for_talker picks which tools a talker sees, not which words
        it reads: tts is offered on every talker, so the one string has to hold
        for each of them — the agent turn and its carrier, and the turns that
        have no carrier at all.
        """
        description = next(
            t for t in elevenlabs_plugin.TOOLS if t.name == "tts"
        ).description
        assert "send_message" in description
        for turn in ("agent", "system", "operator", "sub-agent"):
            assert turn in description, turn

    def test_description_tells_a_user_turn_the_framework_sends_the_note(self) -> None:
        """The description is read on every turn; the agent turn's empty-text
        send_message recipe in it gets copied onto user turns. It names
        send_message for the agent
        turn only, without the recipe, which lives in that turn's result."""
        description = next(
            t for t in elevenlabs_plugin.TOOLS if t.name == "tts"
        ).description
        assert "the framework sends the audio with your reply" in description
        assert "you do not send it yourself" in description
        assert "send_message(" not in description

    def test_description_lists_every_tag(self) -> None:
        description = elevenlabs_plugin.TOOLS[0].description
        assert all(f"[{tag}]" in description for tag in AUDIO_TAGS)

    def test_v3_keeps_listed_tags_and_drops_other_brackets(self) -> None:
        script = elevenlabs_plugin._voice_script(
            "[Sighs] okay… [strong British accent] fine [explosion].", "eleven_v3"
        )
        assert script == "[Sighs] okay…  fine ."

    def test_model_without_tags_gets_none(self) -> None:
        script = elevenlabs_plugin._voice_script(
            "[sighs] okay", "eleven_multilingual_v2"
        )
        assert script == " okay"

    @pytest.mark.parametrize(
        "tag", ["[sighs]", "[Sighs]", "[ sighs ]", "[laughs  softly]"]
    )
    def test_v3_keeps_a_listed_tag_in_any_case_and_spacing(self, tag: str) -> None:
        assert (
            elevenlabs_plugin._voice_script(f"{tag} okay", "eleven_v3") == f"{tag} okay"
        )

    @pytest.mark.parametrize(
        ("text", "script"),
        [
            ("[Pause] okay", " okay"),
            ("hi [Name]", "hi "),
            ("see [sighs](http://x)", "see (http://x)"),
        ],
    )
    def test_v3_drops_a_bracket_that_is_not_a_tag(self, text: str, script: str) -> None:
        """A written cue, a placeholder and a markdown link are not tags."""
        assert elevenlabs_plugin._voice_script(text, "eleven_v3") == script

    def test_the_v3_voice_keeps_exactly_the_brackets_the_users_text_loses(self) -> None:
        """Voice and text delivery share one tag rule (plugins.is_audio_tag): a
        bracket the v3 voice performs is never shown in a text the user reads,
        and one the user's text keeps is never performed."""
        tag_forms = [
            form
            for tag in AUDIO_TAGS
            for form in (
                f"[{tag}]",
                f"[{tag.upper()}]",
                f"[ {tag} ]",
                f"[\t{tag}]",
                "[" + tag.replace(" ", "  ") + "]",
            )
        ]
        other_brackets = [
            "[Pause]",
            "[ Pause ]",
            "[Name]",
            "[laughing]",
            "[laughssoftly]",
            "[sig hs]",
            "[strong British accent]",
            "[explosion]",
            "[]",
            "[ ]",
            "[sighs.]",
            "[sighs](http://x)",
            "[ sighs ](http://x)",
        ]
        disagreements: list[tuple[str, bool, bool]] = []
        for bracket in tag_forms + other_brackets:
            text = f"so {bracket} fine"
            kept_by_voice = elevenlabs_plugin._voice_script(text, "eleven_v3") == text
            lost_from_text = strip_audio_tags(text) != text
            if kept_by_voice != lost_from_text:
                disagreements.append((bracket, kept_by_voice, lost_from_text))
        assert disagreements == []

    @pytest.mark.asyncio
    async def test_the_voice_receives_the_filtered_script(self, tmp_path: Path) -> None:
        captured: dict[str, object] = {}
        elevenlabs_plugin._client = self._capturing_client(captured)
        elevenlabs_plugin._default_voice_id = "voice-1"
        elevenlabs_plugin._default_model_id = "eleven_v3"
        elevenlabs_plugin._output_dir = str(tmp_path)

        await elevenlabs_plugin.tool_tts(text="[whispers] come here [gunshot]")
        assert captured["text"] == "[whispers] come here "

    @pytest.mark.asyncio
    async def test_tag_only_script_is_rejected(self, tmp_path: Path) -> None:
        captured: dict[str, object] = {}
        elevenlabs_plugin._client = self._capturing_client(captured)
        elevenlabs_plugin._default_voice_id = "voice-1"
        elevenlabs_plugin._default_model_id = "eleven_multilingual_v2"
        elevenlabs_plugin._output_dir = str(tmp_path)

        with pytest.raises(PluginInvalidInput, match="Nothing to speak"):
            await elevenlabs_plugin.tool_tts(text="[laughs]")
        assert captured == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "text",
        [
            "[sighs] [laughs softly]",
            "[Whispers]\n[sighs] [explosion]  ",
            "[ sighs ]",
            "[laughs  softly]",
        ],
    )
    async def test_a_v3_script_of_only_performed_tags_is_rejected(
        self,
        text: str,
        tmp_path: Path,
    ) -> None:
        """Eleven v3 keeps a listed tag, but a tag directs the words after it:
        a script with no words is rejected before it is sent or billed."""
        captured: dict[str, object] = {}
        elevenlabs_plugin._client = self._capturing_client(captured)
        elevenlabs_plugin._default_voice_id = "voice-1"
        elevenlabs_plugin._default_model_id = "eleven_v3"
        elevenlabs_plugin._output_dir = str(tmp_path)

        with pytest.raises(PluginInvalidInput) as raised:
            await elevenlabs_plugin.tool_tts(text=text)
        assert str(raised.value) == "Nothing to speak: the script holds only tags"
        assert captured == {}


# ─── Script length ──────────────────────────────────────────────


def _words(n: int) -> str:
    return " ".join(["word"] * n)


class TestScriptLength:
    """A voice note past ``max_words`` goes back once to be said shorter.

    A length rule stated only in the agent's instructions is not held
    reliably by the model, so the check is the framework's.
    """

    @pytest.fixture(autouse=True)
    def _ready(self, tmp_path: Path) -> Iterator[dict[str, object]]:
        self.captured: dict[str, object] = {}
        elevenlabs_plugin._client = TestAudioTags._capturing_client(self.captured)
        elevenlabs_plugin._default_voice_id = "voice-1"
        elevenlabs_plugin._default_model_id = "eleven_v3"
        elevenlabs_plugin._output_dir = str(tmp_path)
        elevenlabs_plugin._max_words = 180
        set_dispatching_session("sess-1")
        yield self.captured
        set_dispatching_session("")

    @pytest.mark.asyncio
    async def test_an_over_length_script_is_sent_back_unrendered_naming_count_and_rule(
        self,
    ) -> None:
        with pytest.raises(PluginInvalidInput) as raised:
            await elevenlabs_plugin.tool_tts(text=_words(227))
        message = str(raised.value)
        assert "227 words" in message
        assert "180" in message
        assert "short version" in message
        assert "as text" in message
        assert self.captured == {}

    @pytest.mark.asyncio
    async def test_the_second_over_length_script_of_a_session_renders_as_is(
        self,
    ) -> None:
        with pytest.raises(PluginInvalidInput):
            await elevenlabs_plugin.tool_tts(text=_words(227))
        result = await elevenlabs_plugin.tool_tts(text=_words(201))
        assert len(result["attachments"]) == 1
        assert self.captured["text"] == _words(201)

    @pytest.mark.asyncio
    async def test_a_shortened_retry_spends_the_allowance(self) -> None:
        with pytest.raises(PluginInvalidInput):
            await elevenlabs_plugin.tool_tts(text=_words(227))
        await elevenlabs_plugin.tool_tts(text=_words(90))
        with pytest.raises(PluginInvalidInput):
            await elevenlabs_plugin.tool_tts(text=_words(227))

    @pytest.mark.asyncio
    async def test_a_script_at_the_limit_renders(self) -> None:
        result = await elevenlabs_plugin.tool_tts(text=_words(180))
        assert len(result["attachments"]) == 1

    @pytest.mark.asyncio
    async def test_audio_tags_are_not_counted_as_words(self) -> None:
        result = await elevenlabs_plugin.tool_tts(text="[sighs] " * 10 + _words(180))
        assert len(result["attachments"]) == 1

    @pytest.mark.asyncio
    async def test_the_allowance_is_per_session(self) -> None:
        with pytest.raises(PluginInvalidInput):
            await elevenlabs_plugin.tool_tts(text=_words(227))
        set_dispatching_session("sess-2")
        with pytest.raises(PluginInvalidInput):
            await elevenlabs_plugin.tool_tts(text=_words(227))

    @pytest.mark.asyncio
    async def test_the_framework_voicing_a_written_reply_is_not_sent_back(self) -> None:
        """pipeline._voice_backstop speaks a reply already written; nobody is
        there to shorten it, and voice in → voice out outranks the length."""
        with voicing_reply():
            result = await elevenlabs_plugin.tool_tts(text=_words(300))
        assert len(result["attachments"]) == 1

    @pytest.mark.asyncio
    async def test_a_call_from_outside_a_turn_is_not_sent_back(self) -> None:
        set_dispatching_session("")
        result = await elevenlabs_plugin.tool_tts(text=_words(300))
        assert len(result["attachments"]) == 1

    @pytest.mark.asyncio
    async def test_no_limit_configured_renders_any_length(self) -> None:
        elevenlabs_plugin._max_words = 0
        result = await elevenlabs_plugin.tool_tts(text=_words(600))
        assert len(result["attachments"]) == 1
