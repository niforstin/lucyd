"""Whisper speech-to-text preprocessor plugin.

Transcribes audio attachments before the agent sees them.
The agent receives the transcription as text — it never sees raw audio.

Two backends:
- ``openai``: OpenAI Whisper API via the ``openai`` SDK.
- ``local``: Self-hosted whisper.cpp server via httpx.

Requires: the ``openai`` SDK (pinned in requirements.txt) for the cloud backend.
Configuration: ``plugins.d/whisper.toml`` (see ``whisper.toml.example``).

On failure raises :class:`plugins.PluginError` subclasses — the preprocessor
dispatch in ``pipeline.py`` logs, emits metrics, and falls back to the
registered ``fallback_text``. The agent never sees SDK exception detail.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import logging
import os
import shutil
import tempfile
import time
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any  # Any: _client holds an optional SDK instance
from urllib.parse import urlsplit

import httpx

import metrics
from plugins import (
    PluginAuth,
    PluginEmptyOutput,
    PluginInvalidInput,
    PluginNotConfigured,
    PluginQuota,
    PluginTransient,
    PluginUpstream,
    PreprocessorSpec,
    mark_configured,
    mark_unconfigured,
    run_plugin_op,
    transcribe_audio_attachments,
)
from providers import Usage
from tools import dispatching_session
from tools.shell import _safe_env

if TYPE_CHECKING:
    from config import Config
    from conversion import CurrencyConverter
    from metering import MeteringDB

log = logging.getLogger(__name__)

try:
    import openai as openai_sdk
except ImportError:
    openai_sdk = None  # type: ignore[assignment]


# ─── Enrichment metric ──────────────────────────────────────────

if metrics.ENABLED:
    from prometheus_client import Histogram

    AUDIO_DURATION = Histogram(
        "lucyd_plugin_whisper_audio_duration_seconds",
        "Duration of audio transcribed (seconds), from provider response",
        ["backend"],
        buckets=(0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600),
    )


# ─── Local endpoint ─────────────────────────────────────────────


def _cleartext_host(endpoint: object) -> str:
    """The host an endpoint URL sends to unencrypted; "" if none.

    "" for an https URL and for a loopback host: ``localhost`` itself, or an
    IP literal in 127.0.0.0/8 or ::1. Any other name counts as remote,
    whatever it resolves to or starts with — ``localhost.evil.example`` is
    someone else's host. Raises ValueError for a value httpx cannot post to:
    not a string, or not an http(s) URL with a host (urlsplit raises its own
    for an unbalanced "[").
    """
    if not isinstance(endpoint, str):
        raise ValueError(f"{type(endpoint).__name__}, not a string")
    parts = urlsplit(endpoint)
    # urlsplit lowercases scheme and hostname, as both compare.
    host = parts.hostname
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError("not an http(s) URL with a host")
    if parts.scheme == "https" or host == "localhost":
        return ""
    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:  # a name, not an IP literal
        return host
    return "" if is_loopback else host


# ─── Module config (set by configure()) ─────────────────────────

# The OpenAI SDK builds request URLs as base_url + this path, so a configured
# api_url is trimmed back to the API root before the client is created.
_TRANSCRIPTIONS_PATH = "/audio/transcriptions"

# The backend transcribe() dispatches to. configure() names it only once that
# backend is usable, so an unconfigured plugin's transcribe() refuses every
# attachment with PluginNotConfigured before any backend call.
_backend: str = ""
_client: Any = None  # openai.AsyncOpenAI — optional SDK import, None until configured

# OpenAI backend config
_api_key: str = ""
_api_url: str = ""
_model: str = "gpt-transcribe"
_timeout: int = 60
_retries: int = 2

# Local backend config
_local_endpoint: str = ""
_local_language: str = "auto"
_local_ffmpeg_timeout: int = 30
_local_request_timeout: int = 60

# Cost config
_cost_per_minute: float = 0.0  # whisper-1, gpt-transcribe: per audio minute
_cost_input_mtok: float = 0.0  # gpt-4o-transcribe: per 1M input (incl. audio) tokens
_cost_output_mtok: float = 0.0  # gpt-4o-transcribe: per 1M output (text) tokens
_cost_currency: str = "USD"
_metering: MeteringDB | None = None
_converter: CurrencyConverter | None = None


def configure(
    config: Config | None = None,
    metering: MeteringDB | None = None,
    converter: CurrencyConverter | None = None,
    **_: object,
) -> None:
    """Load plugin config from whisper.toml and create SDK client."""
    global _backend, _client
    global _api_key, _api_url, _model, _timeout, _retries
    global \
        _local_endpoint, \
        _local_language, \
        _local_ffmpeg_timeout, \
        _local_request_timeout
    global \
        _cost_per_minute, \
        _cost_input_mtok, \
        _cost_output_mtok, \
        _cost_currency, \
        _metering, \
        _converter

    _metering = metering
    _converter = converter
    _backend = ""

    toml_path = Path(__file__).parent / "whisper.toml"
    if not toml_path.exists():
        log.debug("Whisper plugin: no whisper.toml found, plugin inactive")
        mark_unconfigured("whisper")
        return

    with toml_path.open("rb") as f:
        cfg = tomllib.load(f)

    backend = cfg.get("backend", "")
    if not backend:
        log.debug("Whisper plugin: no backend configured, plugin inactive")
        mark_unconfigured("whisper")
        return

    openai_cfg = cfg.get("openai", {})
    api_key_env = openai_cfg.get("api_key_env", "")
    _api_key = os.environ.get(api_key_env, "") if api_key_env else ""
    _api_url = openai_cfg.get(
        "api_url", f"https://api.openai.com/v1{_TRANSCRIPTIONS_PATH}"
    )
    _model = openai_cfg.get("model", "gpt-transcribe")
    _timeout = openai_cfg.get("timeout", 60)
    _retries = openai_cfg.get("retries", 2)

    local_cfg = cfg.get("local", {})
    _local_endpoint = local_cfg.get("endpoint", "http://whisper-server:8082/inference")
    _local_language = local_cfg.get("language", "auto")
    _local_ffmpeg_timeout = local_cfg.get("ffmpeg_timeout", 30)
    _local_request_timeout = local_cfg.get("request_timeout", 60)

    cost_cfg = cfg.get("cost", {})
    _cost_per_minute = cost_cfg.get("per_minute", 0.0)
    _cost_input_mtok = cost_cfg.get("input_per_mtok", 0.0)
    _cost_output_mtok = cost_cfg.get("output_per_mtok", 0.0)
    _cost_currency = cost_cfg.get("currency", "USD")

    if backend == "openai":
        if openai_sdk is None:
            log.warning(
                "Whisper plugin: openai package not installed — "
                "install with: pip install openai"
            )
            mark_unconfigured("whisper", backend="openai")
            return
        if not _api_key:
            log.warning(
                "Whisper plugin: API key not configured (env var: %s)", api_key_env
            )
            mark_unconfigured("whisper", backend="openai")
            return
        base_url = _api_url
        if base_url.endswith(_TRANSCRIPTIONS_PATH):
            base_url = base_url[: -len(_TRANSCRIPTIONS_PATH)]
        try:
            cleartext_host = _cleartext_host(base_url) if base_url else ""
        except ValueError as e:
            log.warning(
                "Whisper plugin: %s holds [openai] api_url = %r: %s. Set it to "
                "the https URL of an OpenAI-compatible transcriptions endpoint, "
                "or remove it for OpenAI's own; until then the openai backend "
                "is unconfigured and no audio is transcribed.",
                toml_path,
                _api_url,
                e,
            )
            mark_unconfigured("whisper", backend="openai")
            return
        if cleartext_host:
            log.warning(
                "Whisper plugin: [openai] api_url %s is cleartext http:// to %s, "
                "which is not a loopback host: the API key, voice audio and its "
                "transcript cross the network unencrypted. Acceptable when %s is "
                "reachable only on a private network; otherwise use an https:// "
                "api_url.",
                _api_url,
                cleartext_host,
                cleartext_host,
            )
        kwargs: dict[str, Any] = {
            "api_key": _api_key,
            "max_retries": _retries,
        }
        if base_url:
            kwargs["base_url"] = base_url
        _client = openai_sdk.AsyncOpenAI(**kwargs)
        log.info("Whisper plugin: AsyncOpenAI client initialized (model: %s)", _model)
        _backend = backend
        mark_configured("whisper", backend="openai")
    elif backend == "local":
        if shutil.which("ffmpeg") is None:
            log.warning(
                "Whisper plugin: the local backend converts audio with "
                "ffmpeg and it is not on PATH — add ffmpeg to the "
                "image's EXTRA_APT_PACKAGES build argument, or set "
                'backend = "openai"'
            )
            mark_unconfigured("whisper", backend="local")
            return
        try:
            cleartext_host = _cleartext_host(_local_endpoint)
        except ValueError as e:
            log.warning(
                "Whisper plugin: %s holds [local] endpoint = %r: %s. Set it to "
                "the http(s) URL of the whisper.cpp server's inference "
                "endpoint; until then the local backend is unconfigured and "
                "no audio is transcribed.",
                toml_path,
                _local_endpoint,
                e,
            )
            mark_unconfigured("whisper", backend="local")
            return
        if cleartext_host:
            log.warning(
                "Whisper plugin: [local] endpoint %s is cleartext http:// to "
                "%s, which is not a loopback host: voice audio and its "
                "transcript cross the network unencrypted. Acceptable when %s "
                "is reachable only on a private network, such as a Docker "
                "network shared with the whisper.cpp server; otherwise use an "
                "https:// endpoint.",
                _local_endpoint,
                cleartext_host,
                cleartext_host,
            )
        log.info(
            "Whisper plugin: local backend configured (endpoint: %s)", _local_endpoint
        )
        _backend = backend
        mark_configured("whisper", backend="local")
    else:
        log.warning("Whisper plugin: unknown backend %r", backend)
        mark_unconfigured("whisper", backend=backend)


# ─── Transcription ──────────────────────────────────────────────


async def transcribe(file_path: str, content_type: str) -> str:
    """Transcribe audio via the configured backend.

    Wraps the backend-specific implementation in :func:`run_plugin_op`
    so the call is counted, timed, and retried per framework policy.
    """
    if _backend == "openai":
        return await run_plugin_op(
            "whisper",
            "transcribe",
            _transcribe_openai,
            file_path,
            content_type,
        )
    if _backend == "local":
        return await run_plugin_op(
            "whisper",
            "transcribe",
            _transcribe_local,
            file_path,
        )
    raise PluginNotConfigured(
        "The whisper plugin is not configured — its startup log names why",
    )


async def _transcribe_openai(file_path: str, content_type: str) -> str:
    """Transcribe through the openai SDK, translating errors to PluginError subclasses."""
    if _client is None:
        raise PluginNotConfigured("OpenAI client not initialized")

    try:
        audio_data = Path(file_path).read_bytes()
    except OSError as e:
        # Not the SDK's failure, but still this attachment's: the helper in
        # plugins.py absorbs a PluginError into its own envelope and keeps
        # transcribing, where a raw OSError would unwind the batch and throw
        # away a transcript already made and billed.
        raise PluginInvalidInput(
            f"Cannot read audio file {file_path}: {e} — check the bridge "
            "download landed and is readable inside the container",
        ) from e
    filename = Path(file_path).name

    # gpt-transcribe and gpt-4o-transcribe whitelist by extension and reject
    # ".oga" — the Ogg/Opus extension Telegram uses for voice notes — though they
    # accept the identical bytes as ".ogg" (whisper-1 accepted .oga). Relabel
    # only; audio is untouched.
    if Path(filename).suffix.lower() == ".oga":
        filename = Path(filename).stem + ".ogg"
        content_type = "audio/ogg"

    start = time.monotonic()
    try:
        # whisper-1 is the only model that returns verbose_json (segments +
        # duration, used below). Every other transcription model accepts
        # json|text and answers verbose_json with a 400, so json is the default.
        response_format = "verbose_json" if _model == "whisper-1" else "json"
        response = await _client.audio.transcriptions.create(
            file=(filename, audio_data, content_type),
            model=_model,
            response_format=response_format,
            temperature=0,  # greedy decode — less prone to inventing phrases
            timeout=_timeout,
        )
    except openai_sdk.AuthenticationError as e:
        raise PluginAuth(str(e)) from e
    except openai_sdk.PermissionDeniedError as e:
        raise PluginAuth(str(e)) from e
    except openai_sdk.RateLimitError as e:
        raise PluginQuota(str(e)) from e
    except (openai_sdk.APITimeoutError, openai_sdk.APIConnectionError) as e:
        raise PluginTransient(str(e)) from e
    except (openai_sdk.BadRequestError, openai_sdk.UnprocessableEntityError) as e:
        raise PluginInvalidInput(str(e)) from e
    except openai_sdk.APIError as e:
        raise PluginUpstream(str(e)) from e

    # whisper-1 invents trailing phrases ("bye", "thank you", "thanks for
    # watching") during silence at the end of a clip. They come back as
    # segments with high no_speech_prob and poor avg_logprob. Reconstruct the
    # transcript from segments and drop those, so a hallucinated farewell can't
    # make the agent think the user signed off. Falls back to the raw text if nothing
    # survives (never over-filter to empty).
    text = str(response.text).strip()
    segments = getattr(response, "segments", None) or []
    if segments:

        def _seg(seg: object, key: str) -> object:
            return seg.get(key) if isinstance(seg, dict) else getattr(seg, key, None)

        kept: list[str] = []
        dropped: list[str] = []
        for seg in segments:
            stext = str(_seg(seg, "text") or "").strip()
            nsp = _seg(seg, "no_speech_prob")
            alp = _seg(seg, "avg_logprob")
            if not stext:
                continue
            if (
                isinstance(nsp, (int, float))
                and isinstance(alp, (int, float))
                and nsp > 0.6
                and alp < -0.4
            ):
                dropped.append(stext)
                continue
            kept.append(stext)
        if dropped:
            log.info(
                "Whisper: dropped %d likely-hallucinated segment(s): %s",
                len(dropped),
                ", ".join(repr(d) for d in dropped),
            )
        filtered = " ".join(kept).strip()
        if filtered:
            text = filtered

    elapsed_ms = int((time.monotonic() - start) * 1000)

    # Meter by the billing unit the response reports: token usage
    # (gpt-4o-transcribe), verbose_json's top-level duration (whisper-1), or a
    # usage object of type "duration" (gpt-transcribe, billed per audio minute).
    usage_obj = getattr(response, "usage", None)
    in_tok = int(getattr(usage_obj, "input_tokens", 0) or 0) if usage_obj else 0
    out_tok = int(getattr(usage_obj, "output_tokens", 0) or 0) if usage_obj else 0
    duration_seconds = float(getattr(response, "duration", 0.0) or 0.0)
    if not duration_seconds and usage_obj is not None and usage_obj.type == "duration":
        duration_seconds = float(usage_obj.seconds)

    if metrics.ENABLED and duration_seconds > 0:
        AUDIO_DURATION.labels(backend="openai").observe(duration_seconds)

    usage = Usage(input_tokens=in_tok, output_tokens=out_tok)
    metrics.record_api_call(
        model=_model, provider="openai", usage=usage, latency_ms=elapsed_ms
    )

    if _metering:
        if in_tok or out_tok:
            # token-billed (gpt-4o-transcribe): standard input/output per-Mtok rates
            await _metering.record(
                session_id=dispatching_session(),
                model=_model,
                provider="openai",
                usage=usage,
                cost_rates=[_cost_input_mtok, _cost_output_mtok, 0.0, 0.0],
                call_type="transcription",
                currency=_cost_currency,
                converter=_converter,
            )
        elif _cost_per_minute > 0 and duration_seconds > 0:
            # per-minute billed (whisper-1, gpt-transcribe)
            await _metering.record(
                session_id=dispatching_session(),
                model=_model,
                provider="openai",
                usage=Usage(),
                cost_rates=[],
                call_type="transcription",
                cost_override=(duration_seconds / 60) * _cost_per_minute,
                currency=_cost_currency,
                converter=_converter,
            )

    # Raised only now: an answer with no words was still billed for the audio
    # it heard, so it is metered like any other (a silent voice note).
    if not text:
        raise PluginEmptyOutput("Whisper returned empty transcription")
    return text


async def _run_ffmpeg(src_path: str, wav_path: str) -> None:
    """Convert ``src_path`` to 16 kHz mono WAV at ``wav_path``.

    Spawned through asyncio so the daemon's single message loop keeps
    serving every other session while ffmpeg decodes. ffmpeg parses a file
    from outside, so it gets the secret-scrubbed environment
    (``tools.shell._safe_env``): a decoder exploit finds no key in it. On
    timeout the child is killed and reaped before the error is raised:
    abandoned, it would keep writing to the temp wav the caller deletes on
    its way out.
    """
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-i",
        src_path,
        "-ar",
        "16000",
        "-ac",
        "1",
        "-f",
        "wav",
        "-y",
        wav_path,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
        env=_safe_env(),
    )
    try:
        _, stderr = await asyncio.wait_for(proc.communicate(), _local_ffmpeg_timeout)
    except TimeoutError as e:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()
        raise PluginTransient(
            f"ffmpeg did not finish {src_path} within "
            f"{_local_ffmpeg_timeout}s and was killed — raise [local] "
            "ffmpeg_timeout if voice notes this long are expected",
        ) from e

    if proc.returncode != 0:
        # Not retryable: the same bytes decode the same way every time, and
        # PluginInvalidInput is user_safe, so the agent is told which file
        # it was rather than that something went wrong.
        lines = stderr.decode("utf-8", "replace").strip().splitlines()
        raise PluginInvalidInput(
            f"ffmpeg cannot decode {src_path} (exit {proc.returncode}): "
            f"{lines[-1].strip() if lines else 'no ffmpeg output'}",
        )


async def _transcribe_local(file_path: str) -> str:
    """Transcribe via local whisper.cpp, translate errors to PluginError."""
    wav_fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(wav_fd)
    try:
        await _run_ffmpeg(file_path, wav_path)

        try:
            async with httpx.AsyncClient(timeout=_local_request_timeout) as client:
                with Path(wav_path).open("rb") as f:
                    resp = await client.post(
                        _local_endpoint,
                        files={"file": ("audio.wav", f, "audio/wav")},
                        data={"response_format": "json", "language": _local_language},
                    )
                resp.raise_for_status()
        except httpx.TimeoutException as e:
            raise PluginTransient(f"local whisper timed out: {e}") from e
        except httpx.ConnectError as e:
            raise PluginTransient(f"local whisper unreachable: {e}") from e
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if status in (401, 403):
                raise PluginAuth(f"local whisper auth rejected: {status}") from e
            if status == 429:
                raise PluginQuota(f"local whisper rate limited: {status}") from e
            raise PluginUpstream(f"local whisper HTTP {status}") from e
        except httpx.HTTPError as e:
            raise PluginUpstream(f"local whisper HTTP error: {e}") from e

        text = str(resp.json().get("text", "")).strip()
        if not text:
            raise PluginEmptyOutput("local whisper returned empty transcription")

        return text
    finally:
        with contextlib.suppress(OSError):
            Path(wav_path).unlink()


# ─── Preprocessor hook ──────────────────────────────────────────


async def preprocess_audio(
    text: str,
    attachments: list[Any],
    _config: Any,
) -> tuple[str, list[Any]]:
    """Transcribe audio attachments and append transcriptions to text.

    Claims audio/* attachments. Non-audio attachments pass through unchanged.
    Raises :class:`plugins.PluginError` on failure — preprocessor dispatch
    logs, emits metrics, and applies the registered ``fallback_text``. That
    includes an unconfigured plugin, whose ``transcribe`` raises
    :class:`plugins.PluginNotConfigured` for every audio attachment.
    """
    return await transcribe_audio_attachments(text, attachments, transcribe)


PREPROCESSORS = [
    PreprocessorSpec(
        name="stt",
        fn=preprocess_audio,
        critical=True,
        fallback_text="[voice message received — transcription unavailable]",
    ),
]
