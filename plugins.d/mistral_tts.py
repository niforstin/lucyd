"""Mistral Voxtral text-to-speech plugin.

Generates speech audio from text using the Mistral /v1/audio/speech API.
Returns an audio file as an attachment. A user turn's reply carries it out
through the bridge when the turn ends; on an agent turn it goes out only when
send_message is handed the file, and on any other turn it does not reach the
user.

Configuration: ``plugins.d/mistral_tts.toml`` (see ``mistral_tts.toml.example``).

On failure raises :class:`plugins.PluginError` subclasses — the tool
registry translates to agent-safe text.
"""

from __future__ import annotations

import base64
import ipaddress
import logging
import os
import re
import tempfile
import time
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import httpx

import metrics
from async_utils import run_blocking
from plugins import (
    PluginAuth,
    PluginInvalidInput,
    PluginNotConfigured,
    PluginQuota,
    PluginTransient,
    PluginUpstream,
    mark_configured,
    mark_unconfigured,
    run_plugin_op,
    strip_audio_tags,
)
from providers import Usage
from tools import ToolSpec, dispatching_session, dispatching_talker

if TYPE_CHECKING:
    from config import Config
    from conversion import CurrencyConverter
    from metering import MeteringDB

log = logging.getLogger(__name__)


# ─── Enrichment metric ──────────────────────────────────────────

if metrics.ENABLED:
    from prometheus_client import Counter

    CHARS_TOTAL = Counter(
        "lucyd_plugin_mistral_tts_chars_total",
        "Characters synthesized via Mistral TTS",
        ["voice", "model"],
    )


# The talker whose reply carries this turn's attachments to the user: only
# a user turn has a delivered reply (pipeline._deliver_reply).
_DELIVERING_TALKER = "user"

# The talkers send_message is offered to, the one tool that delivers a file
# on its own (tools/send_message.py gates it to talkers={"agent", "user"}).
# test_send_message_is_offered_where_this_plugin_says_it_is keeps them equal.
_CARRIER_TALKERS = frozenset({"agent", "user"})


# ─── Config value types ─────────────────────────────────────────

# A value of the wrong TOML type is not caught where it is used: a string
# timeout reaches httpx.post and a string per_1k_chars the cost arithmetic,
# both raising TypeError mid-call — the second after the audio is generated,
# written and paid for. Every key this plugin reads is checked here, before
# any of it is used.
_STRING: tuple[type, ...] = (str,)
_NUMBER: tuple[type, ...] = (int, float)
_TABLE: tuple[type, ...] = (dict,)

_EXPECTED_NAME: dict[tuple[type, ...], str] = {
    _STRING: "a string",
    _NUMBER: "a number",
    _TABLE: "a table",
}

_CONFIG_TYPES: dict[str, tuple[type, ...]] = {
    "api_key_env": _STRING,
    "api_url": _STRING,
    "default_voice": _STRING,
    "default_model": _STRING,
    "timeout": _NUMBER,
    "cost": _TABLE,
    "cost.per_1k_chars": _NUMBER,
    "cost.currency": _STRING,
}


def _config_type_errors(cfg: Mapping[str, object]) -> list[str]:
    """One message per key whose value is not the type the plugin reads it as.

    A key the file omits is no error — each has a code default. A key under a
    table that is not a table is skipped, so a wrong ``[cost]`` is reported
    once rather than once per key beneath it.
    """
    errors: list[str] = []
    for path, expected in _CONFIG_TYPES.items():
        parent, _, key = path.rpartition(".")
        table: Mapping[str, object] = cfg
        if parent:
            outer = cfg.get(parent)
            if not isinstance(outer, dict):
                continue
            table = outer
        if key not in table:
            continue
        value = table[key]
        # bool subclasses int, and no key here takes a boolean.
        if isinstance(value, bool) or not isinstance(value, expected):
            errors.append(
                f"{path} = {value!r} is {type(value).__name__}, "
                f"expected {_EXPECTED_NAME[expected]}"
            )
    return errors


# ─── Module config (set by configure()) ─────────────────────────

_api_key: str = ""
_api_url: str = "https://api.mistral.ai/v1/audio/speech"
_default_voice: str = ""
_default_model: str = "voxtral-mini-tts-2603"
_timeout: float = 60
_output_dir: str = ""
_cost_per_1k_chars: float = 0.0
_cost_currency: str = "USD"
_silent_token: str = ""
_metering: MeteringDB | None = None
_converter: CurrencyConverter | None = None


def _cleartext_host(api_url: str) -> str:
    """The host an ``api_url`` sends the API key to unencrypted; "" if none.

    "" for https and for a loopback host: ``localhost`` itself, or an IP
    literal in 127.0.0.0/8 or ::1. Any other name counts as remote, whatever
    it starts with (whisper's ``_cleartext_host`` holds the same rule).
    """
    parts = urlsplit(api_url)
    host = parts.hostname or ""
    if parts.scheme != "http" or host == "localhost":
        return ""
    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:  # a name, not an IP literal
        return host
    return "" if is_loopback else host


def configure(
    config: Config | None = None,
    metering: MeteringDB | None = None,
    converter: CurrencyConverter | None = None,
    **_: object,
) -> None:
    """Load plugin config from mistral_tts.toml."""
    global _api_key, _api_url, _default_voice, _default_model
    global _timeout, _output_dir, _cost_per_1k_chars, _cost_currency, _silent_token
    global _metering, _converter

    _metering = metering
    _converter = converter

    toml_path = Path(__file__).parent / "mistral_tts.toml"
    if not toml_path.exists():
        log.debug("Mistral TTS plugin: no mistral_tts.toml found, plugin inactive")
        mark_unconfigured("mistral_tts")
        return

    with toml_path.open("rb") as f:
        cfg = tomllib.load(f)

    type_errors = _config_type_errors(cfg)
    if type_errors:
        log.warning(
            "Mistral TTS plugin: %s holds a value of the wrong type — %s. "
            "Correct the file; until then the plugin is inactive and its tts "
            "tool is not registered.",
            toml_path,
            "; ".join(type_errors),
        )
        mark_unconfigured("mistral_tts")
        return

    api_key_env = cfg.get("api_key_env", "LUCYD_MISTRAL_KEY")
    _api_key = os.environ.get(api_key_env, "") if api_key_env else ""
    _api_url = cfg.get("api_url", "https://api.mistral.ai/v1/audio/speech")
    _default_voice = cfg.get("default_voice", "")
    _default_model = cfg.get("default_model", "voxtral-mini-tts-2603")
    _timeout = cfg.get("timeout", 60)

    cost_cfg = cfg.get("cost", {})
    _cost_per_1k_chars = cost_cfg.get("per_1k_chars", 0.0)
    _cost_currency = cost_cfg.get("currency", "USD")

    if config is not None:
        _output_dir = str(config.http_download_dir)
        Path(_output_dir).mkdir(parents=True, exist_ok=True)
        # Named back to the agent in the user-turn tts result — the token is
        # what suppresses a closing text (pipeline._is_silent), so the
        # instruction has to carry the deployment's own token, not a literal.
        _silent_token = config.silent_token

    if not _api_key:
        log.warning(
            "Mistral TTS plugin: API key not configured (env var: %s)", api_key_env
        )
        mark_unconfigured("mistral_tts")
        return

    cleartext_host = _cleartext_host(_api_url)
    if cleartext_host:
        log.warning(
            "Mistral TTS plugin: api_url %s is cleartext http:// to %s, which is "
            "not a loopback host: the API key and every script cross the network "
            "unencrypted. Acceptable when %s is reachable only on a private "
            "network; otherwise use an https:// api_url.",
            _api_url,
            cleartext_host,
            cleartext_host,
        )

    log.info(
        "Mistral TTS plugin: initialized (model: %s, voice: %s)",
        _default_model,
        _default_voice,
    )
    mark_configured("mistral_tts", backend="mistral")


# ─── Tool function ──────────────────────────────────────────────

# A line that opens with a tl;dr, the framework's rule (plugins._TLDR_LINE_RE)
# held here as a copy: agentctl syncs this file into the agent, and a rollback
# runs it under the image before, which need not have a newer framework helper
# (tests/test_a_tldr_line_is_never_spoken.py holds the copies equal). A tl;dr
# is the bottom line of a text, read on screen; nothing spoken carries one, so
# tool_tts cuts each such line from the script before anything else reads it,
# and the result says so.
_TLDR_LINE_RE = re.compile(r"[ \t>*_~#•-]*tl;?[ \t]?dr(?![a-z0-9]).*", re.IGNORECASE)
_TLDR_CUT = (
    "The script's tl;dr line was cut before it rendered: nothing spoken carries one."
)
_TLDR_ONLY = (
    "Not rendered: the script is only a tl;dr line, and nothing spoken carries one."
)


def _cut_tldr_lines(script: str) -> tuple[str, int]:
    """*script* without its tl;dr lines, and how many it held."""
    lines = script.split("\n")
    kept = [line for line in lines if _TLDR_LINE_RE.fullmatch(line) is None]
    return "\n".join(kept), len(lines) - len(kept)


async def tool_tts(
    text: str,
    voice: str = "",
    model: str = "",
    output_file: str = "",
    ends_turn: bool = False,
) -> dict[str, Any]:
    """Generate speech audio from text.

    *ends_turn* is the agentic loop's to read (``agentic._ends_turn_on_its_note``):
    the render does not change with it.
    """
    if not _api_key:
        raise PluginNotConfigured("Mistral TTS not configured")

    voice = voice or _default_voice
    model = model or _default_model

    if not voice:
        raise PluginInvalidInput("No voice specified and no default configured")

    text, tldr_lines = _cut_tldr_lines(text)
    if tldr_lines:
        log.info(
            "Mistral TTS: cut %d tl;dr line(s) from the script: nothing spoken carries one",
            tldr_lines,
        )
        if not text.strip():
            raise PluginInvalidInput(_TLDR_ONLY)
    # Whether a Voxtral voice performs an audio tag or reads the bracket aloud
    # is unverified — it takes a live render to settle. Until it is, the tags
    # are stripped: a tag spoken as "open bracket sighs close bracket" is a
    # worse answer than one without the nuance. elevenlabs.py keeps its tags
    # because each was rendered in that voice and measured (plugins.AUDIO_TAGS).
    text = strip_audio_tags(text)
    if not text.strip():
        raise PluginInvalidInput("Nothing to speak: the script holds only tags")

    if output_file:
        from tools.filesystem import _check_path

        err = _check_path(output_file)
        if err:
            raise PluginInvalidInput(f"Output path not allowed: {output_file}")

    result = await run_plugin_op(
        "mistral_tts",
        "tts",
        _tts_impl,
        text,
        voice,
        model,
        output_file,
    )
    if tldr_lines:
        result["text"] = f"{result['text']} {_TLDR_CUT}"
    return result


async def _tts_impl(
    text: str,
    voice: str,
    model: str,
    output_file: str,
) -> dict[str, Any]:
    """Call Mistral TTS API, translate errors to PluginError subclasses.

    The output file is created only once the audio has arrived, so a failed
    attempt leaves no file behind.
    """
    start = time.monotonic()

    def _request() -> bytes:
        resp = httpx.post(
            _api_url,
            headers={
                "Authorization": f"Bearer {_api_key}",
                "Content-Type": "application/json",
            },
            json={"model": model, "input": text, "voice": voice},
            timeout=_timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return base64.b64decode(data["audio_data"])

    try:
        audio: bytes = await run_blocking(_request)
    except httpx.TimeoutException as e:
        raise PluginTransient(f"Mistral TTS timed out: {e}") from e
    except httpx.ConnectError as e:
        raise PluginTransient(f"Mistral TTS unreachable: {e}") from e
    except httpx.HTTPStatusError as e:
        status = e.response.status_code
        if status in (401, 403):
            raise PluginAuth(f"Mistral TTS auth rejected: {status}") from e
        if status == 429:
            raise PluginQuota(f"Mistral TTS rate limited: {status}") from e
        if status in (400, 422):
            raise PluginInvalidInput(f"Mistral TTS rejected request: {status}") from e
        raise PluginUpstream(f"Mistral TTS HTTP {status}") from e
    except httpx.HTTPError as e:
        raise PluginUpstream(f"Mistral TTS HTTP error: {e}") from e

    # The file is created here, with the audio in hand: a call that raised
    # above — including each of run_plugin_op's retries — leaves nothing on
    # disk for _sweep_expired_media to collect 24 h later.
    if not output_file:
        fd, output_file = tempfile.mkstemp(
            suffix=".mp3",
            prefix="lucyd-tts-",
            dir=_output_dir or None,
        )
        os.close(fd)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(audio)
    output_path.chmod(0o600)

    elapsed_ms = int((time.monotonic() - start) * 1000)
    metrics.record_api_call(
        model=model,
        provider="mistral",
        usage=Usage(),
        latency_ms=elapsed_ms,
    )

    if metrics.ENABLED:
        CHARS_TOTAL.labels(voice=voice, model=model).inc(len(text))

    if _metering and _cost_per_1k_chars > 0:
        cost = len(text) / 1000 * _cost_per_1k_chars
        await _metering.record(
            session_id=dispatching_session(),
            model=model,
            provider="mistral",
            usage=Usage(),
            cost_rates=[],
            call_type="tts",
            cost_override=cost,
            currency=_cost_currency,
            converter=_converter,
        )

    # A user turn's reply carries the file at the end of the turn. An agent
    # turn replies silently but is offered send_message. A system turn replies
    # silently, an operator turn answers the agentctl console, which renders
    # no attachment, and a call from outside a turn reads "" and has no reply:
    # none of them is offered send_message.
    talker = dispatching_talker()
    if talker == _DELIVERING_TALKER:
        close = (
            f"end the turn by replying with the single token {_silent_token} and "
            "nothing else."
            if _silent_token
            else "end the turn by writing nothing further."
        )
        text = (
            f"Voice file written to {output_file} ({len(audio)} bytes). The framework "
            "sends it with your final reply when this turn ends; you do not send it "
            "yourself — passing it to send_message adds a call and sends nothing new. "
            f"If that voice note is the whole answer, then after any quiet bookkeeping {close}"
        )
    elif talker in _CARRIER_TALKERS:
        text = (
            f"Voice file written to {output_file} ({len(audio)} bytes). Nothing has "
            "gone out: this turn's reply is silent, so hand the file to "
            f'send_message(text="", attachments=["{output_file}"]).'
        )
    else:
        carriers = " and ".join(sorted(_CARRIER_TALKERS))
        text = (
            f"Voice file written to {output_file} ({len(audio)} bytes). Nothing has "
            "gone out, and this call has no way to send it: no reply here carries an "
            f"attachment to the user, and send_message is offered on {carriers} "
            "turns only."
        )
    return {"text": text, "attachments": [output_file]}


# ─── Tool registration ──────────────────────────────────────────

TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="tts",
        description=(
            "Generate a voice message. On a user turn the framework sends it to the "
            "user with your reply when the turn ends; you do not send it yourself. On "
            "an agent turn the reply is silent, so the file reaches the user only "
            "through send_message — the result says how. On a system or operator "
            "turn, and in a sub-agent, it cannot reach the user. "
            "Set ends_turn: true when this note is your whole answer and nothing is left to do or say after it: the turn ends as soon as it is rendered, and the note goes out at once. Leave it out when you will still write text beside it, call another tool, or check the note first."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to convert to speech"},
                "voice": {
                    "type": "string",
                    "description": "Voice slug (default: from config)",
                },
                "model": {
                    "type": "string",
                    "description": "Model ID (default: from config)",
                },
                "output_file": {
                    "type": "string",
                    "description": "Output file path (default: auto-generated)",
                },
                "ends_turn": {
                    "type": "boolean",
                    "description": "true when this note is your whole answer: the turn "
                    "ends once it is rendered (default false)",
                },
            },
            "required": ["text"],
        },
        function=tool_tts,
    ),
]
