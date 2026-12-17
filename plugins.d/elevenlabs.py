"""ElevenLabs text-to-speech plugin.

Generates speech audio from text using the ElevenLabs SDK.
Returns an audio file as an attachment: on a user turn the bridge delivers it
with the final reply, or send_message delivers it at once; on a silent agent
turn it reaches the user only through send_message.

Requires: ``pip install elevenlabs`` (declared as optional dep in pyproject.toml).
Configuration: ``plugins.d/elevenlabs.toml`` (see ``elevenlabs.toml.example``).

On failure raises :class:`plugins.PluginError` subclasses — the tool
registry translates to agent-safe text. The agent sees the API's own
reason only for a rejected request (400/422), fenced as untrusted content, so it can correct the call.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import math
import os
import re
import tempfile
import time
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any  # Any: _client holds an optional SDK instance
from urllib.parse import urlsplit

import httpx

import metrics
from plugins import (
    AUDIO_TAGS,
    PluginAuth,
    PluginInvalidInput,
    PluginNotConfigured,
    PluginQuota,
    PluginTransient,
    PluginUpstream,
    is_audio_tag,
    mark_configured,
    mark_unconfigured,
    run_plugin_op,
    strip_audio_tags,
)
from providers import Usage
from tools import (
    ToolSpec,
    dispatching_session,
    dispatching_talker,
    is_voicing_reply,
    wrap_untrusted,
)

if TYPE_CHECKING:
    from config import Config
    from conversion import CurrencyConverter
    from metering import MeteringDB

log = logging.getLogger(__name__)

try:
    from elevenlabs.client import AsyncElevenLabs
    from elevenlabs.core.api_error import ApiError
    from elevenlabs.types import VoiceSettings
except ImportError:
    AsyncElevenLabs = None  # type: ignore[misc,assignment]
    VoiceSettings = None  # type: ignore[misc,assignment]
    # Never reached without the SDK: configure() leaves the plugin inactive.
    ApiError = None  # type: ignore[misc,assignment]


# ─── Enrichment metric ──────────────────────────────────────────

if metrics.ENABLED:
    from prometheus_client import Counter

    CHARS_TOTAL = Counter(
        "lucyd_plugin_elevenlabs_chars_total",
        "Characters synthesized via ElevenLabs TTS",
        ["voice", "model"],
    )


# The turn whose reply carries the audio to the user: the bridge sends the reply's
# attachments, and only a user turn has that reply (pipeline._deliver_reply).
_DELIVERING_TALKER = "user"

# The turns on which send_message — the one tool that delivers an attachment
# on its own — is offered: tools/send_message.py pins it to
# talkers={"agent", "user"}. test_send_message_is_offered_where_this_plugin_says_it_is
# holds the two in sync.
_CARRIER_TALKERS = frozenset({"agent", "user"})


# ─── Voice script ───────────────────────────────────────────────

# Eleven v3 is the model family that performs audio tags; any other model
# reads a bracket aloud.
_AUDIO_TAG_MODEL = "eleven_v3"
# Any square-bracketed span in a script. v3 reads a bracket as direction,
# so one outside AUDIO_TAGS and LANGUAGE_MARKS is dropped rather than left
# for the voice to interpret (any other accent, a sound effect) or to say.
_BRACKET_RE = re.compile(r"\[[^\[\]\n]*\]")


def _voice_script(text: str, model_id: str) -> str:
    """Keep the audio tags and language marks the model performs
    (``plugins.is_audio_tag``, the rule text delivery strips by); drop every
    other bracket."""
    performs_tags = model_id.startswith(_AUDIO_TAG_MODEL)
    dropped: list[str] = []

    def _keep(match: re.Match[str]) -> str:
        if performs_tags and is_audio_tag(match.string, match.start()):
            return match.group(0)
        dropped.append(match.group(0))
        return ""

    script = _BRACKET_RE.sub(_keep, text)
    if dropped:
        log.info(
            "ElevenLabs: dropped %d bracket(s) the %s voice would not perform: %s",
            len(dropped),
            model_id,
            ", ".join(dropped)[:200],
        )
    return script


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


# ─── API errors ─────────────────────────────────────────────────

# Room for ElevenLabs' one-sentence reasons and a validation error or two;
# a proxy's HTML error page is cut here before it reaches a log or the agent.
_API_ERROR_DETAIL_MAX_CHARS = 300


def _api_error_detail(body: object) -> str:
    """The API's own reason for refusing a request, on one line and cut short.

    ElevenLabs answers ``{"detail": {"status": …, "message": …}}``, a request
    that fails validation (422) ``{"detail": [{"loc": […], "msg": …}, …]}``,
    and a body that is not JSON arrives as its text. Any other shape gives "".
    """
    detail: object = body.get("detail") if isinstance(body, dict) else body
    if isinstance(detail, dict):
        detail = detail.get("message")
    elif isinstance(detail, list):
        detail = "; ".join(
            f"{'.'.join(str(part) for part in item.get('loc', ()))}: {item.get('msg', '')}"
            for item in detail
            if isinstance(item, dict)
        )
    if not isinstance(detail, str):
        return ""
    return " ".join(detail.split())[:_API_ERROR_DETAIL_MAX_CHARS]


# The status a 401 carries when the account's characters ran out (observed:
# a 401 with detail.status "quota_exceeded"); ElevenLabs's error
# reference names a 402 for used-up credits.
_QUOTA_EXCEEDED_STATUS = "quota_exceeded"


def _names_used_up_quota(body: object) -> bool:
    """Whether a refusal's ``detail.status`` says the quota is used up."""
    detail = body.get("detail") if isinstance(body, dict) else None
    return isinstance(detail, dict) and detail.get("status") == _QUOTA_EXCEEDED_STATUS


# ─── Config value types ─────────────────────────────────────────

# A value of the wrong TOML type is not caught by the SDK: a string
# per_1k_credits reaches the cost arithmetic and raises TypeError after the
# audio is generated, written and paid for, outside run_plugin_op, and the
# agent reads it as "Invalid arguments for 'tts'". Every key this plugin
# reads is checked here, before any of it is used.
_STRING: tuple[type, ...] = (str,)
_NUMBER: tuple[type, ...] = (int, float)
_INTEGER: tuple[type, ...] = (int,)
_TABLE: tuple[type, ...] = (dict,)

_EXPECTED_NAME: dict[tuple[type, ...], str] = {
    _STRING: "a string",
    _NUMBER: "a number",
    _INTEGER: "a whole number",
    _TABLE: "a table",
}

_CONFIG_TYPES: dict[str, tuple[type, ...]] = {
    "api_key_env": _STRING,
    "api_url": _STRING,
    "default_voice_id": _STRING,
    "default_model_id": _STRING,
    "timeout": _NUMBER,
    "max_words": _NUMBER,
    "max_concurrent": _INTEGER,
    "max_request_chars": _INTEGER,
    "max_reading_chars": _INTEGER,
    "voice": _TABLE,
    "voice.speed": _NUMBER,
    "voice.stability": _NUMBER,
    "voice.similarity_boost": _NUMBER,
    "cost": _TABLE,
    "cost.per_1k_credits": _NUMBER,
    "cost.currency": _STRING,
    "cost.credits_per_char": _TABLE,
}

# The tables whose every value must be of one type, whatever its key: the
# estimate's credits a character, one per model id.
_CONFIG_TABLE_VALUES: dict[str, tuple[type, ...]] = {
    "cost.credits_per_char": _NUMBER,
}


def _type_error(path: str, value: object, expected: tuple[type, ...]) -> str:
    """The message for *value* at *path*, or "" when it is of the *expected* type."""
    # bool subclasses int, and no key here takes a boolean.
    if isinstance(value, bool) or not isinstance(value, expected):
        return (
            f"{path} = {value!r} is {type(value).__name__}, "
            f"expected {_EXPECTED_NAME[expected]}"
        )
    return ""


def _config_table(cfg: Mapping[str, object], path: str) -> Mapping[str, object]:
    """The table at the dotted *path*; empty when a step of it is missing or
    not a table."""
    table: Mapping[str, object] = cfg
    for step in path.split("."):
        inner = table.get(step)
        if not isinstance(inner, dict):
            return {}
        table = inner
    return table


def _config_type_errors(cfg: Mapping[str, object]) -> list[str]:
    """One message per key whose value is not the type the plugin reads it as.

    A key the file omits is no error — each has a code default. A key under a
    table that is not a table is skipped, so a wrong ``[cost]`` is reported
    once rather than once per key beneath it.
    """
    errors: list[str] = []
    for path, expected in _CONFIG_TYPES.items():
        parent, _, key = path.rpartition(".")
        table = _config_table(cfg, parent) if parent else cfg
        if key in table:
            errors.append(_type_error(path, table[key], expected))
    for path, expected in _CONFIG_TABLE_VALUES.items():
        for key, value in _config_table(cfg, path).items():
            errors.append(_type_error(f"{path}.{key}", value, expected))
    return [error for error in errors if error]


# The least value of each whole-number key: max_concurrent 0 would hold every
# call for good, max_request_chars 0 could cut a reading into nothing.
_CONFIG_MINIMUMS: dict[str, int] = {
    "max_concurrent": 1,
    "max_request_chars": 1,
    "max_reading_chars": 0,
}


def _config_range_errors(cfg: Mapping[str, object]) -> list[str]:
    """One message per whole-number key below its least value; run after
    ``_config_type_errors`` found none, so each value present is an int."""
    errors: list[str] = []
    for key, least in _CONFIG_MINIMUMS.items():
        value = cfg.get(key)
        if isinstance(value, int) and value < least:
            errors.append(f"{key} = {value}: it must be at least {least}")
    return errors


# ─── API URL ────────────────────────────────────────────────────

# The SDK's production host. An api_url on it leaves the SDK on its own
# endpoint; a host that merely starts with this name is some other server.
_PRODUCTION_HOST = "api.elevenlabs.io"
# The path segment the SDK puts ahead of every endpoint it calls
# (v1/text-to-speech/<voice_id>), so a base URL must stop short of it.
_API_VERSION_SEGMENT = "v1"


def _sdk_base_url(api_url: str) -> str:
    """The SDK ``base_url`` an ``api_url`` names; "" leaves the SDK on production.

    The base is the scheme, the host and the path up to the first ``/v1``
    segment, without a trailing slash: ``https://proxy.example/v1`` and
    ``https://proxy.example/v1/text-to-speech/{voice_id}`` both give
    ``https://proxy.example``. Raises ValueError for a value that is not an
    http(s) URL with a host (urlsplit raises its own for an unbalanced "[").
    """
    if not api_url:
        return ""
    parts = urlsplit(api_url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("not an http(s) URL with a host")
    # urlsplit lowercases hostname, as hostnames compare.
    if parts.hostname == _PRODUCTION_HOST:
        return ""
    segments = parts.path.split("/")
    if _API_VERSION_SEGMENT in segments:
        segments = segments[: segments.index(_API_VERSION_SEGMENT)]
    return f"{parts.scheme}://{parts.netloc}{'/'.join(segments).rstrip('/')}"


def _cleartext_host(base_url: str) -> str:
    """The host an SDK ``base_url`` sends the API key to unencrypted; "" if none.

    "" for no base URL, for https and for a loopback host: ``localhost``
    itself, or an IP literal in 127.0.0.0/8 or ::1. Any other name counts
    as remote, whatever it starts with (whisper's ``_cleartext_host`` holds
    the same rule for its endpoints).
    """
    parts = urlsplit(base_url)
    host = parts.hostname or ""
    if parts.scheme != "http" or host == "localhost":
        return ""
    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:  # a name, not an IP literal
        return host
    return "" if is_loopback else host


# ─── Credits ────────────────────────────────────────────────────

# ElevenLabs bills credits, and names each request's cost in this response
# header (its API reference: "Access character cost from headers"; the page
# names no unit, so the first renders' log lines prove it against the plan).
_COST_HEADER = "character-cost"
# The estimate's credits a character for a model credits_per_char does not
# name: the list rate of ElevenLabs's v3 and multilingual models
# (elevenlabs.io/pricing), the highest it lists, so the estimate errs high.
_LIST_CREDITS_PER_CHAR = 1.0
# error_type of a row whose credits are that estimate (the response named no
# cost); a row metered by the header has none.
_CREDITS_ESTIMATED = "credits_estimated"


# ─── Module config (set by configure()) ─────────────────────────

_client: Any = None  # elevenlabs.AsyncElevenLabs — optional SDK, None until configured
_api_url: str = ""
_default_voice_id: str = ""
_default_model_id: str = ""
_timeout: float = 60
_max_words: float = 0
_voice_speed: float = 1.0
_voice_stability: float = 0.5
_voice_similarity_boost: float = 0.75
_output_dir: str = ""
_cost_per_1k_credits: float = 0.0
_credits_per_char: dict[str, float] = {}
_cost_currency: str = "USD"
_silent_token: str = ""
_metering: MeteringDB | None = None
_converter: CurrencyConverter | None = None

# ElevenLabs runs as many requests of an account at once as its plan's
# concurrency limit and refuses each one past it with a 429, and one reply's
# tool calls run at once (agentic.py gathers them). So every request of this
# process waits for one of max_concurrent slots. The default is the smallest
# plan's limit (Free, 2): an account that never set the key is never refused
# for it, only slower.
_DEFAULT_MAX_CONCURRENT = 2
_in_flight = asyncio.Semaphore(_DEFAULT_MAX_CONCURRENT)

# A reading (tts with reading=True) is what the user asked to hear in full, in
# one call: a text read out, or the model's own answer asked for at length. It
# is cut at sentence ends into the fewest requests of at most max_request_chars
# characters (eleven_v3 takes 5,000 a request and offers no request stitching,
# so the parts render apart) and refused past max_reading_chars (0: no
# ceiling), the plan being a monthly character budget.
_max_request_chars: int = 5000
_max_reading_chars: int = 0


def configure(
    config: Config | None = None,
    metering: MeteringDB | None = None,
    converter: CurrencyConverter | None = None,
    **_: object,
) -> None:
    """Load plugin config from elevenlabs.toml and create SDK client."""
    global _client, _api_url, _default_voice_id, _default_model_id
    global _timeout, _max_words, _voice_speed, _voice_stability, _voice_similarity_boost
    global _output_dir, _cost_per_1k_credits, _credits_per_char, _cost_currency
    global _silent_token
    global _metering, _converter, _in_flight, _max_request_chars, _max_reading_chars

    _metering = metering
    _converter = converter

    toml_path = Path(__file__).parent / "elevenlabs.toml"
    if not toml_path.exists():
        log.debug("ElevenLabs plugin: no elevenlabs.toml found, plugin inactive")
        mark_unconfigured("elevenlabs")
        return

    with toml_path.open("rb") as f:
        cfg = tomllib.load(f)

    type_errors = _config_type_errors(cfg)
    if type_errors:
        log.warning(
            "ElevenLabs plugin: %s holds a value of the wrong type — %s. "
            "Correct the file; until then the plugin is inactive and its tts "
            "tool is not registered.",
            toml_path,
            "; ".join(type_errors),
        )
        mark_unconfigured("elevenlabs")
        return

    range_errors = _config_range_errors(cfg)
    if range_errors:
        log.warning(
            "ElevenLabs plugin: %s holds a value out of range — %s. Correct the "
            "file; until then the plugin is inactive and its tts tool is not "
            "registered.",
            toml_path,
            "; ".join(range_errors),
        )
        mark_unconfigured("elevenlabs")
        return
    _in_flight = asyncio.Semaphore(cfg.get("max_concurrent", _DEFAULT_MAX_CONCURRENT))
    _max_request_chars = cfg.get("max_request_chars", 5000)
    _max_reading_chars = cfg.get("max_reading_chars", 0)

    api_key_env = cfg.get("api_key_env", "")
    api_key = os.environ.get(api_key_env, "") if api_key_env else ""

    _api_url = cfg.get("api_url", "")
    _default_voice_id = cfg.get("default_voice_id", "")
    _default_model_id = cfg.get("default_model_id", "eleven_v3")
    _timeout = cfg.get("timeout", 60)
    _max_words = cfg.get("max_words", 0)

    voice_cfg = cfg.get("voice", {})
    _voice_speed = voice_cfg.get("speed", 1.0)
    _voice_stability = voice_cfg.get("stability", 0.5)
    _voice_similarity_boost = voice_cfg.get("similarity_boost", 0.75)

    cost_cfg = cfg.get("cost", {})
    _cost_per_1k_credits = cost_cfg.get("per_1k_credits", 0.0)
    _credits_per_char = dict(cost_cfg.get("credits_per_char", {}))
    _cost_currency = cost_cfg.get("currency", "USD")

    if config is not None:
        _output_dir = str(config.http_download_dir)
        Path(_output_dir).mkdir(parents=True, exist_ok=True)
        # Named back to the agent in the tts tool result — the token is what
        # actually suppresses a closing text (pipeline._is_silent), so the
        # instruction has to carry the deployment's own token, not a literal.
        _silent_token = config.silent_token

    if AsyncElevenLabs is None:
        log.warning(
            "ElevenLabs plugin: elevenlabs package not installed — "
            "install with: pip install elevenlabs"
        )
        mark_unconfigured("elevenlabs")
        return
    if not api_key:
        log.warning(
            "ElevenLabs plugin: API key not configured (env var: %s)", api_key_env
        )
        mark_unconfigured("elevenlabs")
        return

    try:
        base_url = _sdk_base_url(_api_url)
    except ValueError as e:
        log.warning(
            "ElevenLabs plugin: %s holds api_url = %r: %s. Correct it, or remove "
            "it for the ElevenLabs production endpoint; until then the plugin is "
            "inactive and its tts tool is not registered.",
            toml_path,
            _api_url,
            e,
        )
        mark_unconfigured("elevenlabs")
        return

    cleartext_host = _cleartext_host(base_url)
    if cleartext_host:
        log.warning(
            "ElevenLabs plugin: api_url %s is cleartext http:// to %s, which is "
            "not a loopback host: the API key and every script cross the network "
            "unencrypted. Acceptable when %s is reachable only on a private "
            "network; otherwise use an https:// api_url.",
            _api_url,
            cleartext_host,
            cleartext_host,
        )
    kwargs: dict[str, Any] = {"api_key": api_key, "timeout": _timeout}
    if base_url:
        kwargs["base_url"] = base_url
    _client = AsyncElevenLabs(**kwargs)
    log.info("ElevenLabs plugin: SDK client initialized")
    mark_configured("elevenlabs", backend="elevenlabs")


# ─── Script length ──────────────────────────────────────────────

# Sessions whose last over-length script was sent back. The next script from
# the same session renders whatever its length, so a turn never dead-ends on
# the check; any script that renders clears the entry. Keyed on the session
# because no turn id reaches a tool: a turn that is sent back and then gives
# up on voice leaves its entry, and that session's next over-length script
# renders unchecked.
_sent_back_sessions: set[str] = set()


def _check_length(script: str) -> None:
    """Send an over-length script back to the model once, before it is billed.

    Counts the words the voice says (audio tags are direction, not words)
    against ``max_words``; 0 is no check. Not checked: a reply the framework
    voices for the model (``tools.is_voicing_reply`` — pipeline._voice_backstop),
    which has nobody left to shorten it, and a call from outside a turn.
    """
    session = dispatching_session()
    if _max_words <= 0 or not session or is_voicing_reply():
        return
    words = len(strip_audio_tags(script).split())
    if words <= _max_words or session in _sent_back_sessions:
        _sent_back_sessions.discard(session)
        return
    _sent_back_sessions.add(session)
    log.info(
        "ElevenLabs: sent a %d-word script back to be shortened (max_words %g)",
        words,
        _max_words,
    )
    raise PluginInvalidInput(
        f"Not rendered: this script is {words} words, and a voice note here stops "
        f"at {_max_words:g}. If the user asked to hear this at length (your whole answer "
        "by voice, or a text read out), send all of it again in one call with "
        "reading: true. Otherwise a note that long is lecturing, not talking: say "
        "the short version and offer the detail as text, then call tts again with it."
    )


# Where a reading may be cut: after a sentence's end mark (and a closing quote
# or bracket after it), in the whitespace that follows.
_SENTENCE_END_RE = re.compile(r"[.!?…][\"'”’»)\]]*\s+")


def _reading_parts(text: str, limit: int) -> list[str]:
    """*text* in the fewest parts of at most *limit* characters, in order, each
    stripped: a part ends at a sentence end; a sentence longer than *limit* is
    cut at its last space within it, and a word longer than that at *limit*."""
    sentences: list[str] = []
    start = 0
    for end in _SENTENCE_END_RE.finditer(text):
        sentences.append(text[start : end.end()])
        start = end.end()
    sentences.append(text[start:])
    parts: list[str] = []
    current = ""
    for sentence in sentences:
        if len((current + sentence).strip()) <= limit:
            current += sentence
            continue
        if current.strip():
            parts.append(current.strip())
        current = sentence.lstrip()
        while len(current.strip()) > limit:
            cut = current.rfind(" ", 0, limit + 1)
            cut = cut if cut > 0 else limit
            parts.append(current[:cut].strip())
            current = current[cut:].lstrip()
    if current.strip():
        parts.append(current.strip())
    return parts


def _part_path(output_file: str, number: int, count: int) -> str:
    """Where part *number* of *count* goes: *output_file* for a single part
    (or "" for a temp file), else its stem numbered."""
    if not output_file or count == 1:
        return output_file
    path = Path(output_file)
    return str(path.with_name(f"{path.stem}-{number}{path.suffix}"))


# ─── Tool function ──────────────────────────────────────────────


async def tool_tts(
    text: str,
    voice_id: str = "",
    model_id: str = "",
    output_file: str = "",
    speed: float = 0.0,
    reading: bool = False,
    ends_turn: bool = False,
) -> dict[str, Any]:
    """Generate speech audio from text: one file, or a reading's parts in order.

    *ends_turn* is the agentic loop's to read (``agentic._ends_turn_on_its_note``):
    the render does not change with it.
    """
    if _client is None:
        raise PluginNotConfigured("ElevenLabs not configured")

    voice_id = voice_id or _default_voice_id
    model_id = model_id or _default_model_id

    if not voice_id:
        raise PluginInvalidInput("No voice_id specified and no default configured")

    text, tldr_lines = _cut_tldr_lines(text)
    if tldr_lines:
        log.info(
            "ElevenLabs: cut %d tl;dr line(s) from the script: nothing spoken carries one",
            tldr_lines,
        )
        if not text.strip():
            raise PluginInvalidInput(_TLDR_ONLY)
    text = _voice_script(text, model_id)
    # A kept v3 tag directs the words after it; with no words it has nothing to direct.
    if not strip_audio_tags(text).strip():
        raise PluginInvalidInput("Nothing to speak: the script holds only tags")

    if reading:
        if _max_reading_chars and len(text) > _max_reading_chars:
            raise PluginInvalidInput(
                f"Not rendered: this reading is {len(text)} characters, and one "
                f"reading stops at {_max_reading_chars}: the voice is paid per "
                "character from a monthly allowance. Read the part that matters, "
                "or send the text as text."
            )
        parts = _reading_parts(text, _max_request_chars)
        # A script sent back for length and then read in full has rendered.
        _sent_back_sessions.discard(dispatching_session())
    else:
        _check_length(text)
        parts = [text]

    if output_file:
        from tools.filesystem import _check_path

        err = _check_path(output_file)
        if err:
            raise PluginInvalidInput(f"Output path not allowed: {output_file}")

    files = await _render_in_order(parts, voice_id, model_id, output_file, speed)
    result = _result(files, len(text))
    if tldr_lines:
        result["text"] = f"{result['text']} {_TLDR_CUT}"
    return result


async def _render_in_order(
    parts: list[str],
    voice_id: str,
    model_id: str,
    output_file: str,
    speed: float,
) -> list[tuple[str, int]]:
    """Render *parts* one after another (one request in flight): each file's
    path and size, in order. A part that fails removes the files of the parts
    before it, so a reading renders whole or leaves nothing behind."""
    files: list[tuple[str, int]] = []
    try:
        for number, part in enumerate(parts, 1):
            files.append(
                await run_plugin_op(
                    "elevenlabs",
                    "tts",
                    _tts_impl,
                    part,
                    voice_id,
                    model_id,
                    _part_path(output_file, number, len(parts)),
                    speed,
                )
            )
    except BaseException:  # removal only: whatever ended the reading propagates
        for path, _ in files:
            Path(path).unlink(missing_ok=True)
        raise
    return files


async def _tts_impl(
    text: str,
    voice_id: str,
    model_id: str,
    output_file: str,
    speed: float = 0.0,
) -> tuple[str, int]:
    """Call ElevenLabs SDK, translate errors to PluginError subclasses; the
    file written and its size.

    ``speed`` of 0.0 means "use the configured ``_voice_speed``"; any
    positive value overrides playback speed for this render only.

    The output file is created only once the audio has arrived, so a failed
    attempt leaves no file behind.

    The request waits for one of the ``max_concurrent`` slots (``_in_flight``)
    and holds it until the audio is in; a retry's backoff in ``run_plugin_op``
    holds none, and the latency recorded leaves the wait out.

    The SDK's raw ``convert`` (``with_raw_response``, for the response's
    headers) raises ``ApiError`` for every non-2xx answer and lets httpx's
    request errors through; both are translated. A render that arrived is
    metered by ``_meter``.
    A 429 is ElevenLabs's rate-limit error (its rate, concurrency and busy
    refusals) and is retried; used-up credits (402, or a 401/403 whose status
    is ``quota_exceeded``) are the quota. Anything else is a defect, not an
    API failure: it propagates unretried to ``ToolRegistry.execute``, which
    logs it with its traceback.
    """
    try:
        voice_settings = VoiceSettings(
            speed=speed if speed > 0 else _voice_speed,
            stability=_voice_stability,
            similarity_boost=_voice_similarity_boost,
        )
        chunks: list[bytes] = []
        async with _in_flight:
            start = time.monotonic()
            async with _client.text_to_speech.with_raw_response.convert(
                voice_id=voice_id,
                text=text,
                model_id=model_id,
                output_format="mp3_44100_128",
                voice_settings=voice_settings,
            ) as response:
                cost_header: str | None = response.headers.get(_COST_HEADER)
                async for chunk in response.data:
                    chunks.append(chunk)
        audio = b"".join(chunks)
    except httpx.TimeoutException as e:
        raise PluginTransient(f"ElevenLabs timed out: {e}") from e
    except httpx.ConnectError as e:
        raise PluginTransient(f"ElevenLabs unreachable: {e}") from e
    except httpx.RequestError as e:
        # A connection dropped mid-audio (ReadError, RemoteProtocolError) and
        # the rest of httpx's request failures.
        raise PluginUpstream(f"ElevenLabs call failed: {type(e).__name__}") from e
    except ApiError as e:
        # 422 arrives as the subclass UnprocessableEntityError.
        status = e.status_code
        reason = _api_error_detail(e.body)
        said = f" — {reason}" if reason else ""
        if status == 402 or (status in (401, 403) and _names_used_up_quota(e.body)):
            raise PluginQuota(f"ElevenLabs quota used up: {status}{said}") from e
        if status in (401, 403):
            raise PluginAuth(f"ElevenLabs auth rejected: {status}{said}") from e
        if status == 429:
            raise PluginTransient(f"ElevenLabs rate limited: {status}{said}") from e
        if status in (400, 422):
            # The one message the agent reads: the API's reason is third-party
            # text, so it goes in the untrusted-content fence.
            fenced = (
                f"\n{wrap_untrusted('ElevenLabs API error', reason)}" if reason else ""
            )
            raise PluginInvalidInput(
                f"ElevenLabs rejected request: {status}{fenced}"
            ) from e
        raise PluginUpstream(f"ElevenLabs HTTP {status}{said}") from e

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
        model=model_id,
        provider="elevenlabs",
        usage=Usage(),
        latency_ms=elapsed_ms,
    )

    if metrics.ENABLED:
        CHARS_TOTAL.labels(voice=voice_id, model=model_id).inc(len(text))

    await _meter(len(text), model_id, cost_header)
    return output_file, len(audio)


def _header_credits(value: str | None) -> float | None:
    """The credits a ``character-cost`` header names: a finite number of 0 or
    more; None for no header or any other text."""
    if value is None:
        return None
    try:
        credits = float(value)
    except ValueError:
        return None
    return credits if math.isfinite(credits) and credits >= 0 else None


async def _meter(chars: int, model_id: str, cost_header: str | None) -> None:
    """Log a render's characters and credits, and meter the credits.

    The credits are the ``character-cost`` header's number, else the script's
    characters at the model's ``credits_per_char`` (``_LIST_CREDITS_PER_CHAR``
    for a model it does not name), and that row is marked
    ``_CREDITS_ESTIMATED``. The row holds the credits as its ``input_tokens``
    (the billed units of the input) and costs them at ``per_1k_credits``. The
    log line carries numbers only, never the header's text.
    """
    reported = _header_credits(cost_header)
    if reported is not None:
        credits = round(reported)
        log.info(
            "ElevenLabs: rendered %d characters on %s, %s %g",
            chars,
            model_id,
            _COST_HEADER,
            reported,
        )
    else:
        rate = _credits_per_char.get(model_id, _LIST_CREDITS_PER_CHAR)
        credits = round(chars * rate)
        log.info(
            "ElevenLabs: rendered %d characters on %s, %s: %d credits estimated "
            "at %g a character",
            chars,
            model_id,
            f"no {_COST_HEADER} header"
            if cost_header is None
            else f"{_COST_HEADER} header not a number",
            credits,
            rate,
        )
    if _metering and _cost_per_1k_credits > 0:
        await _metering.record(
            session_id=dispatching_session(),
            model=model_id,
            provider="elevenlabs",
            usage=Usage(input_tokens=credits),
            cost_rates=[],
            call_type="tts",
            error_type=None if reported is not None else _CREDITS_ESTIMATED,
            cost_override=credits / 1000 * _cost_per_1k_credits,
            currency=_cost_currency,
            converter=_converter,
        )


def _written(files: list[tuple[str, int]], chars: int) -> str:
    """The result's first sentence: the file, or a reading's parts in order."""
    if len(files) == 1:
        path, size = files[0]
        return f"Voice file written to {path} ({size} bytes)."
    listed = ", ".join(f"{path} ({size} bytes)" for path, size in files)
    return (
        f"Voice files written, the reading's {len(files)} parts in order "
        f"({chars} characters): {listed}."
    )


def _result(files: list[tuple[str, int]], chars: int) -> dict[str, Any]:
    """What the turn is told about its voice files, by the talker it runs for.

    The user's own turn is the one whose reply carries the audio to the user, at
    the end of the turn. An agent turn replies silently but is offered
    send_message, so the files still have a way out. Nothing else does: a
    system turn replies silently with no carrier, an operator turn answers
    the agentctl console, which renders no attachment, and a call from
    outside a turn reads "".
    """
    paths = [path for path, _ in files]
    written = _written(files, chars)
    talker = dispatching_talker()
    if talker == _DELIVERING_TALKER:
        return {"text": _user_turn_result(written, len(files)), "attachments": paths}

    if talker in _CARRIER_TALKERS:
        listed = ", ".join(f'"{path}"' for path in paths)
        return {
            "text": (
                f"{written} This turn's reply is silent, so nothing has gone out: "
                f'deliver the audio with send_message(text="", attachments=[{listed}]). '
                "Leave that text empty for conversational voice — fill it only "
                "with a deliverable the user needs on screen (a list, a link, a number, "
                "a file, code). A status line, a sign-off or any restatement is "
                "not a deliverable: it lands on the user's screen as junk under the audio."
            ),
            "attachments": paths,
        }

    one = len(files) == 1
    stays = "The file stays at that path" if one else "The files stay at those paths"
    carriers = " and ".join(sorted(_CARRIER_TALKERS))
    return {
        "text": (
            f"{written} Nothing has gone out and nothing here can send "
            f"{'it' if one else 'them'}: no attachment reaches the user from this "
            "call, and send_message — the only tool that delivers one — is "
            f"offered on {carriers} turns only. {stays}; say in text what you "
            "would have said in the voice."
        ),
        "attachments": paths,
    }


def _user_turn_result(written: str, count: int) -> str:
    """What a user turn is told about its voice file.

    The note goes out with the final reply when the turn ends, and the result
    says the framework sends it: a result that said only that nothing had gone
    out yet read as an open task, and voice-only turns then handed the note
    to send_message themselves — one more model call, and
    the same note a moment sooner. send_message is named only to say so: sent
    mid-turn, a finished note arrives no sooner than the reply would, and an
    acknowledgment before work is send_message's own text, which goes out as
    voice on a voice turn. When the note is the whole answer the turn still
    closes on the deployment's silent token; the caption rules for text beside
    a voice note are unchanged. A reading's parts (*count* above one) are told
    the same in the plural, sent in the order *written* lists them.
    """
    one = count == 1
    them = "it" if one else "them"
    if _silent_token:
        close = (
            f"end the turn by replying with the single token {_silent_token} and "
            f"nothing else — the framework drops that whole message, so it never "
            f"reaches the user."
        )
        alone = (
            f" — your final text reply is that message, under the voice "
            f"note{'' if one else 's'}; no "
            f"tool sends it (run_script and exec only print back to you), and it "
            f"must not carry {_silent_token}, which would drop it"
        )
    else:
        close = "end the turn by writing nothing further."
        alone = ""
    return (
        f"{written} The framework sends {them}{'' if one else ' in that order'} with "
        f"your final reply when this turn ends; you do not send {them} yourself — passing {them} "
        f"to send_message adds a call and sends nothing new. If "
        f"{'that voice note is' if one else 'those voice notes are'} "
        f"the whole answer, then after any quiet bookkeeping (memory, logging) {close} "
        "Any other closing text goes to the user verbatim under the voice, so a status line "
        "('turn complete', 'awaiting a reply'), a goodnight, a sign-off, or any "
        "restatement all land on the user's screen as junk beneath the audio — write none of "
        "them. Put text alongside voice ONLY when it carries distinct content the user will "
        f"scroll back to: a list, a link, a number, a file, code{alone}. "
        "A closing remark is never that; a tl;dr line closing such a text is part of it."
    )


# ─── Tool registration ──────────────────────────────────────────

TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="tts",
        description=(
            "Generate a voice message. Answering the user, the framework sends the "
            "audio with your reply when the turn ends; you do not send it yourself. "
            "On an agent turn the reply is silent, so the file reaches the user only "
            "through send_message — the result says how. "
            "On a system or operator turn, and in a sub-agent, nothing you attach "
            "reaches the user at all. "
            "The script may carry voice-direction "
            "tags, which the voice performs instead of reading: "
            + ", ".join(f"[{tag}]" for tag in AUDIO_TAGS)
            + ". A tag colours what follows it up to the next sentence break: "
            '"[sighs] okay… that one stung." Use one only where you\'d really make '
            "that sound or shift your tone — most lines need none, and an ellipsis "
            "gives a pause. When an English script says a German word or name, put "
            "[german] right before it and [english] right after it, so the voice says "
            "it in German and goes back to English for what follows; [strong German "
            "accent] in place of [german] is the other form. Any other bracket, and "
            "any tl;dr line, is removed before the voice renders. "
            "What the user asked to hear in full goes in one call with all of it and "
            "reading: true, whatever its length: a text read out, or your own answer "
            "when the user asked for it long or in depth by voice; it is never sent back "
            "for length, and comes out in order, as one voice note or, past what the "
            "voice takes in one request, several. "
            "Set ends_turn: true when this note is your whole answer and nothing is left to do or say after it: the turn ends as soon as it is rendered, and the note goes out at once. Leave it out when you will still write text beside it, call another tool, or check the note first. "
            "Tags exist only in the voice: the framework strips them from every text "
            "you send, so never write them there."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "What you say, written for the ear; may carry "
                    "the tags above",
                },
                "voice_id": {
                    "type": "string",
                    "description": "Voice identifier (default: from config)",
                },
                "model_id": {
                    "type": "string",
                    "description": "TTS model (default: from config)",
                },
                "output_file": {
                    "type": "string",
                    "description": "Output file path (default: auto-generated)",
                },
                "speed": {
                    "type": "number",
                    "description": "Playback speed override (default: config). "
                    "Normal 1.02, Emotional 1.00, "
                    "Analytical 1.04.",
                },
                "reading": {
                    "type": "boolean",
                    "description": "true for what the user asked to hear in full: a "
                    "text read out, or your own answer they asked for at length by "
                    "voice (default false)",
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
