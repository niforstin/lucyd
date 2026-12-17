"""Plugin runtime: typed errors + execution helper.

Plugins raise typed :class:`PluginError` subclasses on failure so the
framework (tool registry in ``tools/__init__.py``, preprocessor dispatch
in ``pipeline.py``) can emit Prometheus metrics, apply retry policy, and
expose the minimal signal the agent needs — without leaking SDK
internals, HTTP status codes, or exception class names into the agent's
context.

Plugins MUST NOT catch their own exceptions and return error-shaped
strings or dicts. Raise a :class:`PluginError` subclass. See
``docs/plugins.md`` for the full contract.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import metrics

log = logging.getLogger(__name__)


# ─── Preprocessor envelope ────────────────────────────────────────

# Preprocessor signature: fn(text, attachments, config) → (text, attachments).
# A preprocessor claims attachments it handles (returning fewer than it
# received) and leaves the rest for downstream processors or the main
# pipeline. Raises :class:`PluginError` on failure; see pipeline.py for
# the dispatch contract. The pipeline only invokes preprocessors when
# ``attachments`` is a non-empty list, so the function receives
# ``list[Any]`` rather than ``list[Any] | None``.
PreprocessorFn = Callable[
    [str, "list[Any]", Any],
    Awaitable[tuple[str, "list[Any]"]],
]


@dataclass(frozen=True)
class PreprocessorSpec:
    """Typed preprocessor registration.

    Plugins declare ``PREPROCESSORS = [PreprocessorSpec(...)]`` at module
    level; the loader in ``lucyd.py`` collects them, and
    ``MessagePipeline._run_preprocessors`` dispatches in plugin-file
    order.
    """

    name: str
    fn: PreprocessorFn
    critical: bool = False
    fallback_text: str = ""

    @property
    def failure_text(self) -> str:
        """What a critical preprocessor's failure appends to the turn's text:
        ``fallback_text``, or ``[<name> processing failed]`` when it is empty."""
        return self.fallback_text or f"[{self.name} processing failed]"


# ─── STT preprocessor helper ──────────────────────────────────────

TranscribeFn = Callable[[str, str], Awaitable[str]]

# What one attachment's envelope carries when its transcription failed. It
# takes the place of the transcript inside the same wrap, so the turn still
# reads as the voice message it was (``pipeline._VOICE_INBOUND_RE``, which
# gates the voice reply cue and the voice backstop) and the recent-exchange
# brief still strips the metadata (``pipeline._ATTACHMENT_PREFIX_RE``).
_TRANSCRIPTION_UNAVAILABLE = "transcription unavailable"
# What it carries when the transcriber answered with no words
# (:class:`PluginEmptyOutput`). That is a silent recording far more often than
# a fault (a muted mic, a Bluetooth headset), so it names the next step instead of an outage.
_TRANSCRIPTION_NO_SPEECH = (
    "no speech heard: the transcriber worked, and this recording holds no words "
    "it could hear (often a muted or blocked mic); ask for it again"
)


async def transcribe_audio_attachments(
    text: str,
    attachments: list[Any],
    transcribe: TranscribeFn,
) -> tuple[str, list[Any]]:
    """Claim audio/* attachments, transcribe each, append to text.

    Non-audio attachments are returned in the remaining list for downstream
    processors. Callers (STT plugins) supply a ``transcribe(local_path,
    content_type) -> text`` coroutine that owns the backend specifics.

    A failure costs its own attachment and nothing else: that envelope
    carries ``transcription unavailable`` (or, when the transcriber answered
    with no words, ``_TRANSCRIPTION_NO_SPEECH``) and the batch goes on, so a
    transcript already made — and already billed, since a plugin meters
    inside ``transcribe`` before this appends anything — survives a later
    attachment's failure, and a second voice note still gets its turn.
    :class:`PluginNotConfigured` is the one exception. It is raised before
    any backend call and is the same verdict for every attachment in the
    batch, so it propagates whole: the critical-preprocessor dispatch in
    ``pipeline.py`` then applies the plugin's registered ``fallback_text``
    and the operator gets the loud signal a broken plugin deserves.
    """
    remaining: list[Any] = []
    for att in attachments:
        if not att.content_type.startswith("audio/"):
            remaining.append(att)
            continue
        label = "voice message" if att.is_voice else "audio transcription"
        try:
            transcription = await transcribe(att.local_path, att.content_type)
        except PluginNotConfigured:
            raise
        except PluginEmptyOutput as e:
            log.warning(
                "Transcription of %s heard no speech (%s): %s — the "
                "attachment reaches the agent as a silent recording",
                att.local_path,
                e.code,
                e,
            )
            transcription = _TRANSCRIPTION_NO_SPEECH
        except PluginError as e:
            log.warning(
                "Transcription failed for %s (%s): %s — the attachment "
                "reaches the agent as unavailable, the batch continues",
                att.local_path,
                e.code,
                e,
            )
            transcription = _TRANSCRIPTION_UNAVAILABLE
        result = f"[{label}, saved: {att.local_path}]: {transcription}"
        text = f"{text}\n{result}" if text else result
    return text, remaining


# ─── TTS audio tags ───────────────────────────────────────────────

# Voice-direction tags a tts script may carry (Eleven v3 audio tags). They
# belong to the voice alone: a text the user reads never shows them, and
# ``strip_audio_tags`` is how the framework holds that line on every text
# it delivers. The set is closed on purpose — text stripping stays exact
# (a written "[Pause]" cue in a user's talk script is not a tag and is
# left alone, which is why "pause" is not in the list), and elevenlabs.py
# drops any bracket outside it and LANGUAGE_MARKS, so other accent or
# sound-effect tags ("[strong British accent]", "[explosion]") never reach
# that voice. Each entry
# was rendered in an ElevenLabs v3 voice and transcribed: none was read aloud
# (the second row in English and German).
# That is evidence about that voice, not a property of TTS at large: no
# other engine here is known to perform these tags, which is why
# mistral_tts.py strips them out of its script instead of sending them.
# "neutral" is not a tag: an untagged line is the voice's normal delivery.
AUDIO_TAGS: tuple[str, ...] = (
    "laughs",
    "laughs softly",
    "chuckles",
    "giggles",
    "sighs",
    "exhales",
    "gasps",
    "whispers",
    "softly",
    "warmly",
    "playfully",
    "mischievously",
    "sarcastic",
    "curious",
    "excited",
    "sadly",
    "hesitates",
    "serious",
    "angry",
    "annoyed",
    "frustrated",
    "happy",
    "thoughtful",
    "surprised",
    "tired",
    "nervous",
    "calm",
    "crying",
)
# Language marks (Eleven v3). In an English script a German word or name is
# said as English unless a mark directs it: "[german]" right before it,
# "[english]" right after it where English goes on, or the accent form
# ElevenLabs documents for v3, "[strong German accent]" (experimental).
# Unlike AUDIO_TAGS they are not verified by a rendering test: "[german]"
# was rendered by hand on ElevenLabs' page, and ElevenLabs documents no
# "[german]" or "[english]" for v3, so listening to the first voice replies
# is the test. In every other rule they are audio tags
# (is_audio_tag): kept in an Eleven v3 script, cut for any other model and
# by mistral_tts.py, stripped from every text the user reads.
LANGUAGE_MARKS: tuple[str, ...] = (
    "german",
    "english",
    "german accent",
    "strong german accent",
)
# Horizontal space: pads a tag inside its brackets, parts the words of a
# multi-word tag, and surrounds a run of tags.
_HSPACE = r"[ \t]"
# One tag in its brackets, the rule is_audio_tag states. The case flag is
# scoped to the fragment so every pattern built from it carries it.
_AUDIO_TAG = (
    r"(?i:\["
    + _HSPACE
    + "*(?:"
    + "|".join(
        (_HSPACE + "+").join(re.escape(word) for word in tag.split())
        for tag in sorted((*AUDIO_TAGS, *LANGUAGE_MARKS), key=len, reverse=True)
    )
    + ")"
    + _HSPACE
    + r"*\](?!\())"
)
_AUDIO_TAG_RE = re.compile(_AUDIO_TAG)
# A run of adjacent tags with the horizontal space around it, so a run
# leaves one gap (or none) behind rather than one per tag.
_AUDIO_TAG_RUN_RE = re.compile(
    "(?:" + _HSPACE + "*" + _AUDIO_TAG + ")+" + _HSPACE + "*"
)
# Neighbours of a removed run that take no space between them and the text.
_NO_GAP_BEFORE = frozenset("\n([{\"'")
_NO_GAP_AFTER = frozenset("\n.,!?;:…)]}\"'")


def _audio_tag_gap(match: re.Match[str]) -> str:
    text = match.string
    before = text[match.start() - 1] if match.start() > 0 else "\n"
    after = text[match.end()] if match.end() < len(text) else "\n"
    return "" if before in _NO_GAP_BEFORE or after in _NO_GAP_AFTER else " "


def is_audio_tag(text: str, start: int) -> bool:
    """Whether the bracket opening at ``text[start]`` is one of :data:`AUDIO_TAGS`
    or :data:`LANGUAGE_MARKS`.

    The one rule both uses of the lists share: :func:`strip_audio_tags`
    removes exactly these brackets from a text and elevenlabs.py keeps
    exactly these in an Eleven v3 script, so no delivered text shows a tag
    the voice would have performed. Case is ignored, and spaces or tabs may
    pad the words and separate those of a multi-word tag
    (``[ Laughs  softly ]``); the words themselves are exact, so ``[Pause]``,
    ``[Name]`` and ``[laughing]`` are not tags. A bracket followed by ``(``
    is a markdown link, never a tag, which is why this takes the text and a
    position rather than the bracket alone.
    """
    return _AUDIO_TAG_RE.match(text, start) is not None


def strip_audio_tags(text: str) -> str:
    """Remove every audio tag (:func:`is_audio_tag`) from text meant to be read.

    ``"[sighs] okay [laughs softly] fine."`` → ``"okay fine."``: a tag at a
    line edge or against punctuation leaves no space behind; between two
    words it leaves one. Anything else — markdown links, ``[Name]``
    placeholders, other brackets — is untouched.
    """
    return _AUDIO_TAG_RUN_RE.sub(_audio_tag_gap, text)


# ─── tl;dr lines: text only ───────────────────────────────────────

# A line that opens with a tl;dr: the bottom line a text closes on, in any
# case and spelling ("TL;DR:", "tldr -", "tl; dr") and behind markdown or a
# list marker ("**tl;dr:**", "> tl;dr", "- tl;dr"). It is written for the eye,
# and nothing spoken carries one: the voice backstop keeps a text's closing
# tl;dr on screen (pipeline._split_for_ear) and each tts plugin cuts every
# such line from its script. A tl;dr named inside a line is speech. The
# plugins hold this pattern as their own copy, not by import: a synced plugin
# also runs on the image before (a rollback), which need not have it.
_TLDR_LINE_RE = re.compile(r"[ \t>*_~#•-]*tl;?[ \t]?dr(?![a-z0-9]).*", re.IGNORECASE)


def is_tldr_line(line: str) -> bool:
    """Whether one line (no newline in it) opens with a tl;dr."""
    return _TLDR_LINE_RE.fullmatch(line) is not None


# ─── Typed errors ──────────────────────────────────────────────────


class PluginError(Exception):
    """Base class for plugin-raised errors.

    Subclasses declare a stable ``code`` (used as a Prometheus label),
    a ``retryable`` flag (whether the framework should retry), and a
    ``user_safe`` flag (whether the message can be shown to the agent
    verbatim — otherwise the framework replaces it with an opaque
    "unavailable" string).
    """

    code: str = "plugin_error"
    retryable: bool = False
    user_safe: bool = False

    def __init__(self, message: str = "") -> None:
        super().__init__(message or type(self).__name__)


class PluginNotConfigured(PluginError):
    """Plugin is not set up (missing API key, no TOML, disabled).

    Operator must fix; the agent should see "unavailable".
    """

    code = "not_configured"


class PluginInvalidInput(PluginError):
    """Caller supplied invalid arguments to a plugin operation.

    The message IS propagated to the agent so it can correct its call
    (e.g., "voice_id 'foo' not found, no default configured").
    """

    code = "invalid_input"
    user_safe = True


class PluginTransient(PluginError):
    """Transient network/connection failure. Framework retries."""

    code = "transient"
    retryable = True


class PluginUpstream(PluginError):
    """Upstream API returned 5xx or malformed response. Framework retries."""

    code = "upstream"
    retryable = True


class PluginAuth(PluginError):
    """Authentication failed (401, invalid token). Not retryable."""

    code = "auth_failed"


class PluginQuota(PluginError):
    """Quota or rate limit exhausted (429, credits empty). Not retryable."""

    code = "quota_exceeded"


class PluginEmptyOutput(PluginError):
    """Plugin returned empty result where one was expected (e.g., empty STT)."""

    code = "empty_output"


# ─── Execution helper ─────────────────────────────────────────────


T = TypeVar("T")


async def run_plugin_op(
    plugin: str,
    operation: str,
    fn: Callable[..., Awaitable[T]],
    *args: object,
    retry_max: int = 2,
    retry_backoff: float = 1.0,
    **kwargs: object,
) -> T:
    """Execute a plugin operation with retry policy + Prometheus emission.

    ``fn`` must be an async callable that raises :class:`PluginError`
    subclasses on failure. Retryable errors are retried up to
    ``retry_max`` times with ``retry_backoff`` seconds between attempts.
    The final exception is re-raised after exhaustion — the caller
    decides what the agent sees.

    Emits on every call:
        - ``lucyd_plugin_calls_total{plugin, operation, status, code}``
        - ``lucyd_plugin_duration_seconds{plugin, operation}``

    Emits per retry:
        - ``lucyd_plugin_retries_total{plugin, operation, code}``
    """
    start = time.monotonic()
    attempt = 0
    while True:
        try:
            result = await fn(*args, **kwargs)
        except PluginError as e:
            if e.retryable and attempt < retry_max:
                attempt += 1
                if metrics.ENABLED:
                    metrics.PLUGIN_RETRIES_TOTAL.labels(
                        plugin=plugin,
                        operation=operation,
                        code=e.code,
                    ).inc()
                log.warning(
                    "Plugin %s.%s retry %d/%d after %s: %s",
                    plugin,
                    operation,
                    attempt,
                    retry_max,
                    e.code,
                    e,
                )
                await asyncio.sleep(retry_backoff)
                continue
            if metrics.ENABLED:
                metrics.PLUGIN_CALLS_TOTAL.labels(
                    plugin=plugin,
                    operation=operation,
                    status="error",
                    code=e.code,
                ).inc()
                metrics.PLUGIN_DURATION.labels(
                    plugin=plugin,
                    operation=operation,
                ).observe(time.monotonic() - start)
            raise
        else:
            if metrics.ENABLED:
                metrics.PLUGIN_CALLS_TOTAL.labels(
                    plugin=plugin,
                    operation=operation,
                    status="success",
                    code="",
                ).inc()
                metrics.PLUGIN_DURATION.labels(
                    plugin=plugin,
                    operation=operation,
                ).observe(time.monotonic() - start)
            return result


# One plugin's health: the state its ``configure()`` declared, plus the names
# the loader went on to register from it. ``configured`` answers "did this
# plugin's setup succeed"; only ``tools`` and ``preprocessors`` answer "is any
# of it in use" — a plugin none of whose tools is in ``[tools] enabled`` is
# configured and registers nothing.
PluginHealth = dict[str, str | bool | list[str]]

_plugin_state: dict[str, PluginHealth] = {}


def mark_configured(plugin: str, backend: str = "") -> None:
    """Signal that the plugin finished ``configure()`` successfully.

    Records the plugin in the in-process state registry and sets the
    :data:`metrics.PLUGIN_CONFIGURED` gauge to 1. Plugins call this at
    the end of their ``configure()`` once all credentials and SDK
    clients are wired. Dashboards and the ``/api/v1/plugins`` endpoint
    use this to show the set of active plugins per deployment.

    Registration happens after ``configure()``, so the record starts with
    empty ``tools`` and ``preprocessors``; the loader fills them through
    :func:`record_registrations`.
    """
    _plugin_state[plugin] = {
        "configured": True,
        "backend": backend,
        "tools": [],
        "preprocessors": [],
    }
    if metrics.ENABLED:
        metrics.PLUGIN_CONFIGURED.labels(plugin=plugin, backend=backend).set(1)


def mark_unconfigured(plugin: str, backend: str = "") -> None:
    """Signal that the plugin is inactive (no config, missing creds).

    Records inactive state in the registry and sets the
    :data:`metrics.PLUGIN_CONFIGURED` gauge to 0. Called from the
    ``configure()`` early-return paths so dashboards and the health
    endpoint correctly distinguish inactive plugins from uninstalled
    ones (the latter don't appear in the registry at all). An inactive
    plugin registers no tools; the loader registers only a critical
    preprocessor of it whose name no configured plugin took, and names it
    through :func:`record_registrations`.
    """
    _plugin_state[plugin] = {
        "configured": False,
        "backend": backend,
        "tools": [],
        "preprocessors": [],
    }
    if metrics.ENABLED:
        metrics.PLUGIN_CONFIGURED.labels(plugin=plugin, backend=backend).set(0)


def record_registrations(
    plugin: str,
    tools: Sequence[str],
    preprocessors: Sequence[str],
) -> None:
    """Record the names the loader registered from this plugin.

    ``LucydDaemon._init_tools`` calls this once per plugin file, after
    registering, so health says what the plugin contributes rather than only
    that its setup succeeded: a configured plugin whose tools are all missing
    from ``[tools] enabled``, and one that lost a duplicate name to an earlier
    file, both report empty lists.

    A plugin that declared neither state is absent from the registry and stays
    absent — the loader warns about that contract breach on its own.
    """
    state = _plugin_state.get(plugin)
    if state is None:
        return
    state["tools"] = list(tools)
    state["preprocessors"] = list(preprocessors)


def list_plugin_health() -> list[PluginHealth]:
    """Return {name, configured, backend, tools, preprocessors} per plugin.

    Order is alphabetical by plugin name. Only plugins that called
    ``mark_configured`` or ``mark_unconfigured`` appear — so unloaded
    plugins are absent rather than listed as ``configured: false``.
    """
    return [{"name": name, **state} for name, state in sorted(_plugin_state.items())]


def plugin_health(name: str) -> PluginHealth | None:
    """Return health for a single plugin, or None if the plugin is unknown."""
    state = _plugin_state.get(name)
    if state is None:
        return None
    return {"name": name, **state}
