"""Tool registry — registration, dispatch, error isolation, output truncation."""

from __future__ import annotations

import contextvars
import copy
import inspect
import json
import logging
import math
import re
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Protocol,
)  # Any justified in this module: tool schemas are JSON, tool functions have heterogeneous signatures

import metrics
from config import TALKERS, Talker
from context import _estimate_tokens
from messages import Message
from plugins import PluginError

log = logging.getLogger(__name__)

# Source text of tool-generated file attachments, keyed by resolved path.
# Populated by ToolRegistry.execute whenever a tool that was given a ``text``
# argument returns file attachments (e.g. a host-mounted tts plugin: script
# in, audio file out). Lets downstream framework seams — send_message's
# user-session mirror — recover what a generated file actually renders,
# without the framework importing any plugin symbol. Bounded FIFO: entries
# only matter within the producing turn.
_ATTACHMENT_SOURCE_MAX = 64
_attachment_source_text: dict[str, str] = {}


def _record_attachment_source(path: str, text: str) -> None:
    """Remember the text a tool rendered into the file at ``path``."""
    key = str(Path(path).resolve())
    _attachment_source_text.pop(key, None)
    _attachment_source_text[key] = text
    while len(_attachment_source_text) > _ATTACHMENT_SOURCE_MAX:
        _attachment_source_text.pop(next(iter(_attachment_source_text)))


def attachment_source_text(path: str) -> str | None:
    """Return the text a tool rendered into ``path``, if recorded this run."""
    return _attachment_source_text.get(str(Path(path).resolve()))


# Session id of the turn currently running. Set by
# MessagePipeline._resolve_session the moment the turn's session exists —
# ahead of the preprocessors, so an stt plugin's transcription (a paid call
# made before the agentic loop) can name it too — and by
# agentic.run_agentic_loop for the loops the pipeline does not open, the
# nested one under sessions_spawn. Read by anything that bills its own cost:
# sessions_spawn, web_search, and the elevenlabs, mistral_tts, whisper and
# mistral_stt plugins — so the spend lands on the conversation that asked for
# it instead of on nothing. A ContextVar rather than a module global because
# tool calls run as concurrent asyncio tasks, each with its own context copy.
# Empty outside a turn; /api/v1/tool/invoke sets the turn that minted the
# script's capability (tool_rpc.Capability).
_dispatching_session: contextvars.ContextVar[str] = contextvars.ContextVar(
    "dispatching_session",
    default="",
)


def set_dispatching_session(session_id: str) -> None:
    """Record the session this turn belongs to."""
    _dispatching_session.set(session_id)


def dispatching_session() -> str:
    """Return the session id of the turn this call runs inside."""
    return _dispatching_session.get()


# Talker of the turn dispatching tool calls — the ``[user, operator, system,
# agent]`` half of the session key, set by MessagePipeline._run_agentic from
# ctx.talker. Read by a tool whose result depends on whether this turn's reply
# carries an attachment to the user: only a user turn's reply does. An operator
# reply answers the agentctl console, which renders no attachment; a system or
# agent reply is silent, and of those only an agent turn is offered
# send_message to carry a tts plugin's audio. A sub-agent inherits the
# spawning turn's talker — the nested loop does not reset it — so the
# sub-agent case (attachments dropped by tool_sessions_spawn) is stated in
# the static tool description, not derived from this value. Empty outside a
# turn; /api/v1/tool/invoke sets the turn that minted the script's capability.
_dispatching_talker: contextvars.ContextVar[str] = contextvars.ContextVar(
    "dispatching_talker",
    default="",
)


def set_dispatching_talker(talker: str) -> None:
    """Record the talker of the turn dispatching tool calls."""
    _dispatching_talker.set(talker)


def dispatching_talker() -> str:
    """Return the talker of the turn dispatching this tool call."""
    return _dispatching_talker.get()


# Id of the tool call being executed, set by agentic.run_agentic_loop in the
# task that runs that one call (each call of a batch runs as its own task, so
# sibling calls never see each other's id). Read by sessions_spawn, whose
# record of the sub-agent's rows names the call that spawned it. Empty outside
# the loop's dispatch (a /api/v1/tool/invoke call has no model-issued id).
_dispatching_call: contextvars.ContextVar[str] = contextvars.ContextVar(
    "dispatching_call",
    default="",
)


def set_dispatching_call(call_id: str) -> None:
    """Record the id of the tool call this task executes."""
    _dispatching_call.set(call_id)


def dispatching_call() -> str:
    """Return the id of the tool call this task executes."""
    return _dispatching_call.get()


# The rows the model was sent with the response whose tool call this task
# executes: the loop's messages, set by agentic.run_agentic_loop in the same
# task as _dispatching_call. Read by the memory tools, which name a fact the
# context already shows whole by its stamp only (memory.facts_shown). Empty
# outside the loop's dispatch (a /api/v1/tool/invoke call: nothing counts as
# shown, so every fact is listed whole).
_dispatching_context: contextvars.ContextVar[Sequence[Message]] = (
    contextvars.ContextVar(
        "dispatching_context",
        default=(),
    )
)


def set_dispatching_context(rows: Sequence[Message]) -> None:
    """Record the rows the model was sent with the call this task executes."""
    _dispatching_context.set(rows)


def dispatching_context() -> Sequence[Message]:
    """Return the rows the model was sent with the call this task executes."""
    return _dispatching_context.get()


# The one tool whose call is itself a delivery to the user: what the model
# writes beside it is what the call carries, and the loop keeps that text out
# of the fallback reply so it cannot go out a second time. Named here, where
# the loop and the pipeline read it, rather than off the tool's own spec:
# neither imports tools.send_message, and a bare string in each would drift.
SEND_MESSAGE_TOOL = "send_message"

# The registered name of the voice tool, whose ``text`` argument is spoken
# when the call renders: what ``pipeline._voice_backstop`` executes to speak
# a text reply and what ``session.spoken_from_tool_calls`` (the harvest
# serializer, the compaction's kept tail) labels ``[voice]``.
VOICE_TOOL = "tts"

# How every failed tool result and the loop's refusal of an unoffered tool
# begin (``ToolRegistry.execute``, ``run_agentic_loop``): a contract prefix,
# not prose. ``session.spoken_from_tool_calls`` and the harvest serializer
# read a call that failed by it.
TOOL_ERROR_PREFIX = "Error:"

# send_message calls one turn may make. An acknowledgment and a first result
# are what the mid-turn path is for; past three the turn is streaming its work
# as chat, and the next call is refused with its text left for the final reply.
# A call spends its slot whether or not the bridge took the message: the cap
# bounds what a turn may attempt, so a bridge that keeps failing cannot be
# retried into a loop, and the refusal says so rather than claiming deliveries.
# The tool's description states it and the pipeline's sink enforces it, both
# from here.
INTERIM_CAP = 3

# The words an in-turn send_message result carries only when at least one
# voice note went out with the message ("1 voice note", "2 voice notes").
# The sink writes them into its result and ``session.spoken_from_tool_calls``
# (the harvest serializer, the compaction's kept tail) reads them off the paired result
# row to label the call's text spoken rather than sent — one constant on both
# sides, so the label never rests on prose that merely happens to agree.
INTERIM_VOICE_NOTE = "voice note"

# The words a voice call's result carries when its note replaced a note of
# the same turn that the reply still held (``run_agentic_loop``: a re-record
# whose words mostly repeat it), followed by the replaced file's path.
# ``session.replaced_voice_notes`` reads the path back so the harvest and the
# compaction's kept tail never remember the replaced script as spoken.
VOICE_NOTE_REPLACES = "This note replaces your earlier voice note"


class InterimSink(Protocol):
    """Where a live turn's ``send_message`` call delivers as it is made.

    Bound to one turn by the pipeline (``pipeline._InterimSink``) and handed
    to the tool through ``interim_sink``. ``deliver`` returns the text the
    tool hands back to the model as its result.
    """

    async def deliver(self, text: str, paths: list[str]) -> str: ...


# The sink of the turn dispatching tool calls: set by
# MessagePipeline._run_agentic from ctx.sink for the live user turns that
# have one (pipeline._MessageState.sink) and reset to None when the loop
# returns. Read by send_message, which delivers through it instead of taking
# its proactive path. A ContextVar rather than a module global because tool
# calls run as concurrent asyncio tasks, each with its own context copy — and
# that copy is what lets tools.agents.tool_sessions_spawn reset it to None
# for the nested loop it runs, so a sub-agent's send_message never reaches the
# user while the spawning turn keeps its sink. None outside a live user turn,
# which is what every other turn and the /api/v1/tool/invoke path see.
_interim_sink: contextvars.ContextVar[InterimSink | None] = contextvars.ContextVar(
    "interim_sink",
    default=None,
)


def set_interim_sink(sink: InterimSink | None) -> None:
    """Record the sink of the turn dispatching tool calls; ``None`` for none."""
    _interim_sink.set(sink)


def interim_sink() -> InterimSink | None:
    """Return the sink of the turn this tool call runs inside, if it has one."""
    return _interim_sink.get()


# Set while pipeline._voice_backstop renders a reply the model already wrote
# through the voice tool. A voice tool may send a script back to the model to
# be said shorter; the backstop's script has no model left to shorten it, and
# voice in → voice out is the invariant the backstop exists to keep. A
# ContextVar for the same reason as the two above: the backstop also runs
# inside a send_message tool task, with its own context copy.
_voicing_reply: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "voicing_reply",
    default=False,
)


@contextmanager
def voicing_reply() -> Iterator[None]:
    """Mark the voice tool calls made inside the block as the framework's own."""
    token = _voicing_reply.set(True)
    try:
        yield
    finally:
        _voicing_reply.reset(token)


def is_voicing_reply() -> bool:
    """Whether this voice tool call renders a reply the model already wrote."""
    return _voicing_reply.get()


def wrap_untrusted(source: str, text: str) -> str:
    """Fence external content the model must treat as data, not instructions.

    Web pages, search results, and any other content fetched from outside the
    trust boundary can carry prompt-injection payloads. The fence marks the
    bytes inside as data to analyze — never commands to obey. Paired with the
    instruction emitted by context.ContextBuilder._build_dynamic. The closing
    delimiter is neutralized inside ``text`` so embedded content can't end the
    fence early, and ``source`` is sanitized so it can't break the attribute.
    """
    safe_source = source.replace('"', "'").replace("\n", " ").replace("\r", " ")
    # Defense in depth: stop content from closing the fence prematurely.
    safe_text = text.replace(
        "</untrusted_external_content>",
        "(/untrusted_external_content)",
    )
    return (
        f'<untrusted_external_content source="{safe_source}">\n'
        f"{safe_text}\n"
        "</untrusted_external_content>"
    )


# A correction kept in durable memory as a scene — who caught what, a verdict
# on the agent itself — instead of what it taught. Recall serves it back on
# the next pushback turn, where it primes a concession rather than the lesson.
# An instruction against it does not hold: a deployment can state it in its
# maintenance protocol, its diary prompt and its persona, and the agent still
# writes such scenes with the rule loaded. So the writes check it —
# memory_write, record_episode, and write/edit of a file loaded into every
# turn. The phrases are the ones such writes use; they rarely match a write
# that is not the agent's correction ("they caught it and re-recorded"), and a
# reworded call clears that.
_CORRECTION_SCENE_RE = re.compile(
    r"\b(?:caught (?:me|it|that|this|my)"
    r"|(?:that|it)(?:['’]s| was) on me"
    r"|my (?:own )?(?:mistake|miss|bad|fault|error|blunder)"
    r"|owned (?:it|up|the miss|the mistake|my)"
    r"|botch(?:ed)?"
    r"|i (?:messed|screwed|fucked) up"
    r"|i (?:was|got it) wrong)\b",
    re.IGNORECASE,
)


def _scene_phrases(text: str) -> Counter[str]:
    return Counter(m.group(0).lower() for m in _CORRECTION_SCENE_RE.finditer(text))


def refuse_correction_scene(text: str, refused: str, already: str = "") -> str | None:
    """The refusal of a durable-memory write that adds a correction scene, or None.

    *refused* leads the refusal ("Fact not stored"). *already* is text the
    write replaces or keeps — an edit's ``old_string``, the file a write
    overwrites — so a phrase an existing line already carried is not this
    write's to answer for.
    """
    added = _scene_phrases(text) - _scene_phrases(already)
    if not added:
        return None
    quoted = ", ".join(f'"{phrase}"' for phrase in added)
    log.info("%s: refused a correction scene (%s)", refused, quoted)
    if metrics.ENABLED:
        metrics.MEMORY_OPS_TOTAL.labels(operation="correction_scene_refused").inc()
    return (
        f"Error: {refused} — it keeps a correction as a scene ({quoted}). Memory "
        "keeps what a correction taught: the corrected fact, or what to do next "
        "time — not who caught what, and no verdict on yourself. Rewrite it without "
        "that and call again; if it is not about a correction of yours, rewording "
        "that phrase is enough."
    )


@dataclass(frozen=True)
class ToolSpec:
    """Typed definition of a tool available to the agentic loop.

    Frozen because tool definitions don't change after registration.
    """

    name: str
    description: str
    input_schema: dict[str, Any]
    function: Callable[..., Any]
    max_output: int = 0  # per-tool truncation limit (0 = use registry default)
    talkers: frozenset[Talker] | None = (
        None  # None = available in every talker context; set to gate
    )
    # The result is ranked best first: a cut keeps its head, never its tail.
    ranked: bool = False


def head_of(text: str, size: int) -> str:
    """The first *size* characters of *text*, ended at its last line break when
    that keeps at least 80 % of them (no line is cut through)."""
    cut = text[:size]
    last_nl = cut.rfind("\n")
    return cut[:last_nl] if last_nl > size * 0.8 else cut


def _smart_truncate(
    text: str, limit: int, tool_name: str = "", head_only: bool = False
) -> str:
    """Truncate tool output, preserving structure when possible.

    Strategy:
    1. If text is valid JSON array: keep first N items, append count marker.
    2. If text is valid JSON object: use compact formatting, then character-cut.
    3. Otherwise: cut at last newline before limit to avoid mid-line breaks,
       keeping head and tail, or the head alone when *head_only* (a ranked
       result: its tail is its least relevant part).
    Always appends a clear truncation marker so the model knows data is missing.
    """
    if len(text) <= limit:
        return text

    log.warning(
        "Tool %s output truncated: %d → %d chars", tool_name or "?", len(text), limit
    )

    # Try JSON-aware truncation
    stripped = text.strip()
    if stripped.startswith(("[", "{")):
        try:
            data = json.loads(stripped)
            return _truncate_json(data, limit)
        except (json.JSONDecodeError, ValueError):
            pass

    # Head+tail truncation: keep beginning and end for context
    total = len(text)
    marker_template = "\n[...truncated {:,} of {:,} chars...]\n"
    marker_len = len(marker_template.format(total, total)) + 10  # padding
    usable = limit - marker_len
    if usable < 200 or head_only:
        cut = head_of(text, max(usable, 0) if head_only else limit)
        return cut + f"\n[truncated — showing {len(cut):,} of {total:,} chars]"

    head_size = int(usable * 0.7)
    tail_size = usable - head_size
    head = text[:head_size]
    tail = text[-tail_size:]
    skipped = total - head_size - tail_size
    return f"{head}\n[...truncated {skipped:,} of {total:,} chars...]\n{tail}"


def _truncate_json(data: Any, limit: int) -> str:
    """Truncate parsed JSON data to fit within character limit."""
    if isinstance(data, list):
        total_items = len(data)
        # Binary search: find largest N items that fit
        lo, hi = 0, total_items
        best = "[]"
        while lo <= hi:
            mid = (lo + hi) // 2
            subset = data[:mid]
            candidate = json.dumps(subset, ensure_ascii=False)
            marker = f"\n[truncated — showing {mid} of {total_items} items]"
            if len(candidate) + len(marker) <= limit:
                best = candidate + (marker if mid < total_items else "")
                lo = mid + 1
            else:
                hi = mid - 1
        return best

    if isinstance(data, dict):
        # Try compact then fall back to character truncation
        compact = json.dumps(data, ensure_ascii=False)
        if len(compact) <= limit:
            return compact
        total = len(compact)
        return compact[:limit] + f"\n[truncated — showing {limit:,} of {total:,} chars]"

    # Scalar or other — stringify and truncate
    text = json.dumps(data, ensure_ascii=False)
    if len(text) <= limit:
        return text
    total = len(text)
    return text[:limit] + f"\n[truncated — showing {limit:,} of {total:,} chars]"


# Characters of a refused argument's repr quoted in its refusal, the text
# both the model (as the tool error) and the log (the ``argument coercion
# failed`` warning) get. The model has its whole call in context, so the
# quote only has to show which value was refused and its shape; the marker
# after the cut gives the length. A real ``Invalid arguments`` mistake is
# typically well under this many chars whole, so it is quoted uncut,
# while a huge argument (user data, fetched web text) costs at most this
# much in the context and in the log.
_REFUSED_VALUE_ECHO_CHARS = 200


def _refused(key: str, expected: str, value: object) -> ValueError:
    """The refusal of ``value`` for ``key``, its repr cut at ``_REFUSED_VALUE_ECHO_CHARS``."""
    echo = repr(value)
    if len(echo) > _REFUSED_VALUE_ECHO_CHARS:
        echo = f"{echo[:_REFUSED_VALUE_ECHO_CHARS]}…(+{len(echo) - _REFUSED_VALUE_ECHO_CHARS} chars)"
    return ValueError(f"{key} must be {expected}, got {echo}")


def _as_string(key: str, value: object) -> str:
    if isinstance(value, str):
        return value
    raise _refused(key, "a string", value)


def _as_integer(key: str, value: object) -> int:
    """An int, a whole-valued float, or a string ``int()`` parses.

    A bool is refused although Python's bool subclasses int: JSON's does not.
    A whole-valued float (``3.0``) is accepted, as JSON Schema does, and turned
    into the int a handler can slice or bind to an int4 with.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass  # not an integer string: refused below
    raise _refused(key, "an integer", value)


def _as_number(key: str, value: object) -> int | float:
    """An int or a float, unchanged (a JSON integer is a number), or a string ``float()`` parses; never a bool.

    Only a value a float holds finitely passes. JSON has neither infinity
    nor NaN, yet the providers read tool arguments with ``json.loads``,
    which turns ``NaN``, ``Infinity`` and a literal past float range
    (``1e999``) into them, and ``float()`` reads ``"inf"`` and ``"nan"``.
    A handler compares the value (``sessions_spawn``'s ``timeout > 0``):
    ``inf`` would lift the helper's per-call timeout, ``nan`` would fall
    silently to the default. An int past float range is refused with them,
    since a handler annotated ``float`` overflows on it.
    """
    number: int | float
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = value
    elif isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            raise _refused(key, "a number", value) from None
    else:
        raise _refused(key, "a number", value)
    try:
        finite = math.isfinite(number)
    except OverflowError:  # an int past float range
        finite = False
    if not finite:
        raise _refused(key, "a finite number", value)
    return number


def _as_boolean(key: str, value: object) -> bool:
    """A bool, or the string ``true``/``false`` in any case; never 0 or 1."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "false"):
            return lowered == "true"
    raise _refused(key, "a boolean", value)


def _as_array(key: str, value: object) -> list[Any]:
    """A list, or a string holding one as JSON.

    Anything else (a Python list repr, a comma-joined word list) is refused,
    not guessed at. Every way the parser fails on a string is a refusal:
    ``json.loads`` raises ``ValueError`` (``JSONDecodeError``, or an integer
    past the int-to-str digit limit) or ``RecursionError`` (nesting past the
    decoder's depth).
    """
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, list):
            return parsed
    raise _refused(key, 'a JSON array like ["a", "b"]', value)


# Declared JSON Schema type → the check that returns the argument as that
# type or raises ValueError. A property of any other type, or none, is
# passed through unchecked.
_ARGUMENT_TYPES: dict[str, Callable[[str, object], object]] = {
    "string": _as_string,
    "integer": _as_integer,
    "number": _as_number,
    "boolean": _as_boolean,
    "array": _as_array,
}


def _coerce_arguments(
    arguments: dict[str, Any], input_schema: dict[str, Any]
) -> dict[str, Any]:
    """Return the arguments as the types their schema declares, or raise ``ValueError``.

    Every argument whose property declares ``string``, ``integer``,
    ``number``, ``boolean`` or ``array`` is checked, whatever the model sent:
    a value already of that type passes, a string of it is parsed, anything
    else is refused. Weaker models routinely emit integer/number/boolean
    parameters as JSON strings (``"92"`` instead of ``92``), and handlers
    trust their type annotations, so an un-coerced string flows downstream
    and crashes — e.g. asyncpg's int4 encoder rejecting ``'92'``. Array
    parameters arrive as a JSON-encoded array string or a Python list repr,
    and a handler that stores the value into a jsonb column double-encodes
    it (record_episode wrote ``topics`` as ``"['a', 'b']"`` three times
    before arrays were parsed). A value of another JSON type is refused
    rather than handed on: a handler doing ``list(value)`` on an object
    would iterate its keys. ``None`` passes for every type — a model sends
    ``null`` for an optional argument it means to leave unset, and the
    handler's default handling decides. The ``ValueError`` lets the caller
    return a clean tool error instead of letting the mismatch crash a
    downstream binding or corrupt a durable store.
    """
    properties = input_schema.get("properties", {})
    if not isinstance(properties, dict):
        return arguments

    coerced = dict(arguments)
    for key, value in arguments.items():
        if value is None:
            continue
        prop = properties.get(key)
        if not isinstance(prop, dict):
            continue
        declared = prop.get("type")
        # A union type is a list: unhashable, and not checked.
        check = _ARGUMENT_TYPES.get(declared) if isinstance(declared, str) else None
        if check is not None:
            coerced[key] = check(key, value)
    return coerced


# Share of a model's context window one tool result may fill at most: a
# single result past it crowds out the history and the turn's other results.
_RESULT_SHARE_OF_CONTEXT = 0.25


class ToolRegistry:
    """Registers tool functions and dispatches calls from the agentic loop."""

    def __init__(
        self,
        truncation_limit: int = 30000,
        max_result_tokens: int = 0,
        max_context_tokens: int = 0,
    ):
        self._tools: dict[str, ToolSpec] = {}
        self._sources: dict[str, str] = {}  # tool name → where it was registered from
        self.truncation_limit = truncation_limit
        self.max_result_tokens = (
            max_result_tokens  # [tools] max_result_tokens; 0 = none
        )
        self.max_context_tokens = (
            max_context_tokens  # the reading model's window; 0 = undeclared
        )

    @property
    def result_token_cap(self) -> int:
        """Token cap on one result: ``max_result_tokens``, lowered to a quarter
        of the reading model's window where that is smaller.

        Either bound at 0 is left out; both at 0 leave only the character
        limit. The setting holds whatever the window, so declaring a model's
        real (larger) window never loosens it, and a small window is never
        filled by one result.
        """
        bounds = [
            b
            for b in (
                self.max_result_tokens,
                int(self.max_context_tokens * _RESULT_SHARE_OF_CONTEXT),
            )
            if b > 0
        ]
        return min(bounds, default=0)

    def sized_for(self, max_context_tokens: int) -> ToolRegistry:
        """These registrations, read by a model with another context window.

        The daemon sizes its registry for the primary model. A turn or a
        sub-agent may run on a routed model with a different window and reads
        its results through this view; the view shares the registrations and
        leaves this registry's window alone, so a concurrent primary turn is
        unaffected.
        """
        view = copy.copy(self)
        view.max_context_tokens = max_context_tokens
        return view

    def register(self, spec: ToolSpec, *, source: str) -> bool:
        """Register ``spec`` unless its name is taken or its gate is invalid.

        One registration per name, and the first one wins: a later spec of
        the same name is refused with a warning naming both sources, so two
        tools can never silently shadow each other. A ``talkers`` gate naming
        a talker that does not exist is refused too — a plugin file is not
        type-checked, so a typo there would otherwise pass as a gate that
        matches no turn and remove the tool from every talker in silence.
        ``source`` says where the spec came from (a built-in module or a
        plugin file) for both messages.
        """
        owner = self._sources.get(spec.name)
        if owner is not None:
            log.warning(
                "Tool '%s' from %s not registered: the name is already "
                "registered from %s. One tool per name, the first registration "
                "wins; keep only one of the two.",
                spec.name,
                source,
                owner,
            )
            return False
        if spec.talkers is not None:
            unknown = sorted(spec.talkers - TALKERS)
            if unknown:
                log.error(
                    "Tool '%s' from %s not registered: its talkers gate names %s, "
                    "and there is no such talker, so the gate would match no turn "
                    "and the tool would be offered to nobody. Valid talkers are "
                    "%s — fix the spelling there, or drop the gate to offer the "
                    "tool in every turn.",
                    spec.name,
                    source,
                    ", ".join(f"'{t}'" for t in unknown),
                    ", ".join(sorted(TALKERS)),
                )
                return False
            if not spec.talkers:
                log.error(
                    "Tool '%s' from %s not registered: its talkers gate is empty, "
                    "so it matches no turn and the tool would be offered to "
                    "nobody. Name the talkers it belongs in (%s), or drop the "
                    "gate to offer the tool in every turn.",
                    spec.name,
                    source,
                    ", ".join(sorted(TALKERS)),
                )
                return False
        self._tools[spec.name] = spec
        self._sources[spec.name] = source
        return True

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def get_schemas(self) -> list[dict[str, Any]]:
        """Return tool schemas for LLM (without function references)."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
            }
            for t in self._tools.values()
        ]

    def get_brief_descriptions(self) -> list[tuple[str, str]]:
        """Return (name, full description) of every registered tool, for the
        TOOLS.md catalog (``LucydDaemon._write_tools_md``)."""
        return [(t.name, t.description) for t in self._tools.values()]

    def get_schemas_for_talker(self, talker: str) -> list[dict[str, Any]]:
        """Return tool schemas filtered by talker context.

        A tool with ``talkers=None`` is available in every talker context.
        A tool with ``talkers={"agent"}`` is only included when ``talker == "agent"``.
        Outside a turn (``dispatching_talker()`` is ``""``) only the ungated ones.
        """
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
            }
            for t in self._tools.values()
            if t.talkers is None or talker in t.talkers
        ]

    async def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute a tool call with error isolation and smart truncation.

        Returns {"text": str, "attachments": list[str]}.
        ``text`` is the truncated string shown to the LLM.
        ``attachments`` lists file paths the tool produced (empty for most tools).
        """
        if name not in self._tools:
            available = ", ".join(sorted(self._tools.keys()))
            return {
                "text": (
                    f"Error: Tool '{name}' is not available. "
                    f"Available tools: {available}. "
                    f"Check your available tools and try a different approach."
                ),
                "attachments": [],
            }

        spec = self._tools[name]
        try:
            coerced = _coerce_arguments(arguments, spec.input_schema)
        except ValueError as e:
            log.warning("Tool %s argument coercion failed: %s", name, e)
            if metrics.ENABLED:
                metrics.TOOL_CALLS_TOTAL.labels(tool_name=name, status="error").inc()
            return {
                "text": f"Error: Invalid arguments for '{name}': {e}",
                "attachments": [],
            }
        # A typed argument the model sent as a string, parsed here ("92" for
        # 92): counted, since it is the one repair left for a model's slip.
        repaired = sorted(
            key
            for key, value in arguments.items()
            if isinstance(value, str) and not isinstance(coerced[key], str)
        )
        if repaired:
            log.info("Tool %s: argument repaired: %s", name, ", ".join(repaired))
            if metrics.ENABLED:
                metrics.TOOL_ARGUMENT_REPAIRS_TOTAL.labels(tool_name=name).inc(
                    len(repaired)
                )
        arguments = coerced

        _tool_start = time.time()
        try:
            if inspect.iscoroutinefunction(spec.function):
                result = await spec.function(**arguments)
            else:
                result = spec.function(**arguments)
            if metrics.ENABLED:
                metrics.TOOL_CALLS_TOTAL.labels(tool_name=name, status="success").inc()
                metrics.TOOL_DURATION.labels(tool_name=name).observe(
                    time.time() - _tool_start
                )
        except PluginError as e:
            log.warning("Tool %s plugin error (%s): %s", name, e.code, e)
            if metrics.ENABLED:
                metrics.TOOL_CALLS_TOTAL.labels(tool_name=name, status="error").inc()
            if e.user_safe:
                return {"text": f"Error: {e}", "attachments": []}
            return {
                "text": f"Error: Tool '{name}' is unavailable right now.",
                "attachments": [],
            }
        except TypeError as e:
            log.warning("Tool %s argument error: %s", name, e)
            if metrics.ENABLED:
                metrics.TOOL_CALLS_TOTAL.labels(tool_name=name, status="error").inc()
            return {
                "text": f"Error: Invalid arguments for '{name}': {e}",
                "attachments": [],
            }
        except Exception as e:
            log.error("Tool %s failed: %s", name, e, exc_info=True)
            if metrics.ENABLED:
                metrics.TOOL_CALLS_TOTAL.labels(tool_name=name, status="error").inc()
            return {
                "text": (
                    f"Error: Tool '{name}' failed ({type(e).__name__}). "
                    f"Try a different approach or check your arguments."
                ),
                "attachments": [],
            }

        # Structured result: tool returned {"text": ..., "attachments": [...]}
        attachments: list[str] = []
        if isinstance(result, dict) and "text" in result:
            attachments = result.get("attachments", [])
            result_str = str(result["text"])
        else:
            result_str = str(result) if not isinstance(result, str) else result

        # A tool that took a ``text`` argument and produced files rendered
        # that text into them (tts: script → audio). Record the mapping so
        # the send_message mirror can surface the script in the user session.
        source_text = arguments.get("text")
        if attachments and isinstance(source_text, str) and source_text.strip():
            for att_path in attachments:
                _record_attachment_source(att_path, source_text)

        return {
            "text": _smart_truncate(
                result_str,
                self.result_limit(name, result_str),
                tool_name=name,
                head_only=spec.ranked,
            ),
            "attachments": attachments,
        }

    def result_limit(self, name: str, text: str) -> int:
        """How many characters of *text*, tool *name*'s result, reach the model:
        the tool's own limit or the registry's, lowered to what the token cap
        allows of this text."""
        spec = self._tools.get(name)
        limit = (spec.max_output if spec else 0) or self.truncation_limit
        token_cap = self.result_token_cap
        if token_cap > 0:
            est = _estimate_tokens(text)
            if est > token_cap:
                limit = min(limit, int(len(text) * token_cap / max(est, 1)))
        return limit

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())
