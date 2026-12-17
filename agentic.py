"""Provider-agnostic agentic tool-use loop.

The core of the agent. Takes a provider, messages, tools, and loops
until a response carries no tool calls (max_turns, the cost cap or a
refusal end it sooner).

run_single_shot: one model call, no tools (for constrained models).
run_agentic_loop: multi-turn tool-use loop (think, act, observe, repeat).
"""

from __future__ import annotations

import asyncio
import difflib
import inspect
import json
import logging
import random
import time
import uuid
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import metrics
from messages import (
    Message,
    ToolResultEntry,
    ToolResultsMessage,
    mark_turn_opener,
)
from plugins import strip_audio_tags

from providers import (
    CacheScope,
    CostContext,
    LLMProvider,
    LLMResponse,
    ModelRefusal,
    SystemPrompt,
    ToolCall,
)
from tools import (
    SEND_MESSAGE_TOOL,
    VOICE_NOTE_REPLACES,
    VOICE_TOOL,
    ToolRegistry,
    set_dispatching_call,
    set_dispatching_context,
    set_dispatching_session,
)
from log_utils import redact_content

log = logging.getLogger(__name__)


# How often the loop consults final_nudge: each answer buys one more turn, and
# the second consultation lets a re-ask whose own round raised a new question
# ask that once (pipeline._final_nudge: the facts a pass's re-ask round wrote
# near). Never more, so no caller can keep a loop going.
_MAX_FINAL_NUDGES = 2


# ─── Loop Configuration ──────────────────────────────────────────


@dataclass(frozen=True)
class LoopConfig:
    """Configuration bundle for the agentic loop.

    Groups max_turns, timeout, retry, cost, and behavior tuning params
    that always travel together through the call chain.
    """

    max_turns: int = 25
    timeout: float = 120.0
    api_retries: int = 3
    api_retry_base_delay: float = 1.0
    max_cost: float = 0.0
    tool_success_warn_threshold: float = 0.5
    trace_id: str = ""
    # Identical-call repeats before a wedge nudge fires. 0 disables. The
    # dataclass default is off; production policy is set from config (see
    # pipeline.py / config.loop_guard_repeat_limit).
    loop_guard_repeat_limit: int = 0


@dataclass
class LoopGuard:
    """Detects a wedged agentic loop and yields a one-shot nudge.

    The loop already caps turns and cost; this catches the narrower failure
    where the model re-issues an identical, non-progressing call (a failing
    ``exec``, a ``read`` of a missing file) and would otherwise burn the budget
    on it. Stateful across one loop run — one instance per ``run_agentic_loop``
    call. Advisory only: it never blocks a call, it asks the model to change
    approach. Keying on (tool, args) catches the real pattern (the model
    repeating the exact same call); content is not hashed.
    """

    repeat_limit: int = 0
    _counts: dict[tuple[str, str], int] = field(default_factory=dict)
    _nudged: set[tuple[str, str]] = field(default_factory=set)

    def observe(
        self, tool_name: str, arguments: dict[str, Any], content: str
    ) -> str | None:
        """Record one tool result; return a nudge the first time a (tool, args)
        signature reaches ``repeat_limit`` repeats, else ``None``. ``content`` is
        accepted for symmetry with the loop's result entries but is not part of
        the signature. Disabled when ``repeat_limit <= 0``.
        """
        if self.repeat_limit <= 0:
            return None
        sig = (tool_name, json.dumps(arguments, sort_keys=True, default=str))
        self._counts[sig] = self._counts.get(sig, 0) + 1
        if self._counts[sig] < self.repeat_limit or sig in self._nudged:
            return None
        self._nudged.add(sig)
        return (
            f"[system: You have called {tool_name} with identical arguments "
            f"{self._counts[sig]} times with the same result. This is not making "
            f"progress. Change the arguments, try a different tool, or stop and "
            f"explain what is blocking you.]"
        )


# (configured, served) pairs already logged: an API that serves another model than the one asked for (an alias
# moved, a fallback, a retirement redirect) is logged once per pair and process; every metering row carries it.
_SERVED_OTHER: set[tuple[str, str]] = set()


def _last_message_id(messages: list[Message]) -> str:
    """The API's id of the last answer in *messages* (``LLMResponse.message_id``), "" when none carries one.

    The response this request extends: the previous call of the turn, else
    the conversation's last answer; a provider's cache diagnostics compare
    the request with it.
    """
    for msg in reversed(messages):
        if msg["role"] == "agent":
            return msg.get("message_id", "")
    return ""


async def _call_provider_with_retry(
    provider: LLMProvider,
    system: SystemPrompt,
    fmt_messages: list[
        dict[str, Any]
    ],  # Any justified: provider-formatted message dicts
    fmt_tools: list[dict[str, Any]],  # Any justified: provider-formatted tool schemas
    *,
    cfg: LoopConfig,
    trace_id: str,
    previous_message_id: str = "",
) -> LLMResponse:
    """Call the provider with retry.

    Shared by both run_single_shot and run_agentic_loop. Handles:
    - Retry with exponential backoff + jitter for transient errors
    - Timeout enforcement
    """
    last_exc: BaseException | None = None
    _model = getattr(provider, "model", "")
    _prov = getattr(provider, "provider_name", "")

    for attempt in range(1 + cfg.api_retries):
        _api_start = time.time()
        try:
            response = await asyncio.wait_for(
                provider.complete(
                    system,
                    fmt_messages,
                    fmt_tools,
                    # Named only when a row carries one (Anthropic's
                    # cache diagnostics); a provider ignores what it
                    # does not read.
                    **(
                        {"previous_message_id": previous_message_id}
                        if previous_message_id
                        else {}
                    ),
                ),
                timeout=cfg.timeout,
            )
            response._api_latency_ms = int((time.time() - _api_start) * 1000)
            response.model = (
                response.model or _model
            )  # a provider that reports none: the one asked for
            if (
                response.model != _model
                and (_model, response.model) not in _SERVED_OTHER
            ):
                _SERVED_OTHER.add((_model, response.model))
                log.warning(
                    "[%s] %s served model %s for the configured %s",
                    trace_id[:8],
                    _prov,
                    response.model,
                    _model,
                )
            metrics.record_api_call(
                response.model,
                _prov,
                response.usage,
                latency_ms=response._api_latency_ms,
            )
            return response
        except TimeoutError:
            log.error("[%s] API call timed out after %.0fs", trace_id[:8], cfg.timeout)
            if metrics.ENABLED:
                metrics.API_CALLS_TOTAL.labels(
                    model=_model, provider=_prov, status="timeout"
                ).inc()
            raise
        except Exception as exc:
            log.warning(
                "[%s] API error: %s: %s",
                trace_id[:8],
                type(exc).__name__,
                str(exc)[:200],
            )
            if metrics.ENABLED:
                metrics.API_CALLS_TOTAL.labels(
                    model=_model, provider=_prov, status="error"
                ).inc()
            if not is_transient_error(exc) or attempt >= cfg.api_retries:
                raise
            delay = cfg.api_retry_base_delay * (2**attempt) * (0.5 + random.random())  # noqa: S311 — jitter for backoff timing
            log.warning(
                "[%s] Transient API error (attempt %d/%d): %s — retrying in %.1fs",
                trace_id[:8],
                attempt + 1,
                cfg.api_retries + 1,
                exc,
                delay,
            )
            last_exc = exc
            if metrics.ENABLED:
                metrics.API_RETRIES_TOTAL.labels(model=_model, provider=_prov).inc()
            await asyncio.sleep(delay)

    raise last_exc  # type: ignore[misc]  # loop always runs ≥1 iteration; last_exc is set on retry path


async def run_single_shot(
    provider: LLMProvider,
    system: SystemPrompt,
    messages: list[Message],
    tools: list[dict[str, Any]],  # ignored; Any justified: tool schema dicts
    tool_executor: ToolRegistry,  # ignored
    config: LoopConfig | None = None,
    cost: CostContext | None = None,
    on_response: Callable[[LLMResponse], Any]
    | None = None,  # Any justified: may be sync or async
    on_tool_results: Callable[[ToolResultsMessage], Any]
    | None = None,  # Any justified: may be sync or async
    cache_scope: CacheScope = "loop",
    trailer: str = "",
) -> LLMResponse:
    """Single model call, no tools. For constrained models or simple queries."""
    cfg = config or LoopConfig()
    cc = cost if cost else CostContext.none()
    trace_id = cfg.trace_id or str(uuid.uuid4())

    mark_turn_opener(messages)
    fmt_messages = provider.format_messages(
        messages, cache_scope=cache_scope, trailer=trailer
    )

    response = await _call_provider_with_retry(
        provider,
        system,
        fmt_messages,
        [],
        cfg=cfg,
        trace_id=trace_id,
        previous_message_id=_last_message_id(messages),
    )
    declined = response.stop_reason == "refusal"

    if cc.metering and cc.cost_rates:
        latency = getattr(response, "_api_latency_ms", None)
        response.total_cost = await cc.metering.record(
            session_id=cc.session_id,
            model=response.model,
            provider=cc.provider_name,
            usage=response.usage,
            cost_rates=cc.cost_rates,
            call_type=cc.call_type,
            trace_id=trace_id,
            latency_ms=latency,
            success=not declined,
            error_type="refusal" if declined else None,
            converter=cc.converter,
            currency=cc.currency,
            key_env=response.key_env,
            cache_miss_reason=response.cache_miss_reason,
            input_transformations=response.input_transformations,
            refusal_category=response.refusal_category,
        )
    if declined:
        raise ModelRefusal("model declined the request (stop_reason=refusal)")

    messages.append(response.to_internal_message(provider.model))

    if on_response:
        await on_response(response) if inspect.iscoroutinefunction(
            on_response
        ) else on_response(response)

    return response


def _drop_unanswered_hints(messages: list[Message], loop_start: int) -> None:
    """Pop the synthetic ``[system: …]`` rows this loop appended last.

    Each hint is written for the next call to read. On the way out no
    recorded response answers the ones at the end: the turn cap stops the
    loop behind them, and a cost-capped or empty response is never
    appended. Left last, such a row makes the session's next user message
    raise ``ConsecutiveRoleError``. Rows before ``loop_start`` belong to
    the caller — the turn's own user row, which may be synthetic (the
    diary prompt) and is already persisted — and are never touched.
    """
    while len(messages) > loop_start:
        last = messages[-1]
        if not (last["role"] == "user" and last.get("synthetic", False)):
            return
        messages.pop()


# The word-sequence ratio (difflib) at which a voice script re-records a note
# of the same turn rather than adds one: a re-record of a rendered note scores
# well above it (around 0.85-0.9), two distinct notes of one turn far below
# (0.16 or less).
_RE_RECORD_RATIO = 0.6


def _ends_turn_on_its_note(
    calls: list[ToolCall],
    results: list[ToolResultEntry],
    rendered: list[tuple[ToolResultEntry, str, str]],
    attachments: list[str],
) -> bool:
    """True when the step's voice notes are all marked ``ends_turn``, each rendered and still riding on the reply, and no call of the step failed.

    The model says the note is its whole answer (``tts`` ``ends_turn``); the
    step's other calls (a ``memory_write`` beside the note) have run by now,
    so the framework ends the turn on it once each note became a file the
    reply carries. A refused, failed or repeated render, a reading, an
    unmarked note, a call beside it that failed (the model reads the failure), or a
    note already delivered keeps the turn going.
    """
    notes = [tc for tc in calls if tc.name == VOICE_TOOL]
    return (
        bool(notes)
        and all(
            tc.arguments.get("ends_turn") is True
            and tc.arguments.get("reading") is not True
            for tc in notes
        )
        and len(rendered) == len(notes)
        and all(path in attachments for _, _, path in rendered)
        and not any(entry["content"].startswith("Error:") for entry in results)
    )


def _re_records(words: str, earlier: str) -> bool:
    """Whether *words* mostly repeat *earlier* (both ``_spoken_words``)."""
    return (
        difflib.SequenceMatcher(
            None, earlier.split(), words.split(), autojunk=False
        ).ratio()
        >= _RE_RECORD_RATIO
    )


def _spoken_words(arguments: dict[str, Any]) -> str:
    """The words a voice call says, as a repeat is matched: audio tags
    stripped (direction, not words), whitespace-collapsed, case-folded —
    exact matching, nothing fuzzy. "" for a call without a text."""
    text = arguments.get("text")
    return (
        " ".join(strip_audio_tags(text).split()).casefold()
        if isinstance(text, str)
        else ""
    )


async def run_agentic_loop(
    provider: LLMProvider,
    system: SystemPrompt,
    messages: list[Message],
    tools: list[dict[str, Any]],  # Any justified: tool schema dicts
    tool_executor: ToolRegistry,
    config: LoopConfig | None = None,
    cost: CostContext | None = None,
    on_response: Callable[[LLMResponse], Any]
    | None = None,  # Any justified: may be sync or async
    on_tool_results: Callable[[ToolResultsMessage], Any]
    | None = None,  # Any justified: may be sync or async
    on_status: Callable[[str], Awaitable[None]] | None = None,
    cache_scope: CacheScope = "loop",
    trailer: str = "",
    final_nudge: Callable[[LLMResponse], str | None] | None = None,
    delivered_paths: Callable[[], Collection[str]] | None = None,
    pending_attachments: Callable[[list[str], bool], None] | None = None,
    voice_guard: Callable[[str], Awaitable[str | None]] | None = None,
    withheld: frozenset[str] = frozenset(),
) -> LLMResponse:
    """Run the provider-agnostic agentic loop.

    Args:
        provider: LLM provider instance.
        system: Formatted system prompt (provider-specific format).
        messages: Conversation messages in internal format. The loop
            appends this turn's rows in place and never returns with one
            of its own synthetic rows last (``_drop_unanswered_hints``).
        tools: Tool schemas in generic format — the list sent to the API.
            The loop executes only those of them the turn offers (all but
            *withheld*); a call naming any other tool, registered or not,
            gets an error result and does not run.
        tool_executor: ToolRegistry for executing tool calls.
        config: LoopConfig bundle (turns, timeout, retries, cost limits, behavior flags).
        cost: CostContext bundle (metering, session_id, model_name, cost_rates).
        on_response: Callback(response) after each LLM response.
        on_tool_results: Callback(results_msg) after each tool execution.
        on_status: Awaited with a one-line status ("Running tools: read...")
            before each step's tools run: the operator chat stream's ``status``
            event (``MessagePipeline.process_message``).
        cache_scope: TTL class of this turn's cache breakpoints (providers.CacheScope);
            must match what ``system`` was formatted with.
        trailer: Per-turn text (memory recall, image note) the provider places
            behind its last cache breakpoint on every iteration. Never added
            to ``messages`` — the persisted transcript stays byte-identical
            to what the cache entries hold.
        final_nudge: Consulted on a turn the loop would return, with that
            response, at most ``_MAX_FINAL_NUDGES`` (2) times in a loop and
            only with a turn left to answer it. Returning a string hands it to
            the model as a synthetic ``[system: …]`` user row (not a
            ``notice``: it follows the final reply, where no wire takes a
            system message) and buys one more turn, whose answer becomes the
            reply unless the second consultation asks again; ``None`` returns
            as-is. A callback with one question returns ``None`` when it is
            consulted again. The same doctrine as ``LoopGuard``: it asks, it
            never suppresses, and the model keeps the last word.
        delivered_paths: The attachment paths a turn's ``send_message`` calls
            have handed to the bridge, confirmed or not (the pipeline's
            interim sink: a timed-out upload is still uploading). Read after
            every tool batch: each path it names leaves the reply's
            attachments, so ``final_nudge`` and the delivery layer see only
            what the final reply itself carries. With it given, a voice call
            whose words an earlier batch already rendered renders nothing:
            its result names that file and whether it already went out.
        pending_attachments: Told, before every tool batch runs, the
            attachments the reply carries so far, in the order the tools
            produced them, and whether the batch makes a voice call. The
            pipeline's interim sink sends them ahead of a ``send_message`` in
            that batch, so a message the model hands out later never reaches
            the user before a file it produced earlier, and on a voice turn it
            leaves a text message as text when a voice note of the model's is
            held or in the making.
        voice_guard: Asked with a voice call's script before the call runs:
            a text answers the call in its place and nothing is rendered,
            ``None`` lets it render. The pipeline's ``_guard_voice`` (when
            ``[bridges] exit_socket`` names an exit filter): a voice note is
            opaque to the bridge's filter, so a script with third-party data
            goes out as text, or not at all.
        withheld: Names in *tools* the turn does not offer (the pipeline's
            ``send_message`` where nobody listens): sent in the list, removed
            by the request after the turn's row, never executed.

    Returns:
        Final LLMResponse from the loop. response.text is the final
        turn's text, or intermediate text from earlier turns if the
        final turn produced none. Text written beside a ``send_message``
        call is what that call delivered and never becomes the fallback.
    """
    cfg = config or LoopConfig()
    cc = cost if cost else CostContext.none()
    # This loop's session, for a tool that bills its own cost. A turn's
    # session is already published by MessagePipeline._resolve_session, and
    # a sub-agent's cost context carries the spawning turn's id, so both
    # write the same value here; a loop started outside a turn gets it from
    # its own cost context and nowhere else.
    set_dispatching_session(cc.session_id)
    guard = LoopGuard(repeat_limit=cfg.loop_guard_repeat_limit)
    trace_id = cfg.trace_id or str(uuid.uuid4())
    max_turns = max(1, cfg.max_turns)
    max_cost = cfg.max_cost
    fmt_tools = provider.format_tools(tools, withheld) if tools else []
    # Dispatch is checked against the names this loop offers: the list sent
    # to the API less what the turn withholds (the request removes those
    # after the turn's row, UserMessage.turn_withheld). Offering filters
    # ([tools] subagent_deny, ToolSpec.talkers) only decide what the model is
    # told about; a model can still name a registered tool it was never
    # offered, and that call must not run.
    offered: frozenset[str] = frozenset(t["name"] for t in tools) - withheld
    loop_start = len(messages)
    mark_turn_opener(messages)
    accumulated_cost = 0.0
    fallback_text: list[str] = []
    final_nudges = 0

    tool_calls_total = 0
    tool_calls_failed = 0
    all_attachments: list[str] = []
    # The file each voice script of an earlier batch became, by its spoken
    # words (_spoken_words). Kept only when the caller says what has gone out
    # (delivered_paths): such a turn alone knows whether an earlier note still
    # rides on the reply or already went out, so it alone can answer a repeat
    # truthfully. Filled after each batch, so two identical calls in one
    # batch both render (and the later replaces the earlier, below).
    voiced: dict[str, str] = {}
    # The conversation notes (not a reading) of the turn, by spoken words and
    # file, in render order, a batch's own earlier notes included: a later
    # note that re-records one the reply still holds replaces it
    # (_replace_earlier).
    notes: list[tuple[str, str]] = []

    response = None
    for turn in range(max_turns):
        turn_start = time.time()
        # [system: …] notes about this turn's tool-call response (truncated),
        # appended behind the turn's tool results, never ahead of them: every
        # wire needs a tool call's result right after it.
        # Marked ``notice`` (UserMessage.notice), as is the LoopGuard nudge.
        advisories: list[str] = []

        fmt_messages = provider.format_messages(
            messages, cache_scope=cache_scope, trailer=trailer
        )

        response = await _call_provider_with_retry(
            provider,
            system,
            fmt_messages,
            fmt_tools,
            cfg=cfg,
            trace_id=trace_id,
            previous_message_id=_last_message_id(messages),
        )

        turn_elapsed = time.time() - turn_start
        u = response.usage
        # prompt= is the whole prompt (Usage.context_tokens), not input_tokens:
        # on a cold turn the prompt sits in the cache-write segment and
        # input_tokens is a handful, which would log a 60k-token request as
        # prompt=1k.
        log.info(
            "[%s] turn %d: prompt=%dk gen=%d tokens time=%.1fs%s",
            trace_id[:8],
            turn,
            u.context_tokens // 1000,
            u.output_tokens,
            turn_elapsed,
            f" thinking={redact_content(response.thinking, 200)}"
            if response.thinking
            else "",
        )

        # Track cost (Prometheus emission happens inside metering.record)
        declined = response.stop_reason == "refusal"
        if cc.metering and cc.cost_rates:
            latency = getattr(response, "_api_latency_ms", None)
            turn_cost = await cc.metering.record(
                session_id=cc.session_id,
                model=response.model,
                provider=cc.provider_name,
                usage=response.usage,
                cost_rates=cc.cost_rates,
                call_type=cc.call_type,
                trace_id=trace_id,
                latency_ms=latency,
                success=not declined,
                error_type="refusal" if declined else None,
                converter=cc.converter,
                currency=cc.currency,
                key_env=response.key_env,
                cache_miss_reason=response.cache_miss_reason,
                input_transformations=response.input_transformations,
                refusal_category=response.refusal_category,
            )
            accumulated_cost += turn_cost

        # A declined call's partial text is not a reply and is never appended.
        if declined:
            raise ModelRefusal(
                f"model declined the request (stop_reason=refusal) on turn {turn}"
            )

        # Max cost circuit breaker
        if max_cost > 0 and accumulated_cost > max_cost:
            log.warning(
                "[%s] Cost limit reached: %.4f > %.2f EUR (turn %d)",
                trace_id[:8],
                accumulated_cost,
                max_cost,
                turn,
            )
            response.cost_limited = True
            if not response.text and fallback_text:
                response.text = "\n\n".join(fallback_text)
            response.attachments = all_attachments
            response.turns = turn + 1
            response.total_cost = accumulated_cost
            _drop_unanswered_hints(messages, loop_start)
            response.recorded_nothing = len(messages) == loop_start
            return response

        # Add to messages (skip empty post-attachment turns — no useful content)
        internal_msg = response.to_internal_message(provider.model)
        _has_content = internal_msg.get("text") or internal_msg.get("tool_calls")
        if _has_content:
            messages.append(internal_msg)

        if on_response:
            await on_response(response) if inspect.iscoroutinefunction(
                on_response
            ) else on_response(response)

        # Collect text generated alongside tool calls.  If the final
        # turn produces its own text, that wins.  Otherwise this text
        # is surfaced as the response so the user isn't left with silence.
        # Text beside a send_message call is what that call carries: kept
        # here, "on it" written beside send_message("on it") would go out a
        # second time as the fallback reply.
        if (
            response.text
            and response.tool_calls
            and not any(tc.name == SEND_MESSAGE_TOOL for tc in response.tool_calls)
        ):
            fallback_text.append(response.text)

        if response.stop_reason == "max_tokens":
            log.warning(
                "[%s] Response truncated (max_tokens) on turn %d", trace_id[:8], turn
            )
            # Warn agent so it can wrap up
            if response.tool_calls:
                advisories.append(
                    "[system: Your response was truncated (max output tokens). "
                    "Some tool calls may be missing. Wrap up quickly.]"
                )

        # Tool calls run whatever the stop label says, max_tokens and end_turn
        # included: a call left without its result corrupts the session (every
        # later request carries a tool_use with no tool_result) and wastes the
        # model's work. The label is the provider's mapping, not the model's
        # choice: every provider reads a stop reason it does not know as
        # end_turn, and an OpenAI-compatible server may label a tool call
        # "stop". A truncated response may still hold complete calls.
        if not response.tool_calls:
            if not response.text and fallback_text:
                response.text = "\n\n".join(fallback_text)
            else:
                # Final turn's own text won. Preserve the earlier text for
                # the delivery layer: a final turn that is only a silent
                # token would otherwise erase an undelivered reply.
                if fallback_text:
                    response.fallback_text = "\n\n".join(fallback_text)
            response.attachments = all_attachments
            # A re-ask of the final reply at most _MAX_FINAL_NUDGES times, and
            # only with a turn left to answer it in — spending the last turn
            # on the question would return the same text with the max-turns
            # stop marker appended to it.
            if (
                final_nudge is not None
                and final_nudges < _MAX_FINAL_NUDGES
                and turn + 1 < max_turns
            ):
                final_nudges += 1
                nudge = final_nudge(response)
                if nudge is not None:
                    # A user row on every wire, never a notice: it follows the
                    # final reply, and no wire takes a system message there.
                    messages.append(
                        {"role": "user", "content": nudge, "synthetic": True}
                    )
                    continue
            response.turns = turn + 1
            response.total_cost = accumulated_cost
            _drop_unanswered_hints(messages, loop_start)
            response.recorded_nothing = len(messages) == loop_start
            return response

        # Notify consumer about tool execution status
        if on_status:
            tool_names = [tc.name for tc in response.tool_calls]
            await on_status(f"Running tools: {', '.join(tool_names)}...")

        def _voice_repeat(words: str) -> str | None:
            """The answer to a voice call whose words an earlier batch already
            rendered (``voiced``): where that note is now. None renders it."""
            path = voiced.get(words)
            if path is None or delivered_paths is None:
                return None
            where = (
                "your send_message already sent that voice note"
                if path in delivered_paths()
                else "that voice note goes out with your final reply"
            )
            log.info(
                "[%s] %s not rendered again: these words already became %s this turn",
                trace_id[:8],
                VOICE_TOOL,
                path,
            )
            return (
                f"Not rendered again: this turn already rendered these exact words "
                f"to {path}, and {where}."
            )

        def _replace_earlier(words: str, path: str) -> str:
            """What the result of the note at *path* adds when its *words*
            re-record an earlier conversation note of this turn: a held one
            leaves the reply and its file is removed, a delivered one stays
            out. "" when it re-records none."""
            gone = delivered_paths() if delivered_paths is not None else ()
            for earlier_words, earlier in reversed(notes):
                if not _re_records(words, earlier_words):
                    continue
                if earlier in gone:
                    return (
                        f" The earlier voice note {earlier} of this turn, which "
                        "these words mostly repeat, already went out through your "
                        "send_message: both reach the user."
                    )
                if earlier not in all_attachments:
                    continue
                all_attachments.remove(earlier)
                notes.remove((earlier_words, earlier))
                for key in [k for k, v in voiced.items() if v == earlier]:
                    del voiced[key]
                # Its own words now name this note: when they are the earlier
                # note's exactly, the key just went with the earlier file.
                voiced[words] = path
                Path(earlier).unlink(missing_ok=True)
                log.info(
                    "[%s] %s %s replaces %s: the reply carries only the later note",
                    trace_id[:8],
                    VOICE_TOOL,
                    path,
                    earlier,
                )
                return (
                    f" {VOICE_NOTE_REPLACES} {earlier} of this turn: that file is "
                    "removed and only this one goes out."
                )
            return ""

        # Execute tool calls in parallel
        async def _execute_tool(
            tc: ToolCall, words: str
        ) -> tuple[ToolResultEntry, list[str]]:
            if tc.name not in offered:
                log.warning(
                    "[%s] Tool call refused: %s was not offered this turn "
                    "(session=%s call_type=%s registered=%s)",
                    trace_id[:8],
                    tc.name,
                    cc.session_id,
                    cc.call_type,
                    tc.name in tool_executor,
                )
                return {
                    "tool_call_id": tc.id,
                    "tool_name": tc.name,
                    "content": f"Error: {tc.name} is not available here",
                }, []
            log.info(
                "[%s] Tool call: %s(%s)",
                trace_id[:8],
                tc.name,
                _arg_sizes(tc.arguments),
            )
            repeat = _voice_repeat(words)
            if repeat is not None:
                return {
                    "tool_call_id": tc.id,
                    "tool_name": tc.name,
                    "content": repeat,
                }, []
            script = tc.arguments.get("text")
            if (
                voice_guard is not None
                and tc.name == VOICE_TOOL
                and isinstance(script, str)
            ):
                held = await voice_guard(script)
                if held is not None:
                    return {
                        "tool_call_id": tc.id,
                        "tool_name": tc.name,
                        "content": held,
                    }, []
            set_dispatching_call(tc.id)
            # What the model was sent with this call: a memory tool names a
            # fact these rows already show whole by its stamp only.
            set_dispatching_context(messages)
            tool_result = await tool_executor.execute(tc.name, tc.arguments)
            # tool_result is {"text": str, "attachments": list[str]}
            entry: ToolResultEntry = {
                "tool_call_id": tc.id,
                "tool_name": tc.name,
                "content": tool_result["text"],
            }
            return entry, tool_result.get("attachments", [])

        if pending_attachments is not None:
            pending_attachments(
                list(all_attachments),
                any(tc.name == VOICE_TOOL for tc in response.tool_calls),
            )
        words_of = [
            _spoken_words(tc.arguments)
            if tc.name == VOICE_TOOL and delivered_paths is not None
            else ""
            for tc in response.tool_calls
        ]
        tasks = [
            _execute_tool(tc, words) for tc, words in zip(response.tool_calls, words_of)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Handle any exceptions from parallel execution
        final_results: list[ToolResultEntry] = []
        # This batch's conversation notes: (result, spoken words, file).
        rendered: list[tuple[ToolResultEntry, str, str]] = []
        for i, result in enumerate(results):
            tc = response.tool_calls[i]
            tool_calls_total += 1
            if isinstance(result, BaseException):
                tool_calls_failed += 1
                log.error(
                    "[%s] Tool %s raised exception: %s", trace_id[:8], tc.name, result
                )
                final_results.append(
                    {
                        "tool_call_id": tc.id,
                        "tool_name": tc.name,
                        "content": f"Error: {type(result).__name__}: {result}",
                    }
                )
            else:
                entry, tool_attachments = result
                # Collect file attachments produced by tools (deduplicate)
                for _att in tool_attachments:
                    if _att not in all_attachments:
                        all_attachments.append(_att)
                if words_of[i] and tool_attachments:
                    voiced.setdefault(words_of[i], tool_attachments[0])
                    if tc.arguments.get("reading") is not True:
                        rendered.append((entry, words_of[i], tool_attachments[0]))
                # Check if tool returned an error (argument errors, etc.)
                content = entry["content"]
                if content.startswith("Error:"):
                    tool_calls_failed += 1
                final_results.append(entry)

        # What a send_message call in this batch delivered has reached the
        # user; the final reply must not carry it again.
        if delivered_paths is not None:
            gone = set(delivered_paths())
            if gone:
                all_attachments[:] = [a for a in all_attachments if a not in gone]
        for entry, words, path in rendered:
            entry["content"] += _replace_earlier(words, path)
            notes.append((words, path))

        results_msg: ToolResultsMessage = {
            "role": "tool_result",
            "results": final_results,
        }
        messages.append(results_msg)

        if on_tool_results:
            await on_tool_results(results_msg) if inspect.iscoroutinefunction(
                on_tool_results
            ) else on_tool_results(results_msg)

        # A voice note the model marked as its whole answer, rendered: the turn
        # ends on it, without the call that would only close it. The reply is
        # the note with no text, as after a bare silent close: the text beside
        # the call stays preamble (process_message drops it undelivered).
        if (
            delivered_paths is not None
            and not advisories
            and _ends_turn_on_its_note(
                response.tool_calls, final_results, rendered, all_attachments
            )
        ):
            log.info(
                "[%s] Turn %d ends on its voice note (ends_turn)", trace_id[:8], turn
            )
            response.tool_calls = []
            response.text = None
            response.stop_reason = "end_turn"
            response.attachments = all_attachments
            response.turns = turn + 1
            response.total_cost = accumulated_cost
            _drop_unanswered_hints(messages, loop_start)
            response.recorded_nothing = len(messages) == loop_start
            return response

        if advisories:
            messages.append(
                {
                    "role": "user",
                    "content": "\n".join(advisories),
                    "synthetic": True,
                    "notice": True,
                }
            )

        # Wedge detection: nudge once if the model keeps issuing an identical,
        # non-progressing tool call. One nudge max per results batch.
        args_by_id = {tc.id: tc.arguments for tc in response.tool_calls}
        for entry in final_results:
            nudge = guard.observe(
                entry["tool_name"],
                args_by_id.get(entry["tool_call_id"], {}),
                entry["content"],
            )
            if nudge is not None:
                messages.append(
                    {
                        "role": "user",
                        "content": nudge,
                        "synthetic": True,
                        "notice": True,
                    }
                )
                break

        if tool_calls_total >= 4:
            success_rate = 1.0 - (tool_calls_failed / tool_calls_total)
            if success_rate < cfg.tool_success_warn_threshold:
                log.warning(
                    "[%s] Tool success rate %.0f%% (%d/%d) — model may be "
                    "struggling with the configured toolset",
                    trace_id[:8],
                    success_rate * 100,
                    tool_calls_total - tool_calls_failed,
                    tool_calls_total,
                )

    log.warning(
        "[%s] Max turns (%d) reached for session %s",
        trace_id[:8],
        max_turns,
        cc.session_id,
    )
    if response is not None:
        stop_msg = f"\n[Stopped: maximum tool-use turns ({max_turns}) reached]"
        if response.text:
            response.text += stop_msg
        elif fallback_text:
            response.text = "\n\n".join(fallback_text) + stop_msg
        else:
            response.text = stop_msg
        response.attachments = all_attachments
    response.turns = max_turns  # type: ignore[union-attr]  # response is always set when loop exits normally
    response.total_cost = accumulated_cost  # type: ignore[union-attr]
    _drop_unanswered_hints(messages, loop_start)
    response.recorded_nothing = len(messages) == loop_start  # type: ignore[union-attr]  # as above
    return response  # type: ignore[return-value]  # same — mypy can't prove the loop body always executes


def is_transient_error(exc: BaseException) -> bool:
    """Check if an exception is transient and worth retrying.

    Uses class name matching to work with both Anthropic and OpenAI SDKs
    without importing them. Never retries auth (401), bad request (400),
    or permission (403) errors.

    Also handles httpx exceptions, which the mistralai SDK lets through
    from its HTTP transport unwrapped.
    """
    cls_name = type(exc).__name__

    # Non-retryable: auth, permission, bad request
    non_retryable = {
        "AuthenticationError",
        "PermissionDeniedError",
        "BadRequestError",
        "NotFoundError",
        "UnprocessableEntityError",
    }
    if cls_name in non_retryable:
        return False

    # Retryable: rate limits, server errors, connection problems
    retryable = {
        "RateLimitError",
        "APIStatusError",
        "InternalServerError",
        "APIConnectionError",
        "APITimeoutError",
        "OverloadedError",
    }
    if cls_name in retryable:
        # APIStatusError: only retry 429 and 5xx
        status = getattr(exc, "status_code", None)
        return status is None or status >= 429

    # httpx exceptions a provider SDK lets through (class-name based
    # to avoid hard-importing httpx in the agentic module).
    if cls_name == "HTTPStatusError":
        # httpx.HTTPStatusError stores status on response.status_code
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None) if resp else None
        return status is not None and status >= 429
    # All httpx transport/network/timeout errors that represent temporary
    # failures.  Covers the full httpx exception tree under NetworkError,
    # TimeoutException, and ProtocolError.
    _httpx_transient = {
        "TimeoutException",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "ConnectError",
        "ReadError",
        "WriteError",
        "CloseError",
        "ProxyError",
        "NetworkError",
        "TransportError",
        "RemoteProtocolError",
        "LocalProtocolError",
        "ProtocolError",
    }
    if cls_name in _httpx_transient:
        return True

    # Mistral SDK exceptions — status_code attribute, no named subclasses
    if cls_name in ("MistralError", "SDKError", "HTTPValidationError"):
        status = getattr(exc, "status_code", None)
        if status is not None:
            if status in (400, 401, 403, 404, 422):
                return False
            return bool(status >= 429)
        return False

    # Connection-level errors
    return isinstance(exc, (ConnectionError, OSError))


def _arg_sizes(args: dict[str, Any]) -> str:
    """A tool call's argument keys and sizes for the log, never a value.

    A text is sized in characters, anything else as its JSON. The values are
    the agent's memory and the user's words, and log lines travel further
    (log shippers, backups) than the session store, whatever pii_safe says.
    """
    return ", ".join(
        f"{key}=<{len(value) if isinstance(value, str) else len(json.dumps(value, default=str))} chars>"
        for key, value in args.items()
    )
