"""Anthropic provider.

Works with any model accessible through the Anthropic Messages API.
Supports prompt caching (cache_control) and extended thinking
(adaptive).  Requires the Anthropic SDK.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import re
from collections.abc import Callable
from typing import Any, Literal, cast, get_args, get_origin, get_type_hints

import anthropic
import httpx
from anthropic._exceptions import OverloadedError as _OverloadedError
from anthropic.types import (
    CacheControlEphemeralParam,
    OutputConfigParam,
    ThinkingConfigAdaptiveParam,
)

from async_utils import run_blocking
from messages import (
    Message,
    UserMessage,
    turn_opener_index,
    with_cue,
)

from . import (
    CacheScope,
    LLMResponse,
    ModelCapabilities,
    OutOfCredit,
    SystemPrompt,
    ToolCall,
    Usage,
)

log = logging.getLogger(__name__)


_STOP_REASON_MAP = {
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "end_turn": "end_turn",
    "refusal": "refusal",
}


def _stop_reason(message: anthropic.types.Message) -> str:
    """The framework stop reason of a final message; a refusal is logged.

    A decline is an HTTP 200 whose ``stop_details.category`` (cyber, bio,
    reasoning_extraction, … or None) names the classifier; this log line is
    where the category is read, and nothing else reads it.
    """
    if message.stop_reason == "refusal":
        details = message.stop_details
        log.warning(
            "Model declined the request: stop_reason=refusal category=%s",
            details.category if details is not None else None,
        )
    return _STOP_REASON_MAP.get(message.stop_reason or "", "end_turn")


# The beta a turn-scoped system message (clear_at) needs; without it the API
# answers 400 "Extra inputs are not permitted" (its mid-conversation system page).
_CLEAR_AT_BETA = "mid-conversation-system-clear-at-2026-08-21"
# The beta a per-message effort needs: a role: system message with empty
# content and an output_config naming a level (Anthropic's migration guide,
# per-message effort; without it every model answers 400 "messages.N.
# output_config: Extra inputs are not permitted"). A section on the persona's
# model sends the persona's level at top level, since a new top-level effort
# starts the prompt cache over on Claude Fable 5.2, and its own level as such
# a message.
_EFFORT_BETA = "mid-conversation-output-config-2026-07-01"
# The beta a tool_removal or tool_addition block (by reference) needs
# (Anthropic's tool-use page, mid-conversation tool changes): every request of
# a model sends one tool list, and a turn that offers fewer tools removes the
# rest after its opening row, so the tools at the front of the prefix stay the
# same bytes for every talker.
_TOOL_CHANGES_BETA = "mid-conversation-tool-changes-2026-07-01"
# The block types of a mid-conversation tool change.
_TOOL_CHANGES = ("tool_removal", "tool_addition")
# The first line of a turn's turn-scoped message (AnthropicProvider._turn_text):
# the role says who speaks, this what it is.
_NOTE_LABEL = "Framework notes for this turn:"


# The API rejects cache_control on thinking blocks; every other block type
# format_messages emits (text, image, tool_use, tool_result) accepts it.
_UNCACHEABLE_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking"})


# ── Configured enumerations ─────────────────────────────────────


def _sdk_values(annotation: object) -> tuple[str, ...]:
    """The strings an SDK field's annotation accepts, in the SDK's own order.

    Reading them off the installed SDK instead of re-typing them here is what
    keeps a configured value from being one this SDK does not know. Two shapes
    occur: a bare ``Literal[...]`` (cache_control's ttl) and the
    ``Optional[Literal[...]]`` of a field the API also takes as null
    (output_config's effort, thinking's display).
    """
    if get_origin(annotation) is not Literal:
        annotation = get_args(annotation)[0]
    return tuple(str(value) for value in get_args(annotation))


# The enumerations a [models.*] section may set, each the API's own vocabulary.
# test_sdk_backed_sets_come_from_the_sdk pins the three derived ones.
_EFFORT_LEVELS: tuple[str, ...] = _sdk_values(
    get_type_hints(OutputConfigParam)["effort"]
)
_THINKING_DISPLAYS: tuple[str, ...] = _sdk_values(
    get_type_hints(ThinkingConfigAdaptiveParam)["display"]
)
_CACHE_TTLS: tuple[str, ...] = _sdk_values(
    get_type_hints(CacheControlEphemeralParam)["ttl"]
)
# The one set with no SDK Literal behind it: the framework's names for
# thinking on (the SDK's {"type": "adaptive"}) and off. Budgeted thinking
# ({"type": "enabled"}) is gone: a 400 on Claude Fable 5.2 and every model
# since Opus 4.7.
_THINKING_MODES: tuple[str, ...] = ("adaptive", "disabled")


# The API's own diagnostics, asked on every call: why a request's cache missed
# (cache diagnostics: the request names the response it extends) and what the
# API changed in a request, a thinking block it dropped among them (thinking
# binding controls: the response's input_transformations). Anthropic's
# cache-diagnostics and prefix-checks pages; both are betas, and one the API
# refuses is dropped for the provider's life (_without_refused_betas).
_CACHE_DIAGNOSIS = "cache-diagnosis-2026-04-07"
_THINKING_BINDING = "thinking-binding-controls-2026-08-01"
_DIAGNOSTIC_BETAS = (_CACHE_DIAGNOSIS, _THINKING_BINDING)


def _cache_miss_reason(response: Any) -> str:
    """The response's ``diagnostics.cache_miss_reason`` as one word.

    "" when the API reports nothing diverged (``diagnostics`` null) or none
    was asked, "pending" while its comparison runs (the reason null), else the
    reason's ``type``. Read off the SDK model's extra fields, which its
    types do not name.
    """
    diagnostics = getattr(response, "diagnostics", None)
    if not isinstance(diagnostics, dict):
        return ""
    reason = diagnostics.get("cache_miss_reason")
    if reason is None:
        return "pending"
    if isinstance(reason, dict):
        return str(reason.get("type") or "unknown")
    return str(reason)


# What an empty cache_ttl leaves on the wire: the API's own default TTL.
_DEFAULT_CACHE_TTL = "5m"
_TTL_UNIT_SECONDS = {"m": 60, "h": 3600}


def _ttl_seconds(ttl: str) -> float:
    """One of the API's TTL names (``_CACHE_TTLS``: ``"5m"``, ``"1h"``) in seconds."""
    return float(int(ttl[:-1]) * _TTL_UNIT_SECONDS[ttl[-1]])


def _check_enum(key: str, value: str, valid: tuple[str, ...]) -> None:
    """Refuse a configured value the provider cannot use, where it is read.

    Config is immutable after load, so a typo here is a permanent property of
    the deployment: raising at construction fails startup for the primary
    model and a logged fallback to primary for a routed one, instead of one
    silently dropped parameter or one HTTP 400 per call, forever. ``""`` is
    not a value — it means "send none" for every one of these keys.
    """
    if value and value not in valid:
        raise ValueError(
            f"{key} = {value!r} in [models.*] is not a value the anthropic "
            f"provider accepts; use one of {', '.join(valid)}, "
            f'or "" to leave it unset'
        )


def _carries_tool_change(message: dict[str, Any]) -> bool:
    content = message.get("content")
    return message["role"] == "system" and any(
        isinstance(b, dict) and b.get("type") in _TOOL_CHANGES
        for b in (content if isinstance(content, list) else [])
    )


# The betas a request depends on, each asked for when one of its messages
# needs it and never dropped on a refusal: (beta, what the ERROR line calls the
# message, whether a message needs it, the words a 400 refusing it names).
_REQUIRED_BETAS: tuple[
    tuple[str, str, Callable[[dict[str, Any]], bool], tuple[str, ...]], ...
] = (
    (
        _CLEAR_AT_BETA,
        "turn-scoped system message",
        lambda m: bool(m.get("clear_at")),
        ("clear_at", _CLEAR_AT_BETA),
    ),
    (
        _EFFORT_BETA,
        "per-message effort",
        lambda m: "output_config" in m,
        ("output_config", _EFFORT_BETA),
    ),
    (
        _TOOL_CHANGES_BETA,
        "tool removal",
        _carries_tool_change,
        (*_TOOL_CHANGES, "tool_reference", _TOOL_CHANGES_BETA),
    ),
)


def _effort_message(level: str) -> dict[str, Any]:
    """A per-message effort: the level of the replies from the next user turn with new input on."""
    return {"role": "system", "content": [], "output_config": {"effort": level}}


def _tool_change_message(removed: list[str], added: list[str]) -> dict[str, Any]:
    """One system message removing and adding tools of the request's list, by name."""
    return {
        "role": "system",
        "content": [
            {"type": kind, "tool": {"type": "tool_reference", "name": name}}
            for kind, names in (("tool_removal", removed), ("tool_addition", added))
            for name in names
        ],
    }


# ── Helpers ─────────────────────────────────────────────────────


def _safe_parse_args(raw: Any) -> dict[str, Any]:
    """Parse tool input, handling both dict and string forms.

    Anthropic usually returns a dict, but may return a string in edge
    cases.  Matches the OpenAI/Mistral fallback pattern ({"raw": ...}).
    """
    if isinstance(raw, dict):
        return raw
    try:
        result: Any = json.loads(raw)
        return result if isinstance(result, dict) else {"raw": raw}
    except (json.JSONDecodeError, TypeError):
        return {"raw": raw}


# ── Provider ────────────────────────────────────────────────────


# A time a denial names for access to return, as Anthropic's documentation
# writes it ("2026-09-01 at 00:00 UTC").
_RESUMES_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2})(?: at |T)(\d{2}):(\d{2})(?::\d{2})? ?UTC"
)


def _money_denial(error: anthropic.APIStatusError) -> OutOfCredit | None:
    """The key's denial for money as ``OutOfCredit``, else None.

    Anthropic's documentation (errors and rate-limits pages): 402
    ``billing_error`` (a billing or payment problem); 429 ``rate_limit_error``
    with ``error.details.error_code`` ``enforced_spend_limit_reached`` (the
    monthly spend cap: access returns 00:00 UTC on the 1st, the time in its
    message); 400 ``invalid_request_error`` for a spend limit the organization
    set, with no code, its message stating when access resumes. A used-up
    credit balance has a documented message but no documented status or type:
    a 400 or 402 whose message names the credit balance. Any other error (an
    ordinary rate limit, an overload, authentication, a refused request) is
    not about money and stays the API's.
    """
    body = error.body if isinstance(error.body, dict) else {}
    err = body.get("error", body)
    if not isinstance(err, dict):
        return None
    etype = str(err.get("type", ""))
    message = str(err.get("message", ""))
    details = err.get("details")
    code = str(details.get("error_code", "")) if isinstance(details, dict) else ""
    resumes = _RESUMES_RE.search(message)
    until = (
        _dt.datetime.fromisoformat(
            f"{resumes.group(1)}T{resumes.group(2)}:{resumes.group(3)}:00+00:00"
        )
        if resumes
        else None
    )
    status = error.status_code
    if status == 402:
        return OutOfCredit(f"402 {etype or 'billing_error'} {code}".strip(), until)
    if status == 429 and code == "enforced_spend_limit_reached":
        return OutOfCredit(f"429 {etype} {code}", until)
    if status == 400 and etype == "invalid_request_error":
        if "credit balance" in message.lower():
            return OutOfCredit("400 invalid_request_error: credit balance", until)
        if until is not None and "limit" in message.lower():
            return OutOfCredit("400 invalid_request_error: spend limit", until)
    return None


class AnthropicProvider:
    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int = 4096,
        base_url: str = "",
        cache_control: bool = False,
        cache_ttl: str = "",
        thinking_enabled: bool = False,
        thinking_effort: str = "",
        thinking_mode: str = "",
        thinking_display: str = "summarized",
        capabilities: ModelCapabilities | None = None,
        provider_name: str = "",
        key_env: str = "",
        request_effort: str = "",
    ):
        _check_enum("cache_ttl", cache_ttl, _CACHE_TTLS)
        _check_enum("thinking_mode", thinking_mode, _THINKING_MODES)
        _check_enum("thinking_display", thinking_display, _THINKING_DISPLAYS)
        _check_enum("thinking_effort", thinking_effort, _EFFORT_LEVELS)
        _check_enum("request_effort", request_effort, _EFFORT_LEVELS)
        self.provider_name = provider_name
        # The env var this provider's key came from when it is a member of a
        # key pool, else "": a row's signed thinking goes back only under the
        # key that signed it (organizations may not share signatures).
        self.key_env = key_env
        self.api_key = api_key or "not-needed"
        self.base_url = base_url.rstrip("/")
        kwargs: dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self.client = anthropic.Anthropic(**kwargs)
        self.model = model
        self.max_tokens = max_tokens
        self.cache_control = cache_control
        # "" -> {"type": "ephemeral"} (the API's 5m default); one of _CACHE_TTLS
        # -> that explicit ttl on the breakpoint, on conversation turns only
        self.cache_ttl = cache_ttl
        self.thinking_enabled = thinking_enabled
        # One of _EFFORT_LEVELS, or "" to send none: the level of this
        # section's own replies
        self.thinking_effort = thinking_effort
        # The level every request's output_config carries: the persona
        # section's (Config.request_effort) when both are set, so this
        # section's requests share the persona's prompt cache; the section's
        # own level then rides as a per-message effort (format_messages).
        self._request_effort = (
            request_effort if request_effort and thinking_effort else thinking_effort
        )
        self._capabilities = capabilities or ModelCapabilities()
        # One of _THINKING_MODES — overrides thinking_enabled if set
        self.thinking_mode = thinking_mode
        # One of _THINKING_DISPLAYS — visibility of adaptive thinking blocks.
        # Sonnet 5 / Opus 4.7+ default to "omitted" server-side, which returns
        # thinking blocks with EMPTY text: the model still reasons and is billed
        # for it, but nothing readable is stored (every persisted thinking block
        # is blank under that default). "summarized" returns a
        # readable summary at no extra cost — display never changes what the
        # model does, only what we get to see.
        self.thinking_display = thinking_display
        # The diagnostic betas still asked for (_DIAGNOSTIC_BETAS less any the
        # API refused since this provider was built).
        self._betas: list[str] = list(_DIAGNOSTIC_BETAS)

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    # ── Format helpers ──────────────────────────────────────────

    def format_tools(
        self, tools: list[dict[str, Any]], withheld: frozenset[str] = frozenset()
    ) -> list[dict[str, Any]]:
        """Every tool of the list, *withheld* ones too: format_messages removes those after the turn's row."""
        formatted = []
        for t in tools:
            formatted.append(
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["input_schema"],
                }
            )
        return formatted

    def _cache_control(self, scope: CacheScope) -> dict[str, Any] | None:
        """The cache_control marker of *scope*'s breakpoints, or None.

        ``conversation``: the configured ``cache_ttl`` — a human is on the
        other end, and many of their reply gaps fall in the 5m–1h band where
        the 2x write pays for itself; every call of the turn marks its history
        with it, so the next turn reads the entry its last call wrote. ``loop``: the 5m
        default — an automated pass or sub-agent reads its own entry seconds
        later for the length of one loop and nobody reads it inside the hour,
        so the 2x premium would buy nothing (a few cents per cold pass).
        ``none``: no breakpoints — a one-shot call whose prefix
        nothing reads pays 1.25x for a write that is never read. Every long
        TTL of a request sits ahead of its 5m ones, as the API demands.
        """
        if not self.cache_control or scope == "none":
            return None
        cc: dict[str, Any] = {"type": "ephemeral"}
        if scope == "conversation" and self.cache_ttl:
            cc["ttl"] = self.cache_ttl
        return cc

    def cache_lifetime(self, scope: CacheScope) -> float:
        """The TTL ``_cache_control`` puts on *scope*'s breakpoints, in seconds; 0 without any."""
        if not self.cache_control or scope == "none":
            return 0.0
        if scope == "conversation" and self.cache_ttl:
            return _ttl_seconds(self.cache_ttl)
        return _ttl_seconds(_DEFAULT_CACHE_TTL)

    def format_system(
        self, blocks: list[dict[str, str]], *, cache_scope: CacheScope = "loop"
    ) -> SystemPrompt:
        """Convert cache-tier blocks to Anthropic system format.

        Each block: {"text": str, "tier": "stable"|"semi_stable"|"dynamic"}.
        The stable and semi_stable blocks get the breakpoint for *cache_scope*;
        the dynamic block deliberately has none (see context._build_dynamic).
        """
        cc = self._cache_control(cache_scope)
        result = []
        for block in blocks:
            entry: dict[str, Any] = {"type": "text", "text": block["text"]}
            if cc is not None and block.get("tier") in ("stable", "semi_stable"):
                entry["cache_control"] = dict(cc)
            result.append(entry)
        return result

    @staticmethod
    def _convert_content_blocks(content: Any) -> Any:
        """Convert neutral image blocks to Anthropic API format.

        Text blocks pass through unchanged.  Neutral image blocks
        {"type": "image", "media_type": ..., "data": ...} become
        {"type": "image", "source": {"type": "base64", ...}}.
        """
        if not isinstance(content, list):
            return content
        result = []
        for block in content:
            if (
                isinstance(block, dict)
                and block.get("type") == "image"
                and "media_type" in block
            ):
                result.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": block["media_type"],
                            "data": block["data"],
                        },
                    }
                )
            else:
                result.append(block)
        return result

    def format_messages(
        self,
        messages: list[Message],
        *,
        cache_scope: CacheScope = "loop",
        trailer: str = "",
    ) -> list[dict[str, Any]]:
        """Convert internal rows to Anthropic messages; a session's requests only ever append.

        On a model that checks the prefix of a replayed thinking block
        (Anthropic's prefix-checks page: Claude Fable 5.2 answers a 400 when
        anything in front of the block changed, on every account) every
        request must begin with what each earlier request sent, byte for
        byte; the system prompt and the tools are the session's
        (``MessagePipeline._turn_changes``). A row renders the same way on
        every call that sends it:

        - A turn the pipeline opened (its row carries ``turn_note``,
          ``Session.record_turn``) sends the row's words alone; its cues and
          its note go as one turn-scoped system message (``clear_at:
          next_user_message``, beta ``mid-conversation-system-clear-at-2026-08-21``,
          the mid-conversation system page): after the run of user messages
          the turn opened with, and again after each run of tool results and
          framework rows, in front of each of the turn's assistant messages
          and last in the request of its own next call. A later user message
          clears it: it costs nothing there and stays in the request as sent.
          The row's ``turn_changes`` goes before it as a persistent system
          message. The API takes a system message only after a user turn and
          never right before one.
        - An agent row this model wrote under this key goes back as its
          ``content_blocks``, every block as the API returned it and in its
          order: a row of the current turn always, a row of an earlier
          pipeline turn when that turn offered the same tools as the current
          one (``turn_tools``), opened at the same compaction count
          (``turn_compaction``: a compaction that kept the turn's fields, as
          an image before this form does, put another history in front of
          it) and carried no images (they leave the row when the turn ends).
          A row of thinking alone goes out as no message. Every other agent
          row (another model's, another key's, a mirrored outbound, a turn
          before this form) is rebuilt from its text and tool calls without
          thinking: such a row renders that
          way on every call from the one after its own turn on, so no block
          sent back ever had another history in front of it.
        - A row of a turn before this form folds its cues into its text
          (``messages.with_cue``), with its ``turn_changes`` after it.
        - A hint the loop wrote behind a step's tool results (the row's
          ``notice``) goes as a persistent system message after that run of
          user messages, before the turn's note: no text follows the
          ``tool_result`` blocks in their user turn. A hint stored without the
          mark, and the final re-ask after a reply, go as user text.
        - Every request of the model sends one tool list and one top-level
          effort (``_request_effort``), so a turn of any talker reads the
          prompt cache another wrote. A turn's own level (``turn_effort``)
          goes as a per-message effort right before its row when it differs
          from the level in force (beta ``mid-conversation-output-config-2026-07-01``),
          and the tools it does not offer (``turn_withheld``) as one
          ``tool_removal`` system message after its note, a tool a later turn
          offers again as a ``tool_addition`` (beta
          ``mid-conversation-tool-changes-2026-07-01``): both from the rows,
          so every later request renders them in place. A request no row of
          which carries a level (a compaction's own request, a helper's loop)
          starts with this provider's own level when it differs.

        *trailer* is not read here: the note comes from the rows.

        The history breakpoint (TTL per *cache_scope*) sits on the last
        message that is no system message, on every call; a user row
        carrying this turn's images also gets one on the message before it,
        since the images leave the row when the turn ends (the request's
        fourth breakpoint, after the system's two). Neutral image blocks
        become Anthropic's nested source format.
        """
        opener = turn_opener_index(messages)
        current = next(
            (
                i
                for i in range(len(messages) - 1, -1, -1)
                if messages[i]["role"] == "user" and "turn_note" in messages[i]
            ),
            None,
        )
        # The current turn's tools and compaction count: an earlier turn's
        # agent rows go back as returned only under both.
        now = (
            (
                cast(UserMessage, messages[current]).get("turn_tools"),
                cast(UserMessage, messages[current]).get("turn_compaction"),
            )
            if current is not None
            else None
        )
        # Where thinking may go back from: after the last row of this model
        # under another key, and from the last row a pool's next key answered
        # after a denial (``key_switched``). A key pool's request carries only
        # the blocks its key signed (``key_pool._signed_by``), so the call a
        # switch answered had no thinking in front of it, and nothing in front
        # of such a row carries any from then on.
        cut = max(
            (
                i + (m.get("key_env", "") != self.key_env)
                for i, m in enumerate(messages)
                if m["role"] == "agent"
                and m.get("model") == self.model
                and (m.get("key_env", "") != self.key_env or m.get("key_switched"))
            ),
            default=0,
        )
        result: list[dict[str, Any]] = []
        # The effort level in force: the request's, until a per-message effort.
        adaptive = self._adaptive()
        level = self._request_effort
        if (
            adaptive
            and self.thinking_effort
            and self.thinking_effort != level
            and not any(m["role"] == "user" and "turn_effort" in m for m in messages)
        ):
            result.append(_effort_message(self.thinking_effort))
            level = self.thinking_effort
        removed: set[str] = set()  # tools of the list the rows so far removed
        change: dict[str, Any] | None = None  # this turn's tool change, once
        told: list[str] = []  # persistent system messages due after this user run
        in_turn = False  # the rows read belong to a turn the pipeline opened
        note = ""  # that turn's turn-scoped text
        due = False  # a copy of it goes before the next assistant message
        replays = False  # that turn's agent rows go back as their blocks
        before_image: int | None = None
        for i, msg in enumerate(messages):
            if msg["role"] == "user" and msg.get("notice"):
                told.append(msg["content"])  # the loop's hint: a system message
                continue
            if msg["role"] == "user":
                if msg.get("turn_changes"):
                    told.append(msg["turn_changes"])
                if "turn_note" in msg:
                    effort = msg.get("turn_effort", "")
                    if adaptive and effort and effort != level:
                        result.append(_effort_message(effort))
                        level = effort
                    withheld = set(msg.get("turn_withheld", []))
                    if withheld != removed:
                        change = _tool_change_message(
                            sorted(withheld - removed), sorted(removed - withheld)
                        )
                        removed = withheld
                    in_turn = True
                    text = msg["content"]
                    note = self._turn_text(msg)
                    replays = (
                        msg.get("turn_tools"),
                        msg.get("turn_compaction"),
                    ) == now and not msg.get("turn_images")
                    due = True
                elif in_turn and msg.get("synthetic") and not msg.get("compaction"):
                    text = msg["content"]  # a framework row of the open turn
                    due = True
                else:
                    text = with_cue(msg)
                    in_turn, note, due, replays = False, "", False, False
                # Always a list of blocks: a breakpoint marks a block, and a
                # row must go out in one form whether it carries one or not.
                content: Any = (
                    [{"type": "text", "text": text}]
                    if isinstance(text, str) and text
                    else text
                )
                image_blocks: list[dict[str, Any]] | None = msg.get("_image_blocks")  # type: ignore[assignment]  # transient key, stripped before persistence
                if image_blocks:
                    content = image_blocks + [{"type": "text", "text": text}]
                    before_image = len(result) - 1 if result else None
                result.append(
                    {"role": "user", "content": self._convert_content_blocks(content)}
                )

            elif msg["role"] == "agent":
                if "source_metadata" in msg:  # an outbound mirrored from another turn
                    in_turn, note, due, replays = False, "", False, False
                if (
                    msg.get("content_blocks")
                    and msg.get("model") == self.model
                    and (i > opener or replays)
                ):
                    # As returned; its thinking only under the key that signed
                    # it and from the cut on.
                    keep = msg.get("key_env", "") == self.key_env and i >= cut
                    blocks = [
                        dict(b)
                        for b in msg["content_blocks"]
                        if keep
                        or b.get("type") not in ("thinking", "redacted_thinking")
                    ]
                    if all(
                        b.get("type") in ("thinking", "redacted_thinking")
                        for b in blocks
                    ):
                        # Thinking alone (a single shot's answer with no
                        # text): the row goes out as no message under every
                        # key, so a pool's filter never empties one.
                        blocks = []
                else:
                    blocks = []
                    if msg.get("text"):
                        blocks.append({"type": "text", "text": msg["text"]})
                    for tc in msg.get("tool_calls", []):
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": tc["id"],
                                "name": tc["name"],
                                "input": tc["arguments"],
                            }
                        )
                if blocks:
                    self._close_user_run(result, told, note if due else "", change)
                    told, due, change = [], False, None
                    result.append({"role": "assistant", "content": blocks})

            elif msg["role"] == "tool_result":
                tool_content: list[dict[str, Any]] = []
                for r in msg["results"]:
                    tool_content.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": r["tool_call_id"],
                            "content": r["content"]
                            if isinstance(r["content"], str)
                            else str(r.get("content", "")),
                        }
                    )
                if tool_content:
                    result.append({"role": "user", "content": tool_content})
                    due = True
        self._close_user_run(result, told, note if due else "", change)

        cc = self._cache_control(cache_scope)
        marked = max(
            (n for n, m in enumerate(result) if m["role"] != "system"), default=None
        )
        if cc is not None and marked is not None:
            self._mark_cache_breakpoint(result[marked], cc)
            if before_image is not None:
                self._mark_cache_breakpoint(result[before_image], cc)
        return result

    @staticmethod
    def _turn_text(msg: UserMessage) -> str:
        """The turn-scoped message a pipeline turn's row stands for: its cues, then its note.

        Every such turn sends one, a turn with neither saying so: the beta's
        acceptance is then proven by every turn, the deploy's smoke included.
        """
        parts = [p for p in (msg.get("system_cue", ""), msg.get("turn_note", "")) if p]
        return "\n".join([_NOTE_LABEL, *parts]) if parts else f"{_NOTE_LABEL} none."

    @staticmethod
    def _close_user_run(
        result: list[dict[str, Any]],
        told: list[str],
        note: str,
        change: dict[str, Any] | None,
    ) -> None:
        """End a run of user messages: its persistent system messages, the turn's note, then its tool change.

        The change goes last: a removal must sit right before an assistant
        message or last in the request (the API's mid-conversation tool
        changes), and it is sent once, at the turn's first close.
        """
        result.extend({"role": "system", "content": t} for t in told)
        if note:
            result.append(
                {"role": "system", "content": note, "clear_at": "next_user_message"}
            )
        if change is not None:
            result.append(change)

    @staticmethod
    def _mark_cache_breakpoint(
        message: dict[str, Any], cache_control: dict[str, Any]
    ) -> None:
        """Set *cache_control* on the last cacheable block of *message*.

        On the last message it is the history breakpoint. Without it only the
        system prefix is served from cache and every agentic-loop iteration
        re-bills the whole session history plus the turn's accumulated tool
        results at full input price.  format_messages rebuilds the request
        from the internal list on every call, so one history breakpoint exists
        per request (an image turn adds the one before its image) and each
        iteration extends the cached prefix incrementally. The next turn's breakpoint finds the
        previous turn's last entry a few blocks back, which is what makes a
        conversation write only its delta — provided nothing ahead of the
        breakpoint changed (a session's requests only append for that reason).

        The marker's TTL follows the call's cache scope: the configured one on
        every call of a live turn so the entry survives the human's reply gap,
        the 5m default inside an automated loop.
        """
        content = message["content"]
        if isinstance(content, str):
            if not content:
                return
            message["content"] = [
                {
                    "type": "text",
                    "text": content,
                    "cache_control": dict(cache_control),
                }
            ]
            return
        for block in reversed(content):
            if (
                isinstance(block, dict)
                and block.get("type") not in _UNCACHEABLE_BLOCK_TYPES
            ):
                block["cache_control"] = dict(cache_control)
                return

    # ── Thinking parameter ──────────────────────────────────────

    def _build_thinking_param(self) -> dict[str, Any] | None:
        """The thinking parameter: ``{"type": "adaptive", "display": …}``, or None when off.

        ``thinking_mode`` decides; empty, ``thinking_enabled`` does. The
        effort level is not part of it: it rides in output_config.
        """
        if not self._adaptive():
            return None
        param: dict[str, Any] = {"type": "adaptive"}
        if self.thinking_display:
            param["display"] = self.thinking_display
        return param

    def _adaptive(self) -> bool:
        if self.thinking_mode:
            return self.thinking_mode == "adaptive"
        return self.thinking_enabled

    def _build_output_config(self) -> dict[str, Any] | None:
        """Build the output_config parameter carrying the request's effort.

        Maps to Anthropic OutputConfigParam, whose ``effort`` is where the
        level belongs: inside the thinking parameter the API answers every
        call with HTTP 400 invalid_request_error "thinking.adaptive.effort:
        Extra inputs are not permitted".  Effort steers adaptive thinking, so
        a call without thinking sends none. The level is the request's
        (``_request_effort``), which a section's own level differs from only
        when a per-message effort carries it (``format_messages``).
        """
        if not self._adaptive() or not self._request_effort:
            return None
        return {"effort": self._request_effort}

    # ── Response parsing ────────────────────────────────────────

    @staticmethod
    def _usage_from_sdk(u: Any) -> Usage:
        """Build Usage from the SDK's typed usage object.

        ``usage.cache_creation`` splits the write total by TTL; it is None on
        responses that wrote nothing.
        """
        if u is None:
            return Usage()
        cache_creation = getattr(u, "cache_creation", None)
        return Usage(
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
            cache_write_1h_tokens=getattr(
                cache_creation, "ephemeral_1h_input_tokens", 0
            )
            or 0,
        )

    @classmethod
    def _response_to_llm(cls, response: Any) -> LLMResponse:
        """Convert an Anthropic SDK Message (or final-message object) to LLMResponse.

        Its content is kept as returned, every block in its order
        (``content_blocks``: each thinking block with its signature, a
        redacted one, text, tool calls), for the calls of the same turn to
        send back unchanged; ``thinking`` joins the readable thinking.
        """
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        thinking: list[str] = []

        for block in response.content or []:
            btype = block.type
            if btype == "text":
                text_parts.append(block.text)
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        arguments=_safe_parse_args(block.input),
                    )
                )
            elif btype == "thinking" and block.thinking:
                thinking.append(block.thinking)

        stop = _stop_reason(response)
        details = getattr(response, "stop_details", None)
        transformations = getattr(response, "input_transformations", None)

        return LLMResponse(
            text="\n".join(text_parts) if text_parts else None,
            tool_calls=tool_calls,
            stop_reason=stop,
            usage=cls._usage_from_sdk(response.usage),
            thinking="\n\n".join(thinking) if thinking else None,
            raw=response,
            model=response.model,
            message_id=str(getattr(response, "id", "") or ""),
            cache_miss_reason=_cache_miss_reason(response),
            input_transformations=len(transformations)
            if isinstance(transformations, list)
            else 0,
            refusal_category=str(getattr(details, "category", "") or "")
            if stop == "refusal"
            else "",
            _content_blocks=[
                block.model_dump(mode="json", exclude_none=True)
                for block in response.content or []
            ],
        )

    # ── Completion ──────────────────────────────────────────────

    async def complete(
        self,
        system: SystemPrompt,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        """Call Anthropic Messages API.

        A request asks for the beta of each message that needs one
        (``_REQUIRED_BETAS``: a turn-scoped system message, a per-message
        effort, a tool change) beside the diagnostic ones. A 400 is read in
        this order: one that names such a message or its beta is the API's
        error, raised at once with one ERROR line naming the beta (there is
        no other form of the request, and the deploy's smoke proves each on
        every key); a denial for money is the key pool's; any other 400
        while diagnostic betas are on goes to ``_without_refused_betas``,
        which never drops a required beta.
        """
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "system": system,
            "messages": messages,
        }
        if tools:
            params["tools"] = tools
        required = [
            (beta, what, refused)
            for beta, what, needs, refused in _REQUIRED_BETAS
            if any(needs(m) for m in messages)
        ]

        thinking_param = self._build_thinking_param()
        if thinking_param:
            params["thinking"] = thinking_param
        output_config = self._build_output_config()
        if output_config:
            params["output_config"] = output_config
        betas = [*self._betas, *(beta for beta, _, _ in required)]
        if betas:
            params["extra_headers"] = {"anthropic-beta": ",".join(betas)}
        if _CACHE_DIAGNOSIS in self._betas:
            # The response this request extends: the previous call of the turn,
            # else the last answer of the conversation; None on its first call.
            params["extra_body"] = {
                "diagnostics": {
                    "previous_message_id": kwargs.get("previous_message_id")
                }
            }

        # Streamed, but for a cache pre-warm: the SDK refuses a non-streamed
        # request whose max_tokens implies more than 10 minutes of generation
        # (over 21333); the final message carries the same content, usage and
        # stop_reason a non-streamed response would. max_tokens 0 is
        # Anthropic's documented pre-warm (prompt-caching page): it reads or
        # writes the cache up to the breakpoint and generates nothing, and
        # the API refuses it streamed; the thinking and effort settings stay,
        # since the requests it warms for carry them.
        def _stream_to_message() -> Any:
            assert self.client is not None
            if params["max_tokens"] == 0:
                return self.client.messages.create(**params)
            with self.client.messages.stream(**params) as stream:
                return stream.get_final_message()

        try:
            response: Any = await run_blocking(_stream_to_message)
        except anthropic.APIStatusError as e:
            # HOTFIX(2026-02-27): Anthropic SDK mid-stream SSE error misclassification.
            # SDK bug (v0.81.0+, github.com/anthropics/anthropic-sdk-python#688):
            # Stream.__stream__() catches SSE "error" events and calls
            # _make_status_error(response=self.response) — but self.response is
            # the original HTTP 200, not the error. So overloaded_error (529) arrives
            # as APIStatusError(status_code=200). Our retry system sees 200 < 429
            # and skips retry. Fix: inspect body, re-raise as correct exception class
            # with synthesized response carrying the correct status code.
            # Remove when test_sdk_bug_still_exists (test_providers.py) fails.
            if e.status_code < 429:
                body = getattr(e, "body", None)
                if isinstance(body, dict):
                    err = body.get("error", body)
                    if isinstance(err, dict):
                        etype = err.get("type", "")
                        if etype == "overloaded_error":
                            resp529 = httpx.Response(529, request=e.response.request)
                            raise _OverloadedError(
                                str(e),
                                response=resp529,
                                body=body,
                            ) from e
                        if etype == "api_error":
                            resp500 = httpx.Response(500, request=e.response.request)
                            raise anthropic.InternalServerError(
                                str(e),
                                response=resp500,
                                body=body,
                            ) from e
            refusals = [
                (beta, what)
                for beta, what, refused in required
                if e.status_code == 400 and any(w in str(e) for w in refused)
            ]
            for beta, what in refusals:
                log.error(
                    "Anthropic refused the %s (beta %s) for %s: %s",
                    what,
                    beta,
                    self.model,
                    str(e)[:300],
                )
            if refusals:
                raise
            denial = _money_denial(e)
            if denial is not None:
                raise denial from e
            if e.status_code == 400 and self._betas:
                # A diagnostic never costs the call: it goes again without it.
                # A required beta stays: it is not theirs to drop.
                return await self._without_refused_betas(
                    e, system, messages, tools, **kwargs
                )
            raise

        result = self._response_to_llm(response)
        if result.cache_miss_reason not in ("", "pending") or (
            result.input_transformations
        ):
            log.info(
                "Anthropic diagnostics: cache miss %s; %d input transformations",
                result.cache_miss_reason or "none",
                result.input_transformations,
            )
        return result

    async def _without_refused_betas(
        self,
        error: anthropic.APIStatusError,
        system: SystemPrompt,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        """The call a 400 refused, sent again without the diagnostic betas that may have caused it.

        A diagnostic must never cost a call. The API answers a beta it does
        not take (or the cache diagnostics' request field) with a 400; when
        its message names some, those go, else all of them. A beta dropped
        this way stays off until the provider is built again (the next
        start), with one WARNING. When the call fails again without them and
        the refusal named none, they were not the cause: they are asked
        again, and the second error is the API's.
        """
        body = error.body if isinstance(error.body, dict) else {}
        err = body.get("error", body)
        message = str(err.get("message", "")) if isinstance(err, dict) else ""
        named = [b for b in self._betas if b in message]
        if _CACHE_DIAGNOSIS in self._betas and (
            "diagnostics" in message or "previous_message_id" in message
        ):
            named = sorted({*named, _CACHE_DIAGNOSIS})
        dropped = named or list(self._betas)
        kept = self._betas
        self._betas = [b for b in kept if b not in dropped]
        try:
            return await self.complete(system, messages, tools, **kwargs)
        # Whatever ends the second call: betas it did not name were not its
        # cause, so they are asked again; the error stays the API's.
        except Exception:
            if not named:
                self._betas = kept
            raise
        finally:
            if self._betas != kept:
                log.warning(
                    "Anthropic refused the beta %s for %s: not asked again until "
                    "the next start",
                    ", ".join(dropped),
                    self.model,
                )
