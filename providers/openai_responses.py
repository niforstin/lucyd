"""OpenAI provider on the Responses API, for OpenAI's reasoning models.

Selected by ``api = "responses"`` on an ``openai`` model; ``providers/openai.py``
keeps Chat Completions for OpenAI-compatible servers (llama.cpp), whose wire
has no place for what a reasoning model carries between calls.

Stateless: every request sends the whole history with ``store=false`` and asks
for the reasoning's encrypted content. A response's output items (its
reasoning, the message with its ``phase``, its function calls) are kept on the
agent row as returned (``output_items``) and replayed verbatim on every later
call, so the reasoning that chose a tool call reaches the call that reads its
result. The API drops a replayed item it cannot use (another organization or
model, an edited prefix) without an error and names it in the response's
``input_transformations``; ``_log_dropped_inputs`` logs that. Rows another
model wrote (their ``model`` is not this provider's, or they have no
``output_items``) are rebuilt from their neutral fields, and an Anthropic
row's ``content_blocks`` are never sent.

One request shape for a whole turn: each call's input begins with the previous
call's input byte for byte. The system prompt is the first input item (a
developer message; top-level ``instructions`` would sit after the input, never
cached), and the turn's trailer stays right after the row the turn opened on
(``messages.turn_opener_index``), never behind the turn's own items. So no
replayed reasoning item loses its prefix inside a turn, and each call reads the
cache entry the call before it wrote. Cache entries (OpenAI's prompt-caching
guide, GPT-5.6 and later): the implicit one at the request's latest eligible
message (a user message or a turn's tool outputs), and an explicit breakpoint
at the end of the system prompt and of the turn's opening row, which the next
turn, without this turn's trailer, still reads up to: three of the four writes a
request may make. Compaction asks for explicit mode with no breakpoint: nothing
written.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal, get_args, get_type_hints

import openai
from openai.types.shared_params import Reasoning

from async_utils import run_blocking
from messages import Message, provider_text, turn_opener_index

from . import (
    CacheScope,
    LLMResponse,
    ModelCapabilities,
    SystemPrompt,
    ToolCall,
    Usage,
    _parse_json,
)

log = logging.getLogger(__name__)


def _sdk_values(annotation: object) -> tuple[str, ...]:
    """The strings an ``Optional[Literal[...]]`` field of the installed SDK accepts."""
    if getattr(annotation, "__origin__", None) is not Literal:
        annotation = next(a for a in get_args(annotation) if a is not type(None))
    return tuple(str(value) for value in get_args(annotation))


_REASONING_FIELDS = get_type_hints(Reasoning)
# reasoning.effort and reasoning.summary as the installed SDK names them;
# test_sdk_backed_sets_come_from_the_sdk pins both.
_EFFORT_LEVELS: tuple[str, ...] = _sdk_values(_REASONING_FIELDS["effort"])
_SUMMARY_MODES: tuple[str, ...] = _sdk_values(_REASONING_FIELDS["summary"])

# prompt_cache_options.ttl on GPT-5.6 and later (OpenAI's prompt-caching guide;
# the SDK pin does not type it): a "30m" entry (the default) lives 30 minutes
# from its last read, a "12h" entry 12 hours from its write.
_CACHE_TTL_SECONDS: dict[str, float] = {"30m": 1800.0, "12h": 43200.0}
_DEFAULT_CACHE_TTL = "30m"
# An explicit cache breakpoint, on an input_text block (the guide's own shape).
_BREAKPOINT: dict[str, str] = {"mode": "explicit"}


def _input_text(text: str, breakpoint: bool = False) -> dict[str, Any]:
    """An ``input_text`` block, ending on an explicit cache breakpoint when asked."""
    block: dict[str, Any] = {"type": "input_text", "text": text}
    if breakpoint:
        block["prompt_cache_breakpoint"] = dict(_BREAKPOINT)
    return block


class OpenAIResponsesProvider:
    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int = 4096,
        base_url: str = "",
        thinking_effort: str = "",
        thinking_display: str = "",
        cache_ttl: str = "",
        capabilities: ModelCapabilities | None = None,
        provider_name: str = "",
    ):
        # Config is immutable after load: a value the SDK does not name fails
        # startup (primary) or falls back to primary (routed) here, never one
        # HTTP 400 per call.
        for key, value, valid in (
            ("thinking_effort", thinking_effort, _EFFORT_LEVELS),
            ("thinking_display", thinking_display, _SUMMARY_MODES),
            ("cache_ttl", cache_ttl, tuple(_CACHE_TTL_SECONDS)),
        ):
            if value and value not in valid:
                raise ValueError(
                    f"{key} = {value!r} in [models.*] is not a value the openai "
                    f'responses api accepts; use one of {", ".join(valid)}, or "" '
                    f"to leave it unset"
                )
        self._capabilities = capabilities or ModelCapabilities()
        self.provider_name = provider_name
        self.api_key = api_key or "not-needed"
        self.base_url = base_url.rstrip("/")
        kwargs: dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self.client = openai.OpenAI(**kwargs)
        self.model = model
        self.max_tokens = max_tokens
        self.thinking_effort = thinking_effort
        self.thinking_display = thinking_display
        # One of _CACHE_TTL_SECONDS, or "" for the server's default; sent on
        # conversation turns only (_cache_ttl_for)
        self.cache_ttl = cache_ttl

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    # ── Format helpers ──────────────────────────────────────────

    def format_tools(
        self, tools: list[dict[str, Any]], withheld: frozenset[str] = frozenset()
    ) -> list[dict[str, Any]]:
        """Function tools with ``strict: false``: the schema goes as written.

        Left unset, the API normalizes a schema to strict mode, which makes
        every optional argument required. Only the tools the turn offers:
        this wire cannot remove one after a row (*withheld*).
        """
        return [
            {
                "type": "function",
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
                "strict": False,
            }
            for t in tools
            if t["name"] not in withheld
        ]

    def _cache_ttl_for(self, scope: CacheScope) -> str:
        """The retention this call asks for: ``cache_ttl`` on a conversation, else none.

        A human is on the other end of a conversation turn and their reply gaps
        outlast the 30-minute default; a pass or sub-agent reads its own entry
        within seconds, and compaction's prefix is never read back, so the
        pricier long write (2x the 30-minute one) would buy them nothing.
        """
        return self.cache_ttl if scope == "conversation" else ""

    def _cache_options(self, scope: CacheScope) -> dict[str, str]:
        """``prompt_cache_options`` for a call at *scope*: ``{}`` sends none.

        ``none`` (compaction, whose prefix nothing reads back) is explicit mode
        with no breakpoint, which writes nothing; a conversation turn asks for
        ``cache_ttl``; anything else gets the server's default.
        """
        if scope == "none":
            return {"mode": "explicit"}
        ttl = self._cache_ttl_for(scope)
        return {"ttl": ttl} if ttl else {}

    def format_system(
        self, blocks: list[dict[str, str]], *, cache_scope: CacheScope = "loop"
    ) -> SystemPrompt:
        """The request fields the system prompt brings, as one dict: ``developer``,
        the first input item (the blocks joined, ending on a cache breakpoint
        unless the scope caches nothing), and ``extra_body`` with the call's
        ``prompt_cache_options`` (the SDK pin's ``create()`` has no such keyword),
        which only the request as a whole can carry. ``complete`` sends both."""
        fields: dict[str, Any] = {}
        text = "\n\n".join(b["text"] for b in blocks)
        if text:
            fields["developer"] = {
                "role": "developer",
                "content": [_input_text(text, breakpoint=cache_scope != "none")],
            }
        options = self._cache_options(cache_scope)
        if options:
            fields["extra_body"] = {"prompt_cache_options": options}
        return [fields]

    def cache_lifetime(self, scope: CacheScope) -> float:
        """Seconds the entry this provider asks for at *scope* lives."""
        return _CACHE_TTL_SECONDS[self._cache_ttl_for(scope) or _DEFAULT_CACHE_TTL]

    def format_messages(
        self,
        messages: list[Message],
        *,
        cache_scope: CacheScope = "loop",
        trailer: str = "",
    ) -> list[dict[str, Any]]:
        """Internal rows as Responses input items, the trailer right after the turn's opening row.

        An agent row this provider's model wrote (its ``model``) replays its
        ``output_items`` as returned; any other agent row (another provider's,
        another model's) becomes its text as an assistant message and its tool
        calls as ``function_call`` items, so no reasoning crosses models. A user row is a list of
        blocks (its images, then its text), the same on every call, so the
        breakpoint its opening call put on its last block is the only thing
        that changes when it becomes history. The trailer is an item of its
        own, placed right after the row the turn opened on
        (``turn_opener_index``) on every call of the turn: anywhere else it
        would move when the turn's own items arrive, edit the prefix of the
        reasoning made after it, and the API drops such an item.
        """
        opener = turn_opener_index(messages)
        breakpoint = cache_scope != "none"
        items: list[dict[str, Any]] = []
        trailer_at = 0
        for i, msg in enumerate(messages):
            if msg["role"] == "user":
                image_blocks: list[dict[str, Any]] = msg.get("_image_blocks") or []  # type: ignore[assignment]  # transient key, stripped before persistence
                content = [
                    {
                        "type": "input_image",
                        "image_url": f"data:{b['media_type']};base64,{b['data']}",
                        "detail": "auto",
                    }
                    for b in image_blocks
                ] + [_input_text(provider_text(msg), breakpoint and i == opener)]
                items.append({"role": "user", "content": content})
            elif msg["role"] == "agent":
                if msg.get("output_items") and msg.get("model") == self.model:
                    items.extend(msg["output_items"])
                else:
                    if msg.get("text"):
                        items.append({"role": "assistant", "content": msg["text"]})
                    for tc in msg.get("tool_calls", []):
                        args = tc["arguments"]
                        items.append(
                            {
                                "type": "function_call",
                                "call_id": tc["id"],
                                "name": tc["name"],
                                "arguments": json.dumps(args)
                                if isinstance(args, dict)
                                else args,
                            }
                        )
            elif msg["role"] == "tool_result":
                for r in msg["results"]:
                    items.append(
                        {
                            "type": "function_call_output",
                            "call_id": r["tool_call_id"],
                            "output": r["content"]
                            if isinstance(r["content"], str)
                            else json.dumps(r["content"]),
                        }
                    )
            if i == opener:
                trailer_at = len(items)
        if trailer:
            items.insert(
                trailer_at, {"role": "user", "content": [_input_text(trailer)]}
            )
        return items

    # ── Response parsing ────────────────────────────────────────

    @staticmethod
    def _usage_from_sdk(u: Any) -> Usage:
        """Build Usage from the SDK's typed usage object.

        ``input_tokens`` is the whole prompt; its details name the part read
        from the cache (``cached_tokens``) and the part written to it
        (``cache_write_tokens``, GPT-5.6 and later; the SDK pin does not type
        it, so it is read off the model's extra fields). Both are subtracted
        out, so ``input_tokens`` is the part processed cold, as on every
        provider, and each part bills at its own rate. The 12-hour writes
        (``cache_write_tokens_details.ttl_12h_tokens``) are the long-TTL subset
        ``Usage.cache_write_1h_tokens`` carries, billed at ``cost_per_mtok``'s
        fifth rate.
        """
        if u is None:
            return Usage()
        details = u.input_tokens_details
        cache_read = (details.cached_tokens or 0) if details else 0
        cache_write = getattr(details, "cache_write_tokens", 0) or 0
        by_ttl = getattr(details, "cache_write_tokens_details", None) or {}
        cache_write_long = (
            by_ttl.get("ttl_12h_tokens", 0)
            if isinstance(by_ttl, dict)
            else getattr(by_ttl, "ttl_12h_tokens", 0)
        ) or 0
        if cache_read + cache_write > u.input_tokens:
            log.warning(
                "OpenAI reported cached_tokens=%d and cache_write_tokens=%d above "
                "input_tokens=%d, so they are not parts of the prompt: billing the "
                "whole prompt uncached.",
                cache_read,
                cache_write,
                u.input_tokens,
            )
            cache_read = cache_write = cache_write_long = 0
        return Usage(
            input_tokens=u.input_tokens - cache_read - cache_write,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            cache_write_1h_tokens=cache_write_long,
        )

    @staticmethod
    def _log_dropped_inputs(response: Any) -> None:
        """One line when the API dropped replayed input items, with its reasons."""
        dropped = getattr(response, "input_transformations", None)
        if not dropped:
            return
        reasons = sorted(
            {
                str(t.get("reason") if isinstance(t, dict) else t)
                for t in dropped
                if t is not None
            }
        )
        log.info(
            "OpenAI dropped %d replayed input items: %s",
            len(dropped),
            ", ".join(reasons),
        )

    @classmethod
    def _response_to_llm(cls, response: Any) -> LLMResponse:
        """Convert an SDK ``Response`` to LLMResponse, its output items kept for replay."""
        if response.status not in ("completed", "incomplete"):
            raise RuntimeError(
                f"OpenAI response {response.id} ended {response.status}: "
                f"{response.error}"
            )
        texts: list[str] = []
        summaries: list[str] = []
        tool_calls: list[ToolCall] = []
        refused = False
        for item in response.output:
            if item.type == "reasoning":
                summaries.extend(s.text for s in item.summary)
            elif item.type == "message":
                for part in item.content:
                    if part.type == "output_text":
                        texts.append(part.text)
                    elif part.type == "refusal":
                        refused = True
            elif item.type == "function_call":
                parsed = _parse_json(item.arguments)
                tool_calls.append(
                    ToolCall(
                        id=item.call_id,
                        name=item.name,
                        arguments=parsed
                        if parsed is not None
                        else {"raw": item.arguments},
                    )
                )

        reason = (
            response.incomplete_details.reason if response.incomplete_details else None
        )
        if refused or reason == "content_filter":
            log.warning(
                "Model declined the request: stop_reason=refusal (%s)",
                "content_filter" if reason == "content_filter" else "refusal",
            )
            stop = "refusal"
        elif reason == "max_output_tokens":
            stop = "max_tokens"
        elif tool_calls:
            stop = "tool_use"
        else:
            stop = "end_turn"

        cls._log_dropped_inputs(response)
        return LLMResponse(
            text="\n".join(texts) if texts else None,
            tool_calls=tool_calls,
            stop_reason=stop,
            usage=cls._usage_from_sdk(response.usage),
            thinking="\n\n".join(summaries) if summaries else None,
            raw=response,
            model=response.model,
            _output_items=[
                item.model_dump(mode="json", exclude_none=True)
                for item in response.output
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
        """Call the Responses API, stateless (``store=false``)."""
        params: dict[str, Any] = {
            "model": self.model,
            "input": messages,
            "max_output_tokens": kwargs.get("max_tokens", self.max_tokens),
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        if isinstance(system, str):
            raise TypeError(
                "OpenAIResponsesProvider.complete takes its own format_system output"
            )
        fields = system[0]
        if "developer" in fields:
            params["input"] = [fields["developer"], *messages]
        if "extra_body" in fields:
            params["extra_body"] = fields["extra_body"]
        if tools:
            params["tools"] = tools
        reasoning: dict[str, str] = {}
        if self.thinking_effort:
            reasoning["effort"] = self.thinking_effort
        if self.thinking_display:
            reasoning["summary"] = self.thinking_display
        if reasoning:
            params["reasoning"] = reasoning
        response: Any = await run_blocking(self.client.responses.create, **params)
        return self._response_to_llm(response)
