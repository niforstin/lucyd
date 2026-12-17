"""LLM Provider interface and shared types.

Defines the contract between the agentic loop and any LLM backend.
Provider-specific features (caching, thinking) are handled inside
implementations, not in the interface.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from messages import AssistantMessage, Message, in_store_order

if TYPE_CHECKING:
    from conversion import CurrencyConverter
    from metering import MeteringDB


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    # The part of cache_write_tokens written with the provider's long TTL,
    # billed at cost_per_mtok's fifth rate: Anthropic's 1h (2x base against
    # 1.25x for the 5m default), OpenAI's 12h (2.5x against 1.25x for 30m).
    # A subset, not a separate bucket: cache_write_tokens stays the total for
    # every consumer.
    cache_write_1h_tokens: int = 0

    @property
    def context_tokens(self) -> int:
        """Size of the prompt the model processed, in tokens.

        Anthropic splits a prompt into three disjoint segments — uncached,
        written to the cache, read from the cache — and which one carries it
        depends on the request: a cold one writes nearly all of it to the
        cache, a warm one reads nearly all of it back. Summing the three is
        the only reading that holds for both; taking ``input_tokens`` for the
        prompt recorded a 54,919-token cold request as 2 (production,
        2026-09). Mistral reports the whole prompt as ``input_tokens`` and no
        cache tokens at all, so the sum holds there too. An OpenAI-compatible
        server reports the prompt total and the cached part of it, which
        overlap; ``OpenAIProvider._usage_from_sdk`` subtracts the cached count
        out at the boundary, so the three segments are disjoint there as well
        and ``input_tokens`` means "processed cold" for every provider.
        """
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens


@dataclass
class ModelCapabilities:
    """Structured capability declaration for a model provider.

    Populated from provider config (TOML) at construction time.
    The framework checks these before using features — never ad-hoc config keys.
    """

    supports_tools: bool = True
    supports_vision: bool = False
    max_context_tokens: int = 0


@dataclass
class CostContext:
    """Cost tracking parameters that travel together through the call chain."""

    metering: MeteringDB | None
    session_id: str
    model_name: str
    cost_rates: list[float]
    provider_name: str = ""
    currency: str = "EUR"
    converter: CurrencyConverter | None = None
    # metering.costs.call_type for this loop's turns. Scheduled turns that
    # run inside a human session (the nightly diary) set their own so their
    # cost is separable from conversation.
    call_type: str = "agentic"

    @classmethod
    def none(cls) -> "CostContext":
        """Null-object: no metering, empty fields. Avoids 'if cost else' patterns."""
        return cls(metering=None, session_id="", model_name="", cost_rates=[])


class OutOfCredit(Exception):
    """The key cannot pay: its credit is used up or a spend limit is reached.

    Raised in place of the API's error by a provider that reads its API's
    denials for money (the Anthropic provider), so a ``KeyPool`` can send the
    same call to its next key. *until* is when the denial says access returns,
    ``None`` when it names no time. Not transient: retrying on the same key is
    denied again.
    """

    def __init__(self, reason: str, until: _dt.datetime | None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.until = until


class ModelRefusal(Exception):
    """The model declined the request: a call ended on stop_reason "refusal".

    A safety classifier's decline (Opus 5.5 runs cyber, bio and
    reasoning_extraction ones) or the model's own. Such a response holds no
    content or a partial reply, never an answer, so the caller ends the turn
    on it instead of reading it as finished. The same request is declined
    again, so nothing retries it.
    """


@dataclass
class LLMResponse:
    text: str | None
    tool_calls: list[ToolCall]
    stop_reason: str  # "end_turn" | "tool_use" | "max_tokens" | "refusal"
    usage: Usage
    thinking: str | None = None
    raw: Any = None  # Provider-specific raw response (Anthropic/OpenAI/Mistral); no common type
    # The model the API says served the call; "" when the provider reports none (_call_provider_with_retry fills
    # in the one asked for). Metering and the call metrics carry it.
    model: str = ""
    # The Anthropic response's content blocks as returned (thinking with its
    # signature, text, tool calls, in order), sent back unchanged by the calls
    # of the same turn
    _content_blocks: list[dict[str, Any]] | None = field(default=None, repr=False)
    # OpenAI Responses output items as returned (reasoning with its encrypted
    # content, the message with its phase, the function calls), replayed by
    # that provider on every later call
    _output_items: list[dict[str, Any]] | None = field(default=None, repr=False)
    # The env var of the pooled key that answered (KeyPool); "" outside a pool.
    # Metering records it, and the row carries it: a key's signed reasoning
    # goes back only under that key.
    key_env: str = ""
    # Set by KeyPool: the key that answered is not the one the request was
    # formatted for, so no thinking block stood in front of it (each member
    # replays only its own). The row carries it: every later request leaves
    # out the thinking of the rows before it.
    key_switched: bool = False
    # The API's id of this response (Anthropic's msg_…), kept on the agent row:
    # the next request names it as the one it extends (cache diagnostics).
    message_id: str = ""
    # What the provider's diagnostics said: why the cache missed ("" nothing
    # diverged or none asked, "pending" the comparison is still running, else
    # the API's type), and how many changes the API made to the request.
    cache_miss_reason: str = ""
    input_transformations: int = 0
    # The category of a declined call (stop_reason "refusal"): cyber, bio, …
    refusal_category: str = ""
    # API call latency (set by _call_provider_with_retry for metering)
    _api_latency_ms: int | None = field(default=None, repr=False)
    # Set by agentic loop when per-message cost limit is exceeded
    cost_limited: bool = False
    # File paths produced by tools during the agentic loop
    attachments: list[str] = field(default_factory=list)
    # Text produced alongside tool calls in earlier turns that lost to the
    # final turn's own text (set by the agentic loop). Delivery metadata,
    # never persisted: the delivery layer falls back to it when the final
    # text is a bare silent token that would erase an undelivered reply.
    fallback_text: str | None = None
    # Agentic loop turn count (set by run_agentic_loop)
    turns: int = 0
    # Set by run_agentic_loop: the loop left no row behind the ones it was
    # handed. It appends neither an empty response nor a cost-capped one, so
    # when its first call is either, the caller's last row is still the one
    # that opened the turn.
    recorded_nothing: bool = False
    # Accumulated cost across all turns (set by agentic loop / single-shot)
    total_cost: float = 0.0

    def to_internal_message(self, model: str) -> AssistantMessage:
        """Convert to internal message format for session storage.

        *model* is the configured model of the provider that made the
        response (``LLMProvider.model``), never the snapshot the API says
        served it: a provider replays a row's ``content_blocks`` or
        ``output_items`` only when the row's ``model`` is its own. The row
        holds every object's keys in the session store's order
        (``messages.in_store_order``), so it renders on the wire the same
        before and after a restart loads it.
        """
        msg: AssistantMessage = {"role": "agent", "model": model}
        if self.key_env:
            msg["key_env"] = self.key_env
        if self.key_switched:
            msg["key_switched"] = True
        if self.message_id:
            msg["message_id"] = self.message_id
        if self.text:
            msg["text"] = self.text
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                for tc in self.tool_calls
            ]
        if self.thinking:
            msg["thinking"] = self.thinking
        if self._content_blocks:
            msg["content_blocks"] = self._content_blocks
        if self._output_items:
            msg["output_items"] = self._output_items
        msg["usage"] = {
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "cache_read_tokens": self.usage.cache_read_tokens,
            "cache_write_tokens": self.usage.cache_write_tokens,
            "context_tokens": self.usage.context_tokens,
        }
        return cast(AssistantMessage, in_store_order(msg))


SystemPrompt = list[dict[str, Any]] | str
"""Provider-formatted system prompt. Anthropic uses a list of content blocks,
OpenAI's Responses provider a one-element list of the request fields it brings
(the developer message, the call's cache options); the Chat Completions providers and
SmokeLocal a single string."""

CacheScope = Literal["none", "loop", "conversation"]
"""How long this call's cache entries must live, decided per turn by the caller.

``conversation``: a human may come back within the hour — the provider's
configured long TTL (``cache_ttl``) goes on the system breakpoints and on the
history breakpoint of the turn's first call, which the next turn reads; a
later call of the turn writes its own history entry for the 5m default, since
only the turn's next calls, seconds later, read it (Anthropic). ``loop``: the
entries only need to outlive one agentic loop's iterations (automated passes,
sub-agents) — the 5m default. ``none``: a one-shot call whose prefix nothing
else reads (compaction) — no breakpoints, because a write that is never read
costs more than plain input. Providers without per-request cache control
ignore it.
"""


class LLMProvider(Protocol):
    """Protocol for LLM provider implementations."""

    # The configured model (its [models.*] section's ``model``), sent as-is.
    # A row this provider writes carries it (``LLMResponse.to_internal_message``),
    # and only a row carrying it gets its reasoning replayed here.
    model: str
    # The provider type, the metrics' and metering's provider label.
    provider_name: str

    @property
    def capabilities(self) -> ModelCapabilities:
        """Structured capability declaration for this provider/model."""
        ...

    def format_tools(
        self, tools: list[dict[str, Any]], withheld: frozenset[str] = frozenset()
    ) -> list[dict[str, Any]]:
        """Convert generic tool schemas to provider-specific format.

        *withheld* names tools of the list the turn does not offer
        (``UserMessage.turn_withheld``). A wire that removes a tool after the
        turn's row (Anthropic) lists them, so its tool list is the same for
        every turn; every other wire leaves them out.
        """
        ...

    def format_system(
        self, blocks: list[dict[str, str]], *, cache_scope: CacheScope = "loop"
    ) -> SystemPrompt:
        """Convert system prompt blocks to provider format.

        *cache_scope* picks the TTL of the persona breakpoints (see CacheScope).
        """
        ...

    def format_messages(
        self,
        messages: list[Message],
        *,
        cache_scope: CacheScope = "loop",
        trailer: str = "",
    ) -> list[dict[str, Any]]:
        """Convert internal message format to provider's API format.

        *cache_scope* picks the TTL of the history breakpoint; it is the one
        the system prompt was formatted with, except that on a live turn's
        later calls the Anthropic wire marks the history for the 5m default
        (``CacheScope``): every long-TTL entry of a request precedes its 5m
        ones, as the API demands.

        *trailer* is per-turn text (memory recall, image note) that must reach
        the model on every iteration of a turn but never enter the persisted
        transcript: the provider renders it behind the history breakpoint of
        the turn's first call (on the row the turn opened on, the same place
        on every call of the turn), so the entry the next turn reads never
        contains it and the cached history stays byte-identical from one turn
        to the next.
        """
        ...

    def cache_lifetime(self, scope: CacheScope) -> float:
        """Seconds a cache entry this provider writes at *scope* lives after its last read.

        0 when it writes none the framework can count on: no breakpoints, or a
        cache the request does not control. Keep-warm refreshes an entry
        before it ends (``MessagePipeline._keep_warm``); the nightly summary
        continues the diary's request while its entry lives
        (``session._continued_summary``).
        """
        ...

    async def complete(
        self,
        system: SystemPrompt,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        """Send to LLM, return normalized response."""
        ...


def _parse_json(raw: str) -> dict[str, Any] | None:
    """Parse JSON tool arguments. Returns dict on success, None on failure.

    No repair heuristics: invalid JSON returns None and the tool executor
    returns an error to the model.
    """
    try:
        result = json.loads(raw)  # Any: JSON deserialization is inherently untyped
        return result if isinstance(result, dict) else None
    except (json.JSONDecodeError, TypeError):
        return None


def _build_capabilities(model_config: dict[str, Any]) -> ModelCapabilities:
    """Extract ModelCapabilities from a model config dict."""
    return ModelCapabilities(
        supports_tools=model_config.get("supports_tools", True),
        supports_vision=model_config.get("supports_vision", False),
        max_context_tokens=model_config.get("max_context_tokens", 0),
    )


def create_provider(
    model_config: dict[str, Any],
    api_key: str = "",
    key_env: str = "",
    request_effort: str = "",
) -> LLMProvider:
    """Factory: create provider from model config section.

    *key_env* names the environment variable *api_key* came from, for a member
    of a key pool (``providers.key_pool``); "" otherwise. *request_effort* is
    the level the section's requests carry at top level
    (``Config.request_effort``), read by the anthropic provider.
    """
    provider_type = model_config.get("provider", "")
    caps = _build_capabilities(model_config)

    if provider_type == "smoke-local":
        from .smoke_local import SmokeLocalProvider

        smoke_caps = ModelCapabilities(
            supports_tools=model_config.get("supports_tools", False),
            supports_vision=model_config.get("supports_vision", False),
            max_context_tokens=model_config.get("max_context_tokens", 8192),
        )
        return SmokeLocalProvider(
            model=model_config["model"],
            reply_text=model_config.get("reply_text", "SMOKE_TEST_OK"),
            max_tokens=model_config.get("max_tokens", 64),
            capabilities=smoke_caps,
            provider_name=provider_type,
        )
    if model_config.get("pool_key_envs") and provider_type != "anthropic":
        raise ValueError(
            f"pool_key_envs in [models.*] of provider {provider_type!r}: only the "
            "anthropic provider reads a key's denials for money, so another "
            "provider's pool would never hand a call to its next key"
        )
    if provider_type == "anthropic":
        from .anthropic import AnthropicProvider

        return AnthropicProvider(
            api_key=api_key,
            key_env=key_env,
            model=model_config["model"],
            max_tokens=model_config.get("max_tokens", 4096),
            base_url=model_config.get("base_url", ""),
            cache_control=model_config.get("cache_control", False),
            cache_ttl=model_config.get("cache_ttl", ""),
            thinking_enabled=model_config.get("thinking_enabled", False),
            thinking_effort=model_config.get("thinking_effort", ""),
            thinking_mode=model_config.get("thinking_mode", ""),
            thinking_display=model_config.get("thinking_display", "summarized"),
            capabilities=caps,
            provider_name=provider_type,
            request_effort=request_effort,
        )
    elif provider_type == "openai":
        api = model_config.get("api", "chat_completions")
        if api == "responses":
            from .openai_responses import OpenAIResponsesProvider

            return OpenAIResponsesProvider(
                api_key=api_key,
                model=model_config["model"],
                max_tokens=model_config.get("max_tokens", 4096),
                base_url=model_config.get("base_url", ""),
                thinking_effort=model_config.get("thinking_effort", ""),
                thinking_display=model_config.get("thinking_display", ""),
                cache_ttl=model_config.get("cache_ttl", ""),
                capabilities=caps,
                provider_name=provider_type,
            )
        if api != "chat_completions":
            raise ValueError(
                f'api = {api!r} in [models.*] is not an openai api; use "responses" '
                f'(OpenAI\'s reasoning models) or "chat_completions" (an '
                f"OpenAI-compatible server)"
            )
        from .openai import OpenAIProvider

        return OpenAIProvider(
            api_key=api_key,
            model=model_config["model"],
            max_tokens=model_config.get("max_tokens", 4096),
            base_url=model_config.get("base_url", ""),
            thinking_budget=model_config.get("thinking_budget", 0),
            slot_id=model_config.get("slot_id", -1),
            capabilities=caps,
            provider_name=provider_type,
            max_tokens_param=model_config.get("max_tokens_param", "max_tokens"),
        )
    elif provider_type == "mistral":
        from .mistral import MistralProvider

        mp: LLMProvider = MistralProvider(
            api_key=api_key,
            model=model_config["model"],
            max_tokens=model_config.get("max_tokens", 4096),
            base_url=model_config.get("base_url", ""),
            capabilities=caps,
            provider_name=provider_type,
        )
        return mp
    else:
        raise ValueError(f"Unknown provider type: {provider_type!r}")
