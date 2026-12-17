"""OpenAI-compatible provider.

Works with OpenAI cloud, Ollama, vLLM, llama.cpp server, LM Studio,
LocalAI, or any server implementing the OpenAI chat completions API.
Requires the OpenAI SDK. The output cap goes out under the request
parameter ``max_tokens_param`` names: ``max_tokens``, which compatible
servers read, or ``max_completion_tokens``, which OpenAI cloud's o-series
reasoning models require.

Small-model optimizations:
- Thinking token detection: parses <think>...</think> blocks from reasoning models
- Prompt cache awareness: reads prompt_tokens_details.cached_tokens (OpenAI, llama-server)
- Thinking budget: passes thinking budget parameters to compatible servers
- Slot affinity: supports id_slot for per-session prompt cache pinning
"""

from __future__ import annotations

import logging
import re
from typing import Any

import openai

from async_utils import run_blocking

from . import (
    LLMResponse,
    ModelCapabilities,
    SystemPrompt,
    ToolCall,
    Usage,
    _parse_json,
)
from ._openai_wire import OpenAIWireMixin

_STOP_REASON_MAP = {
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "stop": "end_turn",
}

# The request parameters the output cap can go out under. OpenAI cloud marks
# max_tokens deprecated and its o-series reasoning models refuse it, reading
# only max_completion_tokens; OpenAI-compatible servers read max_tokens.
_MAX_TOKENS_PARAMS: tuple[str, ...] = ("max_tokens", "max_completion_tokens")

log = logging.getLogger(__name__)


# ── Thinking block extraction ───────────────────────────────────


def _strip_thinking(text: str) -> tuple[str, str]:
    """Extract and remove <think>...</think> blocks from model output.

    Returns (cleaned_text, thinking_content).
    Handles multiple think blocks and partial blocks at the start.
    """
    if not text or "<think>" not in text:
        return text, ""
    thinking_parts: list[str] = []
    cleaned = text
    # Extract complete <think>...</think> blocks
    for match in re.finditer(r"<think>(.*?)</think>", text, re.DOTALL):
        thinking_parts.append(match.group(1).strip())
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
    # Handle unclosed <think> at the start (model still thinking)
    if cleaned.strip().startswith("<think>"):
        rest = cleaned.strip()[len("<think>") :]
        thinking_parts.append(rest.strip())
        cleaned = ""
    return cleaned.strip(), "\n".join(thinking_parts)


# ── Provider ────────────────────────────────────────────────────


class OpenAIProvider(OpenAIWireMixin):
    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int = 4096,
        base_url: str = "",
        thinking_budget: int = 0,
        slot_id: int = -1,
        capabilities: ModelCapabilities | None = None,
        provider_name: str = "",
        max_tokens_param: str = "max_tokens",
    ):
        if max_tokens_param not in _MAX_TOKENS_PARAMS:
            # Config is immutable after load: refused here, a typo fails
            # startup (primary) or falls back to primary (routed) instead of
            # reaching the SDK as an unknown keyword on every call.
            raise ValueError(
                f"max_tokens_param = {max_tokens_param!r} in [models.*] is not a "
                f"parameter the openai provider can send the output cap under; use "
                f"{' or '.join(_MAX_TOKENS_PARAMS)} (max_completion_tokens for "
                f"OpenAI cloud, max_tokens for an OpenAI-compatible server)"
            )
        self.provider_name = provider_name
        self.api_key = api_key or "not-needed"
        self.base_url = base_url.rstrip("/")
        kwargs: dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self.client = openai.OpenAI(**kwargs)
        self.model = model
        self.max_tokens = max_tokens
        self.max_tokens_param = max_tokens_param
        self.thinking_budget = thinking_budget
        self.slot_id = slot_id  # llama-server slot affinity (-1 = auto)
        self._capabilities = capabilities or ModelCapabilities()

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    # ── Response parsing ────────────────────────────────────────

    @staticmethod
    def _usage_from_sdk(u: Any) -> Usage:
        """Build Usage from the SDK's typed usage object.

        ``prompt_tokens_details.cached_tokens`` is where OpenAI reports it and
        where llama-server does too: ``usage_json_oaicompat`` (tools/server/
        server-task.cpp) writes ``n_prompt_tokens_cache``, the prompt tokens its
        KV cache reused, under that key. No other key is read.

        It is the cached *part* of ``prompt_tokens``, not a segment
        beside it, so it is subtracted out: ``input_tokens`` is the part of the
        prompt the server processed cold, exactly as on Anthropic and Mistral.
        Carrying the prompt total instead counted the cached prefix twice —
        once in ``Usage.context_tokens`` and once in ``MeteringDB.record``,
        which bills input and cache-read at their own rates.
        """
        if u is None:
            return Usage()
        prompt_tokens = u.prompt_tokens or 0
        completion_tokens = u.completion_tokens or 0
        details = getattr(u, "prompt_tokens_details", None)
        cache_read = details.cached_tokens if details and details.cached_tokens else 0
        if cache_read > prompt_tokens:
            log.warning(
                "Server reported cached_tokens=%d above prompt_tokens=%d, so it "
                "is not the cached part of the prompt: dropping it and billing "
                "the whole prompt uncached. Check what this server means by "
                "cached_tokens before trusting its cache-read costs.",
                cache_read,
                prompt_tokens,
            )
            cache_read = 0
        return Usage(
            input_tokens=prompt_tokens - cache_read,
            output_tokens=completion_tokens,
            cache_read_tokens=cache_read,
        )

    # ── Request ─────────────────────────────────────────────────

    def _request_params(
        self,
        system: SystemPrompt,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> dict[str, Any]:
        """Build the chat-completions request ``complete`` sends.

        The output cap goes out under ``max_tokens_param``. llama-server
        extras ride in ``extra_body``: ``id_slot`` pins a slot for prompt-cache
        reuse, and ``thinking_budget`` goes only on calls without tools, to
        save generation time on tool turns.
        """
        api_messages: list[dict[str, Any]] = []
        if system:
            api_messages.append({"role": "system", "content": system})
        api_messages.extend(messages)

        params: dict[str, Any] = {
            "model": self.model,
            "messages": api_messages,
            self.max_tokens_param: max_tokens,
        }
        if tools:
            params["tools"] = tools

        extra_body: dict[str, Any] = {}
        if self.slot_id >= 0:
            extra_body["id_slot"] = self.slot_id
        if self.thinking_budget > 0 and not tools:
            extra_body["thinking_budget"] = self.thinking_budget
        if extra_body:
            params["extra_body"] = extra_body
        return params

    # ── Completion ──────────────────────────────────────────────

    async def complete(
        self,
        system: SystemPrompt,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        """Call OpenAI-compatible chat completions API.

        Handles:
        - Thinking token detection (strips <think> blocks from reasoning models)
        - Prompt cache awareness (prompt_tokens_details.cached_tokens)
        - Thinking budget / slot affinity for llama-server
        """
        params = self._request_params(
            system,
            messages,
            tools,
            kwargs.get("max_tokens", self.max_tokens),
        )
        response: Any = await run_blocking(
            self.client.chat.completions.create,
            **params,
        )

        choice = response.choices[0]
        message = choice.message

        # Content + thinking-block detection (reasoning models emit <think>...</think>)
        content = message.content or ""
        thinking_text: str | None = None
        if content and "<think>" in content:
            content, thinking_text = _strip_thinking(content)
        if thinking_text:
            log.debug("Thinking detected: ~%d chars", len(thinking_text))

        # Tool calls — arguments arrive as JSON strings
        tool_calls: list[ToolCall] = []
        for tc in message.tool_calls or []:
            args_raw = tc.function.arguments
            parsed = _parse_json(args_raw) if isinstance(args_raw, str) else args_raw
            args = parsed if isinstance(parsed, dict) else {"raw": args_raw}
            tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))

        # Normalize finish_reason to our stop_reason vocabulary
        stop = _STOP_REASON_MAP.get(choice.finish_reason or "", "end_turn")

        usage = self._usage_from_sdk(response.usage)
        if usage.cache_read_tokens == 0 and usage.input_tokens > 1000:
            log.debug(
                "Prompt cache miss: %d prompt tokens processed cold "
                "(no cached_tokens in response). Full re-processing may "
                "indicate slot mismatch or first request.",
                usage.input_tokens,
            )

        return LLMResponse(
            text=content or None,
            tool_calls=tool_calls,
            stop_reason=stop,
            usage=usage,
            thinking=thinking_text,
            raw=response,
            model=response.model,
        )
