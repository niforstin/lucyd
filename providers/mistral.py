"""Mistral provider.

Works with models accessible through the Mistral chat completions API.
Requires the mistralai package, pinned in requirements.txt.

Uses the sync SDK client with run_blocking for consistency with the
Anthropic and OpenAI providers' async patterns.
"""

from __future__ import annotations

import logging
from typing import Any

from mistralai import Mistral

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

log = logging.getLogger(__name__)


class MistralProvider(OpenAIWireMixin):
    """Provider for Mistral API models.

    Uses the mistralai SDK for all API calls.  No httpx fallback —
    the SDK is a required dependency for this provider.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int = 4096,
        base_url: str = "",
        capabilities: ModelCapabilities | None = None,
        provider_name: str = "",
    ):
        self.provider_name = provider_name
        self.api_key = api_key or "not-needed"
        self.model = model
        self.max_tokens = max_tokens
        self._capabilities = capabilities or ModelCapabilities()
        kwargs: dict[str, Any] = {"api_key": self.api_key}
        if base_url:
            kwargs["server_url"] = base_url
        self.client: Any = Mistral(
            **kwargs
        )  # mistralai.Mistral — Any due to missing stubs

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    # ── Response parsing ────────────────────────────────────────────

    @staticmethod
    def _parse_tool_args(raw: Any) -> dict[str, Any]:
        """Parse tool call arguments from Mistral response.

        Mistral returns arguments as ``Union[Dict, str]``.  Handle both
        forms. Invalid JSON surfaces as ``{"raw": ...}`` which the tool
        executor rejects with an error the model reads.
        """
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str):
            parsed = _parse_json(raw)
            return parsed if parsed is not None else {"raw": raw}
        return {"raw": str(raw)} if raw is not None else {}

    @staticmethod
    def _parse_usage(usage: Any) -> Usage:
        """Parse Mistral ``UsageInfo`` to internal ``Usage`` type."""
        if usage is None:
            return Usage()
        return Usage(
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        )

    @staticmethod
    def _map_stop_reason(finish_reason: Any) -> str:
        """Map Mistral finish_reason to internal stop reason string."""
        fr = str(finish_reason) if finish_reason else "stop"
        if fr == "tool_calls":
            return "tool_use"
        if fr in ("length", "model_length"):
            return "max_tokens"
        return "end_turn"

    # ── Completion ──────────────────────────────────────────────────

    async def complete(
        self,
        system: SystemPrompt,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        """Call Mistral chat completions API."""
        api_messages: list[dict[str, Any]] = []
        if system:
            api_messages.append({"role": "system", "content": system})
        api_messages.extend(messages)

        params: dict[str, Any] = {
            "model": self.model,
            "messages": api_messages,
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
        }
        if tools:
            params["tools"] = tools

        response: Any = await run_blocking(self.client.chat.complete, **params)

        if not response or not response.choices:
            return LLMResponse(
                text=None,
                tool_calls=[],
                stop_reason="end_turn",
                usage=Usage(),
                raw=response,
                model=response.model if response else "",
            )

        choice: Any = response.choices[0]
        message: Any = choice.message

        # Extract text content — string or list of content chunks
        text: str | None = None
        if isinstance(message.content, str):
            text = message.content or None
        elif isinstance(message.content, list):
            parts = []
            for chunk in message.content:
                if hasattr(chunk, "text"):
                    parts.append(chunk.text)
            text = "\n".join(parts) if parts else None

        # Extract tool calls
        tool_calls: list[ToolCall] = []
        for tc in message.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=tc.id or "",
                    name=tc.function.name,
                    arguments=self._parse_tool_args(tc.function.arguments),
                )
            )

        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            stop_reason=self._map_stop_reason(choice.finish_reason),
            usage=self._parse_usage(response.usage),
            raw=response,
            model=response.model,
        )
