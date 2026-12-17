"""Shared OpenAI-compatible wire formatting.

OpenAIProvider and MistralProvider both speak the OpenAI chat-completions wire
format, so their tool/system/message formatting is identical. It lives here
once and both providers inherit it. (Anthropic has its own wire format and does
not use this.)
"""

from __future__ import annotations

import json
from typing import Any

from messages import Message, provider_text

from . import CacheScope, SystemPrompt


class OpenAIWireMixin:
    """Tool/system/message formatting for OpenAI-compatible chat APIs."""

    def format_tools(
        self, tools: list[dict[str, Any]], withheld: frozenset[str] = frozenset()
    ) -> list[dict[str, Any]]:
        """The tools the turn offers: this wire cannot remove one after a row."""
        formatted = []
        for t in tools:
            if t["name"] in withheld:
                continue
            formatted.append(
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["input_schema"],
                    },
                }
            )
        return formatted

    def format_system(
        self, blocks: list[dict[str, str]], *, cache_scope: CacheScope = "loop"
    ) -> SystemPrompt:
        """Concatenate system blocks into a single string.

        OpenAI-compatible APIs have no per-block cache control (caching is
        server-side), so the tier tags and *cache_scope* are flattened away here.
        """
        return "\n\n".join(b["text"] for b in blocks)

    def cache_lifetime(self, scope: CacheScope) -> float:
        """0: the server caches prefixes on its own terms, for no lifetime the request sets."""
        return 0.0

    @staticmethod
    def _convert_content_blocks(content: Any) -> Any:
        """Convert neutral image blocks to the OpenAI data-URI image format.

        Text blocks pass through unchanged. Neutral image blocks
        {"type": "image", "media_type": ..., "data": ...} become
        {"type": "image_url", "image_url": {"url": "data:mime;base64,..."}}.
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
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{block['media_type']};base64,{block['data']}",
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
        """Convert internal message format to OpenAI chat-completions format.

        A user row's framework cues are folded back into its text here
        (``messages.provider_text``) — the request carries them, the stored
        row keeps them out of the user's words.

        *cache_scope* is ignored: caching is server-side on this wire.
        """
        result: list[dict[str, Any]] = []
        for msg in messages:
            if msg["role"] == "user":
                content: Any = provider_text(msg)
                image_blocks: list[dict[str, Any]] | None = msg.get("_image_blocks")  # type: ignore[assignment]  # transient key, stripped before persistence
                if image_blocks:
                    content = image_blocks + [
                        {
                            "type": "text",
                            "text": content if isinstance(content, str) else "",
                        }
                    ]
                result.append(
                    {
                        "role": "user",
                        "content": self._convert_content_blocks(content),
                    }
                )

            elif msg["role"] == "agent":
                entry: dict[str, Any] = {"role": "assistant"}
                text = msg.get("text", "")
                tool_calls_raw = msg.get("tool_calls", [])
                if text:
                    entry["content"] = text
                if tool_calls_raw:
                    entry["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["arguments"])
                                if isinstance(tc["arguments"], dict)
                                else tc["arguments"],
                            },
                        }
                        for tc in tool_calls_raw
                    ]
                if not text and not tool_calls_raw:
                    entry["content"] = ""
                result.append(entry)

            elif msg["role"] == "tool_result":
                for r in msg["results"]:
                    result.append(
                        {
                            "role": "tool",
                            "tool_call_id": r["tool_call_id"],
                            "content": r["content"]
                            if isinstance(r["content"], str)
                            else json.dumps(r["content"]),
                        }
                    )

        if trailer:
            self._append_trailer(result, trailer)
        return result

    @staticmethod
    def _append_trailer(result: list[dict[str, Any]], trailer: str) -> None:
        """Per-turn text at the very end of the request, never persisted.

        Tool results are separate ``tool`` messages on this wire, so after
        them the trailer becomes its own user message; a closing user message
        gets it appended.
        """
        if result and result[-1]["role"] == "user":
            content = result[-1]["content"]
            if isinstance(content, list):
                content.append({"type": "text", "text": trailer})
            else:
                result[-1]["content"] = (
                    f"{content}\n\n{trailer}" if content else trailer
                )
            return
        result.append({"role": "user", "content": trailer})
