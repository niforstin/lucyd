"""A keep-warm refresh goes out in Anthropic's documented pre-warm form: max_tokens 0, not streamed.

Anthropic's prompt-caching page (pre-warming): a request with ``max_tokens: 0``
reads or writes the cache up to its breakpoint and generates nothing; the
response has empty content, ``stop_reason`` ``max_tokens`` and a full usage
block, and no output is billed. It refuses ``stream: true``, ``thinking.type
enabled``, ``output_config.format`` and a forced ``tool_choice``; adaptive
thinking and effort are not refused, and the follow-up requests' settings are
to be kept (a changed thinking setting invalidates the messages cache). Stubbed
at the HTTP boundary, so the SDK's own pre-flight checks run.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

anthropic = pytest.importorskip("anthropic")

from providers.anthropic import AnthropicProvider  # noqa: E402

_PREWARMED = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-fable-5-2",
    "content": [],
    "stop_reason": "max_tokens",
    "stop_sequence": None,
    "usage": {
        "input_tokens": 3,
        "output_tokens": 0,
        "cache_read_input_tokens": 81000,
        "cache_creation_input_tokens": 0,
    },
}


def _provider(requests: list[dict[str, Any]]) -> AnthropicProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if body.get("stream"):
            return httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "stream with max_tokens 0",
                    },
                },
            )
        return httpx.Response(200, json=_PREWARMED)

    p = AnthropicProvider(
        api_key="k",
        model="claude-fable-5-2",
        cache_control=True,
        cache_ttl="1h",
        thinking_mode="adaptive",
        thinking_effort="low",
        thinking_display="summarized",
        max_tokens=65536,
    )
    p.client = anthropic.Anthropic(
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return p


@pytest.mark.asyncio
async def test_a_max_tokens_0_call_is_sent_unstreamed_with_the_configured_thinking_and_effort():
    requests: list[dict[str, Any]] = []
    response = await _provider(requests).complete(
        [
            {
                "type": "text",
                "text": "persona",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            }
        ],
        [{"role": "user", "content": "hi"}],
        [],
        max_tokens=0,
    )

    assert len(requests) == 1
    sent = requests[0]
    assert sent["max_tokens"] == 0
    assert not sent.get("stream")
    assert sent["thinking"]["type"] == "adaptive"
    assert sent["output_config"]["effort"] == "low"
    assert response.text is None
    assert response.tool_calls == []
    assert response.stop_reason == "max_tokens"
    assert response.usage.cache_read_tokens == 81000
    assert response.usage.output_tokens == 0


@pytest.mark.asyncio
async def test_every_other_call_still_streams():
    requests: list[dict[str, Any]] = []
    with pytest.raises(anthropic.APIStatusError):
        await _provider(requests).complete([], [{"role": "user", "content": "hi"}], [])
    assert requests[0]["stream"] is True
