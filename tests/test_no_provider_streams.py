"""No provider streams its output: every model call is one complete response.

Provider ``stream()`` methods, a ``_stream_to_response`` in the loop and a
``supports_streaming`` capability would serve only the operator's
``/api/v1/chat/stream``, and a streamed response is assembled without its
thinking blocks, so every later call of a tool-using turn would go back
without them. The endpoint stays and needs none of it
(``tests/test_chat_stream.py``).
"""

from __future__ import annotations

import dataclasses

import pytest

from providers import LLMProvider, ModelCapabilities
from providers.anthropic import AnthropicProvider
from providers.key_pool import KeyPool
from providers.mistral import MistralProvider
from providers.openai import OpenAIProvider
from providers.openai_responses import OpenAIResponsesProvider
from providers.smoke_local import SmokeLocalProvider


@pytest.mark.parametrize(
    "provider",
    [
        LLMProvider,
        AnthropicProvider,
        KeyPool,
        MistralProvider,
        OpenAIProvider,
        OpenAIResponsesProvider,
        SmokeLocalProvider,
    ],
)
def test_no_provider_has_a_stream(provider: type) -> None:
    assert not hasattr(provider, "stream")


def test_no_model_declares_streaming() -> None:
    assert "supports_streaming" not in {
        f.name for f in dataclasses.fields(ModelCapabilities)
    }
