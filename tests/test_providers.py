"""Tests for providers/ — LLMResponse, Anthropic formatting, OpenAI formatting.

Uses pytest.importorskip for SDK-dependent tests — skips if anthropic/openai
are not installed. Formatting tests use the provider classes directly
(no API calls).
"""

import json

import pytest

from typing import Any
from messages import mark_turn_opener

from providers import (
    LLMResponse,
    ModelCapabilities,
    ToolCall,
    Usage,
    _parse_json,
    create_provider,
)


# ─── Module-level provider helpers ──────────────────────────────


def _make_anthropic(**kw: Any) -> Any:
    """Create an AnthropicProvider with test defaults."""
    pytest.importorskip("anthropic")
    from providers.anthropic import AnthropicProvider

    defaults: dict[str, Any] = {"api_key": "test-key", "model": "test-model"}
    defaults.update(kw)
    return AnthropicProvider(**defaults)


def _make_openai(**kw: Any) -> Any:
    """Create an OpenAIProvider with test defaults."""
    from providers.openai import OpenAIProvider

    defaults: dict[str, Any] = {"api_key": "test-key", "model": "test-model"}
    defaults.update(kw)
    return OpenAIProvider(**defaults)


def _stub_stream(response: Any) -> Any:
    """Stub for ``client.messages.stream``: a manager whose final message is *response*."""
    from unittest.mock import MagicMock

    manager = MagicMock()
    manager.__enter__.return_value.get_final_message.return_value = response
    return MagicMock(return_value=manager)


# ─── LLMResponse ─────────────────────────────────────────────────


class TestLLMResponse:
    def test_to_internal_text_only(self):
        resp = LLMResponse(
            text="Hello",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(input_tokens=10, output_tokens=5),
        )
        msg = resp.to_internal_message("test-model")
        assert msg["role"] == "agent"
        assert msg["text"] == "Hello"
        assert "tool_calls" not in msg

    def test_to_internal_with_tool_calls(self):
        resp = LLMResponse(
            text=None,
            tool_calls=[ToolCall(id="tc-1", name="read", arguments={"path": "/tmp"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=10, output_tokens=5),
        )
        msg = resp.to_internal_message("test-model")
        assert len(msg["tool_calls"]) == 1
        assert msg["tool_calls"][0]["name"] == "read"

    def test_to_internal_with_thinking(self):
        resp = LLMResponse(
            text="Answer",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(),
            thinking="Let me think...",
        )
        msg = resp.to_internal_message("test-model")
        assert msg["thinking"] == "Let me think..."

    def test_to_internal_with_thinking_block(self):
        block = {"type": "thinking", "thinking": "deep thoughts", "signature": "abc123"}
        resp = LLMResponse(
            text="Result",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(),
            _content_blocks=[block],
        )
        msg = resp.to_internal_message("test-model")
        assert msg["content_blocks"] == [block]


# ─── Anthropic Provider ──────────────────────────────────────────


class TestAnthropicFormatTools:
    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("anthropic")

    def test_passthrough_name_desc_schema(self):
        p = _make_anthropic()
        tools = [
            {"name": "t1", "description": "desc1", "input_schema": {"type": "object"}}
        ]
        result = p.format_tools(tools)
        assert result[0]["name"] == "t1"
        assert result[0]["description"] == "desc1"
        assert result[0]["input_schema"] == {"type": "object"}

    def test_empty_list(self):
        p = _make_anthropic()
        assert p.format_tools([]) == []


class TestAnthropicFormatSystem:
    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("anthropic")

    def test_cache_control_on_stable_block(self):
        p = _make_anthropic(cache_control=True)
        blocks = [{"text": "personality", "tier": "stable"}]
        result = p.format_system(blocks)
        assert result[0]["cache_control"] == {"type": "ephemeral"}

    def test_cache_control_ttl_applies_in_conversation_scope(self):
        p = _make_anthropic(cache_control=True, cache_ttl="1h")
        blocks = [{"text": "personality", "tier": "stable"}]
        result = p.format_system(blocks, cache_scope="conversation")
        assert result[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

    def test_cache_control_ttl_not_applied_in_loop_scope(self):
        """Automated passes and sub-agents read their own entry within seconds
        and never again inside the hour: the 5m default, no 2x premium."""
        p = _make_anthropic(cache_control=True, cache_ttl="1h")
        blocks = [{"text": "personality", "tier": "stable"}]
        result = p.format_system(blocks, cache_scope="loop")
        assert result[0]["cache_control"] == {"type": "ephemeral"}

    def test_no_breakpoints_in_none_scope(self):
        """A one-shot call whose prefix nothing reads must not pay for a write."""
        p = _make_anthropic(cache_control=True, cache_ttl="1h")
        blocks = [
            {"text": "personality", "tier": "stable"},
            {"text": "memory", "tier": "semi_stable"},
        ]
        result = p.format_system(blocks, cache_scope="none")
        assert all("cache_control" not in b for b in result)

    def test_no_cache_control_on_dynamic(self):
        p = _make_anthropic(cache_control=True)
        blocks = [{"text": "current time", "tier": "dynamic"}]
        result = p.format_system(blocks)
        assert "cache_control" not in result[0]

    def test_cache_disabled(self):
        p = _make_anthropic(cache_control=False)
        blocks = [{"text": "personality", "tier": "stable"}]
        result = p.format_system(blocks)
        assert "cache_control" not in result[0]


class TestAnthropicFormatMessages:
    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("anthropic")

    def test_user_message(self):
        p = _make_anthropic()
        msgs = [{"role": "user", "content": "Hello"}]
        result = p.format_messages(msgs)
        assert result[0]["role"] == "user"
        assert result[0]["content"] == [{"type": "text", "text": "Hello"}]

    def test_system_cue_is_folded_back_into_the_request(self):
        """The model still reads the turn's framework lines."""
        p = _make_anthropic()
        msgs = [
            {
                "role": "user",
                "content": "Hello",
                "system_cue": "[system: context at 121,571 tokens]",
            }
        ]
        result = p.format_messages(msgs)
        assert result[0]["content"] == [
            {"type": "text", "text": "Hello\n[system: context at 121,571 tokens]"}
        ]

    def test_row_without_a_cue_renders_exactly_as_before(self):
        p = _make_anthropic()
        result = p.format_messages([{"role": "user", "content": "Hello"}])
        assert result[0]["content"] == [{"type": "text", "text": "Hello"}]

    def test_system_cue_travels_with_the_image_blocks(self):
        p = _make_anthropic()
        msgs = [
            {
                "role": "user",
                "content": "look",
                "system_cue": "[system: cue]",
                "_image_blocks": [
                    {"type": "image", "media_type": "image/png", "data": "x"}
                ],
            }
        ]
        result = p.format_messages(msgs)
        texts = [b["text"] for b in result[0]["content"] if b["type"] == "text"]
        assert texts == ["look\n[system: cue]"]

    def test_thinking_text_without_a_signed_block_is_never_sent(self):
        """Another provider's reasoning summary sits on the row as ``thinking``
        alone; the API refuses a thinking block without its signature, so after
        a switch back every call of that session would answer 400."""
        p = _make_anthropic()
        msgs = [
            {
                "role": "agent",
                "text": "Reply",
                "thinking": "hmm",
                "output_items": [{"type": "reasoning", "id": "rs_1", "summary": []}],
            }
        ]
        result = p.format_messages(msgs)
        assert result[0]["content"] == [{"type": "text", "text": "Reply"}]

    def test_assistant_with_tool_calls(self):
        p = _make_anthropic()
        msgs = [
            {
                "role": "agent",
                "tool_calls": [
                    {"id": "tc1", "name": "read", "arguments": {"path": "/tmp"}}
                ],
            }
        ]
        result = p.format_messages(msgs)
        content = result[0]["content"]
        assert content[0]["type"] == "tool_use"
        assert content[0]["name"] == "read"

    def test_tool_results_become_user_role(self):
        p = _make_anthropic()
        msgs = [
            {
                "role": "tool_result",
                "results": [{"tool_call_id": "tc1", "content": "file contents"}],
            }
        ]
        result = p.format_messages(msgs)
        assert result[0]["role"] == "user"
        assert result[0]["content"][0]["type"] == "tool_result"


class TestAnthropicThinkingParam:
    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("anthropic")

    def test_adaptive_mode(self):
        p = _make_anthropic(thinking_mode="adaptive")
        param = p._build_thinking_param()
        assert param["type"] == "adaptive"
        # Default display is "summarized": the server default ("omitted") on
        # Sonnet 5 / Opus 4.7+ returns thinking blocks with empty text, which
        # leaves every stored thinking block blank and a review grading output
        # only.
        assert param["display"] == "summarized"

    def test_adaptive_display_configurable(self):
        p = _make_anthropic(thinking_mode="adaptive", thinking_display="omitted")
        assert p._build_thinking_param()["display"] == "omitted"

    def test_disabled_returns_none(self):
        p = _make_anthropic(thinking_mode="disabled")
        assert p._build_thinking_param() is None


# ─── OpenAI-Compat Provider ─────────────────────────────────────


class TestOpenAIFormatTools:
    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("openai")

    def test_wraps_in_type_function(self):
        p = _make_openai()
        tools = [{"name": "t1", "description": "d", "input_schema": {"type": "object"}}]
        result = p.format_tools(tools)
        assert result[0]["type"] == "function"
        assert result[0]["function"]["name"] == "t1"

    def test_input_schema_becomes_parameters(self):
        p = _make_openai()
        schema = {"type": "object", "properties": {"x": {"type": "string"}}}
        tools = [{"name": "t1", "description": "d", "input_schema": schema}]
        result = p.format_tools(tools)
        assert result[0]["function"]["parameters"] == schema


class TestOpenAIFormatMessages:
    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("openai")

    def test_user_message(self):
        p = _make_openai()
        msgs = [{"role": "user", "content": "Hi"}]
        result = p.format_messages(msgs)
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "Hi"

    def test_system_cue_is_folded_back_into_the_request(self):
        """The model still reads the turn's framework lines."""
        p = _make_openai()
        msgs = [{"role": "user", "content": "Hi", "system_cue": "[system: cue]"}]
        result = p.format_messages(msgs)
        assert result[0]["content"] == "Hi\n[system: cue]"

    def test_row_without_a_cue_renders_exactly_as_before(self):
        p = _make_openai()
        result = p.format_messages([{"role": "user", "content": "Hi"}])
        assert result[0]["content"] == "Hi"

    def test_trailer_appended_to_the_closing_user_message(self):
        p = _make_openai()
        result = p.format_messages(
            [{"role": "user", "content": "Hi"}], trailer="[system: recall]"
        )
        assert result[-1] == {"role": "user", "content": "Hi\n\n[system: recall]"}

    def test_trailer_becomes_its_own_user_message_after_tool_results(self):
        """Tool results are separate ``tool`` messages on this wire."""
        p = _make_openai()
        msgs = [
            {"role": "user", "content": "Hi"},
            {
                "role": "agent",
                "text": "",
                "tool_calls": [{"id": "tc1", "name": "exec", "arguments": {}}],
            },
            {
                "role": "tool_result",
                "results": [{"tool_call_id": "tc1", "content": "out"}],
            },
        ]
        result = p.format_messages(msgs, trailer="[system: recall]")
        assert result[-2]["role"] == "tool"
        assert result[-1] == {"role": "user", "content": "[system: recall]"}
        assert msgs[0] == {"role": "user", "content": "Hi"}

    def test_assistant_with_tool_calls(self):
        p = _make_openai()
        msgs = [
            {
                "role": "agent",
                "text": "",
                "tool_calls": [
                    {"id": "tc1", "name": "exec", "arguments": {"cmd": "ls"}}
                ],
            }
        ]
        result = p.format_messages(msgs)
        tc = result[0]["tool_calls"][0]
        assert tc["type"] == "function"
        assert tc["function"]["name"] == "exec"
        # Arguments should be JSON string
        assert json.loads(tc["function"]["arguments"]) == {"cmd": "ls"}

    def test_tool_results_expanded(self):
        p = _make_openai()
        msgs = [
            {
                "role": "tool_result",
                "results": [
                    {"tool_call_id": "tc1", "content": "output1"},
                    {"tool_call_id": "tc2", "content": "output2"},
                ],
            }
        ]
        result = p.format_messages(msgs)
        # Each tool result becomes a separate message
        assert len(result) == 2
        assert result[0]["role"] == "tool"
        assert result[1]["role"] == "tool"

    def test_user_message_with_neutral_image_blocks(self):
        """Neutral image blocks are converted to OpenAI image_url format."""
        p = _make_openai()
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this"},
                    {"type": "image", "media_type": "image/jpeg", "data": "base64data"},
                ],
            }
        ]
        result = p.format_messages(msgs)
        content = result[0]["content"]
        assert len(content) == 2
        # Text block passes through
        assert content[0] == {"type": "text", "text": "describe this"}
        # Image block converted to OpenAI data URI format
        assert content[1]["type"] == "image_url"
        assert content[1]["image_url"]["url"] == "data:image/jpeg;base64,base64data"

    def test_user_message_string_unchanged(self):
        """Plain string content is not affected by image conversion."""
        p = _make_openai()
        msgs = [{"role": "user", "content": "just text"}]
        result = p.format_messages(msgs)
        assert result[0]["content"] == "just text"

    def test_multiple_images_converted(self):
        """Multiple image blocks all converted to data URIs."""
        p = _make_openai()
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "media_type": "image/png", "data": "img1"},
                    {"type": "text", "text": "compare"},
                    {"type": "image", "media_type": "image/jpeg", "data": "img2"},
                ],
            }
        ]
        result = p.format_messages(msgs)
        content = result[0]["content"]
        images = [b for b in content if b.get("type") == "image_url"]
        assert len(images) == 2
        assert "image/png" in images[0]["image_url"]["url"]
        assert "image/jpeg" in images[1]["image_url"]["url"]


class TestSmokeLocalProvider:
    def test_create_provider_supports_smoke_local(self):
        from providers.smoke_local import SmokeLocalProvider

        provider = create_provider({"provider": "smoke-local", "model": "smoke-model"})
        assert isinstance(provider, SmokeLocalProvider)
        assert provider.capabilities.supports_tools is False

    @pytest.mark.asyncio
    async def test_smoke_local_returns_deterministic_reply(self):
        provider = create_provider(
            {
                "provider": "smoke-local",
                "model": "smoke-model",
                "reply_text": "SMOKE_TEST_OK",
            }
        )

        result = await provider.complete(
            system="system prompt",
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
        )

        assert result.text == "SMOKE_TEST_OK"
        assert result.stop_reason == "end_turn"
        assert result.usage.input_tokens > 0
        assert result.usage.output_tokens > 0

    @pytest.mark.asyncio
    async def test_smoke_local_uses_shared_token_estimator(self):
        from context import _estimate_tokens

        provider = create_provider(
            {
                "provider": "smoke-local",
                "model": "smoke-model",
                "reply_text": "SMOKE_TEST_OK",
            }
        )

        result = await provider.complete(
            system="system prompt",
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
        )

        assert result.usage.input_tokens == (
            _estimate_tokens("system prompt") + _estimate_tokens("hi")
        )
        assert result.usage.output_tokens == _estimate_tokens("SMOKE_TEST_OK")


# ─── TEST-10: Additional provider dataclass and factory tests ────


class TestUsageDefaults:
    """Verify Usage dataclass defaults to zero for all fields."""

    def test_all_defaults_zero(self):
        u = Usage()
        assert u.input_tokens == 0
        assert u.output_tokens == 0
        assert u.cache_read_tokens == 0
        assert u.cache_write_tokens == 0
        assert u.cache_write_1h_tokens == 0

    def test_sdk_usage_splits_1h_writes_out_of_the_write_total(self):
        pytest.importorskip("anthropic")
        from types import SimpleNamespace
        from providers.anthropic import AnthropicProvider

        sdk_usage = SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_read_input_tokens=8,
            cache_creation_input_tokens=100,
            cache_creation=SimpleNamespace(
                ephemeral_5m_input_tokens=40, ephemeral_1h_input_tokens=60
            ),
        )
        u = AnthropicProvider._usage_from_sdk(sdk_usage)
        assert (u.cache_write_tokens, u.cache_write_1h_tokens) == (100, 60)

    def test_sdk_usage_without_cache_creation_reports_no_1h_writes(self):
        pytest.importorskip("anthropic")
        from types import SimpleNamespace
        from providers.anthropic import AnthropicProvider

        sdk_usage = SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
            cache_creation=None,
        )
        u = AnthropicProvider._usage_from_sdk(sdk_usage)
        assert (u.cache_write_tokens, u.cache_write_1h_tokens) == (0, 0)

    def test_context_tokens_sums_the_three_prompt_segments(self):
        """A cold request carries its whole prompt in the cache-write segment.

        Anthropic splits the prompt into uncached, written-to-cache and
        read-from-cache, and the three are disjoint. A production row from
        2026-09: input 2, cache_read 0, cache_write 54,917 — a 54,919-token
        prompt that read as 2 while the write segment was dropped.
        """
        u = Usage(input_tokens=2, cache_read_tokens=0, cache_write_tokens=54_917)
        assert u.context_tokens == 54_919

    def test_partial_override(self):
        u = Usage(input_tokens=100, output_tokens=50)
        assert u.input_tokens == 100
        assert u.output_tokens == 50
        assert u.cache_read_tokens == 0
        assert u.cache_write_tokens == 0


class TestToolCallFields:
    """Verify ToolCall dataclass stores fields correctly."""

    def test_fields_stored(self):
        tc = ToolCall(id="tc-42", name="read_file", arguments={"path": "/tmp/x"})
        assert tc.id == "tc-42"
        assert tc.name == "read_file"
        assert tc.arguments == {"path": "/tmp/x"}

    def test_arguments_dict_type(self):
        tc = ToolCall(id="tc-1", name="exec", arguments={})
        assert isinstance(tc.arguments, dict)


class TestCreateProviderFactory:
    """Verify create_provider raises for unknown types."""

    def test_raises_for_unknown_provider(self):
        with pytest.raises(ValueError, match="Unknown provider type"):
            create_provider({"provider": "nonexistent", "model": "x"}, api_key="k")

    def test_raises_for_empty_provider(self):
        with pytest.raises(ValueError, match="Unknown provider type"):
            create_provider({"model": "x"}, api_key="k")

    def test_anthropic_creates_provider(self):
        """create_provider returns AnthropicProvider for 'anthropic'."""
        pytest.importorskip("anthropic")
        from providers.anthropic import AnthropicProvider

        p = create_provider(
            {"provider": "anthropic", "model": "claude-test", "max_tokens": 1024},
            api_key="test-key",
        )
        assert isinstance(p, AnthropicProvider)

    def test_openai_creates_provider(self):
        """create_provider returns OpenAIProvider for 'openai'."""
        pytest.importorskip("openai")
        from providers.openai import OpenAIProvider

        p = create_provider(
            {"provider": "openai", "model": "gpt-test", "max_tokens": 1024},
            api_key="test-key",
        )
        assert isinstance(p, OpenAIProvider)


class TestModelCapabilities:
    """Verify ModelCapabilities dataclass and provider integration."""

    def test_defaults(self):
        caps = ModelCapabilities()
        assert caps.supports_tools is True
        assert caps.supports_vision is False
        assert caps.max_context_tokens == 0

    def test_anthropic_provider_has_capabilities(self):
        pytest.importorskip("anthropic")
        p = create_provider(
            {
                "provider": "anthropic",
                "model": "test",
                "supports_vision": True,
                "max_context_tokens": 200000,
            },
            api_key="test-key",
        )
        assert isinstance(p.capabilities, ModelCapabilities)
        assert p.capabilities.supports_vision is True
        assert p.capabilities.max_context_tokens == 200000

    def test_openai_provider_has_capabilities(self):
        pytest.importorskip("openai")
        p = create_provider(
            {
                "provider": "openai",
                "model": "test",
                "supports_tools": False,
                "max_context_tokens": 8192,
            },
            api_key="test-key",
        )
        assert isinstance(p.capabilities, ModelCapabilities)
        assert p.capabilities.supports_tools is False
        assert p.capabilities.max_context_tokens == 8192

    def test_supports_tools_defaults_true(self):
        """Tools supported by default when not specified in config."""
        pytest.importorskip("openai")
        p = create_provider(
            {"provider": "openai", "model": "test"},
            api_key="test-key",
        )
        assert p.capabilities.supports_tools is True


class TestLLMResponseEdgeCases:
    """Additional LLMResponse.to_internal_message edge cases."""

    def test_no_text_no_tools_minimal_message(self):
        """Response with no text and no tool calls still has role and usage."""
        resp = LLMResponse(
            text=None,
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(input_tokens=5, output_tokens=2),
        )
        msg = resp.to_internal_message("test-model")
        assert msg["role"] == "agent"
        assert "text" not in msg
        assert "tool_calls" not in msg
        assert msg["usage"]["input_tokens"] == 5

    def test_usage_cache_fields_included(self):
        """Cache token fields are included in the internal message usage."""
        resp = LLMResponse(
            text="cached",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(
                input_tokens=10,
                output_tokens=5,
                cache_read_tokens=8,
                cache_write_tokens=3,
            ),
        )
        msg = resp.to_internal_message("test-model")
        assert msg["usage"]["cache_read_tokens"] == 8
        assert msg["usage"]["cache_write_tokens"] == 3

    def test_multiple_tool_calls(self):
        """Response with multiple tool calls serializes all of them."""
        resp = LLMResponse(
            text=None,
            tool_calls=[
                ToolCall(id="tc-1", name="read", arguments={"path": "/a"}),
                ToolCall(
                    id="tc-2", name="write", arguments={"path": "/b", "content": "x"}
                ),
                ToolCall(id="tc-3", name="exec", arguments={"cmd": "ls"}),
            ],
            stop_reason="tool_use",
            usage=Usage(input_tokens=100, output_tokens=50),
        )
        msg = resp.to_internal_message("test-model")
        assert len(msg["tool_calls"]) == 3
        names = [tc["name"] for tc in msg["tool_calls"]]
        assert names == ["read", "write", "exec"]


class TestAnthropicThinkingParamExtended:
    """Extended _build_thinking_param tests."""

    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("anthropic")

    def test_adaptive_effort_travels_in_output_config(self):
        """effort is an output_config field, never a thinking field.

        The API answers ``thinking.adaptive.effort`` with HTTP 400
        invalid_request_error "Extra inputs are not permitted", so its
        absence from the thinking param is half of the contract.
        """
        p = _make_anthropic(thinking_mode="adaptive", thinking_effort="high")
        param = p._build_thinking_param()
        assert param["type"] == "adaptive"
        assert "effort" not in param
        assert p._build_output_config() == {"effort": "high"}

    def test_adaptive_without_effort(self):
        """No effort configured: no effort key anywhere, and no output_config."""
        p = _make_anthropic(thinking_mode="adaptive", thinking_effort="")
        param = p._build_thinking_param()
        assert param["type"] == "adaptive"
        assert "effort" not in param
        assert p._build_output_config() is None

    def test_effort_stays_home_outside_adaptive_mode(self):
        """disabled grows neither an effort key nor an output_config."""
        for mode, expected in (("disabled", None),):
            p = _make_anthropic(thinking_mode=mode, thinking_effort="high")
            assert p._build_thinking_param() == expected
            assert p._build_output_config() is None

    def test_fallback_enabled_flag(self):
        """When thinking_mode is empty, falls back to thinking_enabled flag."""
        p = _make_anthropic(thinking_mode="", thinking_enabled=True)
        param = p._build_thinking_param()
        assert param["type"] == "adaptive"

    def test_fallback_disabled_flag(self):
        """When both thinking_mode and thinking_enabled are off, returns None."""
        p = _make_anthropic(thinking_mode="", thinking_enabled=False)
        param = p._build_thinking_param()
        assert param is None


class TestAnthropicEnumValidation:
    """Every enumerated provider key is checked at construction.

    The config is immutable after load, so one of these values being a typo is
    a permanent property of the deployment. Checking here fails startup for the
    primary model and a logged fallback to primary for a routed one, instead of
    an HTTP 400 on every call the value reaches.
    """

    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("anthropic")

    def _sets(self):
        from providers.anthropic import (
            _CACHE_TTLS,
            _EFFORT_LEVELS,
            _THINKING_DISPLAYS,
            _THINKING_MODES,
        )

        return {
            "cache_ttl": _CACHE_TTLS,
            "thinking_effort": _EFFORT_LEVELS,
            "thinking_mode": _THINKING_MODES,
            "thinking_display": _THINKING_DISPLAYS,
        }

    # ── The sets themselves ─────────────────────────────────────

    def test_sdk_backed_sets_come_from_the_sdk(self):
        """Canary: three of the four are read off the installed SDK's own types.

        Fails when the SDK adds, drops or reshapes a value — then update the
        docs and the provider examples alongside.
        """
        sets = self._sets()
        assert sets["thinking_effort"] == ("low", "medium", "high", "xhigh", "max")
        assert sets["thinking_display"] == ("summarized", "omitted")
        assert sets["cache_ttl"] == ("5m", "1h")

    def test_thinking_mode_is_this_framework_s_own_vocabulary(self):
        """ "adaptive" and "disabled" are our names; budgeted thinking is gone."""
        assert self._sets()["thinking_mode"] == ("adaptive", "disabled")

    # ── Accepting every valid value ─────────────────────────────

    @pytest.mark.parametrize(
        "key", ["cache_ttl", "thinking_effort", "thinking_mode", "thinking_display"]
    )
    def test_every_valid_value_is_accepted(self, key):
        """Parametrized over the whole set: no value in it may be refused."""
        for value in self._sets()[key]:
            p = _make_anthropic(**{key: value})
            assert getattr(p, key) == value

    @pytest.mark.parametrize(
        "key", ["cache_ttl", "thinking_effort", "thinking_mode", "thinking_display"]
    )
    def test_empty_is_not_a_value(self, key):
        """ "" means "send none" for all four and stays legal."""
        p = _make_anthropic(**{key: ""})
        assert getattr(p, key) == ""

    def test_every_ttl_reaches_a_conversation_breakpoint(self):
        """The accepted TTLs are the ones the API takes on cache_control."""
        for ttl in self._sets()["cache_ttl"]:
            p = _make_anthropic(cache_control=True, cache_ttl=ttl)
            assert p._cache_control("conversation") == {"type": "ephemeral", "ttl": ttl}

    def test_every_sdk_effort_level_reaches_output_config(self):
        for level in self._sets()["thinking_effort"]:
            p = _make_anthropic(thinking_mode="adaptive", thinking_effort=level)
            assert p._build_output_config() == {"effort": level}

    # ── Refusing a typo ─────────────────────────────────────────

    @pytest.mark.parametrize(
        "key,bad",
        [
            ("cache_ttl", "1hr"),
            ("thinking_effort", "highest"),
            ("thinking_mode", "adapative"),
            ("thinking_display", "summary"),
        ],
    )
    def test_a_typo_refuses_construction(self, key, bad):
        """Four holes, each now fatal where the value is read.

        ``cache_ttl = "1hr"`` is the sharpest: the API answers it with HTTP 400
        and it is only sent on conversation-scope turns, so before this the
        user's every turn failed while the automated passes stayed green.
        """
        with pytest.raises(ValueError) as exc:
            _make_anthropic(**{key: bad})
        message = str(exc.value)
        assert key in message
        assert repr(bad) in message
        for value in self._sets()[key]:
            assert value in message

    def test_a_typo_is_refused_in_every_mode(self):
        """The value is config, not a per-request choice: the mode is no excuse."""
        with pytest.raises(ValueError, match="thinking_effort"):
            _make_anthropic(thinking_mode="disabled", thinking_effort="ultra")

    def test_a_disabled_cache_still_refuses_a_bad_ttl(self):
        """cache_control = false today, true tomorrow — the typo is wrong either way."""
        with pytest.raises(ValueError, match="cache_ttl"):
            _make_anthropic(cache_control=False, cache_ttl="60m")

    # ── A typical deployment ────────────────────────────────────

    def test_a_typical_deployment_shape_constructs(self):
        """A typical [models.primary] with adaptive thinking and a 1 h cache."""
        p = _make_anthropic(
            model="claude-sonnet-5",
            max_tokens=65536,
            cache_control=True,
            cache_ttl="1h",
            thinking_enabled=True,
            thinking_mode="adaptive",
            thinking_display="summarized",
        )
        assert p._cache_control("conversation") == {"type": "ephemeral", "ttl": "1h"}
        assert p._build_thinking_param() == {
            "type": "adaptive",
            "display": "summarized",
        }
        assert p._build_output_config() is None


class TestAnthropicFormatSystemExtended:
    """Extended format_system tests for cache_control behavior."""

    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("anthropic")

    def test_semi_stable_gets_cache_control(self):
        """Semi-stable blocks also get cache_control when enabled."""
        p = _make_anthropic(cache_control=True)
        blocks = [{"text": "memory content", "tier": "semi_stable"}]
        result = p.format_system(blocks)
        assert result[0]["cache_control"] == {"type": "ephemeral"}

    def test_multiple_blocks_mixed_tiers(self):
        """Only stable and semi_stable blocks get cache_control."""
        p = _make_anthropic(cache_control=True)
        blocks = [
            {"text": "personality", "tier": "stable"},
            {"text": "memory", "tier": "semi_stable"},
            {"text": "runtime info", "tier": "dynamic"},
        ]
        result = p.format_system(blocks)
        assert "cache_control" in result[0]
        assert "cache_control" in result[1]
        assert "cache_control" not in result[2]

    def test_text_preserved_verbatim(self):
        """Block text is passed through without modification."""
        p = _make_anthropic(cache_control=False)
        blocks = [{"text": "exact content here", "tier": "stable"}]
        result = p.format_system(blocks)
        assert result[0]["text"] == "exact content here"
        assert result[0]["type"] == "text"


class TestAnthropicFormatMessagesExtended:
    """Extended format_messages tests."""

    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("anthropic")

    def test_assistant_with_thinking_block_signature(self):
        """Thinking block with signature is preserved in formatted output."""
        p = _make_anthropic()
        msgs: list[Any] = [{"role": "user", "content": "go"}]
        mark_turn_opener(msgs)
        msgs.append(
            {
                "role": "agent",
                "model": "test-model",
                "text": "Answer",
                "content_blocks": [
                    {
                        "type": "thinking",
                        "thinking": "deep thought",
                        "signature": "sig123",
                    },
                    {"type": "text", "text": "Answer"},
                ],
            }
        )
        result = p.format_messages(msgs)
        content = result[1]["content"]
        thinking_blocks = [b for b in content if b.get("type") == "thinking"]
        assert len(thinking_blocks) == 1
        assert thinking_blocks[0]["signature"] == "sig123"

    def test_empty_message_list(self):
        """Empty message list returns empty result."""
        p = _make_anthropic()
        assert p.format_messages([]) == []

    def test_mixed_conversation(self):
        """Full conversation with user, assistant, tool_result formats correctly."""
        p = _make_anthropic()
        msgs = [
            {"role": "user", "content": "Read /tmp/x"},
            {
                "role": "agent",
                "text": "",
                "tool_calls": [
                    {"id": "tc1", "name": "read", "arguments": {"path": "/tmp/x"}}
                ],
            },
            {
                "role": "tool_result",
                "results": [{"tool_call_id": "tc1", "content": "file contents"}],
            },
            {"role": "agent", "text": "Here is the file content."},
        ]
        result = p.format_messages(msgs)
        assert len(result) == 4
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "assistant"
        assert result[2]["role"] == "user"  # tool_result -> user role
        assert result[3]["role"] == "assistant"

    def test_user_message_with_neutral_image_blocks(self):
        """Neutral image blocks are converted to Anthropic source format."""
        p = _make_anthropic()
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this"},
                    {"type": "image", "media_type": "image/jpeg", "data": "base64data"},
                ],
            }
        ]
        result = p.format_messages(msgs)
        content = result[0]["content"]
        assert len(content) == 2
        # Text block passes through
        assert content[0] == {"type": "text", "text": "what is this"}
        # Image block converted to Anthropic format
        assert content[1]["type"] == "image"
        assert content[1]["source"]["type"] == "base64"
        assert content[1]["source"]["media_type"] == "image/jpeg"
        assert content[1]["source"]["data"] == "base64data"

    def test_user_message_string_unchanged(self):
        """Plain string content is not affected by image conversion."""
        p = _make_anthropic()
        msgs = [{"role": "user", "content": "just text"}]
        result = p.format_messages(msgs)
        assert result[0]["content"] == [{"type": "text", "text": "just text"}]

    def test_multiple_images_converted(self):
        """Multiple image blocks all converted."""
        p = _make_anthropic()
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "media_type": "image/png", "data": "img1"},
                    {"type": "text", "text": "compare these"},
                    {"type": "image", "media_type": "image/jpeg", "data": "img2"},
                ],
            }
        ]
        result = p.format_messages(msgs)
        content = result[0]["content"]
        images = [b for b in content if b.get("type") == "image"]
        assert len(images) == 2
        assert images[0]["source"]["media_type"] == "image/png"
        assert images[1]["source"]["media_type"] == "image/jpeg"


class TestAnthropicHistoryCacheBreakpoint:
    """format_messages marks the last cacheable block when cache_control is on."""

    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("anthropic")

    def _count_breakpoints(self, result):
        count = 0
        for msg in result:
            content = msg["content"]
            if isinstance(content, list):
                count += sum(
                    1 for b in content if isinstance(b, dict) and "cache_control" in b
                )
        return count

    def test_string_user_content_becomes_marked_text_block(self):
        p = _make_anthropic(cache_control=True)
        msgs = [{"role": "user", "content": "Hello"}]
        result = p.format_messages(msgs)
        assert result[0]["content"] == [
            {
                "type": "text",
                "text": "Hello",
                "cache_control": {"type": "ephemeral"},
            }
        ]

    def test_last_tool_result_block_marked(self):
        p = _make_anthropic(cache_control=True)
        msgs = [
            {"role": "user", "content": "Read /tmp/x"},
            {
                "role": "agent",
                "text": "",
                "tool_calls": [
                    {"id": "tc1", "name": "read", "arguments": {"path": "/tmp/x"}}
                ],
            },
            {
                "role": "tool_result",
                "results": [{"tool_call_id": "tc1", "content": "file contents"}],
            },
        ]
        result = p.format_messages(msgs)
        # Only the final tool_result block carries the breakpoint; the
        # earlier user message goes as its one unmarked text block.
        assert result[0]["content"] == [{"type": "text", "text": "Read /tmp/x"}]
        assert result[2]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        assert self._count_breakpoints(result) == 1

    def test_disabled_leaves_messages_untouched(self):
        p = _make_anthropic(cache_control=False)
        msgs = [
            {"role": "user", "content": "Hello"},
            {
                "role": "tool_result",
                "results": [{"tool_call_id": "tc1", "content": "x"}],
            },
        ]
        result = p.format_messages(msgs)
        assert result[0]["content"] == [{"type": "text", "text": "Hello"}]
        assert self._count_breakpoints(result) == 0

    def test_history_breakpoint_takes_the_5m_default_in_loop_scope(self):
        p = _make_anthropic(cache_control=True, cache_ttl="1h")
        msgs = [{"role": "user", "content": "Hello"}]
        result = p.format_messages(msgs, cache_scope="loop")
        assert result[0]["content"][0]["cache_control"] == {"type": "ephemeral"}

    def test_history_breakpoint_carries_the_ttl_in_conversation_scope(self):
        """The entry has to survive the human's reply gap (57 % fall in 5m–1h),
        and a 1h persona entry may not be followed by a 5m history entry."""
        p = _make_anthropic(cache_control=True, cache_ttl="1h")
        msgs = [{"role": "user", "content": "Hello"}]
        result = p.format_messages(msgs, cache_scope="conversation")
        assert result[0]["content"][0]["cache_control"] == {
            "type": "ephemeral",
            "ttl": "1h",
        }

    def test_no_history_breakpoint_in_none_scope(self):
        p = _make_anthropic(cache_control=True, cache_ttl="1h")
        msgs = [
            {"role": "user", "content": "Hello"},
            {
                "role": "tool_result",
                "results": [{"tool_call_id": "tc1", "content": "x"}],
            },
        ]
        result = p.format_messages(msgs, cache_scope="none")
        assert self._count_breakpoints(result) == 0

    def test_one_request_carries_one_ttl(self):
        """Every breakpoint of a request shares the scope's TTL — the API
        requires 1h entries to precede 5m entries, so mixing is never emitted."""
        p = _make_anthropic(cache_control=True, cache_ttl="1h")
        system = p.format_system(
            [
                {"text": "personality", "tier": "stable"},
                {"text": "memory", "tier": "semi_stable"},
                {"text": "framing", "tier": "dynamic"},
            ],
            cache_scope="conversation",
        )
        msgs = p.format_messages(
            [{"role": "user", "content": "Hello"}], cache_scope="conversation"
        )
        markers = [b["cache_control"] for b in system if "cache_control" in b]
        markers += [
            b["cache_control"] for b in msgs[-1]["content"] if "cache_control" in b
        ]
        assert markers == [{"type": "ephemeral", "ttl": "1h"}] * 3

    def test_thinking_block_never_marked(self):
        """A trailing thinking-only assistant message gets no breakpoint."""
        p = _make_anthropic(cache_control=True)
        msgs = [{"role": "agent", "thinking": "hmm"}]
        result = p.format_messages(msgs)
        assert self._count_breakpoints(result) == 0

    def test_thinking_then_tool_use_marks_tool_use(self):
        p = _make_anthropic(cache_control=True)
        msgs: list[Any] = [{"role": "user", "content": "go"}]
        mark_turn_opener(msgs)
        msgs.append(
            {
                "role": "agent",
                "model": "test-model",
                "tool_calls": [{"id": "tc1", "name": "read", "arguments": {}}],
                "content_blocks": [
                    {"type": "thinking", "thinking": "t", "signature": "s"},
                    {"type": "tool_use", "id": "tc1", "name": "read", "input": {}},
                ],
            }
        )
        result = p.format_messages(msgs)
        content = result[1]["content"]
        assert "cache_control" not in content[0]
        assert content[-1]["type"] == "tool_use"
        assert content[-1]["cache_control"] == {"type": "ephemeral"}

    def test_empty_string_user_content_unchanged(self):
        p = _make_anthropic(cache_control=True)
        msgs = [{"role": "user", "content": ""}]
        result = p.format_messages(msgs)
        assert result[0]["content"] == ""


class TestAnthropicSafeParseArgs:
    """_safe_parse_args — handles malformed tool input without crashing."""

    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("anthropic")

    def test_dict_passthrough(self):
        from providers.anthropic import _safe_parse_args

        assert _safe_parse_args({"key": "val"}) == {"key": "val"}

    def test_valid_json_string(self):
        from providers.anthropic import _safe_parse_args

        assert _safe_parse_args('{"a": 1}') == {"a": 1}

    def test_malformed_string_returns_raw_fallback(self):
        from providers.anthropic import _safe_parse_args

        result = _safe_parse_args("not json {{{")
        assert result == {"raw": "not json {{{"}

    def test_none_returns_raw_fallback(self):
        from providers.anthropic import _safe_parse_args

        result = _safe_parse_args(None)
        assert result == {"raw": None}

    def test_non_dict_json_returns_raw(self):
        from providers.anthropic import _safe_parse_args

        assert _safe_parse_args("[1, 2]") == {"raw": "[1, 2]"}


# ─── Provider complete() ─────────────────────────────────────────


class TestAnthropicComplete:
    """Unit tests for AnthropicProvider.complete() with mocked SDK."""

    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("anthropic")

    def _mock_response(
        self, content_blocks, stop_reason="end_turn", input_tokens=50, output_tokens=30
    ):
        from unittest.mock import MagicMock

        resp = MagicMock()
        resp.content = content_blocks
        resp.stop_reason = stop_reason
        resp.usage.input_tokens = input_tokens
        resp.usage.output_tokens = output_tokens
        resp.usage.cache_read_input_tokens = 0
        resp.usage.cache_creation_input_tokens = 0
        return resp

    @pytest.mark.asyncio
    async def test_text_response(self):
        from unittest.mock import MagicMock, patch

        p = _make_anthropic()
        block = MagicMock()
        block.type = "text"
        block.text = "Hello world"
        resp = self._mock_response([block])

        with patch.object(p.client.messages, "stream", _stub_stream(resp)):
            result = await p.complete(
                system=[{"type": "text", "text": "system"}],
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
            )
        assert result.text == "Hello world"
        assert result.stop_reason == "end_turn"
        assert result.usage.input_tokens == 50

    @pytest.mark.asyncio
    async def test_tool_use_response(self):
        from unittest.mock import MagicMock, patch

        p = _make_anthropic()
        block = MagicMock()
        block.type = "tool_use"
        block.id = "tc-1"
        block.name = "read"
        block.input = {"file_path": "/tmp/test"}
        resp = self._mock_response([block], stop_reason="tool_use")

        with patch.object(p.client.messages, "stream", _stub_stream(resp)):
            result = await p.complete(
                system=[{"type": "text", "text": "sys"}],
                messages=[{"role": "user", "content": "read file"}],
                tools=[{"name": "read"}],
            )
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "read"
        assert result.tool_calls[0].arguments == {"file_path": "/tmp/test"}
        assert result.stop_reason == "tool_use"

    @pytest.mark.asyncio
    async def test_max_tokens_stop_reason(self):
        from unittest.mock import MagicMock, patch

        p = _make_anthropic()
        block = MagicMock()
        block.type = "text"
        block.text = "truncated"
        resp = self._mock_response([block], stop_reason="max_tokens")

        with patch.object(p.client.messages, "stream", _stub_stream(resp)):
            result = await p.complete(
                system=[],
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
            )
        assert result.stop_reason == "max_tokens"

    @pytest.mark.asyncio
    async def test_thinking_off_call_carries_no_thinking_param(self):
        """Transport no longer depends on thinking, the request still does."""
        from unittest.mock import MagicMock, patch

        p = _make_anthropic(thinking_mode="disabled")
        block = MagicMock()
        block.type = "text"
        block.text = "ok"
        stub = _stub_stream(self._mock_response([block]))

        with patch.object(p.client.messages, "stream", stub):
            await p.complete(
                system=[],
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
            )
        assert "thinking" not in stub.call_args.kwargs

    @pytest.mark.asyncio
    async def test_thinking_on_call_carries_thinking_param(self):
        from unittest.mock import MagicMock, patch

        p = _make_anthropic(thinking_mode="adaptive")
        block = MagicMock()
        block.type = "text"
        block.text = "ok"
        stub = _stub_stream(self._mock_response([block]))

        with patch.object(p.client.messages, "stream", stub):
            await p.complete(
                system=[],
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
            )
        assert stub.call_args.kwargs["thinking"] == {
            "type": "adaptive",
            "display": "summarized",
        }


class TestAnthropicStreamingTransport:
    """complete() always goes out as a streamed request.

    Stubbed at the HTTP boundary so the SDK's own pre-flight checks run:
    ``messages.create`` refuses a non-streamed request whose max_tokens
    implies more than 10 minutes of generation (over 21333), ``messages.stream``
    does not.
    """

    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("anthropic")

    # One text block, one tool_use block, usage split over message_start and
    # message_delta — the shape a real Messages stream delivers.
    _EVENTS = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "test-model",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": 50,
                        "output_tokens": 0,
                        "cache_read_input_tokens": 7,
                        "cache_creation_input_tokens": 3,
                    },
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Hello world"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {
                    "type": "tool_use",
                    "id": "tc-1",
                    "name": "read",
                    "input": {},
                },
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"file_path": "/tmp/t"}',
                },
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 1}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"output_tokens": 30},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]

    def _provider(self, requests, **kw):
        """A provider whose SDK client answers every call from a canned SSE stream."""
        import anthropic
        import httpx

        body = "".join(
            f"event: {name}\ndata: {json.dumps(data)}\n\n"
            for name, data in self._EVENTS
        ).encode()

        def handler(request: "httpx.Request") -> "httpx.Response":
            requests.append(json.loads(request.content))
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=body,
            )

        p = _make_anthropic(**kw)
        p.client = anthropic.Anthropic(
            api_key="test-key",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        return p

    @pytest.mark.asyncio
    async def test_large_max_tokens_without_thinking_completes(self):
        """Above 21333 output tokens a thinking-off call used to raise ValueError."""
        requests: list[dict[str, Any]] = []
        p = self._provider(requests, thinking_mode="disabled", max_tokens=65536)

        result = await p.complete(
            system=[],
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
        )
        assert result.stop_reason == "tool_use"
        assert requests[0]["max_tokens"] == 65536
        assert requests[0]["stream"] is True

    @pytest.mark.asyncio
    async def test_streamed_final_message_builds_the_full_response(self):
        """Text, tool calls, usage and stop_reason survive the streamed assembly."""
        requests: list[dict[str, Any]] = []
        p = self._provider(requests, thinking_mode="disabled")

        result = await p.complete(
            system=[{"type": "text", "text": "sys"}],
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"name": "read", "description": "d", "input_schema": {}}],
        )
        assert result.text == "Hello world"
        assert [(tc.id, tc.name, tc.arguments) for tc in result.tool_calls] == [
            ("tc-1", "read", {"file_path": "/tmp/t"}),
        ]
        assert result.stop_reason == "tool_use"
        assert result.usage.input_tokens == 50
        assert result.usage.output_tokens == 30
        assert result.usage.cache_read_tokens == 7
        assert result.usage.cache_write_tokens == 3
        assert "thinking" not in requests[0]

    @pytest.mark.asyncio
    async def test_effort_goes_out_as_output_config(self):
        """On the wire: output_config carries effort, thinking does not.

        ``thinking={"type":"adaptive","effort":...}`` is answered with HTTP 400
        invalid_request_error "thinking.adaptive.effort: Extra inputs are not
        permitted" — every call fails, so both halves are asserted here.
        """
        requests: list[dict[str, Any]] = []
        p = self._provider(requests, thinking_mode="adaptive", thinking_effort="high")

        await p.complete(
            system=[], messages=[{"role": "user", "content": "hi"}], tools=[]
        )
        assert requests[0]["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert requests[0]["output_config"] == {"effort": "high"}

    @pytest.mark.asyncio
    async def test_no_effort_sends_no_output_config(self):
        """The deployed shape: adaptive + display, and nothing else."""
        requests: list[dict[str, Any]] = []
        p = self._provider(requests, thinking_mode="adaptive")

        await p.complete(
            system=[], messages=[{"role": "user", "content": "hi"}], tools=[]
        )
        assert requests[0]["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert "output_config" not in requests[0]


class TestAnthropicRefusal:
    """A classifier decline arrives as HTTP 200 with ``stop_reason: "refusal"``.

    Opus 5.5 runs cyber, bio and reasoning_extraction classifiers; a decline
    is a normal 200 whose message has ``stop_reason="refusal"`` and a
    ``stop_details.category`` — before any output (empty content) or after
    some text was streamed. Read as ``end_turn``, the agentic loop took it
    for a finished turn and a user turn ended in silence or a partial reply.
    Stubbed at the HTTP boundary, so the SDK's own stream accumulation
    carries ``stop_details`` from the ``message_delta`` event.
    """

    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("anthropic")

    @staticmethod
    def _events(text: str = "") -> list[tuple[str, dict[str, Any]]]:
        """A declined stream: optional partial text, then the refusal delta."""
        events: list[tuple[str, dict[str, Any]]] = [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_r",
                        "type": "message",
                        "role": "assistant",
                        "model": "test-model",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 40, "output_tokens": 0},
                    },
                },
            ),
        ]
        if text:
            events += [
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": text},
                    },
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ]
        events += [
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": "refusal",
                        "stop_sequence": None,
                        "stop_details": {
                            "type": "refusal",
                            "category": "cyber",
                            "explanation": "declined",
                        },
                    },
                    "usage": {"output_tokens": 5 if text else 0},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
        return events

    def _provider(self, events: list[tuple[str, dict[str, Any]]]) -> Any:
        import anthropic
        import httpx

        body = "".join(
            f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events
        ).encode()

        def handler(request: "httpx.Request") -> "httpx.Response":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=body,
            )

        p = _make_anthropic(thinking_mode="adaptive")
        p.client = anthropic.Anthropic(
            api_key="test-key",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        return p

    @pytest.mark.asyncio
    async def test_decline_before_output_is_reported_as_refusal(self, caplog):
        p = self._provider(self._events())

        with caplog.at_level("WARNING", logger="providers.anthropic"):
            result = await p.complete(
                system=[],
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
            )
        assert result.stop_reason == "refusal"
        assert result.text is None
        assert result.usage.input_tokens == 40
        assert any(
            "refusal" in r.getMessage() and "cyber" in r.getMessage()
            for r in caplog.records
        )

    @pytest.mark.asyncio
    async def test_decline_after_partial_text_is_still_a_refusal(self):
        p = self._provider(self._events(text="Here is how you"))

        result = await p.complete(
            system=[],
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
        )
        assert result.stop_reason == "refusal"


class TestAnthropicMidstreamSSEReRaise:
    """HOTFIX — SDK bug workaround: mid-stream SSE errors arrive
    as APIStatusError(200). Provider re-raises as correct exception class.

    SDK bug: anthropics/anthropic-sdk-python, _streaming.py Stream.__stream__()
    passes response=self.response (HTTP 200) to _make_status_error() for SSE
    error events. Tested on SDK v0.81.0.

    DELETE THIS CLASS + the try/except in anthropic.py when
    test_sdk_bug_still_exists starts failing (= SDK fixed the bug).
    """

    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("anthropic")

    def _make_sse_error(self, error_type, message="error"):
        """Build an APIStatusError that mimics mid-stream SSE error behavior."""
        import anthropic
        import httpx

        # The SDK uses the original HTTP 200 response for mid-stream errors.
        # httpx.Response needs a request to avoid RuntimeError on .request access.
        fake_request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        fake_response = httpx.Response(status_code=200, request=fake_request)
        body = {"type": "error", "error": {"type": error_type, "message": message}}
        return anthropic.APIStatusError(
            str(body),
            response=fake_response,
            body=body,
        )

    def test_sdk_bug_still_exists(self):
        """Canary: detects when Anthropic fixes the mid-stream SSE bug.

        The bug is that _make_status_error() uses response.status_code (200)
        instead of the SSE error type to pick the exception class. When this
        test FAILS, the SDK has been fixed — delete this entire test class
        and the HOTFIX block in anthropic.py.
        """
        import anthropic
        import httpx

        fake_request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        fake_response = httpx.Response(status_code=200, request=fake_request)
        body = {
            "type": "error",
            "error": {"type": "overloaded_error", "message": "Overloaded"},
        }
        exc = anthropic._client.Anthropic._make_status_error(
            None,
            err_msg=str(body),
            body=body,
            response=fake_response,
        )
        # Bug: SDK returns APIStatusError(200) instead of OverloadedError(529)
        assert type(exc).__name__ == "APIStatusError"
        assert exc.status_code == 200

    @pytest.mark.asyncio
    async def test_overloaded_error_reraise(self):
        """overloaded_error SSE event re-raised as OverloadedError."""
        from unittest.mock import patch

        from anthropic._exceptions import OverloadedError

        p = _make_anthropic(thinking_enabled=True, thinking_mode="adaptive")
        exc = self._make_sse_error("overloaded_error", "Overloaded")

        with (
            patch("providers.anthropic.run_blocking", side_effect=exc),
            pytest.raises(OverloadedError),
        ):
            await p.complete(
                system=[], messages=[{"role": "user", "content": "hi"}], tools=[]
            )

    @pytest.mark.asyncio
    async def test_overloaded_reraise_classified_transient(self):
        """Full round-trip: re-raised OverloadedError must be retryable.

        The re-raised exception carries status_code=200 (from the original
        HTTP response). The classifier must still return True — class name
        is the signal, not the poisoned status code.
        """
        from unittest.mock import patch

        from agentic import is_transient_error

        p = _make_anthropic(thinking_enabled=True, thinking_mode="adaptive")
        exc = self._make_sse_error("overloaded_error", "Overloaded")

        with patch("providers.anthropic.run_blocking", side_effect=exc):
            try:
                await p.complete(
                    system=[], messages=[{"role": "user", "content": "hi"}], tools=[]
                )
            except Exception as caught:
                assert is_transient_error(caught) is True, (
                    f"Re-raised {type(caught).__name__}(status={getattr(caught, 'status_code', '?')}) "
                    f"not classified as transient — retry system won't fire"
                )

    @pytest.mark.asyncio
    async def test_api_error_reraise(self):
        """api_error SSE event re-raised as InternalServerError."""
        from unittest.mock import patch

        import anthropic

        p = _make_anthropic(thinking_enabled=True, thinking_mode="adaptive")
        exc = self._make_sse_error("api_error", "Internal error")

        with (
            patch("providers.anthropic.run_blocking", side_effect=exc),
            pytest.raises(anthropic.InternalServerError),
        ):
            await p.complete(
                system=[], messages=[{"role": "user", "content": "hi"}], tools=[]
            )

    @pytest.mark.asyncio
    async def test_invalid_request_not_reraise(self):
        """Non-transient SSE errors pass through unchanged."""
        from unittest.mock import patch

        import anthropic

        p = _make_anthropic(thinking_enabled=True, thinking_mode="adaptive")
        exc = self._make_sse_error("invalid_request_error", "bad input")

        with patch("providers.anthropic.run_blocking", side_effect=exc):
            with pytest.raises(anthropic.APIStatusError) as exc_info:
                await p.complete(
                    system=[], messages=[{"role": "user", "content": "hi"}], tools=[]
                )
            # Should be the original APIStatusError, NOT re-raised as something else
            assert type(exc_info.value) is anthropic.APIStatusError

    @pytest.mark.asyncio
    async def test_thinking_off_call_is_covered_too(self):
        """Every call streams, so every call gets the re-raise."""
        from unittest.mock import patch

        from anthropic._exceptions import OverloadedError

        p = _make_anthropic(thinking_enabled=False, thinking_mode="disabled")
        exc = self._make_sse_error("overloaded_error", "Overloaded")

        with (
            patch("providers.anthropic.run_blocking", side_effect=exc),
            pytest.raises(OverloadedError),
        ):
            await p.complete(
                system=[], messages=[{"role": "user", "content": "hi"}], tools=[]
            )


class TestOpenAIComplete:
    """Unit tests for OpenAIProvider.complete() with mocked SDK."""

    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("openai")

    def _mock_response(
        self,
        content=None,
        tool_calls=None,
        finish_reason="stop",
        prompt_tokens=50,
        completion_tokens=30,
    ):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        choice = MagicMock()
        choice.message.content = content
        choice.message.tool_calls = tool_calls
        choice.finish_reason = finish_reason
        resp = MagicMock()
        resp.choices = [choice]
        # A real usage object, not an auto-MagicMock: every attribute of one
        # is truthy, so cached_tokens read back as a mock and landed in
        # Usage.cache_read_tokens as a token count.
        resp.usage = SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_tokens_details=None,
        )
        return resp

    @pytest.mark.asyncio
    async def test_text_response(self):
        from unittest.mock import patch

        p = _make_openai()
        resp = self._mock_response(content="Hello")

        with patch.object(p.client.chat.completions, "create", return_value=resp):
            result = await p.complete(
                system="system prompt",
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
            )
        assert result.text == "Hello"
        assert result.stop_reason == "end_turn"
        assert result.usage.input_tokens == 50

    @pytest.mark.asyncio
    async def test_tool_call_response(self):
        from unittest.mock import MagicMock, patch

        p = _make_openai()
        tc = MagicMock()
        tc.id = "tc-1"
        tc.function.name = "exec"
        tc.function.arguments = '{"command": "ls"}'
        resp = self._mock_response(tool_calls=[tc], finish_reason="tool_calls")

        with patch.object(p.client.chat.completions, "create", return_value=resp):
            result = await p.complete(
                system="sys",
                messages=[{"role": "user", "content": "list files"}],
                tools=[{"name": "exec"}],
            )
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "exec"
        assert result.tool_calls[0].arguments == {"command": "ls"}
        assert result.stop_reason == "tool_use"

    @pytest.mark.asyncio
    async def test_malformed_tool_args_fallback(self):
        from unittest.mock import MagicMock, patch

        p = _make_openai()
        tc = MagicMock()
        tc.id = "tc-2"
        tc.function.name = "read"
        tc.function.arguments = "not valid json {{{"
        resp = self._mock_response(tool_calls=[tc], finish_reason="tool_calls")

        with patch.object(p.client.chat.completions, "create", return_value=resp):
            result = await p.complete(
                system="sys",
                messages=[{"role": "user", "content": "read"}],
                tools=[{"name": "read"}],
            )
        assert result.tool_calls[0].arguments == {"raw": "not valid json {{{"}

    @pytest.mark.asyncio
    async def test_length_stop_reason(self):
        from unittest.mock import patch

        p = _make_openai()
        resp = self._mock_response(content="cut off", finish_reason="length")

        with patch.object(p.client.chat.completions, "create", return_value=resp):
            result = await p.complete(
                system="",
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
            )
        assert result.stop_reason == "max_tokens"


class TestOpenAIOutputCapParameter:
    """The request parameter the output cap goes out under: ``max_tokens_param``.

    OpenAI cloud marks ``max_tokens`` deprecated and o-series reasoning models
    refuse it, reading only ``max_completion_tokens``; OpenAI-compatible
    servers read ``max_tokens``. The provider is built through
    ``create_provider`` so the model-config key is read the way the daemon
    reads it, and each case is pinned on both transports.
    """

    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self):
        pytest.importorskip("openai")

    @staticmethod
    def _provider(**model_keys: Any) -> Any:
        return create_provider(
            {"provider": "openai", "model": "o3", "max_tokens": 1024, **model_keys}
        )

    @staticmethod
    def _usage() -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(
            prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None
        )

    def _completion(self) -> Any:
        from types import SimpleNamespace

        message = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=self._usage(),
            model="gpt-test",  # ChatCompletion.model is required in the SDK
        )

    async def _sent_by_complete(
        self, provider: Any, **call_kwargs: Any
    ) -> dict[str, Any]:
        from unittest.mock import patch

        with patch.object(
            provider.client.chat.completions,
            "create",
            return_value=self._completion(),
        ) as create:
            await provider.complete(
                system="",
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
                **call_kwargs,
            )
        return dict(create.call_args.kwargs)

    async def test_complete_sends_the_cap_as_max_completion_tokens_when_configured(
        self,
    ):
        sent = await self._sent_by_complete(
            self._provider(max_tokens_param="max_completion_tokens")
        )
        assert sent["max_completion_tokens"] == 1024
        assert "max_tokens" not in sent

    async def test_per_call_cap_goes_out_under_the_configured_parameter(self):
        """A per-call ``max_tokens=`` goes out under the configured parameter name."""
        sent = await self._sent_by_complete(
            self._provider(max_tokens_param="max_completion_tokens"),
            max_tokens=2048,
        )
        assert sent["max_completion_tokens"] == 2048
        assert "max_tokens" not in sent

    async def test_complete_keeps_sending_max_tokens_by_default(self):
        sent = await self._sent_by_complete(self._provider())
        assert sent["max_tokens"] == 1024
        assert "max_completion_tokens" not in sent

    def test_unknown_max_tokens_param_fails_provider_creation(self):
        """A typo would otherwise reach the SDK as an unknown keyword on every call."""
        with pytest.raises(ValueError, match="max_tokens_param = 'max_output_tokens'"):
            self._provider(max_tokens_param="max_output_tokens")


# ─── Mistral Provider ──────────────────────────────────────────


def _make_mistral(**kw: Any) -> Any:
    """Create a MistralProvider with test defaults."""
    pytest.importorskip("mistralai")
    from providers.mistral import MistralProvider

    defaults: dict[str, Any] = {"api_key": "test-key", "model": "test-model"}
    defaults.update(kw)
    return MistralProvider(**defaults)


class TestMistralFormatTools:
    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self) -> None:
        pytest.importorskip("mistralai")

    def test_wraps_in_type_function(self) -> None:
        p = _make_mistral()
        tools = [{"name": "t1", "description": "d", "input_schema": {"type": "object"}}]
        result = p.format_tools(tools)
        assert result[0]["type"] == "function"
        assert result[0]["function"]["name"] == "t1"

    def test_input_schema_becomes_parameters(self) -> None:
        p = _make_mistral()
        schema = {"type": "object", "properties": {"x": {"type": "string"}}}
        tools = [{"name": "t1", "description": "d", "input_schema": schema}]
        result = p.format_tools(tools)
        assert result[0]["function"]["parameters"] == schema

    def test_empty_list(self) -> None:
        p = _make_mistral()
        assert p.format_tools([]) == []


class TestMistralFormatSystem:
    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self) -> None:
        pytest.importorskip("mistralai")

    def test_concatenates_blocks(self) -> None:
        p = _make_mistral()
        blocks = [
            {"text": "block1", "tier": "stable"},
            {"text": "block2", "tier": "dynamic"},
        ]
        result = p.format_system(blocks)
        assert result == "block1\n\nblock2"

    def test_single_block(self) -> None:
        p = _make_mistral()
        result = p.format_system([{"text": "only", "tier": "stable"}])
        assert result == "only"


class TestMistralFormatMessages:
    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self) -> None:
        pytest.importorskip("mistralai")

    def test_user_message(self) -> None:
        p = _make_mistral()
        msgs = [{"role": "user", "content": "Hi"}]
        result = p.format_messages(msgs)
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "Hi"

    def test_assistant_with_tool_calls(self) -> None:
        p = _make_mistral()
        msgs = [
            {
                "role": "agent",
                "text": "",
                "tool_calls": [
                    {"id": "tc1", "name": "exec", "arguments": {"cmd": "ls"}}
                ],
            }
        ]
        result = p.format_messages(msgs)
        tc = result[0]["tool_calls"][0]
        assert tc["type"] == "function"
        assert tc["function"]["name"] == "exec"
        assert json.loads(tc["function"]["arguments"]) == {"cmd": "ls"}

    def test_tool_results_expanded(self) -> None:
        p = _make_mistral()
        msgs = [
            {
                "role": "tool_result",
                "results": [
                    {"tool_call_id": "tc1", "content": "output1"},
                    {"tool_call_id": "tc2", "content": "output2"},
                ],
            }
        ]
        result = p.format_messages(msgs)
        assert len(result) == 2
        assert result[0]["role"] == "tool"
        assert result[0]["tool_call_id"] == "tc1"
        assert result[1]["role"] == "tool"

    def test_empty_assistant_has_content(self) -> None:
        """Assistant with no text and no tools still gets content key."""
        p = _make_mistral()
        msgs = [{"role": "agent"}]
        result = p.format_messages(msgs)
        assert result[0]["content"] == ""

    def test_user_message_with_neutral_image_blocks(self) -> None:
        """Neutral image blocks converted to Mistral image_url format."""
        p = _make_mistral()
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this"},
                    {"type": "image", "media_type": "image/jpeg", "data": "base64data"},
                ],
            }
        ]
        result = p.format_messages(msgs)
        content = result[0]["content"]
        assert len(content) == 2
        assert content[0] == {"type": "text", "text": "describe this"}
        assert content[1]["type"] == "image_url"
        assert content[1]["image_url"]["url"] == "data:image/jpeg;base64,base64data"

    def test_mixed_conversation(self) -> None:
        p = _make_mistral()
        msgs = [
            {"role": "user", "content": "Read /tmp/x"},
            {
                "role": "agent",
                "text": "",
                "tool_calls": [
                    {"id": "tc1", "name": "read", "arguments": {"path": "/tmp/x"}}
                ],
            },
            {
                "role": "tool_result",
                "results": [{"tool_call_id": "tc1", "content": "file contents"}],
            },
            {"role": "agent", "text": "Here is the file content."},
        ]
        result = p.format_messages(msgs)
        assert len(result) == 4
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "assistant"
        assert result[2]["role"] == "tool"
        assert result[3]["role"] == "assistant"


class TestMistralParseToolArgs:
    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self) -> None:
        pytest.importorskip("mistralai")

    def test_dict_passthrough(self) -> None:
        from providers.mistral import MistralProvider

        assert MistralProvider._parse_tool_args({"key": "val"}) == {"key": "val"}

    def test_valid_json_string(self) -> None:
        from providers.mistral import MistralProvider

        assert MistralProvider._parse_tool_args('{"a": 1}') == {"a": 1}

    def test_malformed_string_returns_raw(self) -> None:
        from providers.mistral import MistralProvider

        result = MistralProvider._parse_tool_args("not json {{{")
        assert result == {"raw": "not json {{{"}

    def test_none_returns_empty(self) -> None:
        from providers.mistral import MistralProvider

        assert MistralProvider._parse_tool_args(None) == {}


class TestMistralComplete:
    """Unit tests for MistralProvider.complete() with mocked SDK."""

    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self) -> None:
        pytest.importorskip("mistralai")

    def _mock_response(
        self,
        content: Any = "Hello",
        tool_calls: Any = None,
        finish_reason: str = "stop",
        prompt_tokens: int = 50,
        completion_tokens: int = 30,
    ) -> Any:
        from unittest.mock import MagicMock

        message = MagicMock()
        message.content = content
        message.tool_calls = tool_calls
        choice = MagicMock()
        choice.message = message
        choice.finish_reason = finish_reason
        resp = MagicMock()
        resp.choices = [choice]
        resp.usage.prompt_tokens = prompt_tokens
        resp.usage.completion_tokens = completion_tokens
        return resp

    @pytest.mark.asyncio
    async def test_text_response(self) -> None:
        from unittest.mock import patch

        p = _make_mistral()
        resp = self._mock_response(content="Hello world")

        with patch.object(p.client.chat, "complete", return_value=resp):
            result = await p.complete(
                system="system prompt",
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
            )
        assert result.text == "Hello world"
        assert result.stop_reason == "end_turn"
        assert result.usage.input_tokens == 50
        assert result.usage.output_tokens == 30

    @pytest.mark.asyncio
    async def test_tool_call_response(self) -> None:
        from unittest.mock import MagicMock, patch

        p = _make_mistral()
        tc = MagicMock()
        tc.id = "tc-1"
        tc.function.name = "exec"
        tc.function.arguments = {"command": "ls"}
        resp = self._mock_response(
            content=None, tool_calls=[tc], finish_reason="tool_calls"
        )

        with patch.object(p.client.chat, "complete", return_value=resp):
            result = await p.complete(
                system="sys",
                messages=[{"role": "user", "content": "list files"}],
                tools=[{"name": "exec"}],
            )
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "exec"
        assert result.tool_calls[0].arguments == {"command": "ls"}
        assert result.stop_reason == "tool_use"

    @pytest.mark.asyncio
    async def test_tool_call_string_args_repaired(self) -> None:
        from unittest.mock import MagicMock, patch

        p = _make_mistral()
        tc = MagicMock()
        tc.id = "tc-2"
        tc.function.name = "read"
        tc.function.arguments = '{"path": "/tmp"}'  # string form
        resp = self._mock_response(
            content=None, tool_calls=[tc], finish_reason="tool_calls"
        )

        with patch.object(p.client.chat, "complete", return_value=resp):
            result = await p.complete(
                system="sys",
                messages=[{"role": "user", "content": "read"}],
                tools=[{"name": "read"}],
            )
        assert result.tool_calls[0].arguments == {"path": "/tmp"}

    @pytest.mark.asyncio
    async def test_malformed_tool_args_fallback(self) -> None:
        from unittest.mock import MagicMock, patch

        p = _make_mistral()
        tc = MagicMock()
        tc.id = "tc-3"
        tc.function.name = "read"
        tc.function.arguments = "not valid json {{{"
        resp = self._mock_response(
            content=None, tool_calls=[tc], finish_reason="tool_calls"
        )

        with patch.object(p.client.chat, "complete", return_value=resp):
            result = await p.complete(
                system="sys",
                messages=[{"role": "user", "content": "read"}],
                tools=[{"name": "read"}],
            )
        assert result.tool_calls[0].arguments == {"raw": "not valid json {{{"}

    @pytest.mark.asyncio
    async def test_length_stop_reason(self) -> None:
        from unittest.mock import patch

        p = _make_mistral()
        resp = self._mock_response(content="cut off", finish_reason="length")

        with patch.object(p.client.chat, "complete", return_value=resp):
            result = await p.complete(
                system="",
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
            )
        assert result.stop_reason == "max_tokens"

    @pytest.mark.asyncio
    async def test_model_length_stop_reason(self) -> None:
        from unittest.mock import patch

        p = _make_mistral()
        resp = self._mock_response(content="model limit", finish_reason="model_length")

        with patch.object(p.client.chat, "complete", return_value=resp):
            result = await p.complete(
                system="",
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
            )
        assert result.stop_reason == "max_tokens"

    @pytest.mark.asyncio
    async def test_empty_response_handled(self) -> None:
        from unittest.mock import MagicMock, patch

        p = _make_mistral()
        resp = MagicMock()
        resp.choices = []

        with patch.object(p.client.chat, "complete", return_value=resp):
            result = await p.complete(
                system="sys",
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
            )
        assert result.text is None
        assert result.stop_reason == "end_turn"

    @pytest.mark.asyncio
    async def test_system_prepended_to_messages(self) -> None:
        from unittest.mock import patch

        p = _make_mistral()
        resp = self._mock_response()
        captured: dict[str, Any] = {}

        def capturing_complete(**kwargs: Any) -> Any:
            captured.update(kwargs)
            return resp

        with patch.object(p.client.chat, "complete", side_effect=capturing_complete):
            await p.complete(
                system="be helpful",
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
            )
        assert captured["messages"][0] == {"role": "system", "content": "be helpful"}
        assert captured["messages"][1]["role"] == "user"


class TestMistralFactoryIntegration:
    """Factory creates MistralProvider for type='mistral'."""

    @pytest.fixture(autouse=True)
    def _skip_if_no_sdk(self) -> None:
        pytest.importorskip("mistralai")

    def test_mistral_creates_provider(self) -> None:
        from providers.mistral import MistralProvider

        p = create_provider(
            {
                "provider": "mistral",
                "model": "mistral-large-latest",
                "max_tokens": 2048,
            },
            api_key="test-key",
        )
        assert isinstance(p, MistralProvider)
        assert p.model == "mistral-large-latest"
        assert p.max_tokens == 2048

    def test_mistral_capabilities_from_config(self) -> None:
        p = create_provider(
            {
                "provider": "mistral",
                "model": "test",
                "supports_tools": True,
                "max_context_tokens": 128000,
            },
            api_key="test-key",
        )
        assert p.capabilities.supports_tools is True
        assert p.capabilities.max_context_tokens == 128000

    def test_mistral_provider_name_set(self) -> None:
        p = create_provider(
            {"provider": "mistral", "model": "test"},
            api_key="test-key",
        )
        assert p.provider_name == "mistral"


# ─── Shared utility tests ───────────────────────────────────────


class TestParseJson:
    """providers._parse_json — strict JSON parsing, no repair."""

    def test_valid_json_passthrough(self):
        assert _parse_json('{"key": "value"}') == {"key": "value"}

    def test_trailing_comma_rejected(self):
        assert _parse_json('{"a": 1, "b": 2,}') is None

    def test_single_quotes_rejected(self):
        assert _parse_json("{'key': 'value'}") is None

    def test_unquoted_keys_rejected(self):
        assert _parse_json('{key: "value"}') is None

    def test_non_string_returns_none(self):
        assert _parse_json(123) is None  # type: ignore[arg-type]

    def test_non_dict_json_returns_none(self):
        assert _parse_json("[1, 2, 3]") is None

    def test_invalid_returns_none(self):
        assert _parse_json("not json at all {{{") is None

    def test_empty_string_returns_none(self):
        assert _parse_json("") is None


class TestStripThinking:
    """providers.openai._strip_thinking — thinking block extraction."""

    def test_no_tags_passthrough(self):
        from providers.openai import _strip_thinking

        text, thinking = _strip_thinking("plain text")
        assert text == "plain text"
        assert thinking == ""

    def test_single_block_extracted(self):
        from providers.openai import _strip_thinking

        text, thinking = _strip_thinking("<think>reasoning</think>answer")
        assert text == "answer"
        assert thinking == "reasoning"

    def test_multiple_blocks_extracted(self):
        from providers.openai import _strip_thinking

        text, thinking = _strip_thinking(
            "<think>first</think>middle<think>second</think>end"
        )
        assert text == "middleend"
        assert "first" in thinking
        assert "second" in thinking

    def test_unclosed_at_start(self):
        from providers.openai import _strip_thinking

        text, thinking = _strip_thinking("<think>still thinking...")
        assert text == ""
        assert "still thinking..." in thinking

    def test_empty_content(self):
        from providers.openai import _strip_thinking

        text, thinking = _strip_thinking("<think></think>result")
        assert text == "result"

    def test_empty_string(self):
        from providers.openai import _strip_thinking

        text, thinking = _strip_thinking("")
        assert text == ""
        assert thinking == ""
