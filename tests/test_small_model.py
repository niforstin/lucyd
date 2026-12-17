"""Tests for small model / CPU optimization features.

Covers: model profiles, system prompt diet, compaction auto-scaling,
tool output truncation, prompt cache awareness, thinking detection,
agentic loop efficiency, and graceful degradation.
"""

import json


from config import Config
from context import ContextBuilder, _estimate_tokens
from providers import Usage, _parse_json
from providers.openai import _strip_thinking
from tools import _smart_truncate


# ─── Helpers ────────────────────────────────────────────────────


def _make_config(**overrides):
    """Build a minimal Config with optional overrides."""
    data = {
        "agent": {"name": "Test", "workspace": "/tmp"},
        "user": {"name": "testuser"},
        "models": {"primary": {"provider": "openai", "model": "test"}},
    }
    for key_path, val in overrides.items():
        parts = key_path.split(".")
        d = data
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = val
    return Config(data)


class TestAdaptiveKeepPct:
    def test_small_context_higher_keep_pct(self):
        """Small contexts (<=32k) use keep_pct=0.5 by default."""
        cfg = _make_config(**{"models.primary.max_context_tokens": 32768})
        assert cfg.compaction_keep_pct == 0.5

    def test_large_context_normal_keep_pct(self):
        """Large contexts use standard keep_pct=0.3."""
        cfg = _make_config(**{"models.primary.max_context_tokens": 200000})
        assert cfg.compaction_keep_pct == 0.3

    def test_no_context_info_normal_keep_pct(self):
        """Without max_context_tokens, uses standard 0.3."""
        cfg = _make_config()
        assert cfg.compaction_keep_pct == 0.3

    def test_explicit_keep_pct_wins(self):
        """Explicit keep_recent_pct overrides adaptive behavior."""
        cfg = _make_config(
            **{
                "models.primary.max_context_tokens": 8192,
                "behavior.compaction.keep_recent_pct": 0.4,
            }
        )
        assert cfg.compaction_keep_pct == 0.4


class TestMaxSystemTokens:
    def test_blocks_trimmed_when_exceeding_cap(self, tmp_workspace):
        """Dynamic and semi-stable blocks are trimmed when cap exceeded."""
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md"],
            semi_stable_files=["MEMORY.md"],
            max_system_tokens=10,  # very low cap
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        blocks = builder.build()
        # Should have trimmed some blocks
        tiers = [b["tier"] for b in blocks]
        # If stable alone fits, semi_stable and dynamic may be trimmed
        assert "stable" in tiers

    def test_no_trim_when_under_cap(self, tmp_workspace):
        """No trimming when under the cap."""
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md"],
            semi_stable_files=["MEMORY.md"],
            max_system_tokens=100000,  # very high cap
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        blocks = builder.build()
        tiers = [b["tier"] for b in blocks]
        assert "stable" in tiers
        assert "semi_stable" in tiers
        assert "dynamic" in tiers

    def test_zero_cap_means_unlimited(self, tmp_workspace):
        """max_system_tokens=0 means no limit."""
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md"],
            semi_stable_files=["MEMORY.md"],
            max_system_tokens=0,
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        blocks = builder.build()
        assert len(blocks) >= 3  # stable + semi_stable + dynamic


class TestContextBudget:
    def test_estimate_tokens(self):
        """Token estimation uses tiktoken cl100k_base."""
        result = _estimate_tokens("a" * 400)
        assert result > 0
        assert _estimate_tokens("") == 0
        # Multibyte chars produce more tokens than single-byte
        assert _estimate_tokens("\u00e9" * 100) >= _estimate_tokens("e" * 100)

    def test_budget_logging_doesnt_crash(self, tmp_workspace):
        """_log_budget runs without error."""
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md"],
            semi_stable_files=[],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        builder.build()
        # No assertion — just verify it doesn't crash


# ─── Challenge 3: Head+Tail Truncation ──────────────────────────


class TestHeadTailTruncation:
    def test_short_text_not_truncated(self):
        """Short text passes through unchanged."""
        assert _smart_truncate("hello", 100) == "hello"

    def test_head_tail_preserves_end(self):
        """Truncated text includes both beginning and end."""
        text = "START " + "x" * 5000 + " END"
        result = _smart_truncate(text, 500)
        assert "START" in result
        assert "END" in result
        assert "truncated" in result

    def test_json_array_truncation(self):
        """JSON arrays use item-count-based truncation."""
        data = [{"id": i, "data": "x" * 50} for i in range(100)]
        text = json.dumps(data)
        result = _smart_truncate(text, 500)
        assert "items" in result or len(result) <= 500

    def test_very_small_limit_uses_head_only(self):
        """Very small limits fall back to head-only."""
        text = "a" * 1000
        result = _smart_truncate(text, 100)
        assert "truncated" in result
        assert len(result) <= 200  # some overflow from marker


# ─── Challenge 4: Prompt Cache Awareness ─────────────────────────


class TestPromptCacheAwareness:
    def test_cached_tokens_are_subtracted_out_of_input_tokens(self):
        """``cached_tokens`` is the cached part of ``prompt_tokens``, not a segment beside it.

        A 5,000-token prompt with a 4,096-token cached prefix is 904 uncached
        tokens plus 4,096 read from the cache. Carrying the prompt total in
        ``input_tokens`` as well counted the prefix twice: the prompt read as
        9,096 tokens and the cached part billed at both the input and the
        cache-read rate.
        """
        from types import SimpleNamespace

        from providers.openai import OpenAIProvider

        sdk_usage = SimpleNamespace(
            prompt_tokens=5000,
            completion_tokens=100,
            prompt_tokens_details=SimpleNamespace(cached_tokens=4096),
        )
        usage = OpenAIProvider._usage_from_sdk(sdk_usage)

        assert usage.input_tokens == 904
        assert usage.output_tokens == 100
        assert usage.cache_read_tokens == 4096
        assert usage.context_tokens == 5000

    def test_a_top_level_cached_tokens_is_not_a_cache_read(self):
        """No OpenAI-compatible server reports cached_tokens beside prompt_tokens:
        OpenAI and llama-server (usage_json_oaicompat, n_prompt_tokens_cache) both
        put it under prompt_tokens_details. A key elsewhere is not read, so a
        server meaning something else by the name cannot discount the prompt."""
        from types import SimpleNamespace

        from providers.openai import OpenAIProvider

        sdk_usage = SimpleNamespace(
            prompt_tokens=5000,
            completion_tokens=100,
            cached_tokens=4096,
        )
        usage = OpenAIProvider._usage_from_sdk(sdk_usage)

        assert usage.input_tokens == 5000
        assert usage.cache_read_tokens == 0
        assert usage.context_tokens == 5000

    def test_uncached_prompt_is_all_input_tokens(self):
        """cached_tokens = 0 leaves the whole prompt in input_tokens."""
        from types import SimpleNamespace

        from providers.openai import OpenAIProvider

        sdk_usage = SimpleNamespace(
            prompt_tokens=5000,
            completion_tokens=100,
            prompt_tokens_details=SimpleNamespace(cached_tokens=0),
        )
        usage = OpenAIProvider._usage_from_sdk(sdk_usage)

        assert usage.input_tokens == 5000
        assert usage.cache_read_tokens == 0
        assert usage.context_tokens == 5000

    def test_fully_cached_prompt_leaves_no_uncached_input(self):
        """cached == prompt is a legal report, not the malformed case."""
        from types import SimpleNamespace

        from providers.openai import OpenAIProvider

        sdk_usage = SimpleNamespace(
            prompt_tokens=4096,
            completion_tokens=100,
            prompt_tokens_details=SimpleNamespace(cached_tokens=4096),
        )
        usage = OpenAIProvider._usage_from_sdk(sdk_usage)

        assert usage.input_tokens == 0
        assert usage.cache_read_tokens == 4096
        assert usage.context_tokens == 4096

    def test_cached_tokens_above_the_prompt_are_dropped_and_logged(self, caplog):
        """A server whose cached_tokens is not a subset of the prompt is not trusted.

        Subtracting would give a negative input count; keeping it would make
        ``context_tokens`` larger than the prompt the server reported. The
        prompt total is the one figure that is certain, so it is billed whole
        at the uncached rate, and the discard is logged rather than silent.
        """
        import logging
        from types import SimpleNamespace

        from providers.openai import OpenAIProvider

        sdk_usage = SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=20,
            prompt_tokens_details=SimpleNamespace(cached_tokens=500),
        )
        with caplog.at_level(logging.WARNING, logger="providers.openai"):
            usage = OpenAIProvider._usage_from_sdk(sdk_usage)

        assert usage.input_tokens == 100
        assert usage.cache_read_tokens == 0
        assert usage.context_tokens == 100
        assert any(
            "cached_tokens" in r.getMessage() and r.levelno == logging.WARNING
            for r in caplog.records
        )

    def test_usage_context_tokens_includes_cache(self):
        """Usage.context_tokens includes cache_read_tokens."""
        u = Usage(input_tokens=100, output_tokens=50, cache_read_tokens=200)
        assert u.context_tokens == 300


# ─── Challenge 5: Thinking Token Detection ───────────────────────


class TestThinkingDetection:
    def test_strip_thinking_simple(self):
        """Extracts <think> block and returns clean text."""
        text = "<think>I need to consider this</think>Here is my answer"
        cleaned, thinking = _strip_thinking(text)
        assert cleaned == "Here is my answer"
        assert thinking == "I need to consider this"

    def test_strip_thinking_multiple(self):
        """Handles multiple think blocks."""
        text = "<think>first</think>text<think>second</think>more"
        cleaned, thinking = _strip_thinking(text)
        assert "text" in cleaned
        assert "more" in cleaned
        assert "first" in thinking
        assert "second" in thinking

    def test_strip_thinking_no_blocks(self):
        """No think blocks returns text unchanged."""
        text = "Just regular text"
        cleaned, thinking = _strip_thinking(text)
        assert cleaned == text
        assert thinking == ""

    def test_strip_thinking_empty(self):
        """Empty text returns empty."""
        cleaned, thinking = _strip_thinking("")
        assert cleaned == ""
        assert thinking == ""

    def test_strip_thinking_multiline(self):
        """Handles multiline think blocks."""
        text = "<think>\nline1\nline2\n</think>\nAnswer"
        cleaned, thinking = _strip_thinking(text)
        assert cleaned == "Answer"
        assert "line1" in thinking


# ─── Challenge 8: JSON Repair ────────────────────────────────────


class TestParseJson:
    def test_valid_json_passes_through(self):
        """Valid JSON is parsed normally."""
        assert _parse_json('{"key": "value"}') == {"key": "value"}

    def test_trailing_comma_rejected(self):
        """Trailing comma is invalid JSON — no repair."""
        assert _parse_json('{"key": "value",}') is None

    def test_single_quotes_rejected(self):
        """Single quotes are invalid JSON — no repair."""
        assert _parse_json("{'key': 'value'}") is None

    def test_unquoted_keys_rejected(self):
        """Unquoted keys are invalid JSON — no repair."""
        assert _parse_json('{key: "value"}') is None

    def test_garbage_returns_none(self):
        """Invalid input returns None."""
        assert _parse_json("not json at all") is None

    def test_none_input(self):
        """None input returns None."""
        assert _parse_json(None) is None

    def test_empty_string(self):
        """Empty string returns None."""
        assert _parse_json("") is None


# ─── Challenge 6: Agentic Loop Efficiency ────────────────────────


class TestNewConfigEntries:
    def test_max_system_tokens_default(self):
        """max_system_tokens defaults to 0 (unlimited)."""
        cfg = _make_config()
        assert cfg.max_system_tokens == 0

    def test_all_new_entries_settable(self):
        """All new config entries can be set explicitly."""
        cfg = _make_config(
            **{
                "agent.context.max_system_tokens": 5000,
            }
        )
        assert cfg.max_system_tokens == 5000
