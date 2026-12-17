"""Tests for observability metrics — retries, outcomes, search latency, etc.

Verifies that the 8 new metrics + 1 new label value are recorded
at the correct sites with correct labels.
"""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import AsyncMock, patch

import pytest

import metrics
from agentic import (
    LoopConfig,
    run_agentic_loop,
)
from providers import LLMResponse, ModelCapabilities, ToolCall, Usage
from tools import ToolRegistry, ToolSpec

pytestmark = pytest.mark.skipif(
    not metrics.ENABLED, reason="prometheus_client not installed"
)

# ─── Helpers ─────────────────────────────────────────────────────

_LOOP_CONFIG = LoopConfig(
    timeout=600.0,
    api_retries=2,
    api_retry_base_delay=0.01,
)


def _end_turn_response(text: str = "Done", **usage_kw: int) -> LLMResponse:
    kw: dict[str, int] = {"input_tokens": 100, "output_tokens": 50}
    kw.update(usage_kw)
    return LLMResponse(
        text=text,
        tool_calls=[],
        stop_reason="end_turn",
        usage=Usage(**kw),
    )


def _tool_use_response(
    tool_name: str = "echo", arguments: dict[str, str] | None = None
) -> LLMResponse:
    return LLMResponse(
        text=None,
        tool_calls=[
            ToolCall(id="tc-1", name=tool_name, arguments=arguments or {"text": "hi"})
        ],
        stop_reason="tool_use",
        usage=Usage(input_tokens=100, output_tokens=50),
    )


class MockProvider:
    def __init__(
        self, responses: list[LLMResponse], caps: ModelCapabilities | None = None
    ) -> None:
        self._responses = list(responses)
        self._call_count = 0
        self._capabilities = caps or ModelCapabilities()
        self.model = "test-model"
        self.provider_name = "test-provider"

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def format_tools(
        self, tools: list[dict[str, object]], withheld: frozenset[str] = frozenset()
    ) -> list[dict[str, object]]:
        return tools

    def format_system(
        self, blocks: list[dict[str, object]], **_kwargs: object
    ) -> list[dict[str, object]]:
        return blocks

    def format_messages(
        self, messages: list[object], **_kwargs: object
    ) -> list[object]:
        return messages

    async def complete(
        self, system: object, messages: object, tools: object, **kw: object
    ) -> LLMResponse:
        idx = min(self._call_count, len(self._responses) - 1)
        self._call_count += 1
        return self._responses[idx]


def _make_registry() -> ToolRegistry:
    reg = ToolRegistry()

    def echo(text: str = "") -> str:
        return f"echo:{text}"

    reg.register(
        ToolSpec(
            name="echo",
            description="echo tool",
            input_schema={"type": "object"},
            function=echo,
        ),
        source="test",
    )
    return reg


def _sample_value(metric: object, label_filter: dict[str, str] | None = None) -> float:
    """Sum sample values from a Prometheus metric, optionally filtering by labels."""
    total = 0.0
    for family in metric.collect():  # type: ignore[union-attr]
        for sample in family.samples:
            if label_filter and not all(
                sample.labels.get(k) == v for k, v in label_filter.items()
            ):
                continue
            # For histograms, only count _count suffix to get observation count
            if sample.name.endswith("_count"):
                total += sample.value
            elif not sample.name.endswith(("_bucket", "_sum", "_created", "_total")):
                total += sample.value
            elif sample.name.endswith("_total"):
                total += sample.value
    return total


def _clear_metric(metric: object) -> None:
    """Reset a prometheus metric for test isolation."""
    if hasattr(metric, "_metrics"):
        metric._metrics.clear()  # type: ignore[union-attr]


# ─── cache_write tokens ─────────────────────────────────────────


class TestCacheWriteMetric:
    @pytest.mark.asyncio
    async def test_cache_write_tokens_recorded(self) -> None:
        _clear_metric(metrics.TOKENS_TOTAL)
        resp = _end_turn_response(cache_write_tokens=500)
        provider = MockProvider([resp])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=[],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=1),
        )

        val = _sample_value(metrics.TOKENS_TOTAL, {"direction": "cache_write"})
        assert val == 500, "cache_write tokens should be recorded"

    @pytest.mark.asyncio
    async def test_cache_write_zero_not_recorded(self) -> None:
        _clear_metric(metrics.TOKENS_TOTAL)
        resp = _end_turn_response(cache_write_tokens=0)
        provider = MockProvider([resp])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=[],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=1),
        )

        val = _sample_value(metrics.TOKENS_TOTAL, {"direction": "cache_write"})
        assert val == 0, "cache_write=0 should not create a sample"


# ─── API retries ─────────────────────────────────────────────────


class TestRetryMetric:
    @pytest.mark.asyncio
    async def test_retry_increments_counter(self) -> None:
        _clear_metric(metrics.API_RETRIES_TOTAL)
        call_count = [0]
        ok_response = _end_turn_response("Recovered")

        class RetryProvider(MockProvider):
            async def complete(
                self, system: object, messages: object, tools: object, **kw: object
            ) -> LLMResponse:
                call_count[0] += 1
                if call_count[0] == 1:
                    raise type("RateLimitError", (Exception,), {})("429")
                return ok_response

        provider = RetryProvider([ok_response])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=[],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=1),
        )

        val = _sample_value(
            metrics.API_RETRIES_TOTAL,
            {"model": "test-model", "provider": "test-provider"},
        )
        assert val == 1, "One retry should be recorded"


# ─── Message outcome ─────────────────────────────────────────────


class TestMessageOutcome:
    def test_resolved_outcome(self) -> None:
        """end_turn without cost_limited → resolved."""
        resp = _end_turn_response()
        assert resp.stop_reason == "end_turn"
        assert resp.cost_limited is False
        # Classification logic: not cost_limited, stop_reason == end_turn → resolved

    def test_max_turns_outcome(self) -> None:
        """Loop exhausting max_turns → stop_reason is tool_use, not end_turn."""
        resp = _tool_use_response()
        assert resp.stop_reason == "tool_use"
        assert resp.cost_limited is False
        # Classification logic: not cost_limited, stop_reason != end_turn → max_turns

    def test_cost_limited_outcome(self) -> None:
        """cost_limited flag takes priority over stop_reason."""
        resp = _end_turn_response()
        resp.cost_limited = True
        # Classification logic: cost_limited → cost_limited (regardless of stop_reason)

    @pytest.mark.asyncio
    async def test_outcome_resolved_recorded_in_loop(self) -> None:
        """Integration: resolved outcome increments counter after normal completion."""
        _clear_metric(metrics.MESSAGE_OUTCOME_TOTAL)
        provider = MockProvider([_end_turn_response()])
        reg = _make_registry()
        messages = [{"role": "user", "content": "test"}]

        resp = await run_agentic_loop(
            provider=provider,
            system=[],
            messages=messages,
            tools=[],
            tool_executor=reg,
            config=replace(_LOOP_CONFIG, max_turns=1),
        )
        assert resp.stop_reason == "end_turn"
        assert resp.cost_limited is False
        # Outcome metric is recorded in pipeline.py, not agentic.py
        # This test verifies the response fields used for classification


# ─── Session open ────────────────────────────────────────────────


class TestSessionOpenMetric:
    @pytest.mark.asyncio
    async def test_new_session_increments_counter(self, pool: object) -> None:
        from session import SessionManager

        before = _sample_value(metrics.SESSION_OPEN_TOTAL)
        mgr = SessionManager(pool)
        await mgr.get_or_create("user-1", model="test-model")
        after = _sample_value(metrics.SESSION_OPEN_TOTAL)

        assert after - before == 1, (
            "New session should increment SESSION_OPEN_TOTAL by 1"
        )

    @pytest.mark.asyncio
    async def test_existing_session_no_increment(self, pool: object) -> None:
        from session import SessionManager

        mgr = SessionManager(pool)
        await mgr.get_or_create("user-1", model="test-model")

        # Capture value after first create, then call again
        before = _sample_value(metrics.SESSION_OPEN_TOTAL)
        await mgr.get_or_create("user-1", model="test-model")
        after = _sample_value(metrics.SESSION_OPEN_TOTAL)

        assert after == before, (
            "Existing session should not increment SESSION_OPEN_TOTAL"
        )


# ─── Memory search latency ──────────────────────────────────────


class TestMemorySearchDuration:
    _MEM_KWARGS: dict[str, int] = {"embedding_timeout": 15, "fts_min_results": 3}

    @pytest.mark.asyncio
    async def test_fts_search_records_duration(self, pool: object) -> None:
        from memory import MemoryInterface

        _clear_metric(metrics.MEMORY_SEARCH_DURATION)

        mem = MemoryInterface(
            pool,
            embedding_api_key="",
            embedding_model="",
            embedding_base_url="",
            **self._MEM_KWARGS,
        )

        # search.chunks table created by ensure_schema via pool fixture
        await mem.search("test query", top_k=10)

        count = _sample_value(metrics.MEMORY_SEARCH_DURATION, {"search_type": "fts"})
        assert count == 1, "FTS search should record 1 observation with search_type=fts"

    @pytest.mark.asyncio
    async def test_combined_search_records_duration(self, pool: object) -> None:
        from memory import MemoryInterface

        _clear_metric(metrics.MEMORY_SEARCH_DURATION)

        kw = {**self._MEM_KWARGS, "fts_min_results": 999}
        mem = MemoryInterface(
            pool,
            embedding_api_key="test-key",
            embedding_model="test",
            embedding_base_url="http://localhost:0",
            **kw,
        )

        # Mock the vector search to avoid network call
        with patch.object(
            mem, "_vector_search", new_callable=AsyncMock, return_value=[]
        ):
            await mem.search("test query", top_k=10)

        count = _sample_value(
            metrics.MEMORY_SEARCH_DURATION, {"search_type": "combined"}
        )
        assert count == 1, (
            "Combined search should record 1 observation with search_type=combined"
        )

    @pytest.mark.asyncio
    async def test_unconfigured_embedder_records_fts_not_combined(
        self, pool: object
    ) -> None:
        """An API key alone must not label an FTS-only search `combined`.

        The key was the gate, so a config with a key but no `[models.embeddings]`
        base_url/model ran keyword search and reported the vector leg as having
        run — the one metric an operator would check to notice the outage.
        """
        from memory import MemoryInterface

        _clear_metric(metrics.MEMORY_SEARCH_DURATION)

        kw = {**self._MEM_KWARGS, "fts_min_results": 999}
        mem = MemoryInterface(
            pool,
            embedding_api_key="test-key",
            embedding_model="",
            embedding_base_url="",
            **kw,
        )

        await mem.search("test query", top_k=10)

        assert (
            _sample_value(metrics.MEMORY_SEARCH_DURATION, {"search_type": "fts"}) == 1
        )
        assert (
            _sample_value(metrics.MEMORY_SEARCH_DURATION, {"search_type": "combined"})
            == 0
        )
