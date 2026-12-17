"""Every metered call records the model that served it.

Metering only the configured name (``CostContext.model_name``) and dropping the response's ``model`` would hide a
provider-side substitution (an alias moved, a fallback, a retirement redirect), so nothing could confirm that the
agent's calls ran the model the operator chose. Each provider keeps the model its API reports on
``LLMResponse.model``, the metering row and the call metrics carry it,
and a served model other than the configured one is logged at WARNING once per pair and process.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

import agentic
from agentic import LoopConfig, run_agentic_loop, run_single_shot
from providers import CostContext, LLMResponse, ModelCapabilities, Usage
from tools import ToolRegistry


class _Metering:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    async def record(self, **kwargs: Any) -> float:
        self.rows.append(kwargs)
        return 0.01


class _Provider:
    """Asked for claude-opus-5-5; answers as *served*."""

    model = "claude-opus-5-5"
    provider_name = "anthropic"
    capabilities = ModelCapabilities()

    def __init__(self, served: str) -> None:
        self.served = served

    def format_tools(
        self, tools: list[dict[str, Any]], withheld: frozenset[str] = frozenset()
    ) -> list[dict[str, Any]]:
        return tools

    def format_system(self, blocks: Any, **_: object) -> Any:
        return blocks

    def format_messages(self, messages: Any, **_: object) -> Any:
        return messages

    async def complete(
        self, system: Any, messages: Any, tools: Any, **_: object
    ) -> LLMResponse:
        return LLMResponse(
            text="ok",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(input_tokens=10, output_tokens=5),
            model=self.served,
        )


def _cost(metering: _Metering) -> CostContext:
    return CostContext(
        metering=metering,
        session_id="s",
        model_name="claude-opus-5-5",  # type: ignore[arg-type]  # a stub
        cost_rates=[5.0, 25.0, 0.5],
        provider_name="anthropic",
    )


@pytest.fixture(autouse=True)
def _fresh_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agentic, "_SERVED_OTHER", set(), raising=False)


async def _loop(provider: _Provider, metering: _Metering) -> None:
    await run_agentic_loop(
        provider,
        [],
        [{"role": "user", "content": "hi"}],
        [],
        ToolRegistry(),  # type: ignore[arg-type,list-item]  # stubs
        config=LoopConfig(timeout=30.0),
        cost=_cost(metering),
    )


async def test_a_turn_is_metered_under_the_model_that_served_it() -> None:
    metering = _Metering()

    await _loop(_Provider("claude-opus-5-5-redirect"), metering)

    assert [r["model"] for r in metering.rows] == ["claude-opus-5-5-redirect"]


async def test_a_single_shot_is_metered_under_the_model_that_served_it() -> None:
    metering = _Metering()

    await run_single_shot(
        _Provider("claude-sonnet-5-5"),
        [],
        [{"role": "user", "content": "hi"}],
        [],
        ToolRegistry(),  # type: ignore[arg-type,list-item]  # stubs
        config=LoopConfig(timeout=30.0),
        cost=_cost(metering),
    )

    assert [r["model"] for r in metering.rows] == ["claude-sonnet-5-5"]


async def test_another_served_model_is_warned_once_per_pair(
    caplog: pytest.LogCaptureFixture,
) -> None:
    metering = _Metering()
    caplog.set_level(logging.WARNING, logger="agentic")

    await _loop(_Provider("claude-opus-5-5-redirect"), metering)
    await _loop(_Provider("claude-opus-5-5-redirect"), metering)

    warned = [
        r.getMessage() for r in caplog.records if "served model" in r.getMessage()
    ]
    assert (
        len(warned) == 1
        and "claude-opus-5-5-redirect" in warned[0]
        and "claude-opus-5-5 " in warned[0] + " "
    )


async def test_the_configured_model_served_is_metered_as_is_without_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    metering = _Metering()
    caplog.set_level(logging.WARNING, logger="agentic")

    await _loop(_Provider("claude-opus-5-5"), metering)

    assert [r["model"] for r in metering.rows] == ["claude-opus-5-5"]
    assert not [r for r in caplog.records if "served model" in r.getMessage()]


def test_the_anthropic_response_keeps_the_served_model() -> None:
    pytest.importorskip("anthropic")
    from providers.anthropic import AnthropicProvider

    usage = SimpleNamespace(
        input_tokens=1,
        output_tokens=1,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        cache_creation=None,
    )
    response = SimpleNamespace(
        content=[], usage=usage, stop_reason="end_turn", model="claude-opus-5-5"
    )

    assert AnthropicProvider._response_to_llm(response).model == "claude-opus-5-5"


async def test_the_openai_response_keeps_the_served_model() -> None:
    from providers.openai import OpenAIProvider

    p = OpenAIProvider(api_key="k", model="gpt-x")
    message = SimpleNamespace(content="hi", tool_calls=None, reasoning_content=None)
    sdk = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(
            prompt_tokens=3, completion_tokens=1, prompt_tokens_details=None
        ),
        model="gpt-x-2026-10-01",
    )

    def create(**_: object) -> Any:  # the provider runs the sync client off the loop
        return sdk

    p.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )  # type: ignore[assignment]  # a stub client

    assert (await p.complete("sys", [], [])).model == "gpt-x-2026-10-01"
