"""The agent's turn, cost and compaction limits stop a turn in code and are not shown to the model.

A budget shown to the model (a tool-use turn limit, a per-message cost cap, a
compaction threshold in the dynamic block of the system prompt, or a "You have
2 tool-use turns remaining" countdown from the loop) is among the lines a
vendor's prompt guidance lists to review: it steers the model toward the limit
rather than the task. The limits stay in code and still stop a turn.

Nothing else names them either: no compaction warning past 80 % of
``[behavior.compaction] threshold_tokens`` ("context at N tokens. compaction
will summarize older messages at T.") on the next turn's row, no wrap-up hint
with a context size for tool use ("Context at N tokens (limit: M) …") and no
setting for one, and no "used/max tokens used" footer on recall. Compaction,
its threshold, recall's budget and the pre-loop guard are unchanged.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import fields
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import maintain_state
from agentic import LoopConfig, run_agentic_loop
from config import Config
from context import ContextBuilder
from lucyd import PriorityMessageQueue
from pipeline import MessagePipeline
from providers import (
    CacheScope,
    CostContext,
    LLMResponse,
    ModelCapabilities,
    ToolCall,
    Usage,
)
from providers.smoke_local import SmokeLocalProvider
from memory import RecallBlock, inject_recall
from session import SessionManager
from tests.test_agentic import _LOOP_CONFIG, MockProvider, _make_registry
from tests.test_orchestrator import _make_daemon, _make_response
from tests.test_small_model import _make_config
from tools import ToolRegistry, ToolSpec

_LIMIT_WORDS = (
    "turn limit",
    "turns remaining",
    "Cost limit",
    "10.00 EUR",
    "Compaction threshold",
    "200,000",
)


class _RecordingProvider(SmokeLocalProvider):
    """The offline provider, recording the system blocks of each request."""

    def __init__(self) -> None:
        super().__init__(
            model="test-model",
            reply_text="done",
            capabilities=ModelCapabilities(supports_tools=False),
        )
        self.systems: list[list[dict[str, str]]] = []

    def format_system(
        self, blocks: list[dict[str, str]], *, cache_scope: CacheScope = "loop"
    ) -> Any:
        self.systems.append([dict(b) for b in blocks])
        return super().format_system(blocks, cache_scope=cache_scope)


@pytest.fixture
def limited_config(tmp_path, tmp_workspace, minimal_toml_data, monkeypatch) -> Config:
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)
    data = minimal_toml_data
    data["agent"]["workspace"] = str(tmp_workspace)
    behavior = data.setdefault("behavior", {})
    behavior["max_turns_per_message"] = 50
    behavior["max_cost_per_message"] = 10.0
    behavior.setdefault("compaction", {})["threshold_tokens"] = 200_000
    data["paths"] = {
        "data_dir": str(tmp_path / "data"),
        "state_dir": str(tmp_path / "state"),
        "log_file": str(tmp_path / "lucyd.log"),
    }
    return Config(data)


class TestThePromptShowsNoLimit:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("talker", ["user", "system"])
    async def test_the_rendered_prompt_names_no_turn_cost_or_compaction_limit(
        self, pool, tmp_workspace, limited_config, talker
    ):
        provider = _RecordingProvider()
        pipeline = MessagePipeline(
            config=limited_config,
            get_provider=lambda _role: provider,
            cost_context_for=lambda _r, _s, _c: CostContext.none(),
            session_mgr=SessionManager(pool),
            context_builder=ContextBuilder(
                workspace=tmp_workspace,
                stable_files=limited_config.context_stable,
                semi_stable_files=limited_config.context_semi_stable,
                self_writes=maintain_state.self_writes_path(limited_config.data_dir),
            ),
            tool_registry=ToolRegistry(),
            skill_loader=None,
            pool=pool,
            memory_interface=None,
            preprocessors=[],
            queue=PriorityMessageQueue(),
        )
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        await pipeline.process_message(
            text="hello", sender="testuser", talker=talker, response_future=future
        )

        assert provider.systems, "the turn made no call"
        rendered = "\n".join(b["text"] for b in provider.systems[0])
        assert "Talker:" in rendered, "the dynamic block was not rendered"
        assert [w for w in _LIMIT_WORDS if w in rendered] == []


class _AlwaysCalls:
    """A provider whose every answer calls the echo tool, with new words each time."""

    model = "test-model"

    def __init__(self) -> None:
        self.requests: list[list[dict[str, Any]]] = []

    def format_tools(
        self, tools: list[dict[str, Any]], withheld: frozenset[str] = frozenset()
    ) -> list[dict[str, Any]]:
        return tools

    def format_messages(
        self, messages: list[dict[str, Any]], **_kwargs: Any
    ) -> list[dict[str, Any]]:
        return messages

    async def complete(
        self,
        system: Any,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        self.requests.append([dict(m) for m in messages])
        n = len(self.requests)
        return LLMResponse(
            text="",
            tool_calls=[
                ToolCall(id=f"call_{n}", name="echo", arguments={"text": str(n)})
            ],
            stop_reason="tool_use",
            usage=Usage(),
        )


def _echo_registry() -> ToolRegistry:
    def echo(text: str = "") -> str:
        return f"echo:{text}"

    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="echo",
            description="echo tool",
            input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
            function=echo,
        ),
        source="test",
    )
    return reg


class TestTheLoopShowsNoCountdown:
    @pytest.mark.asyncio
    async def test_no_request_and_no_row_carries_a_turns_remaining_line(self):
        provider = _AlwaysCalls()
        reg = _echo_registry()
        messages: list[Any] = [{"role": "user", "content": "keep echoing"}]
        response = await run_agentic_loop(
            provider,
            "persona",
            messages,
            reg.get_schemas(),
            reg,
            config=LoopConfig(timeout=60.0, api_retries=0, max_turns=4),
        )

        assert len(provider.requests) == 4
        sent = [str(m) for request in provider.requests for m in request]
        assert [s for s in sent if "turns remaining" in s] == []
        assert [str(m) for m in messages if "turns remaining" in str(m)] == []
        assert response.text.endswith("[Stopped: maximum tool-use turns (4) reached]")


# A figure with a thousands separator or "tokens" beside a number.
_TOKEN_FIGURE = re.compile(r"\d{1,3}(?:,\d{3})+|\d+\s*tokens", re.I)


@pytest.mark.asyncio
async def test_a_turn_past_80_percent_of_the_threshold_gives_the_next_turn_no_cue(
    tmp_path,
):
    daemon, _provider, session = _make_daemon(tmp_path)
    session.last_input_tokens = 140000  # above 80 % of the 150,000 threshold
    session.needs_compaction = MagicMock(return_value=False)

    async def fake_loop(**kwargs):
        return _make_response()

    with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
        for text in ("hello", "and again"):
            await daemon._process_message(
                text=text, sender="user", talker="user", channel="telegram"
            )

    cues = [
        call.kwargs.get("system_cue", "")
        for call in session.add_user_message.call_args_list
    ]
    assert len(cues) == 2
    for cue in cues:
        assert "compaction" not in cue.lower()
        assert not _TOKEN_FIGURE.search(cue), cue


@pytest.mark.asyncio
async def test_a_tool_step_at_any_context_size_appends_no_hint():
    huge = LLMResponse(
        text=None,
        tool_calls=[ToolCall(id="tc-1", name="echo", arguments={"text": "x"})],
        stop_reason="tool_use",
        usage=Usage(input_tokens=900_000, output_tokens=50),
    )
    done = LLMResponse(
        text="Done",
        tool_calls=[],
        stop_reason="end_turn",
        usage=Usage(input_tokens=900_000, output_tokens=5),
    )
    reg = _make_registry()
    messages = [{"role": "user", "content": "go"}]
    await run_agentic_loop(
        provider=MockProvider([huge, done]),
        system=[],
        messages=messages,
        tools=reg.get_schemas(),
        tool_executor=reg,
        config=_LOOP_CONFIG,
    )
    assert [m["role"] for m in messages] == ["user", "agent", "tool_result", "agent"]


def test_no_setting_names_a_context_size_for_tool_use():
    """The key is gone: a hint has nothing to fire on."""
    assert "max_context_for_tools" not in {f.name for f in fields(LoopConfig)}
    assert not hasattr(_make_config(), "max_context_for_tools")


@pytest.mark.parametrize("budget", [0, 40])
def test_recall_names_what_it_loaded_and_no_token_figure(budget):
    """A recall footer like "[Memory loaded: … | 1234/1500 tokens used]" is a budget shown to the model."""
    blocks = [
        RecallBlock(priority=40, section="[Known facts]", entries=["a fact"] * 20),
        RecallBlock(priority=20, section="[Episodes]", entries=["an episode"] * 30),
    ]
    text = inject_recall(blocks, max_tokens=budget)
    assert "[Memory loaded: Known facts" in text
    footer = text[text.index("[Memory loaded:") :]
    assert "token" not in footer and "budget" not in footer, footer
    assert not re.search(r"\d+/\d+", footer), footer
