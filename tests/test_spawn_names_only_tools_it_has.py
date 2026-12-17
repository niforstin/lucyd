"""A sessions_spawn naming a tool the helper cannot have answers an error and starts nothing.

A spawn may pass ``"tools": ["web_fetch", "code_execution", "read"]`` where
``code_execution`` is no tool of the agent's (the name reaches it only in the
server tool's replayed blocks). Dropped without a word, it would leave
``web_search`` (not named) listed to the helpers as denied, and they would
spend their calls fetching search-engine pages that block them.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import tools.agents as mod
from config import SUBAGENT_DENY_DEFAULT
from tools.agents import tool_sessions_spawn


@pytest.fixture(autouse=True)
def _agents() -> Any:
    registry = MagicMock()
    registry.get_schemas_for_talker.return_value = [
        {"name": n, "description": n}
        for n in ("read", "web_fetch", "web_search", "memory_search", "sessions_spawn")
    ]
    provider = MagicMock()
    provider.format_system.return_value = [{"type": "text", "text": "x"}]
    config = MagicMock()
    config.user_tz = _dt.timezone.utc
    saved = (
        mod._config,
        mod._provider,
        mod._tool_registry,
        mod._subagent_deny,
        mod._get_provider,
    )
    mod._config, mod._provider, mod._tool_registry = config, provider, registry
    mod._subagent_deny = set(SUBAGENT_DENY_DEFAULT)
    mod._get_provider = None
    yield
    (
        mod._config,
        mod._provider,
        mod._tool_registry,
        mod._subagent_deny,
        mod._get_provider,
    ) = saved


def _response() -> MagicMock:
    resp = MagicMock()
    resp.text = "done"
    return resp


@pytest.mark.asyncio
async def test_an_unknown_tool_name_answers_an_error_and_starts_no_helper() -> None:
    loop = AsyncMock(return_value=_response())
    with patch("agentic.run_agentic_loop", loop):
        result = await tool_sessions_spawn(
            prompt="research", tools=["web_fetch", "code_execution", "read"]
        )

    loop.assert_not_awaited()
    assert result.startswith("Error:")
    assert "code_execution" in result
    assert "web_search" in result, "it names the tools a helper can have"
    assert "sessions_spawn" not in result.split("can have")[-1]


@pytest.mark.asyncio
async def test_a_denied_tool_name_answers_an_error_and_starts_no_helper() -> None:
    loop = AsyncMock(return_value=_response())
    with patch("agentic.run_agentic_loop", loop):
        result = await tool_sessions_spawn(
            prompt="research", tools=["read", "sessions_spawn"]
        )

    loop.assert_not_awaited()
    assert result.startswith("Error:")
    assert "sessions_spawn" in result


@pytest.mark.asyncio
async def test_known_names_start_the_helper_with_exactly_those_tools() -> None:
    loop = AsyncMock(return_value=_response())
    with patch("agentic.run_agentic_loop", loop):
        result = await tool_sessions_spawn(
            prompt="research", tools=["read", "web_search"]
        )

    assert result == "done"
    assert {t["name"] for t in loop.call_args.kwargs["tools"]} == {"read", "web_search"}
