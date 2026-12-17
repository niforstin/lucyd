"""The token cap on one tool result is its own setting, not a share of the window.

``[tools] max_result_tokens`` bounds every result a model reads; a quarter of
the reading model's declared window still bounds it where that is smaller, so
one result never fills a small window. Declaring a model's real window (Opus
5.5's 1M, where a deployment said 200,000) leaves the cap at 50,000 tokens
instead of moving it to 250,000.

Every case runs through the daemon's own tool setup with the character limit
out of reach, so what cuts a result is the token cap alone.
"""

from unittest.mock import MagicMock

import pytest

from config import Config, ConfigError
from context import _estimate_tokens
from providers import ModelCapabilities
from tools import ToolSpec

_CHAR_LIMIT_OUT_OF_REACH = 100_000_000
_LINE = "the quick brown fox jumps over the lazy dog\n"


def _result_of(
    tmp_path, *, window: int, lines: int, tools: dict[str, object] | None = None
) -> str:
    """What a model with this declared window reads back from one long tool result."""
    from lucyd import LucydDaemon

    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    daemon = LucydDaemon(
        Config(
            {
                "agent": {"name": "Mira", "workspace": str(workspace)},
                "user": {"name": "Alex Doe"},
                "models": {
                    "primary": {"provider": "anthropic", "model": "claude-opus-5-5"}
                },
                "paths": {"data_dir": str(tmp_path / "data")},
                "tools": {
                    "enabled": [],
                    "output_truncation": _CHAR_LIMIT_OUT_OF_REACH,
                    **(tools or {}),
                },
            },
            config_dir=tmp_path,
        )
    )
    provider = MagicMock()
    provider.capabilities = ModelCapabilities(max_context_tokens=window)
    daemon.provider = provider
    daemon.session_mgr = MagicMock()
    daemon._init_tools()
    daemon.tool_registry.register(
        ToolSpec(
            name="dump",
            description="dump",
            input_schema={"type": "object"},
            function=lambda: _LINE * lines,
        ),
        source="test",
    )
    return _result_text(daemon.tool_registry, "dump")


def _result_text(registry: object, name: str) -> str:
    import asyncio

    return str(asyncio.run(registry.execute(name, {}))["text"])  # type: ignore[attr-defined]


def _assert_cut_at(text: str, cap: int) -> None:
    """Cut, and to the cap give or take the truncation marker's few tokens."""
    assert "truncated" in text
    assert cap * 0.98 <= _estimate_tokens(text) <= cap * 1.01


class TestTheCapIsItsOwnSetting:
    def test_a_million_token_window_keeps_the_50000_token_cap(self, tmp_path):
        """The real window of the deployed model moves no result cap: a
        100,000-token result is cut to 50,000 tokens, as it was at 200,000."""
        _assert_cut_at(_result_of(tmp_path, window=1_000_000, lines=10_000), 50_000)

    def test_a_200000_token_window_cuts_where_it_did(self, tmp_path):
        _assert_cut_at(_result_of(tmp_path, window=200_000, lines=10_000), 50_000)

    def test_the_setting_moves_the_cap(self, tmp_path):
        text = _result_of(
            tmp_path,
            window=1_000_000,
            lines=10_000,
            tools={"max_result_tokens": 20_000},
        )
        _assert_cut_at(text, 20_000)

    def test_an_undeclared_window_still_caps_at_the_setting(self, tmp_path):
        """No max_context_tokens turns the window checks off, not the cap on
        one result: that cap no longer comes from the window."""
        _assert_cut_at(_result_of(tmp_path, window=0, lines=10_000), 50_000)

    def test_a_result_under_the_cap_is_whole(self, tmp_path):
        text = _result_of(tmp_path, window=1_000_000, lines=4_000)
        assert text == _LINE * 4_000


class TestASmallWindowIsStillProtected:
    def test_a_32k_window_caps_at_a_quarter_of_it(self, tmp_path):
        _assert_cut_at(_result_of(tmp_path, window=32_768, lines=2_000), 8_192)

    def test_zero_leaves_only_the_quarter_of_the_window(self, tmp_path):
        text = _result_of(
            tmp_path, window=1_000_000, lines=30_000, tools={"max_result_tokens": 0}
        )
        _assert_cut_at(text, 250_000)

    def test_zero_and_no_window_leave_only_the_character_limit(self, tmp_path):
        text = _result_of(
            tmp_path, window=0, lines=10_000, tools={"max_result_tokens": 0}
        )
        assert text == _LINE * 10_000


class TestTheKey:
    def test_its_default_is_50000(self, minimal_toml_data):
        assert Config(minimal_toml_data).max_result_tokens == 50_000

    @pytest.mark.parametrize("value", [-1, 1.5, "50000", True])
    def test_anything_but_an_integer_of_zero_or_more_is_refused(
        self, minimal_toml_data, value
    ):
        minimal_toml_data.setdefault("tools", {})["max_result_tokens"] = value
        with pytest.raises(
            ConfigError, match=r"\[tools\] max_result_tokens must be an integer >= 0"
        ):
            Config(minimal_toml_data)
