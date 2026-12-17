"""Tests for tools/agents.py — sub-agent deny-list enforcement.

Phase 1c: Sub-Agent Deny-List — tools/agents.py
Tests call REAL tool_sessions_spawn, mock run_agentic_loop, verify deny-list.
"""

import datetime as _dt
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import agentic
from config import SUBAGENT_DENY_DEFAULT, Config
from providers import CostContext, ModelCapabilities
from tools import ToolRegistry, ToolSpec
from tools.agents import tool_sessions_spawn

# Canonical deny set — the value config provides when [tools] subagent_deny is absent
_DEFAULT_SUBAGENT_DENY = frozenset(SUBAGENT_DENY_DEFAULT)


@pytest.fixture
def mock_registry():
    """Mock tool registry that returns schemas with known names."""
    reg = MagicMock()
    reg.get_schemas_for_talker.return_value = [
        {"name": "read", "description": "Read a file"},
        {"name": "write", "description": "Write a file"},
        {"name": "exec", "description": "Execute shell"},
        {"name": "sessions_spawn", "description": "Spawn sub-agent"},
        {"name": "load_skill", "description": "Load skill"},
    ]
    return reg


@pytest.fixture
def mock_provider():
    """Mock LLM provider."""
    provider = MagicMock()
    provider.format_system.return_value = [{"type": "text", "text": "test"}]
    provider.format_messages.return_value = [{"role": "user", "content": "test"}]
    provider.format_tools.return_value = []
    return provider


@pytest.fixture
def mock_config():
    """Mock config."""
    cfg = MagicMock()
    cfg.model_config.return_value = {
        "model": "claude-sonnet-4-6",
        "cost_per_mtok": [3.0, 15.0, 0.3],
    }
    cfg.subagent_max_turns = 50
    cfg.subagent_timeout = 600.0
    cfg.loop_guard_repeat_limit = 4
    # A real tzinfo: the preamble renders the clock in it, and a MagicMock is
    # not a tzinfo subclass.
    cfg.user_tz = _dt.timezone.utc
    return cfg


@pytest.fixture(autouse=True)
def setup_agents(mock_registry, mock_provider, mock_config):
    """Configure agents module with mock dependencies."""
    import tools.agents as mod

    # _get_provider belongs in here: tests/test_fix_plan.py configures a
    # routed provider and never restores it, so a module global this fixture
    # did not own leaked in and decided what spawn returned. Alphabetical
    # collection put that file after this one and hid it; any reordering
    # (a renamed file, -p randomly, a shard) made it a real failure.
    original = (
        mod._config,
        mod._provider,
        mod._tool_registry,
        mod._subagent_deny,
        mod._default_max_turns,
        mod._default_timeout,
        mod._get_provider,
    )
    mod._config = mock_config
    mod._provider = mock_provider
    mod._tool_registry = mock_registry
    mod._subagent_deny = set(_DEFAULT_SUBAGENT_DENY)
    mod._default_max_turns = 50
    mod._default_timeout = 600.0
    mod._get_provider = None
    yield
    (
        mod._config,
        mod._provider,
        mod._tool_registry,
        mod._subagent_deny,
        mod._default_max_turns,
        mod._default_timeout,
        mod._get_provider,
    ) = original


def _make_mock_response(text="test response"):
    """Create a mock LLMResponse."""
    resp = MagicMock()
    resp.text = text
    resp.usage = MagicMock()
    resp.usage.input_tokens = 100
    resp.usage.output_tokens = 50
    return resp


# ─── Deny-list enforcement — calls REAL tool_sessions_spawn ──────


class TestDenyListRealFunction:
    """Tests calling REAL tool_sessions_spawn and inspecting
    what tools are passed to run_agentic_loop."""

    @pytest.mark.asyncio
    async def test_default_mode_excludes_denied_tools(self, mock_registry):
        """Default mode (no tools param): denied tools not passed to agentic loop."""
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="test task")

        mock_loop.assert_awaited_once()
        tools_passed = mock_loop.call_args.kwargs.get(
            "tools",
            mock_loop.call_args[0][3] if len(mock_loop.call_args[0]) > 3 else [],
        )
        tool_names = {t["name"] for t in tools_passed}
        # All denied tools must be absent
        for denied in _DEFAULT_SUBAGENT_DENY:
            assert denied not in tool_names, f"{denied} should be denied but was passed"
        # Non-denied tools should be present
        assert "read" in tool_names
        assert "write" in tool_names

    @pytest.mark.asyncio
    async def test_explicit_tools_blocks_exec(self):
        """Explicit tools=['exec', 'read']: exec is NOT in _DEFAULT_SUBAGENT_DENY."""
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="test", tools=["exec", "read"])

        tools_passed = mock_loop.call_args.kwargs.get(
            "tools",
            mock_loop.call_args[0][3] if len(mock_loop.call_args[0]) > 3 else [],
        )
        tool_names = {t["name"] for t in tools_passed}
        # exec is a working tool, not in _DEFAULT_SUBAGENT_DENY — it passes through
        assert "read" in tool_names
        assert "exec" in tool_names
        assert "sessions_spawn" not in tool_names

    @pytest.mark.asyncio
    async def test_explicit_tools_blocks_sessions_spawn(self):
        """Explicitly requesting sessions_spawn starts no helper and says why
        (tests/test_spawn_names_only_tools_it_has.py)."""
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            result = await tool_sessions_spawn(
                prompt="test", tools=["read", "sessions_spawn"]
            )

        mock_loop.assert_not_awaited()
        assert result.startswith("Error:") and "sessions_spawn" in result

    @pytest.mark.asyncio
    async def test_non_denied_tools_pass_through(self):
        """Non-denied tools pass through when explicitly requested."""
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="test", tools=["read", "write"])

        tools_passed = mock_loop.call_args.kwargs.get(
            "tools",
            mock_loop.call_args[0][3] if len(mock_loop.call_args[0]) > 3 else [],
        )
        tool_names = {t["name"] for t in tools_passed}
        assert "read" in tool_names
        assert "write" in tool_names


# ─── Return value tests ─────────────────────────────────────────


class TestSpawnReturnValue:
    """tool_sessions_spawn return text or error."""

    @pytest.mark.asyncio
    async def test_returns_response_text(self):
        mock_loop = AsyncMock(return_value=_make_mock_response("hello world"))
        with patch("agentic.run_agentic_loop", mock_loop):
            result = await tool_sessions_spawn(prompt="test")
        assert result == "hello world"

    @pytest.mark.asyncio
    async def test_returns_no_output_when_empty(self):
        mock_loop = AsyncMock(return_value=_make_mock_response(""))
        with patch("agentic.run_agentic_loop", mock_loop):
            result = await tool_sessions_spawn(prompt="test")
        assert result == "(no output)"

    @pytest.mark.asyncio
    async def test_returns_no_output_when_none(self):
        resp = _make_mock_response()
        resp.text = None
        mock_loop = AsyncMock(return_value=resp)
        with patch("agentic.run_agentic_loop", mock_loop):
            result = await tool_sessions_spawn(prompt="test")
        assert result == "(no output)"

    @pytest.mark.asyncio
    async def test_error_when_not_initialized(self):
        """Agent system not initialized returns error."""
        import tools.agents as mod

        original = mod._config
        mod._config = None
        try:
            result = await tool_sessions_spawn(prompt="test")
            assert "Error" in result
            assert "not initialized" in result
        finally:
            mod._config = original

    @pytest.mark.asyncio
    async def test_error_for_no_provider(self):
        """No provider configured returns error."""
        import tools.agents as mod

        original = mod._provider
        mod._provider = None
        try:
            result = await tool_sessions_spawn(prompt="test")
            assert "Error" in result
            assert "No provider" in result
        finally:
            mod._provider = original


# ─── Deny list contents ─────────────────────────────────────────


class TestDenyListContents:
    """Verify the deny list contains expected entries."""

    def test_sessions_spawn_denied(self):
        assert "sessions_spawn" in _DEFAULT_SUBAGENT_DENY

    def test_load_skill_not_denied(self):
        assert "load_skill" not in _DEFAULT_SUBAGENT_DENY

    @pytest.mark.parametrize(
        "tool",
        [
            "send_message",
            "send_file",
            "remind_user",
            "schedule_self_task",
            "cancel_scheduled",
            "memory_write",
            "memory_forget",
            "record_episode",
        ],
    )
    def test_write_and_outbound_tools_denied(self, tool):
        """Helpers read; the agent that answers to the user is the only writer."""
        assert tool in _DEFAULT_SUBAGENT_DENY

    @pytest.mark.parametrize(
        "tool",
        [
            "read",
            "write",
            "edit",
            "exec",
            "run_script",
            "web_search",
            "web_fetch",
            "memory_search",
            "memory_get",
            "pdf_read",
            "ocr",
            "list_scheduled",
        ],
    )
    def test_working_tools_not_denied(self, tool):
        assert tool not in _DEFAULT_SUBAGENT_DENY


class TestDefaultDenyFromConfig:
    """A config without [tools] subagent_deny keeps a spawned helper read-only."""

    @pytest.mark.asyncio
    async def test_absent_key_withholds_write_and_outbound_tools(
        self,
        minimal_toml_data,
        mock_provider,
    ):
        import tools.agents as mod

        del minimal_toml_data["tools"]["subagent_deny"]
        cfg = Config(minimal_toml_data)
        names = [
            "read",
            "web_search",
            "memory_search",
            "list_scheduled",
            "send_message",
            "send_file",
            "remind_user",
            "schedule_self_task",
            "cancel_scheduled",
            "memory_write",
            "memory_forget",
            "record_episode",
            "sessions_spawn",
        ]
        reg = MagicMock()
        reg.get_schemas_for_talker.return_value = [
            {"name": n, "description": n} for n in names
        ]
        mod.configure(config=cfg, provider=mock_provider, tool_registry=reg)

        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="test")

        tool_names = {t["name"] for t in mock_loop.call_args.kwargs["tools"]}
        assert tool_names == {"read", "web_search", "memory_search", "list_scheduled"}


# ─── Configurable deny list ────────────────────────────────────


class TestConfigurableDenyList:
    """Verify deny-list can be overridden via configure()."""

    def test_configure_with_custom_deny_list(
        self, mock_config, mock_provider, mock_registry
    ):
        """Custom subagent_deny replaces default."""
        import tools.agents as mod

        mock_config.subagent_deny = ["read", "write"]
        mod.configure(
            config=mock_config,
            provider=mock_provider,
            tool_registry=mock_registry,
            session_manager=MagicMock(),
        )
        assert mod._subagent_deny == {"read", "write"}

    def test_configure_with_empty_deny_list(
        self, mock_config, mock_provider, mock_registry
    ):
        """Empty deny list means no tools are denied."""
        import tools.agents as mod

        mock_config.subagent_deny = []
        mod.configure(
            config=mock_config,
            provider=mock_provider,
            tool_registry=mock_registry,
            session_manager=MagicMock(),
        )
        assert mod._subagent_deny == set()

    @pytest.mark.asyncio
    async def test_custom_deny_blocks_read(self, mock_registry):
        """Custom deny-list blocking 'read' actually works at runtime."""
        import tools.agents as mod

        mod._subagent_deny = {"read"}
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="test")
        tools_passed = mock_loop.call_args.kwargs.get("tools", [])
        tool_names = {t["name"] for t in tools_passed}
        assert "read" not in tool_names
        # sessions_spawn should now pass through since it's not in custom deny
        assert "sessions_spawn" in tool_names

    @pytest.mark.asyncio
    async def test_empty_deny_passes_all(self, mock_registry):
        """Empty deny-list passes all tools through."""
        import tools.agents as mod

        mod._subagent_deny = set()
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="test")
        tools_passed = mock_loop.call_args.kwargs.get("tools", [])
        tool_names = {t["name"] for t in tools_passed}
        # All tools from registry should pass through
        all_names = {t["name"] for t in mock_registry.get_schemas_for_talker("")}
        assert tool_names == all_names


# ─── Config-resolved defaults ─────────────────────────────────


class TestConfigDefaults:
    """Sub-agent defaults resolved from config at configure() time."""

    @pytest.mark.asyncio
    async def test_default_max_turns_from_config(self):
        """max_turns=0 resolves to config default (50)."""
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="test")
        call_kwargs = mock_loop.call_args.kwargs
        assert call_kwargs["config"].max_turns == 50

    @pytest.mark.asyncio
    async def test_explicit_max_turns_overrides_default(self):
        """Explicit max_turns overrides config default."""
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="test", max_turns=25)
        call_kwargs = mock_loop.call_args.kwargs
        assert call_kwargs["config"].max_turns == 25

    @pytest.mark.asyncio
    async def test_default_timeout_from_config(self):
        """timeout=0 resolves to config default (600)."""
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="test")
        call_kwargs = mock_loop.call_args.kwargs
        assert call_kwargs["config"].timeout == 600.0

    @pytest.mark.asyncio
    async def test_explicit_timeout_overrides_default(self):
        """Explicit timeout overrides config default."""
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="test", timeout=30.0)
        call_kwargs = mock_loop.call_args.kwargs
        assert call_kwargs["config"].timeout == 30.0

    @pytest.mark.asyncio
    async def test_loop_guard_limit_from_config(self):
        """The sub-agent loop runs under the configured wedge guard, not the
        LoopConfig default of 0 (disabled)."""
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="test")
        assert mock_loop.call_args.kwargs["config"].loop_guard_repeat_limit == 4

    def test_configure_resolves_defaults(
        self, mock_config, mock_provider, mock_registry
    ):
        """configure() resolves sub-agent defaults from config."""
        import tools.agents as mod

        mock_config.subagent_max_turns = 50
        mock_config.subagent_timeout = 600.0
        mod.configure(
            config=mock_config,
            provider=mock_provider,
            tool_registry=mock_registry,
            session_manager=MagicMock(),
        )
        assert mod._default_max_turns == 50
        assert mod._default_timeout == 600.0


# ─── The routed model's capabilities ────────────────────────────


# A typical primary's window, and the per-result token cap
# LucydDaemon._init_tools gives the shared registry ([tools] max_result_tokens
# at its default; a quarter of this window is no lower).
_PRIMARY_WINDOW = 200_000
_PRIMARY_RESULT_CAP = 50_000
_SMALL_WINDOW = 4_000
# ~8,000 tokens of prose: well under the primary's cap and the registry's
# character limit, well over a quarter of the small window.
_LONG_RESULT = "the quick brown fox jumps over the lazy dog\n" * 900


def _routed_provider(caps: ModelCapabilities) -> MagicMock:
    """A provider whose capabilities are declared, like one create_provider built."""
    provider = MagicMock()
    provider.capabilities = caps
    provider.format_system.return_value = [{"type": "text", "text": "formatted"}]
    return provider


def _route_to(provider: MagicMock) -> None:
    import tools.agents as mod

    mod._get_provider = lambda role: provider


def _registry_sized_for_primary(names: list[str]) -> ToolRegistry:
    reg = ToolRegistry(
        truncation_limit=100_000,
        max_result_tokens=_PRIMARY_RESULT_CAP,
        max_context_tokens=_PRIMARY_WINDOW,
    )
    for name in names:
        reg.register(
            ToolSpec(
                name=name,
                description=f"{name} tool",
                input_schema={"type": "object"},
                function=lambda: _LONG_RESULT,
            ),
            source="test",
        )
    return reg


def _preamble(provider: MagicMock) -> str:
    return provider.format_system.call_args.args[0][0]["text"]


class TestRoutedModelCapabilities:
    """A sub-agent runs on the [models.routing] subagent model, so what that
    model declares it can do decides what the sub-agent is given — the same
    way the primary's own capabilities decide it for every turn."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("requested", [None, ["read", "exec"]])
    async def test_model_without_tool_support_is_offered_no_tools(self, requested):
        """Like the primary with supports_tools = false: no tools are sent,
        whatever the spawning call asked for."""
        _route_to(_routed_provider(ModelCapabilities(supports_tools=False)))
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="summarize this text", tools=requested)

        assert mock_loop.call_args.kwargs["tools"] == []

    @pytest.mark.asyncio
    async def test_tool_less_preamble_advertises_no_tool(self, mock_registry):
        """The preamble names no tool it cannot call, and promises no tool-use turns."""
        routed = _routed_provider(ModelCapabilities(supports_tools=False))
        _route_to(routed)
        with patch(
            "agentic.run_agentic_loop", AsyncMock(return_value=_make_mock_response())
        ):
            await tool_sessions_spawn(prompt="summarize this text")

        preamble = _preamble(routed)
        assert "You have no tools: work from the task text alone." in preamble
        for schema in mock_registry.get_schemas_for_talker(""):
            assert f"**{schema['name']}**" not in preamble
            assert f"- {schema['name']}\n" not in preamble
        assert "Denied Tools" not in preamble
        assert "tool-use turns" not in preamble

    @pytest.mark.asyncio
    async def test_tool_results_are_capped_for_the_routed_models_window(self):
        """The shared registry caps a result at [tools] max_result_tokens; a
        sub-agent on a routed model whose window is small enough reads its
        results capped at a quarter of that window, and the primary's cap is
        untouched."""
        import tools.agents as mod

        registry = _registry_sized_for_primary(["read"])
        mod._tool_registry = registry
        _route_to(_routed_provider(ModelCapabilities(max_context_tokens=_SMALL_WINDOW)))
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="read the file")

        executor = mock_loop.call_args.kwargs["tool_executor"]
        through_subagent = (await executor.execute("read", {}))["text"]
        through_primary = (await registry.execute("read", {}))["text"]
        assert "truncated" in through_subagent
        assert len(through_subagent) < len(_LONG_RESULT) // 4
        assert through_primary == _LONG_RESULT

    @pytest.mark.asyncio
    async def test_routed_model_without_a_declared_window_reads_at_the_configured_cap(
        self,
    ):
        """No max_context_tokens on the routed model means what it means on
        the primary: the window checks are off, and the cap on one result,
        [tools] max_result_tokens, still holds — it is not a share of a
        window. The primary's window is not the sub-agent's either."""
        import tools.agents as mod

        registry = ToolRegistry(truncation_limit=100_000, max_result_tokens=1_000)
        registry.register(
            ToolSpec(
                name="read",
                description="read tool",
                input_schema={"type": "object"},
                function=lambda: _LONG_RESULT,
            ),
            source="test",
        )
        mod._tool_registry = registry
        _route_to(_routed_provider(ModelCapabilities()))
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="read the file")

        text = (await mock_loop.call_args.kwargs["tool_executor"].execute("read", {}))[
            "text"
        ]
        assert "truncated" in text
        assert len(text) < len(_LONG_RESULT) // 4

    @pytest.mark.asyncio
    async def test_tool_capable_route_with_primary_window_changes_nothing(
        self, mock_config
    ):
        """A route to the primary (subagent = "primary"): a tool-capable model
        with the primary's window gets the tool list, loop config and result
        cap it got before the route's capabilities were read."""
        import tools.agents as mod

        names = ["read", "write", "exec", "sessions_spawn", "load_skill"]
        registry = _registry_sized_for_primary(names)
        mod._tool_registry = registry
        mock_config.api_retries = 2
        mock_config.api_retry_base_delay = 2.0
        _route_to(
            _routed_provider(
                ModelCapabilities(
                    supports_tools=True, max_context_tokens=_PRIMARY_WINDOW
                )
            )
        )
        mock_loop = AsyncMock(return_value=_make_mock_response())
        with patch("agentic.run_agentic_loop", mock_loop):
            await tool_sessions_spawn(prompt="do the legwork")

        kwargs = mock_loop.call_args.kwargs
        assert kwargs["tools"] == [
            s for s in registry.get_schemas() if s["name"] not in _DEFAULT_SUBAGENT_DENY
        ]
        assert kwargs["config"] == agentic.LoopConfig(
            max_turns=50,
            timeout=600.0,
            api_retries=2,
            api_retry_base_delay=2.0,
            loop_guard_repeat_limit=4,
        )
        assert kwargs["tool_executor"].result_token_cap == _PRIMARY_RESULT_CAP


# ─── The description the spawning agent reads ───────────────────


# One text for every deployment, whatever model its helpers run on: it names
# no model, so a route never changes the spawning agent's cached tool schemas,
# and it says when to hand a question over for thought (deep) and that the
# answer is then the agent's to word.
_DESCRIPTION = (
    "Spawn a sub-agent for delegated work. It is ephemeral — its context is discarded "
    "after the task, so what it reads never enters yours. Delegate by what comes back, "
    "not by size: work whose inputs or outputs are tool text — web searches, reading long "
    "files, comparing options, analysis, running commands, anything that returns pages of "
    "results or code. Set deep for a question that needs careful thought before you answer "
    "it — a hard problem, a plan, a decision with many sides: the sub-agent thinks it "
    "through and hands back its whole answer, which you then say in your own words. Prose "
    "you would say or write yourself (a reply, an email, a note) is not delegation "
    "material. Without deep the sub-agent does the legwork and hands back only a clean "
    "summary. It cannot message the user, schedule jobs or write memory — do those "
    "yourself with what it returns."
)


def _spawn_schema(tmp_path, routing: dict[str, str] | None) -> dict:
    """The sessions_spawn schema the model is sent, through the daemon's own
    tool setup for a config with this [models.routing]."""
    from lucyd import LucydDaemon

    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    models: dict[str, object] = {
        "primary": {"provider": "anthropic", "model": "claude-sonnet-5"},
        "opus": {"provider": "anthropic", "model": "claude-opus-5"},
    }
    if routing is not None:
        models["routing"] = routing
    daemon = LucydDaemon(
        Config(
            {
                "agent": {"name": "Mira", "workspace": str(workspace)},
                "user": {"name": "Alex Doe"},
                "models": models,
                "paths": {"data_dir": str(tmp_path / "data")},
                "tools": {"enabled": ["sessions_spawn"]},
            },
            config_dir=tmp_path,
        )
    )
    daemon.session_mgr = MagicMock()
    daemon._init_tools()
    (schema,) = daemon.tool_registry.get_schemas()
    return schema


class TestSpawnDescription:
    """What the spawning agent is told names no model and says when to hand over."""

    @pytest.mark.parametrize(
        "routing",
        [
            None,
            {"subagent": "primary"},
            {"subagent": "opus"},
            {"mind": "opus"},
            {"subagent": "primary", "subagent_deep": "opus"},
        ],
    )
    def test_one_text_for_every_route(self, tmp_path, routing):
        assert _spawn_schema(tmp_path, routing)["description"] == _DESCRIPTION

    def test_deep_is_a_flag_the_call_may_set(self, tmp_path):
        params = _spawn_schema(tmp_path, None)["input_schema"]["properties"]
        assert params["deep"]["type"] == "boolean"
        assert params["deep"]["default"] is False


# ─── A question handed over for thought ──────────────────────────


class TestDeepHandOver:
    """``deep`` runs the helper on [models.routing] subagent_deep (its side,
    the mind, when unset) and asks it for its whole answer."""

    @staticmethod
    def _routes() -> tuple[list[str], MagicMock]:
        import tools.agents as mod

        asked: list[str] = []
        provider = _routed_provider(ModelCapabilities())

        def get_provider(role: str) -> MagicMock:
            asked.append(role)
            return provider

        mod._get_provider = get_provider
        return asked, provider

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("deep", "role"), [(True, "subagent_deep"), (False, "subagent")]
    )
    async def test_the_route_follows_deep(self, deep, role):
        asked, _ = self._routes()
        with patch(
            "agentic.run_agentic_loop", AsyncMock(return_value=_make_mock_response())
        ):
            await tool_sessions_spawn(prompt="is the plan sound?", deep=deep)
        assert asked == [role]

    @pytest.mark.asyncio
    async def test_the_deep_route_bills_its_own_model(self):
        import tools.agents as mod

        self._routes()
        billed: list[str] = []
        original = mod._cost_context_for

        def cost_context_for(role: str, session: str, call_type: str) -> CostContext:
            billed.append(role)
            return CostContext.none()

        mod._cost_context_for = cost_context_for
        try:
            with patch(
                "agentic.run_agentic_loop",
                AsyncMock(return_value=_make_mock_response()),
            ):
                await tool_sessions_spawn(prompt="is the plan sound?", deep=True)
        finally:
            mod._cost_context_for = original
        assert billed == ["subagent_deep"]

    @pytest.mark.asyncio
    async def test_a_deep_helper_is_asked_for_its_whole_answer(self):
        _, provider = self._routes()
        with patch(
            "agentic.run_agentic_loop", AsyncMock(return_value=_make_mock_response())
        ):
            await tool_sessions_spawn(prompt="is the plan sound?", deep=True)
        preamble = _preamble(provider)
        assert "whole answer" in preamble
        assert "concise" not in preamble

    @pytest.mark.asyncio
    async def test_a_plain_helper_is_asked_for_a_summary(self):
        _, provider = self._routes()
        with patch(
            "agentic.run_agentic_loop", AsyncMock(return_value=_make_mock_response())
        ):
            await tool_sessions_spawn(prompt="find the date")
        assert "concise text summary" in _preamble(provider)

    @pytest.mark.asyncio
    async def test_an_answer_cut_at_the_helpers_output_limit_says_so(self):
        self._routes()
        cut = _make_mock_response("the first half of the answer")
        cut.stop_reason = "max_tokens"
        with patch("agentic.run_agentic_loop", AsyncMock(return_value=cut)):
            result = await tool_sessions_spawn(prompt="is the plan sound?", deep=True)
        assert result.startswith("the first half of the answer")
        assert result.endswith(
            "[The sub-agent's answer was cut at its output limit: it is incomplete.]"
        )

    @pytest.mark.asyncio
    async def test_a_finished_answer_comes_back_as_written(self):
        self._routes()
        done = _make_mock_response("the whole answer")
        done.stop_reason = "end_turn"
        with patch("agentic.run_agentic_loop", AsyncMock(return_value=done)):
            result = await tool_sessions_spawn(prompt="is the plan sound?", deep=True)
        assert result == "the whole answer"


# ─── The sub-agent's clock ───────────────────────────────────────


_INSTANT = _dt.datetime(2026, 1, 15, 12, 0, tzinfo=_dt.timezone.utc)


class _FrozenDatetime:
    """`datetime` with `now()` pinned, so a rendered clock is assertable."""

    @staticmethod
    def now(tz: _dt.tzinfo | None = None) -> _dt.datetime:
        return _INSTANT.astimezone(tz) if tz else _INSTANT


def _tz_config(tmp_path, timezone: str) -> Config:
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    (tmp_path / "data").mkdir(exist_ok=True)
    return Config(
        {
            "agent": {"name": "Mira", "workspace": str(workspace)},
            "user": {"name": "Alex Doe", "timezone": timezone},
            "models": {"primary": {"provider": "anthropic", "model": "m"}},
            "paths": {"data_dir": str(tmp_path / "data")},
        }
    )


def _clock_line(tmp_path, timezone: str | None) -> str:
    import tools.agents as mod

    mod._config = _tz_config(tmp_path, timezone) if timezone else None
    with patch.object(
        mod, "_dt", SimpleNamespace(datetime=_FrozenDatetime, timezone=_dt.timezone)
    ):
        preamble = mod._build_subagent_preamble([], deep=False)
    return next(
        ln for ln in preamble.split("\n") if ln.startswith("Current date/time: ")
    )


class TestSubagentClock:
    """A sub-agent reasoning about "today" or "this evening" reasons about the
    user's day. Everything user-facing renders in [user] timezone; the
    container clock is UTC by deployment decision, so reading it hands a
    sub-agent a wall-clock the user never sees."""

    def test_clock_is_the_users_zone_not_the_containers(self, tmp_path):
        assert (
            _clock_line(tmp_path, "Europe/Berlin")
            == "Current date/time: Thu, 15. Jan 2026 - 13:00 CET"
        )

    def test_clock_follows_the_configured_zone(self, tmp_path):
        assert (
            _clock_line(tmp_path, "Pacific/Auckland")
            == "Current date/time: Fri, 16. Jan 2026 - 01:00 NZDT"
        )

    def test_unconfigured_module_renders_utc_and_says_so(self, tmp_path):
        """No config is the schema's own default zone, labelled: a sub-agent
        reads UTC as UTC rather than a local time that is silently wrong."""
        assert (
            _clock_line(tmp_path, None)
            == "Current date/time: Thu, 15. Jan 2026 - 12:00 UTC"
        )


def test_unknown_zone_name_falls_back_to_utc(tmp_path):
    """An unresolvable [user] timezone renders UTC — labelled, not guessed."""
    assert (
        _clock_line(tmp_path, "Mars/Olympus_Mons")
        == "Current date/time: Thu, 15. Jan 2026 - 12:00 UTC"
    )
