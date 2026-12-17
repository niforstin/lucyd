"""Tests for tools/scripting.py — the run_script tool.

A full subprocess → /api/v1/tool/invoke round-trip needs a live daemon, so it
is left to manual e2e (see the feature spec). Here we verify the offline,
deterministic pieces: the unconfigured guard, and that a run mints a capability,
writes lucyd_tools.py + script.py into a temp dir, and revokes the capability
afterward — with the subprocess stubbed to a no-op.
"""

import asyncio
import re
from pathlib import Path

import pytest

import tools.scripting as scripting
from config import DEFAULT_PRONOUNS
from tool_rpc import CapabilityStore
from tools import ToolRegistry, ToolSpec


class _GuardCfg:
    """What configure()'s ChildWriteGuard.from_config reads off a config."""

    workspace = Path("/nonexistent/workspace")
    data_dir = Path("/nonexistent/data")
    user_display_name = "the user"
    user_pronouns = DEFAULT_PRONOUNS
    context_watched_paths: list[str] = []


def _registry_with(*names: str) -> ToolRegistry:
    """A ToolRegistry exposing the named read-only tools (echo bodies)."""
    registry = ToolRegistry()
    for name in names:

        async def _fn(_n: str = name, **_: object) -> str:
            return f"{_n} ran"

        registry.register(
            ToolSpec(
                name=name,
                description=f"{name} description",
                input_schema={
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"],
                },
                function=_fn,
            ),
            source="test",
        )
    return registry


@pytest.fixture(autouse=True)
def _reset_module_state():
    """Snapshot and restore tools.scripting module globals around each test."""
    saved = (
        scripting._store,
        scripting._registry,
        scripting._port,
        scripting._timeout,
        scripting._allowed,
    )
    saved_tools = list(scripting.TOOLS)
    yield
    (
        scripting._store,
        scripting._registry,
        scripting._port,
        scripting._timeout,
        scripting._allowed,
    ) = saved
    # configure() rewrites the description in place — hand the next test the original.
    scripting.TOOLS[:] = saved_tools


class TestUnconfigured:
    @pytest.mark.asyncio
    async def test_returns_error_when_store_unset(self):
        scripting._store = None
        scripting._registry = _registry_with("read")
        out = await scripting.tool_run_script("print('hi')")
        assert out.startswith("Error:")

    @pytest.mark.asyncio
    async def test_returns_error_when_registry_unset(self):
        scripting._store = CapabilityStore()
        scripting._registry = None
        out = await scripting.tool_run_script("print('hi')")
        assert out.startswith("Error:")


class TestConfigure:
    def test_configure_pulls_from_config(self):
        class _Cfg(_GuardCfg):
            http_port = 9100
            scripting_timeout = 45
            scripting_allowed_tools = ["read", "web_search"]

        scripting.configure(config=_Cfg())  # type: ignore[arg-type]
        assert scripting._port == 9100
        assert scripting._timeout == 45
        assert scripting._allowed == ("read", "web_search")

    def test_configure_empty_allowed_stays_empty(self):
        # Empty config means "no narrowing" — _allowed stays empty and the
        # resolver falls back to the full safe cap at run time (not here).
        class _Cfg(_GuardCfg):
            http_port = 8100
            scripting_timeout = 120
            scripting_allowed_tools: list[str] = []

        scripting.configure(config=_Cfg())  # type: ignore[arg-type]
        assert scripting._allowed == ()


class TestRunMintsAndRevokes:
    @pytest.mark.asyncio
    async def test_capability_carries_the_minting_turn(self, monkeypatch):
        """The grant names the turn that ran the script, so the tools it calls
        over ``/api/v1/tool/invoke`` meter to that session (without it, the
        ``web_search`` rows of a maintenance pass's sub-agent carry none)."""
        from tools import set_dispatching_session, set_dispatching_talker

        store = CapabilityStore()
        scripting._store = store
        scripting._registry = _registry_with("read", "web_search")
        scripting._port = 8100
        scripting._timeout = 5
        scripting._allowed = ("read", "web_search")
        seen: dict[str, str] = {}

        class _FakeProc:
            returncode = 0

            async def communicate(self):
                return (b"", b"")

        async def _fake_exec(*args, **kwargs):
            cap = next(iter(store._caps.values()))
            seen["session"], seen["talker"] = cap.session_id, cap.talker
            return _FakeProc()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

        async def _turn() -> None:
            set_dispatching_session("sess-x")
            set_dispatching_talker("system")
            await scripting.tool_run_script("print(1)")

        await asyncio.create_task(_turn())
        assert seen == {"session": "sess-x", "talker": "system"}

    @pytest.mark.asyncio
    async def test_capability_revoked_and_stub_written(self, monkeypatch):
        store = CapabilityStore()
        scripting._store = store
        scripting._registry = _registry_with("read", "web_search")
        scripting._port = 8100
        scripting._timeout = 5
        scripting._allowed = ("read", "web_search")

        seen: dict[str, object] = {}

        class _FakeProc:
            returncode = 0

            async def communicate(self):
                return (b"script stdout", b"")

        async def _fake_exec(*args, **kwargs):
            cwd = Path(kwargs["cwd"])
            seen["cwd"] = str(cwd)
            seen["stub_exists"] = (cwd / "lucyd_tools.py").exists()
            seen["script_exists"] = (cwd / "script.py").exists()
            seen["stub_src"] = (cwd / "lucyd_tools.py").read_text()
            # Exactly one capability is live at run time.
            seen["live_caps"] = len(store._caps)
            return _FakeProc()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

        out = await scripting.tool_run_script(
            "from lucyd_tools import read\nprint(read(q='x'))"
        )

        # Output assembly mirrors tool_exec: stdout passes through.
        assert "script stdout" in out
        # The stub and script were materialized in the temp dir.
        assert seen["stub_exists"] is True
        assert seen["script_exists"] is True
        # The stub only exposes the allowed tools the registry actually has.
        assert "def read(" in seen["stub_src"]
        assert "def web_search(" in seen["stub_src"]
        # A single capability existed during the run.
        assert seen["live_caps"] == 1
        # ...and it is revoked afterward — the store is empty again.
        assert len(store._caps) == 0

    @pytest.mark.asyncio
    async def test_nonzero_exit_appends_exit_code(self, monkeypatch):
        store = CapabilityStore()
        scripting._store = store
        scripting._registry = _registry_with("read")
        scripting._timeout = 5
        scripting._allowed = ("read",)

        class _FakeProc:
            returncode = 2

            async def communicate(self):
                return (b"partial", b"boom")

        async def _fake_exec(*args, **kwargs):
            return _FakeProc()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

        out = await scripting.tool_run_script("raise SystemExit(2)")
        assert "STDERR:" in out
        assert "boom" in out
        assert "[exit code: 2]" in out
        # Capability still revoked on the non-zero path.
        assert len(store._caps) == 0

    @pytest.mark.asyncio
    async def test_allowed_filtered_to_registry_tools(self, monkeypatch):
        """allowed list entries absent from the registry are not exposed."""
        store = CapabilityStore()
        scripting._store = store
        scripting._registry = _registry_with("read")  # only "read" exists
        scripting._timeout = 5
        scripting._allowed = ("read", "web_search", "memory_get")

        captured: dict[str, str] = {}

        class _FakeProc:
            returncode = 0

            async def communicate(self):
                return (b"ok", b"")

        async def _fake_exec(*args, **kwargs):
            cwd = Path(kwargs["cwd"])
            captured["stub_src"] = (cwd / "lucyd_tools.py").read_text()
            return _FakeProc()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

        await scripting.tool_run_script("print('x')")
        assert "def read(" in captured["stub_src"]
        assert "def web_search(" not in captured["stub_src"]
        assert "def memory_get(" not in captured["stub_src"]


_LISTED_TOOLS = re.compile(r"as functions \(([^)]*)\)")


def _described_tools() -> set[str]:
    """The tool names run_script's own description says a script may call."""
    spec = next(t for t in scripting.TOOLS if t.name == "run_script")
    match = _LISTED_TOOLS.search(spec.description)
    assert match, "the description no longer lists the callable tools"
    return {name.strip() for name in match.group(1).split(",") if name.strip()}


class TestToolSpec:
    def test_run_script_is_registered_in_tools(self):
        names = [t.name for t in scripting.TOOLS]
        assert "run_script" in names

    def test_output_texts_name_every_part_the_result_can_carry(self):
        """The result is not stdout alone, and the three texts must say so.

        _assemble_output appends a STDERR: block and an exit-code line, so a
        text promising stdout only teaches the model to ignore a script's
        error output and its failure.
        """
        assembled = scripting._assemble_output(b"out\n", b"boom\n", 3)
        assert "STDERR:" in assembled and "[exit code: 3]" in assembled
        spec = next(t for t in scripting.TOOLS if t.name == "run_script")
        texts = {
            "tool description": spec.description,
            "tool_run_script docstring": scripting.tool_run_script.__doc__ or "",
            "module docstring": scripting.__doc__ or "",
        }
        for where, text in texts.items():
            assert "stderr" in text.lower(), f"{where} does not name stderr"
            assert "exit code" in text.lower(), f"{where} does not name the exit code"

    def test_description_names_exactly_the_tools_config_allows(self):
        """The listed tools track [tools.scripting] allowed_tools, narrowed by the cap.

        A description listing the whole cap under a narrowed allow-list sends
        the model importing a function the stub module does not define.
        """

        class _Cfg(_GuardCfg):
            http_port = 8100
            scripting_timeout = 120
            scripting_allowed_tools = ["memory_search", "read", "exec"]

        scripting.configure(config=_Cfg())  # type: ignore[arg-type]
        assert _described_tools() == {"memory_search", "read"}
        first = next(t for t in scripting.TOOLS if t.name == "run_script").description
        scripting.configure(config=_Cfg())  # type: ignore[arg-type]
        second = next(t for t in scripting.TOOLS if t.name == "run_script").description
        assert first == second, "a second configure() changed the description"

        _Cfg.scripting_allowed_tools = []
        scripting.configure(config=_Cfg())  # type: ignore[arg-type]
        assert _described_tools() == set(scripting._SCRIPT_SAFE_TOOLS)

    def test_safe_cap_is_read_only(self):
        # The hard cap must never include mutating/recursing tools.
        forbidden = {
            "exec",
            "write",
            "edit",
            "send_message",
            "memory_write",
            "remind_user",
            "run_script",
        }
        assert not (scripting._SCRIPT_SAFE_TOOLS & forbidden)


class TestResolveAllowed:
    def _reg(self, *names):
        from tools import ToolRegistry, ToolSpec

        reg = ToolRegistry()
        for n in names:
            reg.register(
                ToolSpec(
                    name=n,
                    description=n,
                    input_schema={"type": "object"},
                    function=lambda: "x",
                ),
                source="test",
            )
        return reg

    def test_config_cannot_widen_to_mutating_or_recursing_tools(self, monkeypatch):
        import tools.scripting as scr

        monkeypatch.setattr(scr, "_allowed", ("exec", "run_script", "write", "read"))
        reg = self._reg("read", "exec", "run_script", "write", "memory_search")
        allowed = scr._resolve_allowed(reg)
        assert allowed == frozenset({"read"})  # everything outside the cap is dropped

    def test_empty_config_uses_full_safe_cap_intersected_with_registry(
        self, monkeypatch
    ):
        import tools.scripting as scr

        monkeypatch.setattr(scr, "_allowed", ())
        reg = self._reg(
            "read", "web_search", "exec"
        )  # exec registered but not script-safe
        allowed = scr._resolve_allowed(reg)
        assert allowed == frozenset({"read", "web_search"})

    def test_config_narrows_within_cap(self, monkeypatch):
        import tools.scripting as scr

        monkeypatch.setattr(scr, "_allowed", ("read",))
        reg = self._reg("read", "web_search", "memory_get")
        allowed = scr._resolve_allowed(reg)
        assert allowed == frozenset({"read"})
