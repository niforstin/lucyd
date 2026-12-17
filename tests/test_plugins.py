"""Tests for tool registration in _init_tools — plugins, then built-ins.

Verifies: discovery, filtering by enabled, configure() injection,
bad plugin resilience, no TOOLS list, no plugins dir, one registration
per tool or preprocessor name, unconfigured plugins registering nothing
but a critical preprocessor whose name no configured plugin serves (the
shipped STT plugins then answer a voice note with their fallback text),
the health record naming what each plugin actually registered, and a
plugin whose TOML holds a value of the wrong type registering no tool;
and on the built-in path, that every enabled name a module provides
registers, an enabled name nothing provides is reported, and the tools
backed by the database register with their memory backend.
"""

import logging
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import metrics
import plugins as plugins_mod
from attachments import Attachment
from lucyd import LucydDaemon
from pipeline import _VOICE_INBOUND_RE, MessagePipeline
from tools import filesystem


def _make_config(tmp_path, enabled=None, plugins_dir="plugins.d"):
    """Build a complete Config for plugin testing."""
    from config import Config

    base = {
        "agent": {
            "name": "TestAgent",
            "workspace": str(tmp_path / "workspace"),
            "context": {"stable": ["SOUL.md"], "semi_stable": []},
            "skills": {"dir": "skills", "always_on": []},
        },
        "user": {"name": "testuser"},
        "http": {
            "enabled": False,
            "host": "127.0.0.1",
            "port": 8100,
            "token_env": "",
            "download_dir": "/tmp/lucyd-http",
            "max_body_bytes": 10485760,
            "max_attachment_bytes": 52428800,
            "rate_limit": 30,
            "rate_window": 60,
            "status_rate_limit": 60,
            "rate_limit_cleanup_threshold": 1000,
        },
        "models": {
            "primary": {
                "provider": "anthropic",
                "model": "test-model",
                "max_tokens": 1024,
                "cost_per_mtok": [1.0, 5.0, 0.1],
            },
        },
        "memory": {
            "db": "",
            "embedding_timeout": 15,
            "consolidation": {"enabled": False},
            "recall": {
                "max_facts_in_context": 20,
                "max_dynamic_tokens": 1500,
                "max_episodes": 3,
                "archive_messages": 20,
                "personality": {
                    "priority_vector": 35,
                    "priority_episodes": 25,
                    "priority_facts": 15,
                    "fact_format": "natural",
                    "show_emotional_tone": True,
                    "episode_section_header": "Recent conversations",
                },
            },
            "indexer": {
                "include_patterns": ["memory/*.md"],
                "exclude_dirs": [],
                "chunk_size_chars": 1600,
                "chunk_overlap_chars": 320,
                "embed_batch_limit": 100,
            },
        },
        "tools": {
            "enabled": enabled or ["read", "write"],
            "plugins_dir": plugins_dir,
            "output_truncation": 30000,
            "subagent_deny": [],
            "subagent_max_turns": 0,
            "subagent_timeout": 0,
            "exec_timeout": 120,
            "exec_max_timeout": 600,
            "filesystem": {"allowed_paths": ["/tmp/"], "default_read_limit": 2000},
            "web_search": {"provider": "", "api_key_env": "", "timeout": 15},
            "web_fetch": {"timeout": 15},
        },
        "documents": {
            "enabled": True,
            "max_chars": 30000,
            "max_file_bytes": 10485760,
            "text_extensions": [".txt", ".md"],
        },
        "logging": {"suppress": []},
        "vision": {
            "max_image_bytes": 5242880,
            "max_dimension": 1568,
            "jpeg_quality_steps": [85, 60, 40],
        },
        "behavior": {
            "silent_tokens": ["NO_REPLY"],
            "typing_indicators": True,
            "error_message": "error",
            "api_retries": 2,
            "api_retry_base_delay": 2.0,
            "agent_timeout_seconds": 600,
            "max_turns_per_message": 50,
            "max_cost_per_message": 0.0,
            "compaction": {
                "threshold_tokens": 150000,
                "max_tokens": 2048,
                "prompt": "Summarize for {agent_name}.",
                "keep_recent_pct": 0.33,
                "keep_recent_pct_min": 0.05,
                "keep_recent_pct_max": 0.9,
                "diary_prompt": "Write a log for {date}.",
            },
        },
        "paths": {
            "state_dir": str(tmp_path / "state"),
            "log_file": str(tmp_path / "lucyd.log"),
        },
    }

    (tmp_path / "workspace").mkdir(exist_ok=True)
    (tmp_path / "workspace" / "SOUL.md").write_text("# Test Soul")
    (tmp_path / "state").mkdir(exist_ok=True)
    (tmp_path / "sessions").mkdir(exist_ok=True)

    return Config(base, config_dir=tmp_path)


def _make_daemon(tmp_path, enabled=None, plugins_dir="plugins.d"):
    """Build a daemon with mocked deps for plugin testing."""
    config = _make_config(tmp_path, enabled=enabled, plugins_dir=plugins_dir)
    daemon = LucydDaemon(config)
    daemon.session_mgr = MagicMock()
    provider = MagicMock()
    provider.capabilities.max_context_tokens = 0
    daemon.provider = provider
    return daemon


def _write_plugin(plugins_dir, filename, content):
    """Write a plugin file to the plugins directory."""
    plugins_dir.mkdir(parents=True, exist_ok=True)
    (plugins_dir / filename).write_text(content)


SIMPLE_PLUGIN = """\
from tools import ToolSpec

def my_tool(text: str = "") -> str:
    return f"plugin:{text}"

TOOLS = [
    ToolSpec(
        name="my_tool",
        description="A simple plugin tool",
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
        },
        function=my_tool,
    ),
]
"""

CONFIGURABLE_PLUGIN = """\
from tools import ToolSpec

_config_val = None

def configure(config):
    global _config_val
    _config_val = config

def cfg_tool() -> str:
    return str(_config_val)

TOOLS = [
    ToolSpec(
        name="cfg_tool",
        description="Tool that uses configure()",
        input_schema={"type": "object", "properties": {}},
        function=cfg_tool,
    ),
]
"""

MULTI_DEP_PLUGIN = """\
from tools import ToolSpec

_received = {}

def configure(config, provider, session_mgr):
    global _received
    _received = {"config": config, "provider": provider, "session_mgr": session_mgr}

def multi_tool() -> str:
    return str(list(_received.keys()))

TOOLS = [
    ToolSpec(
        name="multi_tool",
        description="Tool with multi-dep configure",
        input_schema={"type": "object", "properties": {}},
        function=multi_tool,
    ),
]
"""

BAD_PLUGIN = """\
raise RuntimeError("Plugin load failure")
"""

NO_TOOLS_PLUGIN = """\
# A Python file without TOOLS list
def helper():
    pass
"""

TWO_TOOLS_PLUGIN = """\
from tools import ToolSpec

def tool_a() -> str:
    return "a"

def tool_b() -> str:
    return "b"

TOOLS = [
    ToolSpec(
        name="tool_a",
        description="Tool A",
        input_schema={"type": "object", "properties": {}},
        function=tool_a,
    ),
    ToolSpec(
        name="tool_b",
        description="Tool B",
        input_schema={"type": "object", "properties": {}},
        function=tool_b,
    ),
]
"""


class TestPluginDiscovery:
    """Plugin files are found and loaded from plugins.d/."""

    def test_loads_simple_plugin(self, tmp_path):
        """Plugin with TOOLS list gets registered."""
        _write_plugin(tmp_path / "plugins.d", "simple.py", SIMPLE_PLUGIN)
        daemon = _make_daemon(tmp_path, enabled=["my_tool"])
        daemon._init_tools()
        assert "my_tool" in daemon.tool_registry.tool_names

    def test_no_plugins_dir_is_silent(self, tmp_path):
        """Missing plugins.d/ directory doesn't raise."""
        daemon = _make_daemon(tmp_path, enabled=["nonexistent_plugin_tool"])
        daemon._init_tools()  # Should not raise
        assert daemon.tool_registry.tool_names == []

    def test_custom_plugins_dir(self, tmp_path):
        """Custom plugins_dir path works."""
        _write_plugin(tmp_path / "my_plugins", "simple.py", SIMPLE_PLUGIN)
        daemon = _make_daemon(tmp_path, enabled=["my_tool"], plugins_dir="my_plugins")
        daemon._init_tools()
        assert "my_tool" in daemon.tool_registry.tool_names


class TestPluginFiltering:
    """Only enabled tools from plugins are registered."""

    def test_only_enabled_tools_registered(self, tmp_path):
        """Plugin tools not in enabled list are skipped."""
        _write_plugin(tmp_path / "plugins.d", "two.py", TWO_TOOLS_PLUGIN)
        daemon = _make_daemon(tmp_path, enabled=["tool_a"])
        daemon._init_tools()
        assert "tool_a" in daemon.tool_registry.tool_names
        assert "tool_b" not in daemon.tool_registry.tool_names

    def test_no_enabled_tools_skips_all(self, tmp_path):
        """Plugin with no matching enabled tools registers nothing."""
        _write_plugin(tmp_path / "plugins.d", "simple.py", SIMPLE_PLUGIN)
        daemon = _make_daemon(tmp_path, enabled=["read", "write"])
        daemon._init_tools()
        assert "my_tool" not in daemon.tool_registry.tool_names


class TestPluginConfigure:
    """configure() function is called with requested deps."""

    def test_configure_receives_config(self, tmp_path):
        """configure(config) gets the Config object."""
        _write_plugin(tmp_path / "plugins.d", "cfg.py", CONFIGURABLE_PLUGIN)
        daemon = _make_daemon(tmp_path, enabled=["cfg_tool"])
        daemon._init_tools()
        assert "cfg_tool" in daemon.tool_registry.tool_names

    def test_configure_receives_multiple_deps(self, tmp_path):
        """configure(config, channel, session_mgr) gets all requested deps."""
        _write_plugin(tmp_path / "plugins.d", "multi.py", MULTI_DEP_PLUGIN)
        daemon = _make_daemon(tmp_path, enabled=["multi_tool"])
        daemon._init_tools()
        assert "multi_tool" in daemon.tool_registry.tool_names


class TestPluginResilience:
    """Bad plugins don't block other plugins."""

    def test_bad_plugin_doesnt_block_others(self, tmp_path):
        """A plugin that raises during import doesn't prevent other plugins."""
        plugins_dir = tmp_path / "plugins.d"
        _write_plugin(plugins_dir, "aaa_bad.py", BAD_PLUGIN)
        _write_plugin(plugins_dir, "zzz_good.py", SIMPLE_PLUGIN)
        daemon = _make_daemon(tmp_path, enabled=["my_tool"])
        daemon._init_tools()
        assert "my_tool" in daemon.tool_registry.tool_names

    def test_no_tools_list_skipped(self, tmp_path):
        """Plugin without TOOLS list is silently skipped."""
        _write_plugin(tmp_path / "plugins.d", "no_tools.py", NO_TOOLS_PLUGIN)
        daemon = _make_daemon(tmp_path, enabled=["nonexistent_plugin_tool"])
        daemon._init_tools()  # Should not raise
        assert daemon.tool_registry.tool_names == []


def _tts_plugin(stem, *, configured):
    """Plugin exporting tool ``tts`` that declares its own configured state."""
    mark = "mark_configured" if configured else "mark_unconfigured"
    return f'''\
from plugins import {mark}
from tools import ToolSpec

def configure():
    {mark}("{stem}")

def tts() -> str:
    return "{stem}"

TOOLS = [
    ToolSpec(
        name="tts",
        description="{stem} tts",
        input_schema={{"type": "object", "properties": {{}}}},
        function=tts,
    ),
]
'''


def _stt_plugin(stem, *, configured, critical=False, name="stt"):
    """Plugin exporting one preprocessor (``stt`` unless *name* says otherwise)
    that declares its own configured state."""
    mark = "mark_configured" if configured else "mark_unconfigured"
    return f'''\
from plugins import PreprocessorSpec, {mark}

def configure():
    {mark}("{stem}")

async def preprocess(text, attachments, config):
    return text + " [{stem}]", []

PREPROCESSORS = [
    PreprocessorSpec(
        name="{name}", fn=preprocess, critical={critical},
        fallback_text="[{stem} unavailable]",
    ),
]
'''


def _mixed_unconfigured_plugin(stem):
    """Unconfigured plugin exporting tool ``tts``, a non-critical preprocessor
    ``ocr`` and a critical preprocessor ``stt``."""
    return f'''\
from plugins import PreprocessorSpec, mark_unconfigured
from tools import ToolSpec

def configure():
    mark_unconfigured("{stem}")

def tts() -> str:
    return "{stem}"

async def preprocess(text, attachments, config):
    return text, attachments

TOOLS = [
    ToolSpec(
        name="tts",
        description="{stem} tts",
        input_schema={{"type": "object", "properties": {{}}}},
        function=tts,
    ),
]

PREPROCESSORS = [
    PreprocessorSpec(name="ocr", fn=preprocess),
    PreprocessorSpec(
        name="stt", fn=preprocess, critical=True,
        fallback_text="[{stem} unavailable]",
    ),
]
'''


def _read_shadow_plugin(stem):
    """Configured plugin exporting a tool named like the built-in ``read``."""
    return f'''\
from plugins import mark_configured
from tools import ToolSpec

def configure():
    mark_configured("{stem}")

def read() -> str:
    return "{stem}"

TOOLS = [
    ToolSpec(
        name="read",
        description="{stem} read",
        input_schema={{"type": "object", "properties": {{}}}},
        function=read,
    ),
]
'''


def _descriptions(daemon):
    return dict(daemon.tool_registry.get_brief_descriptions())


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


class TestOneRegistrationPerName:
    """A name is registered once, first wins, and a refusal is never silent;
    a plugin that declared itself unconfigured registers nothing."""

    @pytest.fixture(autouse=True)
    def _isolated_plugin_state(self, monkeypatch):
        monkeypatch.setattr(plugins_mod, "_plugin_state", {})

    def test_unconfigured_later_plugin_does_not_replace_configured_tool(
        self, tmp_path, caplog
    ):
        plugins_dir = tmp_path / "plugins.d"
        _write_plugin(
            plugins_dir, "aaa_tts.py", _tts_plugin("aaa_tts", configured=True)
        )
        _write_plugin(
            plugins_dir, "zzz_tts.py", _tts_plugin("zzz_tts", configured=False)
        )
        daemon = _make_daemon(tmp_path, enabled=["tts"])
        with caplog.at_level(logging.INFO):
            daemon._init_tools()
        assert _descriptions(daemon)["tts"] == "aaa_tts tts"
        assert _warnings(caplog) == []
        unconfigured = [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.INFO and "zzz_tts.py" in r.getMessage()
        ]
        assert len(unconfigured) == 1
        assert "not configured" in unconfigured[0]

    def test_unconfigured_earlier_plugin_leaves_the_name_to_the_configured_one(
        self, tmp_path, caplog
    ):
        plugins_dir = tmp_path / "plugins.d"
        _write_plugin(
            plugins_dir, "aaa_tts.py", _tts_plugin("aaa_tts", configured=False)
        )
        _write_plugin(
            plugins_dir, "zzz_tts.py", _tts_plugin("zzz_tts", configured=True)
        )
        daemon = _make_daemon(tmp_path, enabled=["tts"])
        with caplog.at_level(logging.INFO):
            daemon._init_tools()
        assert _descriptions(daemon)["tts"] == "zzz_tts tts"
        assert _warnings(caplog) == []

    def test_two_configured_plugins_first_file_keeps_the_name_with_one_warning(
        self, tmp_path, caplog
    ):
        plugins_dir = tmp_path / "plugins.d"
        _write_plugin(
            plugins_dir, "aaa_tts.py", _tts_plugin("aaa_tts", configured=True)
        )
        _write_plugin(
            plugins_dir, "zzz_tts.py", _tts_plugin("zzz_tts", configured=True)
        )
        daemon = _make_daemon(tmp_path, enabled=["tts"])
        with caplog.at_level(logging.INFO):
            daemon._init_tools()
        assert _descriptions(daemon)["tts"] == "aaa_tts tts"
        warnings = _warnings(caplog)
        assert len(warnings) == 1
        assert "tts" in warnings[0]
        assert "aaa_tts.py" in warnings[0]
        assert "zzz_tts.py" in warnings[0]

    def test_plugin_tool_named_like_a_builtin_is_refused_with_a_warning(
        self, tmp_path, caplog
    ):
        _write_plugin(
            tmp_path / "plugins.d", "shadow.py", _read_shadow_plugin("shadow")
        )
        daemon = _make_daemon(tmp_path, enabled=["read"])
        with caplog.at_level(logging.INFO):
            daemon._init_tools()
        builtin_read = next(t for t in filesystem.TOOLS if t.name == "read")
        assert _descriptions(daemon)["read"] == builtin_read.description
        warnings = _warnings(caplog)
        assert len(warnings) == 1
        assert "read" in warnings[0]
        assert "shadow.py" in warnings[0]
        assert "tools.filesystem" in warnings[0]

    def test_two_configured_preprocessors_of_one_name_register_once_with_a_warning(
        self, tmp_path, caplog
    ):
        plugins_dir = tmp_path / "plugins.d"
        _write_plugin(
            plugins_dir, "aaa_stt.py", _stt_plugin("aaa_stt", configured=True)
        )
        _write_plugin(
            plugins_dir, "zzz_stt.py", _stt_plugin("zzz_stt", configured=True)
        )
        daemon = _make_daemon(tmp_path)
        with caplog.at_level(logging.INFO):
            daemon._init_tools()
        assert [pp.name for pp in daemon._preprocessors] == ["stt"]
        assert daemon._preprocessors[0].fn.__module__ == "lucyd_plugin_aaa_stt"
        warnings = _warnings(caplog)
        assert len(warnings) == 1
        assert "stt" in warnings[0]
        assert "aaa_stt.py" in warnings[0]
        assert "zzz_stt.py" in warnings[0]

    def test_unconfigured_plugin_registers_no_non_critical_preprocessor(
        self, tmp_path, caplog
    ):
        _write_plugin(
            tmp_path / "plugins.d",
            "aaa_stt.py",
            _stt_plugin("aaa_stt", configured=False),
        )
        daemon = _make_daemon(tmp_path)
        with caplog.at_level(logging.INFO):
            daemon._init_tools()
        assert daemon._preprocessors == []
        assert _warnings(caplog) == []

    def test_plugin_that_declares_no_state_still_registers_with_a_contract_warning(
        self, tmp_path, caplog
    ):
        _write_plugin(tmp_path / "plugins.d", "simple.py", SIMPLE_PLUGIN)
        daemon = _make_daemon(tmp_path, enabled=["my_tool"])
        with caplog.at_level(logging.INFO):
            daemon._init_tools()
        assert "my_tool" in daemon.tool_registry.tool_names
        warnings = _warnings(caplog)
        assert len(warnings) == 1
        assert "simple did not declare configured state" in warnings[0]


class TestHealthNamesWhatRegistered:
    """`configured: true` on its own cannot say a plugin is doing something:
    a tool-only plugin whose tools are all disabled builds its SDK client and
    registers nothing. The health record names what actually registered."""

    @pytest.fixture(autouse=True)
    def _isolated_plugin_state(self, monkeypatch):
        monkeypatch.setattr(plugins_mod, "_plugin_state", {})

    def test_health_names_the_tool_the_plugin_registered(self, tmp_path):
        _write_plugin(
            tmp_path / "plugins.d",
            "aaa_tts.py",
            _tts_plugin("aaa_tts", configured=True),
        )
        daemon = _make_daemon(tmp_path, enabled=["tts"])
        daemon._init_tools()
        assert plugins_mod.plugin_health("aaa_tts") == {
            "name": "aaa_tts",
            "configured": True,
            "backend": "",
            "tools": ["tts"],
            "preprocessors": [],
        }

    def test_a_configured_plugin_with_nothing_enabled_names_no_tool(self, tmp_path):
        _write_plugin(
            tmp_path / "plugins.d",
            "aaa_tts.py",
            _tts_plugin("aaa_tts", configured=True),
        )
        daemon = _make_daemon(tmp_path, enabled=["read"])
        daemon._init_tools()
        health = plugins_mod.plugin_health("aaa_tts")
        assert health["configured"] is True
        assert health["tools"] == []
        assert "tts" not in daemon.tool_registry.tool_names

    def test_health_names_the_registered_preprocessor(self, tmp_path):
        _write_plugin(
            tmp_path / "plugins.d",
            "aaa_stt.py",
            _stt_plugin("aaa_stt", configured=True),
        )
        daemon = _make_daemon(tmp_path)
        daemon._init_tools()
        assert plugins_mod.plugin_health("aaa_stt") == {
            "name": "aaa_stt",
            "configured": True,
            "backend": "",
            "tools": [],
            "preprocessors": ["stt"],
        }

    def test_the_plugin_that_lost_a_duplicate_name_names_no_tool(self, tmp_path):
        plugins_dir = tmp_path / "plugins.d"
        _write_plugin(
            plugins_dir, "aaa_tts.py", _tts_plugin("aaa_tts", configured=True)
        )
        _write_plugin(
            plugins_dir, "zzz_tts.py", _tts_plugin("zzz_tts", configured=True)
        )
        daemon = _make_daemon(tmp_path, enabled=["tts"])
        daemon._init_tools()
        assert plugins_mod.plugin_health("aaa_tts")["tools"] == ["tts"]
        assert plugins_mod.plugin_health("zzz_tts")["tools"] == []

    def test_an_unconfigured_plugin_names_nothing(self, tmp_path):
        _write_plugin(
            tmp_path / "plugins.d",
            "aaa_tts.py",
            _tts_plugin("aaa_tts", configured=False),
        )
        daemon = _make_daemon(tmp_path, enabled=["tts"])
        daemon._init_tools()
        assert plugins_mod.plugin_health("aaa_tts") == {
            "name": "aaa_tts",
            "configured": False,
            "backend": "",
            "tools": [],
            "preprocessors": [],
        }


def _shipped_plugin_with_toml(plugins_dir, stem, toml_text):
    """Deploy the repo's own plugin file with a TOML of our making beside it,
    or with none when *toml_text* is None."""
    plugins_dir.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent.parent / "plugins.d" / f"{stem}.py"
    (plugins_dir / f"{stem}.py").write_text(source.read_text())
    if toml_text is not None:
        (plugins_dir / f"{stem}.toml").write_text(toml_text)


class TestPluginConfigTypes:
    """A plugin that cannot trust its own config registers no tool: the value
    is wrong at startup, not mid-call after the audio has been paid for."""

    @pytest.fixture(autouse=True)
    def _isolated_plugin_state(self, monkeypatch):
        monkeypatch.setattr(plugins_mod, "_plugin_state", {})

    def test_a_wrong_type_in_a_plugins_toml_registers_no_tool(
        self,
        tmp_path,
        caplog,
        monkeypatch,
    ):
        # The suite already imported the repo's elevenlabs.py under its own
        # module name; a second import would re-register its Counter in the
        # one Prometheus registry. Off for this test, the plugin file is the
        # shipped one either way.
        monkeypatch.setattr(metrics, "ENABLED", False)
        monkeypatch.setenv("TEST_ELEVENLABS_KEY", "sk-test-123")
        _shipped_plugin_with_toml(
            tmp_path / "plugins.d",
            "elevenlabs",
            """\
api_key_env = "TEST_ELEVENLABS_KEY"
default_voice_id = "voice-abc"

[cost]
per_1k_credits = "0.2"
""",
        )
        daemon = _make_daemon(tmp_path, enabled=["tts"])
        with caplog.at_level(logging.INFO):
            daemon._init_tools()

        assert "tts" not in daemon.tool_registry.tool_names
        assert plugins_mod.plugin_health("elevenlabs") == {
            "name": "elevenlabs",
            "configured": False,
            "backend": "",
            "tools": [],
            "preprocessors": [],
        }
        named = [w for w in _warnings(caplog) if "cost.per_1k_credits" in w]
        assert len(named) == 1
        assert str(tmp_path / "plugins.d" / "elevenlabs.toml") in named[0]
        assert "expected a number" in named[0]


_UNSET_KEY_ENV = "LUCYD_TEST_UNSET_STT_KEY"
_STT_FALLBACK = "[voice message received — transcription unavailable]"

# Every way a shipped STT plugin declares itself unconfigured: the plugin, its
# TOML (None: no file at all) and what shutil.which reports for ffmpeg.
_UNCONFIGURED_STT = [
    pytest.param("whisper", None, None, id="whisper-no-toml"),
    pytest.param("whisper", "", None, id="whisper-no-backend"),
    pytest.param(
        "whisper",
        f'backend = "openai"\n\n[openai]\napi_key_env = "{_UNSET_KEY_ENV}"\n',
        None,
        id="whisper-key-unset",
    ),
    pytest.param(
        "whisper", 'backend = "opneai"\n', None, id="whisper-misspelled-backend"
    ),
    pytest.param(
        "whisper", 'backend = "local"\n', None, id="whisper-local-without-ffmpeg"
    ),
    pytest.param(
        "whisper",
        'backend = "local"\n\n[local]\nendpoint = "whisper-server:8082/inference"\n',
        "/usr/bin/ffmpeg",
        id="whisper-local-endpoint-without-scheme",
    ),
    pytest.param("mistral_stt", None, None, id="mistral_stt-no-toml"),
    pytest.param(
        "mistral_stt",
        f'api_key_env = "{_UNSET_KEY_ENV}"\n',
        None,
        id="mistral_stt-key-unset",
    ),
]


class TestUnconfiguredCriticalPreprocessorAnswersWithItsFallback:
    """An STT plugin that declared itself unconfigured used to register
    nothing, so a voice note reached the agent untranscribed with no envelope,
    no fallback text and no voice cue: an expired key read as an empty message
    with an attachment. Its critical preprocessor registers when no configured
    plugin took the name, and the dispatch answers every audio attachment with
    the fallback text, as for a configured plugin whose transcription fails.
    The name rule is untouched, so an unconfigured plugin never takes the name
    from a configured one."""

    @pytest.fixture(autouse=True)
    def _isolated_plugin_state(self, monkeypatch):
        monkeypatch.setattr(plugins_mod, "_plugin_state", {})
        # The suite already imported the shipped STT plugins under their own
        # module names; a second import would re-register their Histograms in
        # the one Prometheus registry.
        monkeypatch.setattr(metrics, "ENABLED", False)
        monkeypatch.delenv(_UNSET_KEY_ENV, raising=False)

    @staticmethod
    def _daemon_with(tmp_path, monkeypatch, stem, toml_text, ffmpeg):
        monkeypatch.setattr(shutil, "which", lambda _cmd: ffmpeg)
        _shipped_plugin_with_toml(tmp_path / "plugins.d", stem, toml_text)
        daemon = _make_daemon(tmp_path)
        daemon._init_tools()
        return daemon

    @staticmethod
    def _voice_note(tmp_path):
        path = tmp_path / "voice.oga"
        path.write_bytes(b"\0" * 4096)
        return Attachment(
            content_type="audio/ogg",
            local_path=str(path),
            filename="voice.oga",
            size=4096,
            is_voice=True,
        )

    @staticmethod
    def _pipeline(daemon):
        return SimpleNamespace(_preprocessors=daemon._preprocessors, _config=None)

    @pytest.mark.parametrize(("stem", "toml_text", "ffmpeg"), _UNCONFIGURED_STT)
    async def test_a_voice_note_gets_the_fallback_text_from_an_unconfigured_stt_plugin(
        self,
        stem,
        toml_text,
        ffmpeg,
        tmp_path,
        monkeypatch,
        caplog,
    ):
        daemon = self._daemon_with(tmp_path, monkeypatch, stem, toml_text, ffmpeg)
        (pp,) = daemon._preprocessors
        assert pp.name == "stt"
        assert pp.fn.__module__ == f"lucyd_plugin_{stem}"

        voice = self._voice_note(tmp_path)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            text, remaining = await MessagePipeline._run_preprocessors(
                self._pipeline(daemon),
                "",
                [voice],
            )

        assert text == _STT_FALLBACK
        assert _VOICE_INBOUND_RE.search(text)
        assert remaining == [voice]
        # The plugin refused before any backend call: no OSError from a
        # missing ffmpeg, no transport error from an unusable endpoint.
        warnings = _warnings(caplog)
        assert len(warnings) == 1, warnings
        assert warnings[0].startswith(
            "Preprocessor stt plugin error (not_configured, critical=True)",
        ), warnings

    @pytest.mark.parametrize(("stem", "toml_text", "ffmpeg"), _UNCONFIGURED_STT)
    async def test_a_message_without_audio_passes_an_unconfigured_stt_plugin_untouched(
        self,
        stem,
        toml_text,
        ffmpeg,
        tmp_path,
        monkeypatch,
        caplog,
    ):
        daemon = self._daemon_with(tmp_path, monkeypatch, stem, toml_text, ffmpeg)
        photo = Attachment(
            content_type="image/png",
            local_path=str(tmp_path / "photo.png"),
            filename="photo.png",
            size=1024,
        )
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            text_only = await MessagePipeline._run_preprocessors(
                self._pipeline(daemon),
                "hello",
                None,
            )
            with_photo = await MessagePipeline._run_preprocessors(
                self._pipeline(daemon),
                "look",
                [photo],
            )

        # A transcribe() call would have raised PluginNotConfigured and
        # appended the fallback text: unchanged text means it was never made.
        assert text_only == ("hello", None)
        assert with_photo == ("look", [photo])
        assert _warnings(caplog) == []

    def test_the_startup_warning_names_the_plugin_the_preprocessor_and_the_fallback_text(
        self,
        tmp_path,
        monkeypatch,
        caplog,
    ):
        with caplog.at_level(logging.INFO):
            self._daemon_with(tmp_path, monkeypatch, "whisper", None, None)
        loader = [
            r.getMessage()
            for r in caplog.records
            if r.name == "lucyd" and r.levelno >= logging.WARNING
        ]
        assert len(loader) == 1, loader
        assert "Plugin whisper is not configured" in loader[0]
        assert "'stt'" in loader[0]
        assert repr(_STT_FALLBACK) in loader[0]

    def test_health_names_the_critical_preprocessor_an_unconfigured_plugin_registered(
        self,
        tmp_path,
        monkeypatch,
    ):
        self._daemon_with(
            tmp_path,
            monkeypatch,
            "whisper",
            f'backend = "openai"\n\n[openai]\napi_key_env = "{_UNSET_KEY_ENV}"\n',
            None,
        )
        assert plugins_mod.list_plugin_health() == [
            {
                "name": "whisper",
                "configured": False,
                "backend": "openai",
                "tools": [],
                "preprocessors": ["stt"],
            }
        ]

    def test_a_configured_whisper_keeps_stt_when_an_unconfigured_mistral_stt_loads_first(
        self,
        tmp_path,
        monkeypatch,
        caplog,
    ):
        monkeypatch.setenv("LUCYD_TEST_WHISPER_KEY", "sk-test-123")
        plugins_dir = tmp_path / "plugins.d"
        _shipped_plugin_with_toml(plugins_dir, "mistral_stt", None)
        _shipped_plugin_with_toml(
            plugins_dir,
            "whisper",
            'backend = "openai"\n\n[openai]\napi_key_env = "LUCYD_TEST_WHISPER_KEY"\n',
        )
        daemon = _make_daemon(tmp_path)
        with caplog.at_level(logging.INFO):
            daemon._init_tools()

        (pp,) = daemon._preprocessors
        assert pp.fn.__module__ == "lucyd_plugin_whisper"
        assert plugins_mod.plugin_health("whisper")["preprocessors"] == ["stt"]
        assert plugins_mod.plugin_health("mistral_stt") == {
            "name": "mistral_stt",
            "configured": False,
            "backend": "",
            "tools": [],
            "preprocessors": [],
        }
        assert _warnings(caplog) == []

    def test_an_unconfigured_plugin_registers_no_tool_and_no_non_critical_preprocessor(
        self,
        tmp_path,
    ):
        _write_plugin(
            tmp_path / "plugins.d",
            "aaa_mixed.py",
            _mixed_unconfigured_plugin("aaa_mixed"),
        )
        daemon = _make_daemon(tmp_path, enabled=["tts"])
        daemon._init_tools()
        assert "tts" not in daemon.tool_registry.tool_names
        assert [pp.name for pp in daemon._preprocessors] == ["stt"]
        assert plugins_mod.plugin_health("aaa_mixed") == {
            "name": "aaa_mixed",
            "configured": False,
            "backend": "",
            "tools": [],
            "preprocessors": ["stt"],
        }

    def test_of_two_unconfigured_plugins_the_first_file_keeps_the_critical_name(
        self,
        tmp_path,
        caplog,
    ):
        plugins_dir = tmp_path / "plugins.d"
        _write_plugin(
            plugins_dir,
            "aaa_stt.py",
            _stt_plugin("aaa_stt", configured=False, critical=True),
        )
        _write_plugin(
            plugins_dir,
            "zzz_stt.py",
            _stt_plugin("zzz_stt", configured=False, critical=True),
        )
        daemon = _make_daemon(tmp_path)
        with caplog.at_level(logging.INFO):
            daemon._init_tools()
        (pp,) = daemon._preprocessors
        assert pp.fallback_text == "[aaa_stt unavailable]"
        assert plugins_mod.plugin_health("aaa_stt")["preprocessors"] == ["stt"]
        assert plugins_mod.plugin_health("zzz_stt")["preprocessors"] == []
        warnings = _warnings(caplog)
        assert len(warnings) == 1, warnings
        assert "Plugin aaa_stt is not configured" in warnings[0]

    async def test_a_critical_preprocessor_without_fallback_text_answers_with_the_named_default(
        self,
        tmp_path,
        caplog,
    ):
        _write_plugin(
            tmp_path / "plugins.d",
            "bare_stt.py",
            """\
from plugins import PluginNotConfigured, PreprocessorSpec, mark_unconfigured

def configure():
    mark_unconfigured("bare_stt")

async def preprocess(text, attachments, config):
    raise PluginNotConfigured("bare_stt has no key")

PREPROCESSORS = [PreprocessorSpec(name="stt", fn=preprocess, critical=True)]
""",
        )
        daemon = _make_daemon(tmp_path)
        with caplog.at_level(logging.INFO):
            daemon._init_tools()
        (warning,) = _warnings(caplog)
        assert "'[stt processing failed]'" in warning

        text, _ = await MessagePipeline._run_preprocessors(
            self._pipeline(daemon),
            "",
            [self._voice_note(tmp_path)],
        )
        assert text == "[stt processing failed]"

    def test_the_fallback_preprocessor_keeps_its_file_order_in_the_dispatch(
        self, tmp_path
    ):
        plugins_dir = tmp_path / "plugins.d"
        _write_plugin(
            plugins_dir,
            "aaa_stt.py",
            _stt_plugin("aaa_stt", configured=False, critical=True),
        )
        _write_plugin(
            plugins_dir,
            "zzz_ocr.py",
            _stt_plugin("zzz_ocr", configured=True, name="ocr"),
        )
        daemon = _make_daemon(tmp_path)
        daemon._init_tools()
        assert [pp.name for pp in daemon._preprocessors] == ["stt", "ocr"]


_NEEDS_DB = [
    "memory_search",
    "memory_get",
    "memory_write",
    "memory_forget",
    "record_episode",
]


class TestBuiltInRegistration:
    """The built-in path: every enabled name a module provides registers, and
    an enabled name nothing provides is reported."""

    def test_the_scheduling_query_tools_register_without_the_scheduling_writers(
        self,
        tmp_path,
        caplog,
    ):
        daemon = _make_daemon(tmp_path, enabled=["list_scheduled", "cancel_scheduled"])
        with caplog.at_level(logging.INFO):
            daemon._init_tools()
        assert sorted(daemon.tool_registry.tool_names) == [
            "cancel_scheduled",
            "list_scheduled",
        ]
        assert _warnings(caplog) == []

    def test_an_enabled_name_no_module_or_plugin_provides_is_named_in_one_warning(
        self,
        tmp_path,
        caplog,
    ):
        daemon = _make_daemon(tmp_path, enabled=["read", "raed"])
        with caplog.at_level(logging.INFO):
            daemon._init_tools()
        assert daemon.tool_registry.tool_names == ["read"]
        warnings = _warnings(caplog)
        assert len(warnings) == 1
        assert "raed" in warnings[0]

    def test_every_enabled_database_tool_registers_with_its_memory_backend(
        self,
        tmp_path,
        caplog,
    ):
        """``run`` creates the pool before ``_init_tools`` or refuses to start
        (``Config.require_database_url``), so an enabled database tool always
        registers, is never reported as registering nothing, and gets the
        ``MemoryInterface`` its calls go through."""
        daemon = _make_daemon(tmp_path, enabled=["read", *_NEEDS_DB])
        daemon.pool = MagicMock()
        with caplog.at_level(logging.INFO):
            daemon._init_tools()
        assert sorted(daemon.tool_registry.tool_names) == sorted(["read", *_NEEDS_DB])
        assert daemon._memory_interface is not None
        assert _warnings(caplog) == []
