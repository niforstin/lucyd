"""Tests for LucydDaemon internals — _build_status, _resolve pattern,
deliver flag, process_http_immediate, message loop HTTP bypass.

These tests mock heavy dependencies (providers, channels, sessions) to isolate
the daemon's orchestration logic.
"""

import asyncio
import os
import time
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from lucyd import LucydDaemon
from metering import MeteringDB
from pipeline import _is_bare_silent, _is_silent


@dataclass
class _U:
    """Minimal usage object for MeteringDB.record()."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_1h_tokens: int = 0


def _attach_orphan_repair(session):
    """Mirror Session.repair_trailing_user_orphan's in-memory half on a mock session.

    pipeline._handle_agentic_error awaits it, so a bare MagicMock attribute
    raises TypeError. The DELETE half needs a live pool and is covered in
    tests/test_pipeline_error_rollback.py.
    """

    async def _repair():
        if session.messages and session.messages[-1]["role"] == "user":
            session.messages.pop()
            return True
        return False

    session.repair_trailing_user_orphan = AsyncMock(side_effect=_repair)


def _mock_response(**overrides):
    """Build a mock LLMResponse with real field types (no MagicMock leaks)."""
    usage = MagicMock()
    usage.input_tokens = overrides.pop("input_tokens", 1000)
    usage.output_tokens = overrides.pop("output_tokens", 50)
    usage.cache_read_tokens = overrides.pop("cache_read_tokens", 0)
    resp = MagicMock()
    resp.text = overrides.pop("text", "ok")
    resp.usage = usage
    resp.turns = overrides.pop("turns", 1)
    resp.attachments = overrides.pop("attachments", [])
    resp.cost_limited = overrides.pop("cost_limited", False)
    resp.recorded_nothing = overrides.pop("recorded_nothing", False)
    resp.stop_reason = overrides.pop("stop_reason", "end_turn")
    resp.tool_calls = overrides.pop("tool_calls", [])
    resp.fallback_text = overrides.pop("fallback_text", None)
    for k, v in overrides.items():
        setattr(resp, k, v)
    return resp


# ─── Helpers ──────────────────────────────────────────────────────


def _deep_merge(base: dict, overrides: dict) -> dict:
    """Deep merge overrides into base dict (mutates base)."""
    for key, val in overrides.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
    return base


def _make_config(tmp_path, **overrides):
    """Build a minimal Config for testing daemon methods."""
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
                "supports_vision": True,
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
            "enabled": ["read", "write", "edit", "exec"],
            "plugins_dir": "plugins.d",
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
            "text_extensions": [".txt", ".md", ".csv", ".json"],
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
            "api_retries": 2,
            "api_retry_base_delay": 2.0,
            "agent_timeout_seconds": 600,
            "max_turns_per_message": 50,
            "max_cost_per_message": 0.0,
            "compaction": {
                "threshold_tokens": 150000,
                "max_tokens": 2048,
                "prompt": "Summarize this conversation for {agent_name}.",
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
    _deep_merge(base, overrides)

    # Ensure directories exist
    (tmp_path / "workspace").mkdir(exist_ok=True)
    (tmp_path / "workspace" / "SOUL.md").write_text("# Test Soul")
    (tmp_path / "state").mkdir(exist_ok=True)
    (tmp_path / "sessions").mkdir(exist_ok=True)

    return Config(base)


def _attach_metering(daemon, pool):
    """Attach a fresh MeteringDB to the daemon."""
    daemon.metering_db = MeteringDB(pool)
    daemon.pool = pool


# ─── _build_status ───────────────────────────────────────────────


class TestBuildStatus:
    """Tests for LucydDaemon._build_status()."""

    @pytest.mark.asyncio
    async def test_basic_status_fields(self, tmp_path, pool):
        """Status dict contains all expected fields."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)
        daemon.provider = MagicMock()
        daemon._providers = {"primary": daemon.provider}
        daemon.session_mgr = MagicMock()
        daemon.session_mgr._index = {"user1": "s-1", "system": "s-2"}
        daemon.session_mgr.session_count = AsyncMock(return_value=2)

        status = await daemon._build_status()

        assert status["status"] == "ok"
        assert status["db"] == "up"
        assert status["pid"] == os.getpid()
        assert isinstance(status["uptime_seconds"], int)
        assert status["model"] == "test-model"
        assert status["active_sessions"] == 2
        assert isinstance(status["today_cost"], float)
        assert isinstance(status["queue_depth"], int)

    @pytest.mark.asyncio
    async def test_today_cost_from_db(self, tmp_path, pool):
        """Today's cost is calculated from metering DB."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)
        daemon.provider = None
        daemon._providers = {}
        daemon.session_mgr = MagicMock()
        daemon.session_mgr._index = {}
        daemon.session_mgr.session_count = AsyncMock(return_value=0)

        # Insert test data via metering DB.
        # cost = input*rate[0]/1M + output*rate[1]/1M + cache_read*rate[2]/1M
        # Record 1: 1M input * 0.5/1M = 0.50
        await daemon.metering_db.record(
            "s-1", "test", "p", _U(input_tokens=1_000_000), [0.5, 0.0, 0.0]
        )
        # Record 2: 1M input * 1.25/1M = 1.25
        await daemon.metering_db.record(
            "s-1", "test", "p", _U(input_tokens=1_000_000), [1.25, 0.0, 0.0]
        )
        # Record 3: will be backdated — should NOT be counted today
        await daemon.metering_db.record(
            "s-2", "test", "p", _U(input_tokens=1_000_000), [10.0, 0.0, 0.0]
        )
        # Backdate the last record to 2 days ago
        await pool.execute(
            "UPDATE metering.costs SET timestamp = to_timestamp($1) "
            "WHERE session_id = $2 AND cost_eur = $3",
            int(time.time()) - 86400 * 2,
            "s-2",
            10.0,
        )

        status = await daemon._build_status()
        assert status["today_cost"] == round(0.50 + 1.25, 4)

    @pytest.mark.asyncio
    async def test_no_cost_db_returns_zero(self, tmp_path, pool):
        """Empty metering DB returns 0.0 cost."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)
        daemon.provider = None
        daemon._providers = {}
        daemon.session_mgr = MagicMock()
        daemon.session_mgr._index = {}
        daemon.session_mgr.session_count = AsyncMock(return_value=0)

        # No records inserted
        status = await daemon._build_status()
        assert status["today_cost"] == 0.0

    @pytest.mark.asyncio
    async def test_empty_cost_db(self, tmp_path, pool):
        """Empty metering DB returns 0.0 cost."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)
        daemon.provider = None
        daemon._providers = {}
        daemon.session_mgr = MagicMock()
        daemon.session_mgr._index = {}
        daemon.session_mgr.session_count = AsyncMock(return_value=0)

        status = await daemon._build_status()
        assert status["today_cost"] == 0.0

    @pytest.mark.asyncio
    async def test_no_session_manager(self, tmp_path, pool):
        """No session manager returns 0 active sessions."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)
        daemon.provider = None
        daemon._providers = {}
        daemon.session_mgr = None

        status = await daemon._build_status()
        assert status["active_sessions"] == 0

    @pytest.mark.asyncio
    async def test_queue_depth_reflects_items(self, tmp_path, pool):
        """Queue depth matches actual items in the queue."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)
        daemon.provider = None
        daemon._providers = {}
        daemon.session_mgr = None

        # Put items on queue
        daemon.queue.put_nowait({"text": "msg1"})
        daemon.queue.put_nowait({"text": "msg2"})

        status = await daemon._build_status()
        assert status["queue_depth"] == 2

    @pytest.mark.asyncio
    async def test_uptime_increases(self, tmp_path, pool):
        """Uptime is positive and based on start_time."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)
        daemon.start_time = time.time() - 120  # Started 2 min ago
        daemon.provider = None
        daemon._providers = {}
        daemon.session_mgr = None

        status = await daemon._build_status()
        assert status["uptime_seconds"] >= 119  # Allow 1s tolerance

    @pytest.mark.asyncio
    async def test_provider_listed_in_status(self, tmp_path, pool):
        """Provider name appears in status."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)
        daemon.provider = MagicMock()
        daemon._providers = {"primary": daemon.provider}
        daemon.session_mgr = None

        status = await daemon._build_status()
        assert status["model"] == "test-model"


# ─── _resolve pattern ────────────────────────────────────────────


class TestResolvePattern:
    """Test the _resolve() inner function behavior via _process_message.

    _resolve is defined inside _process_message, so we test it through
    the daemon's behavior with response_future parameter.
    """

    @pytest.mark.asyncio
    async def test_double_resolve_is_safe(self, tmp_path):
        """If someone tries to resolve an already-done Future, it's safe."""
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        future.set_result({"reply": "first"})

        # Simulating what _resolve does — check done() first
        if not future.done():
            future.set_result({"reply": "second"})

        # Should still have the first result
        assert future.result()["reply"] == "first"

    @pytest.mark.asyncio
    async def test_cancelled_future_is_safe(self, tmp_path):
        """Cancelled Future is handled safely by _resolve pattern."""
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        future.cancel()

        # _resolve pattern: check done() first
        assert future.done()  # cancelled counts as done
        # So _resolve would skip set_result — no crash


class TestResolveIntegration:
    """Integration tests: verify Future is resolved at each exit path."""

    @pytest.fixture
    def daemon_with_mock_provider(self, tmp_path, pool):
        """Daemon with a mocked provider that we can control."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)

        # Mock provider
        provider = MagicMock()
        provider.format_system = MagicMock(return_value=[])
        provider.format_messages = MagicMock(return_value=[])
        provider.format_tools = MagicMock(return_value=[])
        provider.capabilities.max_context_tokens = 200000
        provider.capabilities.supports_tools = True

        daemon.provider = provider
        daemon._providers = {"primary": provider}

        # Mock session manager
        session = MagicMock()
        session.id = "test-session"
        session.messages = []
        session.prompt_sent = session.prompt_seen = None
        session.save_prompt = AsyncMock()
        session.record_turn = AsyncMock()
        session.last_input_tokens = 0
        session.needs_compaction = MagicMock(return_value=False)
        session.add_user_message = AsyncMock()
        session.add_assistant_message = AsyncMock()
        session.add_tool_results = AsyncMock()
        session.save_state = AsyncMock()
        _attach_orphan_repair(session)

        daemon.session_mgr = MagicMock()
        daemon.session_mgr.get_or_create = AsyncMock(return_value=session)
        daemon.session_mgr.has_session = AsyncMock(return_value=False)
        daemon.session_mgr.save_state = AsyncMock()
        daemon.session_mgr.close_session = AsyncMock(return_value=True)
        daemon.session_mgr.compact_session = AsyncMock()
        daemon.session_mgr.session_count = AsyncMock(return_value=0)

        # Mock context builder
        daemon.context_builder = MagicMock()
        daemon.context_builder.build = MagicMock(
            return_value=[
                {"text": "test context", "tier": "stable"},
            ]
        )

        # Mock skill loader
        daemon.skill_loader = MagicMock()
        daemon.skill_loader.build_index = MagicMock(return_value="")
        daemon.skill_loader.get_skills = MagicMock(return_value=[])

        # Mock tool registry
        daemon.tool_registry = MagicMock()

        daemon.tool_registry.get_schemas = MagicMock(return_value=[])

        return daemon, provider, session

    @pytest.mark.asyncio
    async def test_future_resolved_on_agentic_loop_error(
        self, daemon_with_mock_provider
    ):
        """Future is resolved with error when agentic loop raises."""
        daemon, provider, session = daemon_with_mock_provider
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        with patch("pipeline.run_agentic_loop", side_effect=RuntimeError("API down")):
            await daemon._process_message(
                text="test",
                sender="agentctl",
                talker="operator",
                response_future=future,
            )

        assert future.done()
        result = future.result()
        assert "error" in result
        assert "API down" in result["error"]
        assert result["session_id"] == "test-session"

    @pytest.mark.asyncio
    async def test_future_resolved_on_silent_token(self, daemon_with_mock_provider):
        """Future is resolved with silent=True when reply matches a silent token."""
        daemon, provider, session = daemon_with_mock_provider
        daemon.config = MagicMock(
            workspace=daemon.config.workspace, user_tz=daemon.config.user_tz
        )

        daemon.config.model_config = MagicMock(
            return_value={
                "model": "test",
                "cost_per_mtok": [1.0, 5.0, 0.1],
            }
        )
        daemon.config.typing_indicators = False
        daemon.config.max_turns = 10
        daemon.config.cache_keep_warm_hours = 0.0
        daemon.config.agent_timeout = 30
        daemon.config.silent_tokens = ["HEARTBEAT_OK"]
        daemon.config.compaction_threshold = 150000
        daemon.config.always_on_skills = []
        daemon.config.error_message = "Error"
        daemon.config.raw = MagicMock(return_value=0.0)

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        # Mock the agentic loop to return a silent reply
        response = _mock_response(text="HEARTBEAT_OK")

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="heartbeat trigger",
                sender="agentctl",
                talker="operator",
                response_future=future,
            )

        assert future.done()
        result = future.result()
        assert result["silent"] is True
        assert result["reply"] == ""

    @pytest.mark.asyncio
    async def test_silent_token_keeps_attachments(self, daemon_with_mock_provider):
        """Silent token drops the text but still delivers attachments.

        The tts case: the voice note IS the reply, and the turn ends on a
        bare NO_REPLY. Bridges don't read ``silent``, so returning the token
        as ``reply`` shipped it as the voice note's caption.
        """
        daemon, provider, session = daemon_with_mock_provider
        daemon.config = MagicMock(
            workspace=daemon.config.workspace, user_tz=daemon.config.user_tz
        )

        daemon.config.model_config = MagicMock(
            return_value={
                "model": "test",
                "cost_per_mtok": [1.0, 5.0, 0.1],
            }
        )
        daemon.config.typing_indicators = False
        daemon.config.max_turns = 10
        daemon.config.cache_keep_warm_hours = 0.0
        daemon.config.agent_timeout = 30
        daemon.config.silent_tokens = ["NO_REPLY"]
        daemon.config.compaction_threshold = 150000
        daemon.config.always_on_skills = []
        daemon.config.error_message = "Error"
        daemon.config.raw = MagicMock(return_value=0.0)

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        response = _mock_response(
            text="NO_REPLY",
            attachments=["/tmp/lucyd-tts-reply.mp3"],
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="voice message from the user",
                sender="nicolas",
                talker="user",
                response_future=future,
            )

        assert future.done()
        result = future.result()
        assert result["silent"] is True
        assert result["reply"] == ""
        assert result["attachments"] == ["/tmp/lucyd-tts-reply.mp3"]

    @pytest.mark.asyncio
    async def test_bare_silent_token_delivers_swallowed_fallback(
        self,
        daemon_with_mock_provider,
    ):
        """A real reply produced alongside
        tool calls, memory chores, then a bare NO_REPLY close with no
        delivery tool. The earlier text is the reply and must go out."""
        daemon, provider, session = daemon_with_mock_provider
        daemon.config = MagicMock(
            workspace=daemon.config.workspace, user_tz=daemon.config.user_tz
        )

        daemon.config.model_config = MagicMock(
            return_value={
                "model": "test",
                "cost_per_mtok": [1.0, 5.0, 0.1],
            }
        )
        daemon.config.typing_indicators = False
        daemon.config.max_turns = 10
        daemon.config.cache_keep_warm_hours = 0.0
        daemon.config.agent_timeout = 30
        daemon.config.silent_tokens = ["NO_REPLY"]
        daemon.config.compaction_threshold = 150000
        daemon.config.always_on_skills = []
        daemon.config.error_message = "Error"
        daemon.config.raw = MagicMock(return_value=0.0)

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        response = _mock_response(
            text="NO_REPLY",
            fallback_text="good to hear the build is green again.",
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="the build passed after all",
                sender="nicolas",
                talker="user",
                response_future=future,
            )

        assert future.done()
        result = future.result()
        assert result["reply"] == "good to hear the build is green again."
        assert result.get("silent") is not True

    @pytest.mark.asyncio
    async def test_bare_silent_token_with_attachment_stays_silent(
        self,
        daemon_with_mock_provider,
    ):
        """With an attachment present the voice IS the reply: a bare
        NO_REPLY close stays silent even when fallback text exists
        (the narration alongside the tts call is not a second reply)."""
        daemon, provider, session = daemon_with_mock_provider
        daemon.config = MagicMock(
            workspace=daemon.config.workspace, user_tz=daemon.config.user_tz
        )

        daemon.config.model_config = MagicMock(
            return_value={
                "model": "test",
                "cost_per_mtok": [1.0, 5.0, 0.1],
            }
        )
        daemon.config.typing_indicators = False
        daemon.config.max_turns = 10
        daemon.config.cache_keep_warm_hours = 0.0
        daemon.config.agent_timeout = 30
        daemon.config.silent_tokens = ["NO_REPLY"]
        daemon.config.compaction_threshold = 150000
        daemon.config.always_on_skills = []
        daemon.config.error_message = "Error"
        daemon.config.raw = MagicMock(return_value=0.0)

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        response = _mock_response(
            text="NO_REPLY",
            fallback_text="sending you a voice note about this.",
            attachments=["/tmp/lucyd-tts-reply.mp3"],
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="voice message from the user",
                sender="nicolas",
                talker="user",
                response_future=future,
            )

        assert future.done()
        result = future.result()
        assert result["silent"] is True
        assert result["reply"] == ""
        assert result["attachments"] == ["/tmp/lucyd-tts-reply.mp3"]

    @pytest.mark.asyncio
    async def test_trailing_silent_token_on_substantive_text_not_promoted(
        self,
        daemon_with_mock_provider,
    ):
        """A token attached to substantive final text is not the bare-close
        shape: the turn chose its final text, so silencing stands and the
        fallback is not promoted over it."""
        daemon, provider, session = daemon_with_mock_provider
        daemon.config = MagicMock(
            workspace=daemon.config.workspace, user_tz=daemon.config.user_tz
        )

        daemon.config.model_config = MagicMock(
            return_value={
                "model": "test",
                "cost_per_mtok": [1.0, 5.0, 0.1],
            }
        )
        daemon.config.typing_indicators = False
        daemon.config.max_turns = 10
        daemon.config.cache_keep_warm_hours = 0.0
        daemon.config.agent_timeout = 30
        daemon.config.silent_tokens = ["NO_REPLY"]
        daemon.config.compaction_threshold = 150000
        daemon.config.always_on_skills = []
        daemon.config.error_message = "Error"
        daemon.config.raw = MagicMock(return_value=0.0)

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        response = _mock_response(
            text="All done. NO_REPLY",
            fallback_text="earlier narration",
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="do the thing",
                sender="nicolas",
                talker="user",
                response_future=future,
            )

        assert future.done()
        result = future.result()
        assert result["silent"] is True
        assert result["reply"] == ""

    @pytest.mark.asyncio
    async def test_future_resolved_on_success(self, daemon_with_mock_provider):
        """Future is resolved with reply on normal successful processing."""
        daemon, provider, session = daemon_with_mock_provider
        daemon.config = MagicMock(
            workspace=daemon.config.workspace, user_tz=daemon.config.user_tz
        )

        daemon.config.model_config = MagicMock(
            return_value={
                "model": "test",
                "cost_per_mtok": [1.0, 5.0, 0.1],
            }
        )
        daemon.config.typing_indicators = False
        daemon.config.max_turns = 10
        daemon.config.cache_keep_warm_hours = 0.0
        daemon.config.agent_timeout = 30
        daemon.config.silent_tokens = []
        daemon.config.compaction_threshold = 150000
        daemon.config.always_on_skills = []
        daemon.config.error_message = "Error"
        daemon.config.raw = MagicMock(return_value=0.0)

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        response = _mock_response(
            text="Here is my answer.", input_tokens=5000, output_tokens=200
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="test question",
                sender="agentctl",
                talker="operator",
                response_future=future,
            )

        assert future.done()
        result = future.result()
        assert result["reply"] == "Here is my answer."
        assert result["tokens"]["input"] == 5000
        assert result["tokens"]["output"] == 200

    @pytest.mark.asyncio
    async def test_text_suppressed_when_tool_calls_coexist(
        self,
        daemon_with_mock_provider,
    ):
        """When the final agentic response contains both `text` and
        `tool_calls`, the text is preamble/reasoning by Anthropic + OpenAI
        convention — not a user-facing reply.  Pipeline suppresses it
        before reply delivery so the user does not receive third-person
        scaffolding alongside (or instead of) the actual tool-driven
        outcome.

        The leak this guards: a model emits third-person text such as
        "The report thing — the user asked if it helped, the agent said yes…"
        plus tool_calls=[write], and that paragraph would reach the user
        through the channel.
        """
        daemon, provider, session = daemon_with_mock_provider
        daemon.config = MagicMock(
            workspace=daemon.config.workspace, user_tz=daemon.config.user_tz
        )

        daemon.config.model_config = MagicMock(
            return_value={
                "model": "test",
                "cost_per_mtok": [1.0, 5.0, 0.1],
            }
        )
        daemon.config.typing_indicators = False
        daemon.config.max_turns = 10
        daemon.config.cache_keep_warm_hours = 0.0
        daemon.config.agent_timeout = 30
        daemon.config.silent_tokens = []
        daemon.config.compaction_threshold = 150000
        daemon.config.always_on_skills = []
        daemon.config.error_message = "Error"
        daemon.config.raw = MagicMock(return_value=0.0)

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        # Final response carries text alongside tool_calls — the leak case.
        response = _mock_response(
            text="The report thing — the user asked if it helped…",
            tool_calls=[
                MagicMock(
                    id="tc-1", name="write", arguments={"path": "x", "content": "y"}
                )
            ],
            stop_reason="end_turn",
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="any user message",
                sender="agentctl",
                talker="operator",
                response_future=future,
            )

        assert future.done()
        result = future.result()
        # Text suppressed before delivery — user must not receive the preamble.
        assert result["reply"] == ""


# ─── Context Builder Source Integration ──────────────────────────


class TestContextBuilderTalkerPassthrough:
    """Verify that talker is passed through to context_builder.build()."""

    @pytest.fixture
    def daemon_for_context_test(self, tmp_path, pool):
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)

        provider = MagicMock()
        provider.format_system = MagicMock(return_value=[])
        provider.capabilities.max_context_tokens = 200000
        provider.capabilities.supports_tools = True
        daemon.provider = provider
        daemon._providers = {"primary": provider}

        session = MagicMock()
        session.id = "ctx-test"
        session.messages = []
        session.prompt_sent = session.prompt_seen = None
        session.save_prompt = AsyncMock()
        session.record_turn = AsyncMock()
        session.last_input_tokens = 0
        session.needs_compaction = MagicMock(return_value=False)
        session.add_user_message = AsyncMock()
        session.save_state = AsyncMock()
        _attach_orphan_repair(session)

        daemon.session_mgr = MagicMock()
        daemon.session_mgr.get_or_create = AsyncMock(return_value=session)
        daemon.session_mgr.has_session = AsyncMock(return_value=False)
        daemon.session_mgr.save_state = AsyncMock()
        daemon.session_mgr.close_session = AsyncMock(return_value=True)
        daemon.session_mgr.compact_session = AsyncMock()
        daemon.session_mgr.session_count = AsyncMock(return_value=0)

        daemon.context_builder = MagicMock()
        daemon.context_builder.build = MagicMock(return_value=[])

        daemon.skill_loader = MagicMock()
        daemon.skill_loader.build_index = MagicMock(return_value="")
        daemon.skill_loader.get_skills = MagicMock(return_value=[])

        daemon.tool_registry = MagicMock()

        daemon.tool_registry.get_schemas = MagicMock(return_value=[])

        daemon.config = MagicMock(
            workspace=daemon.config.workspace, user_tz=daemon.config.user_tz
        )

        daemon.config.model_config = MagicMock(
            return_value={
                "model": "test",
                "cost_per_mtok": [],
            }
        )
        daemon.config.typing_indicators = False
        daemon.config.max_turns = 10
        daemon.config.cache_keep_warm_hours = 0.0
        daemon.config.agent_timeout = 30
        daemon.config.silent_tokens = []
        daemon.config.compaction_threshold = 150000
        daemon.config.always_on_skills = []
        daemon.config.raw = MagicMock(return_value=0.0)

        resp = _mock_response(text="ok", input_tokens=100, output_tokens=50)

        return daemon, resp

    @pytest.mark.asyncio
    async def test_system_talker_passed_to_context(self, daemon_for_context_test):
        daemon, resp = daemon_for_context_test

        with patch("pipeline.run_agentic_loop", return_value=resp):
            await daemon._process_message(
                text="test",
                sender="automation",
                talker="system",
            )

        daemon.context_builder.build.assert_called_once()
        call_kwargs = daemon.context_builder.build.call_args
        assert call_kwargs.kwargs.get("talker") == "system"

    @pytest.mark.asyncio
    async def test_operator_talker_passed_to_context(self, daemon_for_context_test):
        daemon, resp = daemon_for_context_test
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        with patch("pipeline.run_agentic_loop", return_value=resp):
            await daemon._process_message(
                text="test",
                sender="agentctl",
                talker="operator",
                response_future=future,
            )

        daemon.context_builder.build.assert_called_once()
        call_kwargs = daemon.context_builder.build.call_args
        assert call_kwargs.kwargs.get("talker") == "operator"

    @pytest.mark.asyncio
    async def test_user_talker_passed_to_context(self, daemon_for_context_test):
        daemon, resp = daemon_for_context_test

        with patch("pipeline.run_agentic_loop", return_value=resp):
            await daemon._process_message(
                text="hello",
                sender="nicolas",
                talker="user",
                channel="telegram",
            )

        daemon.context_builder.build.assert_called_once()
        call_kwargs = daemon.context_builder.build.call_args
        assert call_kwargs.kwargs.get("talker") == "user"


# ─── Message Loop HTTP Bypass ────────────────────────────────────


class TestMessageLoopHTTPBypass:
    """Verify that HTTP /chat items bypass debouncing in the message loop."""

    @pytest.mark.asyncio
    async def test_http_item_has_response_future(self):
        """HTTP /chat items have response_future key (not None)."""
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        item = {
            "talker": "operator",
            "sender": "agentctl",
            "text": "test",
            "response_future": future,
        }
        # The bypass check in the message loop
        assert item.get("response_future") is not None

    @pytest.mark.asyncio
    async def test_async_system_event_has_no_response_future(self):
        """System events are fire-and-forget — no response_future."""
        item = {
            "talker": "system",
            "sender": "automation",
            "text": "webhook fired",
        }
        assert item.get("response_future") is None


# ─── Extended _is_silent Tests ───────────────────────────────────


class TestIsSilentExtended:
    """Additional edge cases for _is_silent beyond test_daemon_helpers.py."""

    def test_token_with_surrounding_whitespace(self):
        """Token surrounded by whitespace matches."""
        assert _is_silent("  HEARTBEAT_OK  ", ["HEARTBEAT_OK"]) is True

    def test_token_followed_by_period_and_newline(self):
        assert _is_silent("Done.\nHEARTBEAT_OK", ["HEARTBEAT_OK"]) is True

    def test_token_as_part_of_longer_word_no_match(self):
        """Token embedded in a longer word should not match."""
        assert _is_silent("HEARTBEAT_OK_PLUS", ["HEARTBEAT_OK"]) is False

    def test_case_sensitive_no_match(self):
        """Token matching is case-sensitive."""
        assert _is_silent("heartbeat_ok", ["HEARTBEAT_OK"]) is False

    def test_no_reply_token(self):
        assert _is_silent("NO_REPLY", ["NO_REPLY"]) is True

    def test_no_reply_with_trailing_text(self):
        assert _is_silent("All done. NO_REPLY", ["NO_REPLY"]) is True

    def test_reply_with_only_whitespace(self):
        assert _is_silent("   ", ["HEARTBEAT_OK"]) is False

    def test_multiline_reply_token_at_end(self):
        """Token at the end of a multiline reply."""
        text = "Processing complete.\nAll tasks done.\nHEARTBEAT_OK"
        assert _is_silent(text, ["HEARTBEAT_OK"]) is True

    def test_multiline_reply_token_at_start(self):
        """Token at the start of a multiline reply."""
        text = "HEARTBEAT_OK\nSome extra text"
        # Token at start matches
        assert _is_silent(text, ["HEARTBEAT_OK"]) is True


class TestIsBareSilent:
    """_is_bare_silent: only a token (plus punctuation) counts as bare."""

    def test_bare_token(self):
        assert _is_bare_silent("NO_REPLY", ["NO_REPLY"]) is True

    def test_bare_token_with_whitespace_and_punctuation(self):
        assert _is_bare_silent("  NO_REPLY.  ", ["NO_REPLY"]) is True

    def test_token_with_leading_text_not_bare(self):
        assert _is_bare_silent("All done. NO_REPLY", ["NO_REPLY"]) is False

    def test_token_with_trailing_text_not_bare(self):
        assert _is_bare_silent("NO_REPLY\nSome extra text", ["NO_REPLY"]) is False

    def test_empty_text(self):
        assert _is_bare_silent("", ["NO_REPLY"]) is False

    def test_no_tokens(self):
        assert _is_bare_silent("NO_REPLY", []) is False


# ─── TEST-2: _process_message Integration Tests ─────────────────


class TestProcessMessageIntegration:
    """Integration tests for _process_message — full pipeline with mock
    provider, mock channel, and mock session."""

    @pytest.fixture
    def full_daemon(self, tmp_path, pool):
        """Daemon with all required mocks for _process_message."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)

        # Mock provider
        provider = MagicMock()
        provider.format_system = MagicMock(return_value=[])
        provider.format_messages = MagicMock(return_value=[])
        provider.format_tools = MagicMock(return_value=[])
        provider.capabilities.max_context_tokens = 200000
        provider.capabilities.supports_tools = True
        daemon.provider = provider
        daemon._providers = {"primary": provider}

        # Mock session
        session = MagicMock()
        session.id = "integ-session-1"
        session.messages = []
        session.prompt_sent = session.prompt_seen = None
        session.save_prompt = AsyncMock()
        session.record_turn = AsyncMock()
        session.last_input_tokens = 0
        session.needs_compaction = MagicMock(return_value=False)
        session.add_user_message = AsyncMock()
        session.add_assistant_message = AsyncMock()
        session.add_tool_results = AsyncMock()
        session.save_state = AsyncMock()
        _attach_orphan_repair(session)

        daemon.session_mgr = MagicMock()
        daemon.session_mgr.get_or_create = AsyncMock(return_value=session)
        daemon.session_mgr.compact_session = AsyncMock()
        daemon.session_mgr.close_session = AsyncMock(return_value=True)
        daemon.session_mgr.save_state = AsyncMock(side_effect=lambda s: s.save_state())
        daemon.session_mgr.has_session = AsyncMock(return_value=False)
        daemon.session_mgr.list_contacts = AsyncMock(return_value=[])
        daemon.session_mgr.list_sessions = MagicMock(return_value=[])
        daemon.session_mgr.session_count = AsyncMock(return_value=0)
        daemon.session_mgr.get_index = AsyncMock(return_value={})
        daemon.session_mgr.get_loaded = MagicMock(return_value=None)

        # Mock context builder
        daemon.context_builder = MagicMock()
        daemon.context_builder.build = MagicMock(
            return_value=[
                {"text": "test context", "tier": "stable"},
            ]
        )

        # Mock skill loader
        daemon.skill_loader = MagicMock()
        daemon.skill_loader.build_index = MagicMock(return_value="")
        daemon.skill_loader.get_skills = MagicMock(return_value=[])

        # Mock tool registry
        daemon.tool_registry = MagicMock()

        daemon.tool_registry.get_schemas = MagicMock(return_value=[])

        # Override config as MagicMock for controlled attribute access
        daemon.config = MagicMock(
            workspace=daemon.config.workspace, user_tz=daemon.config.user_tz
        )

        daemon.config.model_config = MagicMock(
            return_value={
                "model": "test-model",
                "cost_per_mtok": [1.0, 5.0, 0.1],
                "supports_vision": True,
            }
        )
        daemon.config.typing_indicators = False
        daemon.config.max_turns = 10
        daemon.config.cache_keep_warm_hours = 0.0
        daemon.config.agent_timeout = 30
        daemon.config.silent_tokens = []
        daemon.config.compaction_threshold = 150000
        daemon.config.compaction_max_tokens = 2048
        daemon.config.compaction_prompt = "Summarize"
        daemon.config.agent_name = "TestAgent"
        daemon.config.consolidation_enabled = False
        daemon.config.always_on_skills = []
        daemon.config.error_message = "Something went wrong."
        daemon.config.raw = MagicMock(return_value=0.0)
        daemon.config.vision_max_image_bytes = 5 * 1024 * 1024
        daemon.config.vision_max_dimension = 1568

        return daemon, provider, session

    @pytest.mark.asyncio
    async def test_normal_text_message_updates_session(self, full_daemon):
        """Normal text message flows through and updates the session."""
        daemon, provider, session = full_daemon

        response = _mock_response(text="Here is the answer to your question.")

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="What is the weather?",
                sender="+431234567890",
                talker="user",
                channel="telegram",
            )

        # Session should have add_user_message called
        session.add_user_message.assert_called_once()
        call_args = session.add_user_message.call_args
        # The text should contain the original message (with timestamp prepended)
        assert "What is the weather?" in call_args[0][0]
        # Session state should be saved
        session.save_state.assert_called()

    @pytest.mark.asyncio
    async def test_tool_use_response_persisted(self, full_daemon):
        """When agentic loop adds tool-use messages, they are persisted."""
        daemon, provider, session = full_daemon

        # Simulate the agentic loop appending messages to session.messages
        def mock_agentic_loop(**kwargs):
            msgs = kwargs["messages"]
            msgs.append({"role": "agent", "content": "Let me check that."})
            msgs.append(
                {
                    "role": "tool_result",
                    "results": [
                        {
                            "tool_call_id": "t1",
                            "tool_name": "read",
                            "content": "result data",
                        },
                    ],
                }
            )
            msgs.append({"role": "agent", "content": "Here is the result."})

            return _mock_response(
                text="Here is the result.", input_tokens=4000, output_tokens=300
            )

        with patch("pipeline.run_agentic_loop", side_effect=mock_agentic_loop):
            await daemon._process_message(
                text="Run the status tool",
                sender="+431234567890",
                talker="user",
                channel="telegram",
            )

        # add_assistant_message(persist_only=True) should be called for each assistant message
        assistant_calls = [
            c
            for c in session.add_assistant_message.call_args_list
            if c.kwargs.get("persist_only") or (len(c.args) > 1 and c.args[1])
        ]
        assert len(assistant_calls) == 2
        # add_tool_results(persist_only=True) should be called once
        tool_calls = [
            c
            for c in session.add_tool_results.call_args_list
            if c.kwargs.get("persist_only") or (len(c.args) > 1 and c.args[1])
        ]
        assert len(tool_calls) == 1
        call_args = tool_calls[0].args[0]
        assert call_args[0]["tool_call_id"] == "t1"

    @pytest.mark.asyncio
    async def test_agentic_loop_error_delivers_error_for_telegram(self, full_daemon):
        """When agentic loop raises, error is captured in the response future."""
        daemon, provider, session = full_daemon

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        with patch(
            "pipeline.run_agentic_loop", side_effect=RuntimeError("Provider timeout")
        ):
            await daemon._process_message(
                text="hello",
                sender="+431234567890",
                talker="user",
                channel="telegram",
                response_future=future,
            )

        assert "error" in future.result()

    @pytest.mark.asyncio
    async def test_agentic_loop_error_resolves_future_for_http(self, full_daemon):
        """When agentic loop raises for HTTP source, future is resolved with error."""
        daemon, provider, session = full_daemon

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        with patch("pipeline.run_agentic_loop", side_effect=ValueError("Bad request")):
            await daemon._process_message(
                text="bad request",
                sender="http",
                talker="operator",
                response_future=future,
            )

        assert future.done()
        result = future.result()
        assert "error" in result
        assert "Bad request" in result["error"]
        assert result["session_id"] == "integ-session-1"

    @pytest.mark.asyncio
    async def test_image_attachment_adds_prefix_to_text(self, full_daemon, tmp_path):
        """Image attachment adds [image] prefix and creates image blocks."""
        daemon, provider, session = full_daemon

        # Create a real small test image via Pillow
        pytest.importorskip("PIL")
        from PIL import Image as PILImage

        pil_img = PILImage.new("RGB", (100, 100), color="red")
        img_path = tmp_path / "test.jpg"
        pil_img.save(str(img_path), format="JPEG")

        from attachments import Attachment

        att = Attachment(
            content_type="image/jpeg",
            local_path=str(img_path),
            filename="test.jpg",
            size=img_path.stat().st_size,
        )

        response = _mock_response(text="I see an image.")

        # Make add_user_message actually append a message to session.messages
        # so that session.messages[user_msg_idx] works for image block injection
        async def fake_add_user(text, **kwargs):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="What is in this picture?",
                sender="+431234567890",
                talker="user",
                channel="telegram",
                attachments=[att],
            )

        # add_user_message should have been called with text containing [image]
        call_text = session.add_user_message.call_args[0][0]
        assert "[image, saved:" in call_text
        assert "What is in this picture?" in call_text

    @pytest.mark.asyncio
    async def test_unfittable_image_shows_fallback(self, full_daemon, tmp_path):
        """PNG that can't be compressed below limit shows fallback message."""
        pytest.importorskip("PIL")
        daemon, provider, session = full_daemon
        # Set very low limit — PNG can't quality-reduce
        daemon.config.vision_max_image_bytes = 100

        response = _mock_response(text="ok")

        async def fake_add_user(text, **kwargs):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        from PIL import Image as PILImage

        from attachments import Attachment

        img = PILImage.new("RGB", (200, 200), color="red")
        img_path = tmp_path / "big.png"
        img.save(str(img_path), format="PNG")
        att = Attachment(
            content_type="image/png",
            local_path=str(img_path),
            filename="big.png",
            size=img_path.stat().st_size,
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="look",
                sender="+431234567890",
                talker="user",
                channel="telegram",
                attachments=[att],
            )

        call_text = session.add_user_message.call_args[0][0]
        assert (
            "too large" in call_text.lower() or "after compression" in call_text.lower()
        )

    @pytest.mark.asyncio
    async def test_unreadable_image_shows_fallback(self, full_daemon, tmp_path):
        """Image file that can't be read injects fallback instead of silent drop."""
        daemon, provider, session = full_daemon

        response = _mock_response(text="ok")

        async def fake_add_user(text, **kwargs):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        from attachments import Attachment

        # Point to a file that doesn't exist
        att = Attachment(
            content_type="image/jpeg",
            local_path=str(tmp_path / "gone.jpg"),
            filename="gone.jpg",
            size=1000,
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="check this",
                sender="+431234567890",
                talker="user",
                channel="telegram",
                attachments=[att],
            )

        call_text = session.add_user_message.call_args[0][0]
        assert "could not read file" in call_text.lower()

    @pytest.mark.asyncio
    async def test_compaction_triggered_when_threshold_exceeded(self, full_daemon):
        """When session.needs_compaction returns True, compact_session is called."""
        daemon, provider, session = full_daemon

        # Session reports it needs compaction after the agentic loop
        session.needs_compaction = MagicMock(return_value=True)
        session.last_input_tokens = 160000  # Above threshold

        response = _mock_response(text="Done.")

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="Continue working",
                sender="+431234567890",
                talker="user",
                channel="telegram",
            )

        # compact_session should have been called
        daemon.session_mgr.compact_session.assert_called_once()
        args = daemon.session_mgr.compact_session.call_args[0]
        assert args[0] is session
        assert args[1] is provider  # Uses the main provider
        assert isinstance(args[2], str) and len(args[2]) > 0


# ─── TEST-3: _message_loop Behavior Tests ───────────────────────


class TestMessageLoop:
    """Test item dispatch in _message_loop."""

    @pytest.fixture
    def loop_daemon(self, tmp_path, pool):
        """Daemon configured for message loop testing."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)

        # Mock everything _process_message needs
        provider = MagicMock()
        provider.format_system = MagicMock(return_value=[])
        provider.capabilities.max_context_tokens = 200000
        provider.capabilities.supports_tools = True
        daemon.provider = provider
        daemon._providers = {"primary": provider}

        session = MagicMock()
        session.id = "loop-test-session"
        session.messages = []
        session.prompt_sent = session.prompt_seen = None
        session.save_prompt = AsyncMock()
        session.record_turn = AsyncMock()
        session.last_input_tokens = 0
        session.needs_compaction = MagicMock(return_value=False)
        session.add_user_message = AsyncMock()
        session.save_state = AsyncMock()
        _attach_orphan_repair(session)

        daemon.session_mgr = MagicMock()
        daemon.session_mgr.get_or_create = AsyncMock(return_value=session)
        daemon.session_mgr.close_session = AsyncMock(return_value=True)
        daemon.session_mgr.close_session_by_id = AsyncMock(return_value=True)
        daemon.session_mgr._index = {}
        daemon.session_mgr.save_state = AsyncMock(side_effect=lambda s: s.save_state())
        daemon.session_mgr.has_session = AsyncMock(return_value=False)
        daemon.session_mgr.list_contacts = AsyncMock(return_value=[])
        daemon.session_mgr.list_sessions = MagicMock(return_value=[])
        daemon.session_mgr.session_count = AsyncMock(return_value=0)
        daemon.session_mgr.get_index = AsyncMock(return_value={})
        daemon.session_mgr.get_loaded = MagicMock(return_value=None)

        daemon.context_builder = MagicMock()
        daemon.context_builder.build = MagicMock(return_value=[])
        daemon.skill_loader = MagicMock()
        daemon.skill_loader.build_index = MagicMock(return_value="")
        daemon.skill_loader.get_skills = MagicMock(return_value=[])
        daemon.tool_registry = MagicMock()

        daemon.tool_registry.get_schemas = MagicMock(return_value=[])

        daemon.config = MagicMock(
            workspace=daemon.config.workspace, user_tz=daemon.config.user_tz
        )

        daemon.config.model_config = MagicMock(
            return_value={
                "model": "test",
                "cost_per_mtok": [1.0, 5.0, 0.1],
            }
        )
        daemon.config.typing_indicators = False
        daemon.config.max_turns = 10
        daemon.config.cache_keep_warm_hours = 0.0
        daemon.config.agent_timeout = 30
        daemon.config.silent_tokens = []
        daemon.config.compaction_threshold = 150000
        daemon.config.compaction_max_tokens = 2048
        daemon.config.compaction_prompt = "Summarize"
        daemon.config.agent_name = "TestAgent"
        daemon.config.user_name = "Nicolas"
        daemon.config.consolidation_enabled = False
        daemon.config.always_on_skills = []
        daemon.config.error_message = "Error"
        daemon.config.raw = MagicMock(return_value=0.0)

        daemon.running = True

        return daemon, session

    @pytest.mark.asyncio
    async def test_two_queued_events_from_one_sender_are_two_turns(self, loop_daemon):
        """Two events for one sender run as two turns, each carrying its own text.

        The loop takes one item, runs it, then takes the next: nothing merges
        the two texts into a single turn.
        """
        daemon, session = loop_daemon

        await daemon.queue.put({"text": "Hello", "talker": "user", "sender": "nicolas"})
        await daemon.queue.put(
            {"text": "How are you?", "talker": "user", "sender": "nicolas"}
        )
        await daemon.queue.put(None)

        with patch.object(daemon, "_process_message", new_callable=AsyncMock) as turns:
            await daemon._message_loop()

        assert [c.kwargs["text"] for c in turns.call_args_list] == [
            "Hello",
            "How are you?",
        ]

    @pytest.mark.asyncio
    async def test_none_sentinel_exits_loop(self, loop_daemon):
        """None sentinel causes the loop to exit gracefully."""
        daemon, session = loop_daemon

        await daemon.queue.put(None)
        await daemon._message_loop()

        assert daemon.running is False

    @pytest.mark.asyncio
    async def test_reset_dict_triggers_close_session(self, loop_daemon):
        """A dict with type=reset triggers close_session on the session manager."""
        daemon, session = loop_daemon

        reset_item = {
            "type": "reset",
            "sender": "testuser",
        }
        await daemon.queue.put(reset_item)
        await daemon.queue.put(None)  # stop the loop

        await daemon._message_loop()

        daemon.session_mgr.close_session.assert_called_once_with("testuser")

    @pytest.mark.asyncio
    async def test_reset_dict_by_session_id(self, loop_daemon):
        """A dict with type=reset and session_id triggers close_session_by_id."""
        daemon, session = loop_daemon

        reset_item = {
            "type": "reset",
            "session_id": "sess-abc-123",
        }
        await daemon.queue.put(reset_item)
        await daemon.queue.put(None)

        await daemon._message_loop()

        daemon.session_mgr.close_session_by_id.assert_called_once_with("sess-abc-123")

    @pytest.mark.asyncio
    async def test_sync_http_item_resolves_its_own_future(self, loop_daemon):
        """A queue item carrying a response_future answers that caller."""
        daemon, session = loop_daemon

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        response = _mock_response(text="http reply")

        http_item = {
            "talker": "operator",
            "sender": "agentctl",
            "text": "api question",
            "response_future": future,
        }
        await daemon.queue.put(http_item)
        await daemon.queue.put(None)

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._message_loop()

        # Future should be resolved
        assert future.done()
        result = future.result()
        assert result["reply"] == "http reply"

    @pytest.mark.asyncio
    async def test_empty_text_and_no_attachments_skipped(self, loop_daemon):
        """Messages with empty text and no attachments are skipped."""
        daemon, session = loop_daemon

        msg = {"text": "", "talker": "user", "sender": "nicolas"}
        await daemon.queue.put(msg)
        await daemon.queue.put(None)

        with patch("pipeline.run_agentic_loop") as mock_loop:
            await daemon._message_loop()

        # _process_message should NOT have been called (empty text, no attachments)
        mock_loop.assert_not_called()

    @pytest.mark.asyncio
    async def test_different_senders_are_each_processed(self, loop_daemon):
        """Messages from different senders are each processed."""
        daemon, session = loop_daemon

        msg1 = {"text": "Hello", "talker": "user", "sender": "alice"}
        msg2 = {"text": "World", "talker": "user", "sender": "bob"}
        await daemon.queue.put(msg1)
        await daemon.queue.put(msg2)
        await daemon.queue.put(None)

        response = _mock_response(text="ok", input_tokens=100, output_tokens=50)

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._message_loop()

        # Both senders should have been processed
        assert session.add_user_message.call_count >= 2

    @pytest.mark.asyncio
    async def test_dict_message_text_reaches_the_turn(self, loop_daemon):
        """A queued dict item's text is what the turn is given."""
        daemon, session = loop_daemon

        queue_item = {
            "talker": "system",
            "sender": "automation",
            "text": "queued message",
        }
        await daemon.queue.put(queue_item)
        await daemon.queue.put(None)

        response = _mock_response(text="ok", input_tokens=100, output_tokens=50)

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._message_loop()

        call_text = session.add_user_message.call_args[0][0]
        assert "queued message" in call_text

    @pytest.mark.asyncio
    async def test_reset_all_closes_every_session(self, loop_daemon):
        """Reset with all=True closes every session in session_mgr._index."""
        daemon, session = loop_daemon
        daemon.session_mgr._index = {
            "alice": MagicMock(),
            "bob": MagicMock(),
            "system": MagicMock(),
        }
        daemon.session_mgr.list_contacts = AsyncMock(
            return_value=["alice", "bob", "system"]
        )

        await daemon.queue.put({"type": "reset", "all": True})
        await daemon.queue.put(None)

        await daemon._message_loop()

        assert daemon.session_mgr.close_session.call_count == 3
        closed = {c.args[0] for c in daemon.session_mgr.close_session.call_args_list}
        assert closed == {"alice", "bob", "system"}

    @pytest.mark.asyncio
    async def test_reset_user_alias_resolves_contact(self, loop_daemon):
        """Reset with sender='user' resolves to first non-http: contact."""
        daemon, session = loop_daemon
        daemon.session_mgr._index = {
            "system:maintenance": MagicMock(),
            "operator:agentctl": MagicMock(),
            "user:Nicolas": MagicMock(),
        }
        daemon.session_mgr.list_contacts = AsyncMock(
            return_value=["system:maintenance", "operator:agentctl", "user:Nicolas"]
        )

        await daemon.queue.put({"type": "reset", "sender": "user"})
        await daemon.queue.put(None)

        await daemon._message_loop()

        daemon.session_mgr.close_session.assert_called_once_with("user:Nicolas")

    @pytest.mark.asyncio
    async def test_reset_unknown_sender_logs_warning(self, loop_daemon):
        """Reset for sender with no session -> close_session returns False."""
        daemon, session = loop_daemon
        daemon.session_mgr.close_session = AsyncMock(return_value=False)

        await daemon.queue.put({"type": "reset", "sender": "nobody"})
        await daemon.queue.put(None)

        await daemon._message_loop()

        daemon.session_mgr.close_session.assert_called_once_with("nobody")

    @pytest.mark.asyncio
    async def test_attachments_preserved_through_processing(self, loop_daemon):
        """Message attachments pass through to _process_message."""
        daemon, session = loop_daemon
        from attachments import Attachment

        att = Attachment(
            content_type="image/png",
            local_path="/tmp/a.png",
            filename="a.png",
            size=100,
        )
        msg = {
            "text": "pic",
            "talker": "user",
            "sender": "nicolas",
            "attachments": [att],
        }

        await daemon.queue.put(msg)
        await daemon.queue.put(None)

        with patch.object(
            daemon, "_process_message", new_callable=AsyncMock
        ) as mock_pm:
            await daemon._message_loop()

        mock_pm.assert_called_once()
        passed_atts = mock_pm.call_args.kwargs.get("attachments")
        assert passed_atts is not None
        assert len(passed_atts) == 1
        assert passed_atts[0].filename == "a.png"

    @pytest.mark.asyncio
    async def test_cancelled_error_exits_cleanly(self, loop_daemon):
        """CancelledError during queue.get exits the loop without crash."""
        daemon, session = loop_daemon

        call_count = 0
        original_get = daemon.queue.get

        async def cancelling_get():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise asyncio.CancelledError()
            return await original_get()

        with patch.object(daemon.queue, "get", side_effect=cancelling_get):
            await daemon._message_loop()

        # Loop exited without crash — running state unchanged by CancelledError
        # (CancelledError breaks out of while loop)


@pytest.mark.asyncio
async def test_a_queued_event_runs_as_soon_as_the_loop_takes_it(tmp_path):
    """A fire-and-forget event reaches its turn as soon as the loop dequeues it.

    Built on the real Config, not the fixture's mock, so a default that puts a
    wait in the path shows up here. The bound is 250 ms: orders of magnitude
    above the sub-millisecond an in-process stub turn costs, so a loaded host
    cannot reach it, and tight enough that any sub-second wait fails.
    """
    daemon = LucydDaemon(_make_config(tmp_path))
    daemon.pipeline = MagicMock()  # the loop takes only session locks from it
    daemon.pipeline.get_session_lock.return_value = asyncio.Lock()
    ran_at = []

    async def turn(**_):
        ran_at.append(time.monotonic())
        return True

    daemon._process_message = turn

    queued_at = time.monotonic()
    await daemon.queue.put(
        {"talker": "system", "sender": "automation", "text": "event"}
    )
    await daemon.queue.put(None)
    await daemon._message_loop()

    assert len(ran_at) == 1
    assert ran_at[0] - queued_at < 0.25


# ─── _build_sessions Tests ────────────────────────────────────────


class TestBuildSessions:
    """Tests for LucydDaemon._build_sessions()."""

    @pytest.mark.asyncio
    async def test_active_sessions(self, tmp_path, pool):
        """Returns session info from index and live sessions."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)

        # Mock session manager with index and live sessions
        daemon.session_mgr = MagicMock()
        the_index = {
            "alice": {"session_id": "s-1", "created_at": 1707000000},
            "bob": {"session_id": "s-2", "created_at": 1707001000},
        }
        daemon.session_mgr._index = the_index
        daemon.session_mgr.get_index = AsyncMock(return_value=the_index)
        live_session = MagicMock()
        live_session.messages = [{"role": "user"}, {"role": "agent"}]
        live_session.compaction_count = 1
        live_session.model = "primary"
        the_sessions = {"alice": live_session}
        daemon.session_mgr._sessions = the_sessions
        daemon.session_mgr.get_loaded = MagicMock(
            side_effect=lambda c: the_sessions.get(c)
        )

        # Mock provider for max_context_tokens
        daemon.provider = MagicMock()
        daemon.provider.capabilities.max_context_tokens = 200000

        result = await daemon._build_sessions()

        assert len(result) == 2
        alice = next(s for s in result if s["contact"] == "alice")
        assert alice["session_id"] == "s-1"
        assert alice["message_count"] == 2
        assert alice["compaction_count"] == 1
        assert alice["model"] == "primary"

        bob = next(s for s in result if s["contact"] == "bob")
        assert bob["session_id"] == "s-2"
        # build_session_info always includes enriched fields (defaults when no state)
        assert bob["message_count"] == 0
        assert bob["compaction_count"] == 0
        assert bob["context_tokens"] == 0
        assert bob["context_pct"] == 0
        assert "cost" in bob

    @pytest.mark.asyncio
    async def test_empty_sessions(self, tmp_path, pool):
        """No active sessions returns empty list."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)
        daemon.session_mgr = MagicMock()
        daemon.session_mgr._index = {}
        daemon.session_mgr.get_index = AsyncMock(return_value={})

        assert await daemon._build_sessions() == []

    @pytest.mark.asyncio
    async def test_no_session_manager(self, tmp_path, pool):
        """No session manager returns empty list."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)
        daemon.session_mgr = None

        assert await daemon._build_sessions() == []


# ─── Cost (metering integration) ─────────────────────────────────


class TestMeteringIntegration:
    """Verify daemon metering DB is wired correctly."""

    @pytest.mark.asyncio
    async def test_get_records_returns_data(self, tmp_path, pool):
        """metering_db.get_records() returns recorded data."""

        @dataclass
        class _Usage:
            input_tokens: int = 1000
            output_tokens: int = 500
            cache_read_tokens: int = 200
            cache_write_tokens: int = 50
            cache_write_1h_tokens: int = 0

        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)

        await daemon.metering_db.record(
            "s1", "test-model", "", _Usage(), [1.0, 1.0, 0.1]
        )

        result = await daemon.metering_db.get_records()
        assert len(result["records"]) == 1
        assert result["records"][0]["model"] == "test-model"
        assert result["records"][0]["cache_read_tokens"] == 200

    @pytest.mark.asyncio
    async def test_empty_db_returns_no_records(self, tmp_path, pool):
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)

        result = await daemon.metering_db.get_records()
        assert result["records"] == []


# ─── _reset_session Tests ────────────────────────────────────────


class TestResetSession:
    """Tests for the extracted _reset_session() method."""

    @pytest.mark.asyncio
    async def test_reset_all(self, tmp_path):
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        daemon.session_mgr = MagicMock()
        daemon.session_mgr._index = {"alice": {}, "bob": {}}
        daemon.session_mgr.list_contacts = AsyncMock(return_value=["alice", "bob"])
        daemon.session_mgr.close_session = AsyncMock(return_value=True)

        result = await daemon._reset_session("all")

        assert result["reset"] is True
        assert result["count"] == 2
        assert daemon.session_mgr.close_session.call_count == 2

    @pytest.mark.asyncio
    async def test_reset_by_uuid(self, tmp_path):
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        daemon.session_mgr = MagicMock()
        daemon.session_mgr.close_session_by_id = AsyncMock(return_value=True)

        sid = "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
        result = await daemon._reset_session(sid)

        assert result["reset"] is True
        assert result["type"] == "session_id"
        daemon.session_mgr.close_session_by_id.assert_called_once_with(sid)

    @pytest.mark.asyncio
    async def test_reset_by_id_flag(self, tmp_path):
        """by_id=True treats any string as session ID."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        daemon.session_mgr = MagicMock()
        daemon.session_mgr.close_session_by_id = AsyncMock(return_value=True)

        result = await daemon._reset_session("not-a-uuid", by_id=True)

        assert result["reset"] is True
        daemon.session_mgr.close_session_by_id.assert_called_once_with("not-a-uuid")

    @pytest.mark.asyncio
    async def test_reset_by_contact(self, tmp_path):
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        daemon.session_mgr = MagicMock()
        daemon.session_mgr.close_session = AsyncMock(return_value=True)

        result = await daemon._reset_session("alice")

        assert result["reset"] is True
        assert result["type"] == "contact"
        daemon.session_mgr.close_session.assert_called_once_with("alice")

    @pytest.mark.asyncio
    async def test_reset_user_targets_configured_user_session(self, tmp_path):
        """'user' alias always targets f'user:{config.user_name}'."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        daemon.session_mgr = MagicMock()
        daemon.session_mgr.close_session = AsyncMock(return_value=True)

        result = await daemon._reset_session("user")

        assert result["reset"] is True
        daemon.session_mgr.close_session.assert_called_once_with(
            f"user:{config.user_name}"
        )

    @pytest.mark.asyncio
    async def test_reset_user_missing_session_returns_not_found(self, tmp_path):
        """If no user:<name> session exists, reset reports not found."""
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        daemon.session_mgr = MagicMock()
        daemon.session_mgr.close_session = AsyncMock(return_value=False)

        result = await daemon._reset_session("user")

        assert result["reset"] is False

    @pytest.mark.asyncio
    async def test_reset_no_session_mgr(self, tmp_path):
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        daemon.session_mgr = None

        result = await daemon._reset_session("all")

        assert result["reset"] is False

    @pytest.mark.asyncio
    async def test_reset_unknown_contact(self, tmp_path):
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        daemon.session_mgr = MagicMock()
        daemon.session_mgr.close_session = AsyncMock(return_value=False)

        result = await daemon._reset_session("nobody")

        assert result["reset"] is False


# ─── _build_monitor Tests ────────────────────────────────────────


class TestBuildMonitor:
    """Tests for _build_monitor()."""

    def test_returns_in_memory_state(self, tmp_path):
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        daemon.provider = MagicMock()
        daemon.session_mgr = MagicMock()

        daemon._ensure_pipeline()
        daemon.pipeline._monitor_state.update(
            {
                "state": "thinking",
                "contact": "alice",
                "turn": 3,
            }
        )

        result = daemon._build_monitor()
        assert result["state"] == "thinking"
        assert result["contact"] == "alice"

    def test_default_state_is_idle(self, tmp_path):
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)

        result = daemon._build_monitor()
        assert result["state"] == "idle"

    def test_returns_copy_not_reference(self, tmp_path):
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        daemon.provider = MagicMock()
        daemon.session_mgr = MagicMock()
        daemon._ensure_pipeline()

        result = daemon._build_monitor()
        result["state"] = "corrupted"
        assert daemon.pipeline.monitor_state["state"] == "idle"


# ─── _build_history Tests ────────────────────────────────────────


class TestBuildHistory:
    """Tests for _build_history()."""

    @pytest.mark.asyncio
    async def test_returns_events(self, tmp_path, pool):
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)

        from session import SessionManager

        daemon.session_mgr = SessionManager(pool)

        # Create a session in the DB
        session = await daemon.session_mgr.get_or_create("test-contact", model="test")
        sid = session.id

        # Write a user event via the session
        await session.append_event(
            {
                "type": "message",
                "role": "user",
                "content": "test",
            }
        )

        result = await daemon._build_history(sid)
        assert result["session_id"] == sid
        assert len(result["events"]) == 1

    @pytest.mark.asyncio
    async def test_no_session_mgr(self, tmp_path, pool):
        config = _make_config(tmp_path)
        daemon = LucydDaemon(config)
        _attach_metering(daemon, pool)
        daemon.session_mgr = None

        result = await daemon._build_history("any")
        assert result["events"] == []


def test_run_refuses_to_start_without_a_database(tmp_path):
    """No database URL is a fatal startup error, not a warning.

    The daemon used to log a warning and carry on with ``pool=None``: every
    module below the pool then failed on first use, /status answered 500 so the
    entrypoint's readiness poll never passed, and the first message killed the
    daemon. It must refuse instead, and refuse before it takes the pid file.
    """
    from config import ConfigError

    config = _make_config(tmp_path)
    daemon = LucydDaemon(config)

    with patch.object(LucydDaemon, "_setup_logging", lambda self: None):
        with pytest.raises(ConfigError, match=r"\[database\] url_env"):
            asyncio.run(daemon.run())

    assert daemon.pool is None
    assert not (tmp_path / "state" / "lucyd.pid").exists()


async def test_persona_budget_measures_the_tools_md_this_start_wrote(
    tmp_path,
    pool,
    monkeypatch,
    caplog,
):
    """With TOOLS.md in the stable tier, the startup persona check measures the
    catalog this start generated, not the file the previous start left behind.

    ``_write_tools_md`` rewrites TOOLS.md during ``run()``; a budget check that
    ran before it measured the previous boot's file while the first turn's
    prompt carried the new one. The stale file here is a bare heading; the catalog
    this start writes carries a skill description sized to 65% of the window,
    so only a check that runs after the write reports the 50% warning.
    """
    import logging

    import db as lucyd_db
    from context import _estimate_tokens

    description = "catalog budget word " * 400
    max_ctx = int(_estimate_tokens(description) / 0.65)
    config = _make_config(
        tmp_path,
        agent={"context": {"stable": ["SOUL.md", "TOOLS.md"]}},
        database={"url_env": "LUCYD_TEST_RUN_DSN"},
        models={"primary": {"provider": "smoke-local", "max_context_tokens": max_ctx}},
        tools={"enabled": ["load_skill"], "plugins_dir": str(tmp_path / "no-plugins")},
        paths={"data_dir": str(tmp_path / "data")},
    )
    workspace = tmp_path / "workspace"
    (workspace / "TOOLS.md").write_text("# Tools\n")
    skill_dir = workspace / "skills" / "big-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: big-skill\ndescription: {description.strip()}\n---\nBody.\n"
    )
    # run() borrows the test pool: create_pool hands it over, close_pool is left
    # to the fixture's teardown.
    monkeypatch.setenv("LUCYD_TEST_RUN_DSN", "postgres://borrowed-test-pool")
    daemon = LucydDaemon(config)

    class _StopAfterStartupChecks(Exception):
        pass

    with (
        patch.object(LucydDaemon, "_setup_logging", lambda self: None),
        patch("lucyd.set_non_dumpable", lambda: None),
        patch.object(lucyd_db, "create_pool", AsyncMock(return_value=pool)),
        patch.object(lucyd_db, "close_pool", AsyncMock()),
        patch.object(
            LucydDaemon, "_ensure_pipeline", side_effect=_StopAfterStartupChecks
        ),
        caplog.at_level(logging.INFO, logger="lucyd"),
    ):
        with pytest.raises(_StopAfterStartupChecks):
            await daemon.run()

    assert (
        "- **big-skill**: catalog budget word" in (workspace / "TOOLS.md").read_text()
    )
    budget = [r for r in caplog.records if r.getMessage().startswith("Persona")]
    assert [r.levelno for r in budget] == [logging.WARNING], [
        r.getMessage() for r in budget
    ]
    assert "limited room" in budget[0].getMessage()
