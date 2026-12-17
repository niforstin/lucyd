"""Contract tests for _process_message and unit tests for extracted decisions.

Phase 2: Contract tests verify _process_message side effects through mocks.
Phase 3: Unit tests verify extracted pure functions directly.

Following LUCYD-ORCHESTRATOR-TESTING-MANUAL.md:
- _process_message returns whether the turn completed — everything else
  is verified through mock side effects
- Mock everything in the "What Must Be Mocked" table
- AsyncMock for channel and provider
- Uses _make_daemon_for_monitor pattern from test_monitor.py as template
"""

import asyncio
import time
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import anthropic
import httpx
import pytest

import operations as ops
from config import DEFAULT_PRONOUNS
from lucyd import LucydDaemon
from memory import RecallBlock

_TEST_DAEMONS: list[LucydDaemon] = []

# ─── Helpers ──────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _cleanup_daemon_memory_conns():
    yield
    while _TEST_DAEMONS:
        daemon = _TEST_DAEMONS.pop()
        conn = getattr(daemon, "_memory_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            daemon._memory_conn = None


def _deep_merge(base, overrides):
    for key, val in overrides.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
    return base


def _make_config(tmp_path, **overrides):
    """Build a complete Config for testing daemon methods."""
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
    _deep_merge(base, overrides)

    (tmp_path / "workspace").mkdir(exist_ok=True)
    (tmp_path / "workspace" / "SOUL.md").write_text("# Test Soul")
    (tmp_path / "state").mkdir(exist_ok=True)
    (tmp_path / "sessions").mkdir(exist_ok=True)

    return Config(base)


def _attach_truncate(session):
    """Mirror Session.truncate_messages' in-memory half on a mock session.

    pipeline._discard_diary_turn awaits it on every forced turn; the DELETE
    half needs a live pool and is covered in tests/test_session.py.
    """

    async def _truncate(count, *, reason):
        dropped = len(session.messages) - count
        if dropped <= 0:
            return 0
        del session.messages[count:]
        return dropped

    session.truncate_messages = AsyncMock(side_effect=_truncate)


def _attach_orphan_repair(session):
    """Mirror Session.repair_trailing_user_orphan's in-memory half on a mock session.

    pipeline._handle_agentic_error awaits it, so a bare MagicMock attribute
    raises TypeError; a no-op stub would make the orphan-removal assertions
    below pass vacuously. The DELETE half needs a live pool and is covered in
    tests/test_pipeline_error_rollback.py.
    """

    async def _repair():
        if session.messages and session.messages[-1]["role"] == "user":
            session.messages.pop()
            return True
        return False

    session.repair_trailing_user_orphan = AsyncMock(side_effect=_repair)


def _maintenance_pool() -> MagicMock:
    """A pool for a maintenance turn (sender ``maintenance``): its start reads the live
    facts naming a gone workspace path (``pipeline.MessagePipeline._carry_gone_paths``)."""
    return MagicMock(fetch=AsyncMock(return_value=[]))


def _make_daemon(tmp_path):
    """Build a daemon rigged for contract testing.

    Returns (daemon, provider, session).
    Based on _make_daemon_for_monitor in test_monitor.py.
    """
    state_dir = tmp_path / "state"
    state_dir.mkdir(exist_ok=True)

    config = _make_config(tmp_path)
    daemon = LucydDaemon(config)
    _TEST_DAEMONS.append(daemon)

    provider = MagicMock()
    provider.model = config.model_config("primary")["model"]
    provider.format_system = MagicMock(return_value=[])
    provider.format_messages = MagicMock(return_value=[])
    provider.format_tools = MagicMock(return_value=[])
    provider.capabilities.max_context_tokens = 200000
    provider.capabilities.supports_tools = True
    daemon.provider = provider
    daemon._providers = {"primary": provider}

    session = MagicMock()
    session.id = "test-session-001"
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
    _attach_truncate(session)

    daemon.session_mgr = MagicMock()
    daemon.session_mgr.get_or_create = AsyncMock(return_value=session)
    daemon.session_mgr.close_session = AsyncMock(return_value=True)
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

    daemon.config = MagicMock()
    daemon.config.state_dir = state_dir
    daemon.config.workspace = tmp_path / "workspace"
    daemon.config.data_dir = tmp_path / "data"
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
    daemon.config.agent_id = "test"
    daemon.config.silent_tokens = []
    daemon.config.compaction_threshold = 150000
    daemon.config.recall_max_dynamic_tokens = 1500
    daemon.config.always_on_skills = []
    daemon.config.context_watched_paths = []
    daemon.config.error_message = "Something went wrong."
    daemon.config.raw = MagicMock(return_value=0.0)
    daemon.config.compaction_max_tokens = 2048
    daemon.config.compaction_prompt = "Compact this."
    daemon.config.diary_index_days = 0
    daemon.config.user_tz = timezone.utc  # a MagicMock is not a tzinfo
    daemon.config.agent_name = "TestAgent"
    daemon.config.consolidation_enabled = False

    daemon.metering_db = None

    return daemon, provider, session


def _provider_error():
    """The SDK error ``run_agentic_loop`` re-raises once a 5xx outlives its retries.

    ``agentic._call_provider_with_retry`` re-raises the provider's own
    exception unchanged, so this is exactly what reaches the pipeline.
    """
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.InternalServerError(
        "Internal server error",
        response=httpx.Response(500, request=request),
        body=None,
    )


def _make_response(
    text="ok",
    stop_reason="end_turn",
    tool_calls=None,
    input_tokens=1000,
    output_tokens=100,
    cache_read_tokens=0,
    cache_write_tokens=0,
):
    """Build a mock LLMResponse."""
    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens
    usage.cache_read_tokens = cache_read_tokens
    usage.cache_write_tokens = cache_write_tokens
    usage.cache_write_1h_tokens = 0

    response = MagicMock()
    response.text = text
    response.stop_reason = stop_reason
    response.tool_calls = tool_calls or []
    response.usage = usage
    response.cost_limited = False
    response.recorded_nothing = False
    response.turns = 1
    response.attachments = []
    response.fallback_text = None
    return response


# ─── Phase 3: Extracted Function Unit Tests ──────────────────────


class TestBasicMessageFlow:
    """Contract: message in → reply delivered via channel."""

    @pytest.mark.asyncio
    async def test_reply_delivered_to_channel(self, tmp_path):
        """Provider response text is returned via response_future."""
        daemon, provider, session = _make_daemon(tmp_path)
        response = _make_response(text="Hello, Nicolas!")

        async def fake_loop(**kwargs):
            return response

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hi",
                sender="Nicolas",
                talker="user",
                channel="telegram",
                response_future=future,
            )

        result = future.result()
        assert result["reply"] == "Hello, Nicolas!"

    @pytest.mark.asyncio
    async def test_session_get_or_create_called(self, tmp_path):
        """get_or_create called with sender and model."""
        daemon, provider, session = _make_daemon(tmp_path)
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="alice",
                talker="user",
                channel="telegram",
            )

        daemon.session_mgr.get_or_create.assert_called_once_with(
            "user:alice", model="test-model"
        )

    @pytest.mark.asyncio
    async def test_session_model_updated_from_current_config(self, tmp_path):
        """Resumed session adopts the current primary model name.

        Prevents the schema-drift bug where sessions.sessions.model stayed
        empty forever because pipeline never propagated ctx.model_name.
        """
        daemon, provider, session = _make_daemon(tmp_path)
        session.model = ""  # Simulate a pre-fix session loaded from DB
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="alice",
                talker="user",
                channel="telegram",
            )

        assert session.model == "test-model"

    @pytest.mark.asyncio
    async def test_user_message_added_to_session(self, tmp_path):
        """add_user_message called with text containing timestamp."""
        daemon, provider, session = _make_daemon(tmp_path)
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="user",
                talker="user",
                channel="telegram",
            )

        session.add_user_message.assert_called_once()
        call_text = session.add_user_message.call_args[0][0]
        # Timestamp is prepended
        assert "hello" in call_text
        assert call_text.startswith("[")


class TestProviderErrorHandling:
    """Contract: provider/agentic loop errors → graceful error message, no crash."""

    @pytest.mark.asyncio
    async def test_error_sends_graceful_message(self, tmp_path):
        """Agentic loop raises → error returned via response_future."""
        daemon, provider, session = _make_daemon(tmp_path)

        async def fake_loop(**kwargs):
            raise RuntimeError("API connection failed")

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="user",
                talker="user",
                channel="telegram",
                response_future=future,
            )

        result = future.result()
        assert "error" in result

    @pytest.mark.asyncio
    async def test_error_does_not_crash(self, tmp_path):
        """Agentic loop raises → _process_message completes without raising."""
        daemon, provider, session = _make_daemon(tmp_path)

        async def fake_loop(**kwargs):
            raise ValueError("bad input")

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            # Should not raise
            await daemon._process_message(
                text="hello",
                sender="user",
                talker="user",
                channel="telegram",
            )

    @pytest.mark.asyncio
    async def test_error_no_delivery_for_system_source(self, tmp_path):
        """System source error → no crash, completes without raising."""
        daemon, provider, session = _make_daemon(tmp_path)

        async def fake_loop(**kwargs):
            raise RuntimeError("API down")

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="heartbeat",
                sender="system",
                talker="system",
            )

    @pytest.mark.asyncio
    async def test_failed_model_call_is_reported_to_the_caller(self, tmp_path):
        """A provider error is caught and rolled back — and the caller learns of it.

        In-process callers (the harvest, the maintenance pass) have no HTTP
        future to read; without the return value a failed turn looks done.
        """
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.pool = _maintenance_pool()

        async def fake_loop(**kwargs):
            raise _provider_error()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            completed = await daemon._process_message(
                text="brief",
                sender="maintenance",
                talker="system",
            )

        assert completed is False

    @pytest.mark.asyncio
    async def test_completed_turn_is_reported_to_the_caller(self, tmp_path):
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.pool = _maintenance_pool()

        async def fake_loop(**kwargs):
            return _make_response()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            completed = await daemon._process_message(
                text="brief",
                sender="maintenance",
                talker="system",
            )

        assert completed is True


class TestSilentTokenSuppression:
    """Contract: silent token replies are not delivered to channel."""

    @pytest.mark.asyncio
    async def test_silent_reply_not_delivered(self, tmp_path):
        """Reply matching silent_tokens → future resolved with silent=True."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.silent_tokens = ["HEARTBEAT_OK"]
        response = _make_response(text="HEARTBEAT_OK")

        async def fake_loop(**kwargs):
            return response

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="run heartbeat",
                sender="user",
                talker="user",
                channel="telegram",
                response_future=future,
            )

        result = future.result()
        assert result["silent"] is True

    @pytest.mark.asyncio
    async def test_non_silent_reply_delivered(self, tmp_path):
        """Reply not matching silent_tokens → future resolved with reply."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.silent_tokens = ["HEARTBEAT_OK"]
        response = _make_response(text="Here's your answer!")

        async def fake_loop(**kwargs):
            return response

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="user",
                talker="user",
                channel="telegram",
                response_future=future,
            )

        result = future.result()
        assert result["reply"] == "Here's your answer!"


class TestHardCompaction:
    """Contract: hard compaction triggers when session.needs_compaction is True."""

    @pytest.mark.asyncio
    async def test_compaction_triggered(self, tmp_path):
        """needs_compaction → compact_session called."""
        daemon, provider, session = _make_daemon(tmp_path)
        session.needs_compaction = MagicMock(return_value=True)
        session.last_input_tokens = 160000
        daemon.session_mgr.compact_session = AsyncMock()
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="user",
                talker="user",
                channel="telegram",
            )

        daemon.session_mgr.compact_session.assert_called_once()
        args = daemon.session_mgr.compact_session.call_args[0]
        assert args[0] is session
        assert args[1] is provider
        assert isinstance(args[2], str) and len(args[2]) > 0

    @pytest.mark.asyncio
    async def test_compaction_split_bounded_to_pre_turn_count(self, tmp_path):
        """compact_session receives split_within = the pre-turn message count,
        not the length inflated by the rows the agentic loop just appended."""
        daemon, provider, session = _make_daemon(tmp_path)
        session.needs_compaction = MagicMock(return_value=True)
        session.last_input_tokens = 160000
        daemon.session_mgr.compact_session = AsyncMock()
        response = _make_response()
        pre_loop_count: dict[str, int] = {}

        async def fake_loop(**kwargs):
            msgs = kwargs["messages"]
            pre_loop_count["n"] = len(msgs)
            for i in range(5):
                msgs.append(
                    {
                        "role": "agent",
                        "text": f"turn row {i}",
                        "usage": {"input_tokens": 1, "output_tokens": 1},
                    }
                )
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="user",
                talker="user",
                channel="telegram",
            )

        daemon.session_mgr.compact_session.assert_called_once()
        kwargs = daemon.session_mgr.compact_session.call_args.kwargs
        assert kwargs["split_within"] == pre_loop_count["n"]
        assert len(session.messages) == pre_loop_count["n"] + 5

    @pytest.mark.asyncio
    async def test_no_compaction_under_threshold(self, tmp_path):
        """needs_compaction=False → compact_session not called."""
        daemon, provider, session = _make_daemon(tmp_path)
        session.needs_compaction = MagicMock(return_value=False)
        daemon.session_mgr.compact_session = AsyncMock()
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="user",
                talker="user",
                channel="telegram",
            )

        daemon.session_mgr.compact_session.assert_not_called()


class TestHTTPFutureResolution:
    """Contract: HTTP response_future is resolved with reply."""

    @pytest.mark.asyncio
    async def test_future_resolved_with_reply(self, tmp_path):
        """response_future gets set_result with reply dict."""
        daemon, provider, session = _make_daemon(tmp_path)
        response = _make_response(text="answer", input_tokens=500, output_tokens=50)
        future = asyncio.get_event_loop().create_future()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="question",
                sender="api",
                talker="operator",
                response_future=future,
            )

        assert future.done()
        result = future.result()
        assert result["reply"] == "answer"
        assert result["session_id"] == "test-session-001"
        assert result["tokens"]["input"] == 500
        assert result["tokens"]["output"] == 50

    @pytest.mark.asyncio
    async def test_future_resolved_on_error(self, tmp_path):
        """On agentic loop error, future resolved with error dict."""
        daemon, provider, session = _make_daemon(tmp_path)
        future = asyncio.get_event_loop().create_future()

        async def fake_loop(**kwargs):
            raise RuntimeError("API exploded")

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="question",
                sender="api",
                talker="operator",
                response_future=future,
            )

        assert future.done()
        result = future.result()
        assert "error" in result

    @pytest.mark.asyncio
    async def test_future_resolved_for_silent_reply(self, tmp_path):
        """Silent reply → future still resolved (with silent=True)."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.silent_tokens = ["HEARTBEAT_OK"]
        response = _make_response(text="HEARTBEAT_OK")
        future = asyncio.get_event_loop().create_future()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="heartbeat",
                sender="system",
                talker="operator",
                response_future=future,
            )

        assert future.done()
        result = future.result()
        assert result["silent"] is True

    @pytest.mark.asyncio
    async def test_no_future_no_crash(self, tmp_path):
        """response_future=None → no crash."""
        daemon, provider, session = _make_daemon(tmp_path)
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="user",
                talker="user",
                channel="telegram",
                response_future=None,
            )


class TestMessagePersistence:
    """Contract: new messages from agentic loop are persisted."""

    @pytest.mark.asyncio
    async def test_assistant_messages_persisted(self, tmp_path):
        """Assistant messages appended by loop → add_assistant_message(persist_only=True) called."""
        daemon, provider, session = _make_daemon(tmp_path)
        response = _make_response(text="reply")

        async def fake_loop(**kwargs):
            # Simulate agentic loop appending messages
            kwargs["messages"].append({"role": "agent", "content": "reply"})
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="user",
                talker="user",
                channel="telegram",
            )

        session.add_assistant_message.assert_called_once_with(
            {"role": "agent", "content": "reply"}, persist_only=True
        )

    @pytest.mark.asyncio
    async def test_tool_results_persisted(self, tmp_path):
        """Tool result messages → add_tool_results(persist_only=True) called."""
        daemon, provider, session = _make_daemon(tmp_path)
        response = _make_response(text="reply")

        async def fake_loop(**kwargs):
            kwargs["messages"].append(
                {
                    "role": "tool_result",
                    "results": [
                        {"tool_call_id": "tc-1", "tool_name": "read", "content": "done"}
                    ],
                }
            )
            kwargs["messages"].append({"role": "agent", "content": "reply"})
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="user",
                talker="user",
                channel="telegram",
            )

        session.add_tool_results.assert_called_once_with(
            [{"tool_call_id": "tc-1", "tool_name": "read", "content": "done"}],
            persist_only=True,
        )

    @pytest.mark.asyncio
    async def test_state_saved_after_processing(self, tmp_path):
        """_save_state called after message processing."""
        daemon, provider, session = _make_daemon(tmp_path)
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="user",
                talker="user",
                channel="telegram",
            )

        session.save_state.assert_called()


# ─── Memory v2 Wiring Contract Tests ─────────────────────────────


class TestMemoryV2Wiring:
    """Contract: Memory v2 structured recall and consolidation wiring."""

    @pytest.mark.asyncio
    async def test_recall_injected_on_user_turn(self, tmp_path):
        """A user turn with consolidation enabled injects per-turn recall."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = True
        daemon._memory_interface = MagicMock()
        session.messages = []
        daemon.pool = MagicMock()
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        block = RecallBlock(
            priority=10,
            section="[Known facts]",
            entries=["nicolas — lives in: Portugal"],
        )
        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch(
                "pipeline.recall", new=AsyncMock(return_value=[block])
            ) as mock_recall:
                await daemon._process_message(
                    text="where do I live?",
                    sender="user",
                    talker="user",
                    channel="telegram",
                )

        mock_recall.assert_called_once()
        # The recalled block text becomes the turn trailer, never a system block
        recall_text = daemon.context_builder.build_turn_note.call_args.args[0]
        assert "nicolas — lives in: Portugal" in recall_text
        assert "extra_dynamic" not in daemon.context_builder.build.call_args.kwargs

    @pytest.mark.asyncio
    async def test_session_spawn_reports_ride_the_turn_trailer(self, tmp_path):
        """A report a sub-agent returned earlier in the session is named in the trailer."""
        daemon, provider, session = _make_daemon(tmp_path)
        session.messages = [
            {"role": "user", "content": "look into the tax form"},
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "t1",
                        "name": "sessions_spawn",
                        "arguments": {"prompt": "Research task — form 7B opt-in"},
                    }
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "t1",
                        "tool_name": "sessions_spawn",
                        "content": "# Report\nForm 7C.",
                    }
                ],
            },
            {"role": "agent", "text": "Found it."},
        ]
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="which form was it?",
                sender="user",
                talker="user",
                channel="telegram",
            )

        reports = daemon.context_builder.build_turn_note.call_args.kwargs["reports"]
        assert "Research task — form 7B opt-in" in reports

    @staticmethod
    def _held_line_daemon(tmp_path):
        """A daemon whose CONTEXT.md holds a Stripe line and whose session records the user's rows."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.user_pronouns = DEFAULT_PRONOUNS
        (daemon.config.workspace / "CONTEXT.md").write_text(
            "# CONTEXT.md\n\n## Holding for them\n\n"
            "- **The refund:** a partial refund can't go through a Stripe payment link.\n",
            encoding="utf-8",
        )

        async def record(text, **kwargs):
            session.messages.append(
                {
                    "role": "user",
                    "content": text,
                    "synthetic": kwargs.get("synthetic", False),
                    "_created_at": datetime.now(timezone.utc),
                }
            )

        session.add_user_message = AsyncMock(side_effect=record)
        return daemon, session

    @pytest.mark.asyncio
    async def test_a_held_line_the_users_message_names_rides_the_turn_trailer(
        self, tmp_path
    ):
        daemon, _ = self._held_line_daemon(tmp_path)
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="I set up the Stripe link today.",
                sender="testuser",
                talker="user",
                channel="telegram",
            )

        held = daemon.context_builder.build_turn_note.call_args.kwargs["held"]
        assert held.startswith("Lines you are holding for them in CONTEXT.md")
        assert "— their message names Stripe" in held

    @pytest.mark.asyncio
    async def test_the_diary_turn_carries_no_held_lines(self, tmp_path):
        """The nightly turn runs as talker=user after the user's last message; it is not their turn."""
        daemon, session = self._held_line_daemon(tmp_path)
        session.messages.append(
            {
                "role": "user",
                "content": "the Stripe link is live",
                "_created_at": datetime.now(timezone.utc),
            }
        )
        session.messages.append({"role": "agent", "text": "Noted."})
        daemon.session_mgr.compact_session = AsyncMock()
        daemon.pool = MagicMock()
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch(
                "operations.harvest_conversation",
                new_callable=AsyncMock,
                return_value={"ok_to_compact": True, "harvested": False},
            ):
                await daemon._process_message(
                    text="[AUTOMATED DAILY MAINTENANCE] write the diary",
                    sender="testuser",
                    talker="user",
                    force_compact=True,
                )

        assert daemon.context_builder.build_turn_note.call_args.kwargs["held"] == ""

    @pytest.mark.asyncio
    async def test_recall_keyed_to_user_message(self, tmp_path):
        """Recall is keyed to the current message — query == ctx.text."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = True
        daemon._memory_interface = MagicMock()
        session.messages = []
        daemon.pool = MagicMock()
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch(
                "pipeline.recall", new=AsyncMock(return_value=[])
            ) as mock_recall:
                await daemon._process_message(
                    text="what did we decide about the database?",
                    sender="user",
                    talker="user",
                    channel="telegram",
                )

        mock_recall.assert_called_once()
        assert (
            mock_recall.call_args.kwargs["query"]
            == "what did we decide about the database?"
        )

    @pytest.mark.asyncio
    async def test_recall_runs_on_subsequent_messages(self, tmp_path):
        """Per-turn recall runs on every user turn, not just the first."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = True
        daemon._memory_interface = MagicMock()
        # Mid-conversation: history already present
        session.messages = [
            {"role": "user", "content": "prior"},
            {"role": "agent", "text": "reply"},
        ]
        daemon.pool = MagicMock()
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch(
                "pipeline.recall", new=AsyncMock(return_value=[])
            ) as mock_recall:
                await daemon._process_message(
                    text="follow-up question",
                    sender="user",
                    talker="user",
                    channel="telegram",
                )

        mock_recall.assert_called_once()

    @pytest.mark.asyncio
    async def test_no_recall_when_consolidation_disabled(self, tmp_path):
        """consolidation_enabled=False → no recall."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = False
        daemon._memory_interface = MagicMock()
        session.messages = []
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch("pipeline.recall") as mock_recall:
                await daemon._process_message(
                    text="hello",
                    sender="user",
                    talker="user",
                    channel="telegram",
                )

        mock_recall.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_recall_for_non_user_talker(self, tmp_path):
        """Non-user talkers (system/operator/agent) carry their own context — no recall."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = True
        daemon._memory_interface = MagicMock()
        session.messages = []
        daemon.pool = _maintenance_pool()
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch("pipeline.recall") as mock_recall:
                await daemon._process_message(
                    text="post-deploy smoke test",
                    sender="maintenance",
                    talker="system",
                    channel=None,
                )

        mock_recall.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_recall_without_memory_interface(self, tmp_path):
        """No memory subsystem (memory tools disabled) → recall is skipped."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = True
        daemon._memory_interface = None
        session.messages = []
        daemon.pool = MagicMock()
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch("pipeline.recall") as mock_recall:
                await daemon._process_message(
                    text="hello",
                    sender="user",
                    talker="user",
                    channel="telegram",
                )

        mock_recall.assert_not_called()

    @pytest.mark.asyncio
    async def test_recall_failure_does_not_crash(self, tmp_path):
        """Recall failure is caught — the turn still completes and replies."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = True
        daemon._memory_interface = MagicMock()
        session.messages = []
        response = _make_response(text="reply despite recall failure")

        async def fake_loop(**kwargs):
            return response

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        daemon.pool = MagicMock()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch(
                "pipeline.recall", new=AsyncMock(side_effect=Exception("DB corrupt"))
            ):
                await daemon._process_message(
                    text="hello",
                    sender="user",
                    talker="user",
                    channel="telegram",
                    response_future=future,
                )

        # Should complete without crashing and deliver reply
        result = future.result()
        assert result["reply"] == "reply despite recall failure"

    @pytest.mark.asyncio
    async def test_pre_compaction_consolidation_called(self, tmp_path):
        """When needs_compaction and consolidation_enabled, consolidation runs before compact."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = True
        session.needs_compaction = MagicMock(return_value=True)
        session.last_input_tokens = 160000
        session.compaction_count = 0
        daemon.session_mgr.compact_session = AsyncMock()
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        daemon.pool = MagicMock()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch(
                "operations.harvest_conversation",
                new_callable=AsyncMock,
                return_value={"ok_to_compact": True, "harvested": True},
            ) as mock_harvest:
                await daemon._process_message(
                    text="hello",
                    sender="user",
                    talker="user",
                    channel="telegram",
                )

        mock_harvest.assert_called_once()
        # A threshold compaction is the context filling up mid-exchange — the
        # harvest brief must be told the conversation may go on.
        assert mock_harvest.await_args.kwargs["mid_conversation"] is True
        # Compaction should also proceed
        daemon.session_mgr.compact_session.assert_called_once()

    @pytest.mark.asyncio
    async def test_harvest_owns_the_span_gate(self, tmp_path):
        """The decline decision lives inside harvest_conversation, not here.

        Whether a span is real conversation or the agent's own scheduled
        output is read off the messages under the maintenance lock
        (consolidation.span_has_user_message) — not guessed from session
        state; the old caller-side empty-session proxy missed a session
        holding only the agent's own reach-out. The pipeline hands the
        session over unconditionally, and compaction still runs when the
        harvest declines (ok_to_compact stays True).
        """
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = True
        session.messages = []  # nothing in the session before this turn
        session.compaction_count = 0

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append(
                {"role": "user", "content": text, "synthetic": synthetic}
            )

        session.add_user_message = AsyncMock(side_effect=fake_add_user)
        daemon.session_mgr.compact_session = AsyncMock()
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        daemon.pool = MagicMock()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch(
                "operations.harvest_conversation",
                new_callable=AsyncMock,
                return_value={"ok_to_compact": True, "harvested": False},
            ) as mock_harvest:
                await daemon._process_message(
                    text="[AUTOMATED DAILY MAINTENANCE] write the diary",
                    sender="Nicolas",
                    talker="user",
                    force_compact=True,
                )

        mock_harvest.assert_awaited_once()
        assert "dispatch" not in mock_harvest.await_args.kwargs
        # The forced nightly compaction closes the day — the span is over.
        assert mock_harvest.await_args.kwargs["mid_conversation"] is False
        # The compaction half still runs — only the harvest turn was declined.
        daemon.session_mgr.compact_session.assert_called_once()

    @pytest.mark.asyncio
    async def test_consolidation_failure_blocks_compaction(self, tmp_path):
        """If consolidation fails, compaction is skipped to prevent fact loss."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = True
        session.needs_compaction = MagicMock(return_value=True)
        session.last_input_tokens = 160000
        session.compaction_count = 0
        daemon.session_mgr.compact_session = AsyncMock()
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        daemon.pool = MagicMock()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch(
                "operations.harvest_conversation",
                new_callable=AsyncMock,
                return_value={"ok_to_compact": False, "harvested": False},
            ):
                await daemon._process_message(
                    text="hello",
                    sender="user",
                    talker="user",
                    channel="telegram",
                )

        # Harvest failed (ok_to_compact False) — don't summarize unconsolidated messages
        daemon.session_mgr.compact_session.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_pre_compaction_consolidation_when_disabled(self, tmp_path):
        """When consolidation_enabled=False, no pre-compaction consolidation."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = False
        session.needs_compaction = MagicMock(return_value=True)
        session.last_input_tokens = 160000
        daemon.session_mgr.compact_session = AsyncMock()
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch(
                "operations.harvest_conversation", new_callable=AsyncMock
            ) as mock_harvest:
                await daemon._process_message(
                    text="hello",
                    sender="user",
                    talker="user",
                    channel="telegram",
                )

        mock_harvest.assert_not_called()
        # Compaction still proceeds
        daemon.session_mgr.compact_session.assert_called_once()

    @staticmethod
    def _compaction_bumping(session):
        """compact_session stand-in that moves compaction_count like the real one."""

        async def _fake(*args, **kwargs):
            session.compaction_count += 1

        return AsyncMock(side_effect=_fake)

    @pytest.mark.asyncio
    async def test_watermark_repointed_after_harvested_compaction(self, tmp_path):
        """A compaction the harvest cleared leaves a fully-consolidated list.

        The watermark must follow it onto the rewritten list, or the retained
        verbatim tail is re-presented to the next harvest.
        """
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = True
        session.needs_compaction = MagicMock(return_value=True)
        session.last_input_tokens = 160000
        session.compaction_count = 0
        daemon.session_mgr.compact_session = self._compaction_bumping(session)
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        daemon.pool = MagicMock()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch(
                "operations.harvest_conversation",
                new_callable=AsyncMock,
                return_value={"ok_to_compact": True, "harvested": True},
            ):
                with patch(
                    "operations.advance_consolidation_after_compaction",
                    new_callable=AsyncMock,
                ) as mock_advance:
                    await daemon._process_message(
                        text="hello",
                        sender="user",
                        talker="user",
                        channel="telegram",
                    )

        mock_advance.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_watermark_not_repointed_without_harvest(self, tmp_path):
        """No harvest ran, so the retained tail may be unconsolidated.

        Re-pointing the watermark here would mark those messages consolidated
        and lose their facts — strictly worse than re-presenting them.
        """
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = False
        session.needs_compaction = MagicMock(return_value=True)
        session.last_input_tokens = 160000
        session.compaction_count = 0
        daemon.session_mgr.compact_session = self._compaction_bumping(session)
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch(
                "operations.advance_consolidation_after_compaction",
                new_callable=AsyncMock,
            ) as mock_advance:
                await daemon._process_message(
                    text="hello",
                    sender="user",
                    talker="user",
                    channel="telegram",
                )

        mock_advance.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_watermark_not_repointed_when_compaction_no_ops(self, tmp_path):
        """compact_session returns early (too few messages, summarizer error).

        Nothing was rewritten, so there is no new list to re-point at and the
        harvest's own watermark already describes the session correctly.
        """
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = True
        session.needs_compaction = MagicMock(return_value=True)
        session.last_input_tokens = 160000
        session.compaction_count = 0
        daemon.session_mgr.compact_session = AsyncMock()  # no count bump
        response = _make_response()

        async def fake_loop(**kwargs):
            return response

        daemon.pool = MagicMock()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch(
                "operations.harvest_conversation",
                new_callable=AsyncMock,
                return_value={"ok_to_compact": True, "harvested": True},
            ):
                with patch(
                    "operations.advance_consolidation_after_compaction",
                    new_callable=AsyncMock,
                ) as mock_advance:
                    await daemon._process_message(
                        text="hello",
                        sender="user",
                        talker="user",
                        channel="telegram",
                    )

        mock_advance.assert_not_awaited()


class TestConsolidateOnClose:
    """Contract: session close callback fires the harvest."""

    @pytest.mark.asyncio
    async def test_consolidate_on_close_runs_harvest(self, tmp_path):
        """_consolidate_on_close dispatches the agentic harvest."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.pool = MagicMock()
        session.compaction_count = 0

        with patch(
            "operations.harvest_conversation",
            new_callable=AsyncMock,
            return_value={"ok_to_compact": True, "harvested": True},
        ) as mock_harvest:
            await daemon._consolidate_on_close(session)

        mock_harvest.assert_called_once()
        # A closing session's conversation is over — never "still in progress".
        assert mock_harvest.await_args.kwargs["mid_conversation"] is False


class TestFailedHarvestTurn:
    """A harvest whose model call fails has consolidated nothing.

    Runs the real ``harvest_conversation`` through the real pipeline; only the
    agentic loop is stubbed, and the harvest's turn raises the provider's own
    error. Compaction must not summarize the span away, and the consolidation
    watermark must not claim it.
    """

    _SPAN = [
        {"role": "user", "content": "we moved the picnic to the lake, 14 October"},
        {"role": "agent", "text": "noted — the lake, 14 October"},
    ]

    @staticmethod
    def _maintenance_session():
        """The ``system:maintenance`` session the harvest turn runs in."""
        maint = MagicMock()
        maint.id = "maintenance-session"
        maint.contact = "system:maintenance"
        maint.messages = []
        maint.prompt_sent = maint.prompt_seen = None
        maint.save_prompt = AsyncMock()
        maint.record_turn = AsyncMock()
        maint.last_input_tokens = 0
        maint.needs_compaction = MagicMock(return_value=False)
        maint.add_user_message = AsyncMock()
        maint.add_assistant_message = AsyncMock()
        maint.add_tool_results = AsyncMock()
        maint.save_state = AsyncMock()
        _attach_orphan_repair(maint)
        _attach_truncate(maint)
        return maint

    def _rig(self, tmp_path):
        """User session over the threshold with an unharvested span; empty watermark."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = True
        session.contact = "user:testuser"
        session.messages = [dict(m) for m in self._SPAN]
        session.needs_compaction = MagicMock(return_value=True)
        session.last_input_tokens = 160000
        session.compaction_count = 0

        def add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append(
                {"role": "user", "content": text, "synthetic": synthetic}
            )

        session.add_user_message = AsyncMock(side_effect=add_user)
        daemon.session_mgr.compact_session = AsyncMock()
        maint = self._maintenance_session()

        async def route(key, **_kwargs):
            return maint if key == "system:maintenance" else session

        daemon.session_mgr.get_or_create = AsyncMock(side_effect=route)

        pool = MagicMock()
        pool.fetchrow = AsyncMock(return_value=None)  # no consolidation_state row
        pool.fetch = AsyncMock(return_value=[])  # no episodes / facts on record
        pool.execute = AsyncMock()
        daemon.pool = pool
        return daemon, session

    @staticmethod
    def _watermark_writes(pool):
        return [
            c
            for c in pool.execute.await_args_list
            if "consolidation_state" in c.args[0]
        ]

    @staticmethod
    def _user_turn_then_failing_harvest(turns):
        """First loop call (the user's turn) completes; the second (the harvest) fails."""

        async def fake_loop(**kwargs):
            turns.append(kwargs)
            if len(turns) == 1:
                return _make_response()
            raise _provider_error()

        return fake_loop

    @pytest.mark.asyncio
    async def test_harvest_reports_not_ok_when_its_model_call_fails(self, tmp_path):
        daemon, session = self._rig(tmp_path)
        daemon._ensure_pipeline()

        async def fake_loop(**kwargs):
            raise _provider_error()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            result = await ops.harvest_conversation(
                session,
                daemon.config,
                daemon.pool,
                daemon._process_message,
                daemon.pipeline.get_session_lock,
                mid_conversation=True,
            )

        assert result == {"ok_to_compact": False, "harvested": False}
        assert self._watermark_writes(daemon.pool) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "force_compact", [False, True], ids=["threshold", "nightly_compact"]
    )
    async def test_failed_harvest_turn_blocks_compaction(self, tmp_path, force_compact):
        """Threshold compaction and the forced nightly one (``/compact``) alike."""
        daemon, session = self._rig(tmp_path)
        turns = []

        with patch(
            "pipeline.run_agentic_loop",
            side_effect=self._user_turn_then_failing_harvest(turns),
        ):
            completed = await daemon._process_message(
                text="hello",
                sender="testuser",
                talker="user",
                force_compact=force_compact,
                reply_to="silent",
            )

        assert len(turns) == 2  # the harvest was dispatched...
        daemon.session_mgr.compact_session.assert_not_called()
        assert self._watermark_writes(daemon.pool) == []
        assert session.messages[:2] == self._SPAN  # the span is still there to retry
        assert completed is True  # ...and the user's own turn went through


# ─── Error Recovery: Orphaned User Messages ──────────────────────


class TestErrorRecoveryOrphanedMessages:
    """Contract: agentic loop failure removes orphaned user message."""

    @pytest.mark.asyncio
    async def test_error_removes_orphaned_user_message(self, tmp_path):
        """Agentic loop error → orphaned user message popped from session."""
        daemon, provider, session = _make_daemon(tmp_path)

        # Make add_user_message actually append (real behavior)
        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        async def fake_loop(**kwargs):
            raise RuntimeError("API returned 400")

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="user",
                talker="user",
                channel="telegram",
            )

        # Session must NOT end with an orphaned user message
        assert not session.messages or session.messages[-1].get("role") != "user"
        # State must be saved after cleanup
        session.save_state.assert_called()

    @pytest.mark.asyncio
    async def test_error_preserves_prior_assistant_message(self, tmp_path):
        """Error cleanup only removes the trailing user message, not earlier ones."""
        daemon, provider, session = _make_daemon(tmp_path)

        # Pre-populate with a valid exchange
        session.messages = [
            {"role": "user", "content": "first"},
            {"role": "agent", "content": "reply"},
        ]

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        async def fake_loop(**kwargs):
            raise RuntimeError("API error")

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="second",
                sender="user",
                talker="user",
                channel="telegram",
            )

        # Prior exchange intact, orphaned user message removed
        assert len(session.messages) == 2
        assert session.messages[-1]["role"] == "agent"

    @pytest.mark.asyncio
    async def test_error_with_image_blocks_cleans_up(self, tmp_path):
        """Error with image attachments → image blocks restored AND user message popped."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.vision_max_image_bytes = 10 * 1024 * 1024
        daemon.config.vision_max_dimension = 1568

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        async def fake_loop(**kwargs):
            raise RuntimeError("API rejected image")

        # Create a tiny fake image
        img_path = tmp_path / "test.jpg"
        img_path.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)

        from attachments import Attachment

        att = Attachment(
            content_type="image/jpeg",
            filename="test.jpg",
            local_path=str(img_path),
            size=104,
        )

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="look at this",
                sender="user",
                talker="user",
                channel="telegram",
                attachments=[att],
            )

        # Orphaned user message removed despite image blocks
        assert not session.messages or session.messages[-1].get("role") != "user"

    @pytest.mark.asyncio
    async def test_second_message_after_error_succeeds(self, tmp_path):
        """After error recovery, next message processes normally (no consecutive-user crash)."""
        daemon, provider, session = _make_daemon(tmp_path)

        call_count = [0]

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="recovered!")

        async def fake_loop(**kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                raise RuntimeError("First call fails")
            return response

        loop = asyncio.get_running_loop()
        future1 = loop.create_future()
        future2 = loop.create_future()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            # First message — error
            await daemon._process_message(
                text="msg1",
                sender="user",
                talker="user",
                channel="telegram",
                response_future=future1,
            )
            # Second message — should succeed
            await daemon._process_message(
                text="msg2",
                sender="user",
                talker="user",
                channel="telegram",
                response_future=future2,
            )

        # Second call completed (loop was called twice)
        assert call_count[0] == 2
        # First call: error; second call: reply
        assert "error" in future1.result()
        assert future2.result()["reply"] == "recovered!"


# ─── Defense: Consecutive User Message Merge ─────────────────────


class TestConsecutiveUserMessageRejection:
    """Contract: consecutive user messages are rejected, not silently merged."""

    @pytest.mark.asyncio
    async def test_consecutive_user_message_rejected(self, tmp_path):
        """Adding a user message when last is already user → rejected."""
        daemon, provider, session = _make_daemon(tmp_path)

        session.messages = [{"role": "user", "content": "orphaned message"}]

        from session import ConsecutiveRoleError

        async def fake_add_user(
            text="",
            sender="",
            source="",
            synthetic=False,
            system_cue="",
            turn_changes="",
        ):
            raise ConsecutiveRoleError("test")

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        fut = asyncio.get_event_loop().create_future()
        await daemon._process_message(
            text="new message",
            sender="user",
            talker="user",
            channel="telegram",
            response_future=fut,
        )

        # Self-heals: the request is resolved with a clear error, not left hanging.
        assert fut.done()
        assert "consecutive user messages" in fut.result().get("error", "")

    @pytest.mark.asyncio
    async def test_normal_alternation_works(self, tmp_path):
        """Normal alternating user/assistant → message added successfully."""
        daemon, provider, session = _make_daemon(tmp_path)

        session.messages = [
            {"role": "user", "content": "first"},
            {"role": "agent", "text": "reply"},
        ]

        def fake_add_user(
            text="",
            sender="",
            source="",
            synthetic=False,
            system_cue="",
            turn_changes="",
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="ok")

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="second",
                sender="user",
                talker="user",
                channel="telegram",
            )

        session.add_user_message.assert_called_once()

    @pytest.mark.asyncio
    async def test_first_message_in_empty_session(self, tmp_path):
        """First message in empty session → no rejection."""
        daemon, provider, session = _make_daemon(tmp_path)
        session.messages = []

        def fake_add_user(
            text="",
            sender="",
            source="",
            synthetic=False,
            system_cue="",
            turn_changes="",
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="ok")

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="user",
                talker="user",
                channel="telegram",
            )

        session.add_user_message.assert_called_once()


# ─── Image Dimension Check ───────────────────────────────────────


# ─── Document Text Extraction ─────────────────────────────────────


class TestExtractDocumentText:
    """Unit tests for _extract_document_text."""

    def test_text_file_extracted(self, tmp_path):
        """Plain .txt file → content returned."""
        from attachments import extract_document_text as _extract_document_text

        f = tmp_path / "notes.txt"
        f.write_text("Hello, world!")
        result = _extract_document_text(
            str(f),
            "text/plain",
            "notes.txt",
            max_chars=30000,
            max_bytes=10_000_000,
            text_extensions=[".txt", ".md"],
        )
        assert result == "Hello, world!"

    def test_text_file_by_mime(self, tmp_path):
        """text/* MIME type → content returned even without matching extension."""
        from attachments import extract_document_text as _extract_document_text

        f = tmp_path / "data.unknown"
        f.write_text("MIME-based extraction")
        result = _extract_document_text(
            str(f),
            "text/csv",
            "data.unknown",
            max_chars=30000,
            max_bytes=10_000_000,
            text_extensions=[],  # no extension match
        )
        assert result == "MIME-based extraction"

    def test_truncation_at_max_chars(self, tmp_path):
        """Large text file truncated at max_chars."""
        from attachments import extract_document_text as _extract_document_text

        f = tmp_path / "big.txt"
        f.write_text("x" * 500)
        result = _extract_document_text(
            str(f),
            "text/plain",
            "big.txt",
            max_chars=100,
            max_bytes=10_000_000,
            text_extensions=[".txt"],
        )
        assert len(result) < 500
        assert result.startswith("x" * 100)
        assert "truncated at 100 chars" in result

    def test_non_readable_format_returns_none(self, tmp_path):
        """Unrecognized format (e.g. .psd) → None."""
        from attachments import extract_document_text as _extract_document_text

        f = tmp_path / "image.psd"
        f.write_bytes(b"\x00" * 100)
        result = _extract_document_text(
            str(f),
            "application/octet-stream",
            "image.psd",
            max_chars=30000,
            max_bytes=10_000_000,
            text_extensions=[".txt"],
        )
        assert result is None

    def test_file_too_large_returns_none(self, tmp_path):
        """File exceeding max_bytes → None."""
        from attachments import extract_document_text as _extract_document_text

        f = tmp_path / "huge.txt"
        f.write_bytes(b"x" * 200)
        result = _extract_document_text(
            str(f),
            "text/plain",
            "huge.txt",
            max_chars=30000,
            max_bytes=100,  # 100 bytes limit
            text_extensions=[".txt"],
        )
        assert result is None

    def test_pdf_returns_none(self, tmp_path):
        """PDF content type → None (PDFs handled by pdf_read tool, not extraction)."""
        from attachments import extract_document_text as _extract_document_text

        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF-1.4 fake")
        result = _extract_document_text(
            str(f),
            "application/pdf",
            "doc.pdf",
            max_chars=30000,
            max_bytes=10_000_000,
            text_extensions=[],
        )
        assert result is None

    def test_md_extension_extracted(self, tmp_path):
        """Markdown file matched by extension."""
        from attachments import extract_document_text as _extract_document_text

        f = tmp_path / "readme.md"
        f.write_text("# Hello\nWorld")
        result = _extract_document_text(
            str(f),
            "application/octet-stream",
            "readme.md",
            max_chars=30000,
            max_bytes=10_000_000,
            text_extensions=[".txt", ".md"],
        )
        assert result == "# Hello\nWorld"

    def test_empty_filename_uses_mime(self, tmp_path):
        """Empty filename → falls back to MIME type detection."""
        from attachments import extract_document_text as _extract_document_text

        f = tmp_path / "noname"
        f.write_text("plain text content")
        result = _extract_document_text(
            str(f),
            "text/plain",
            "",
            max_chars=30000,
            max_bytes=10_000_000,
            text_extensions=[],
        )
        assert result == "plain text content"


class TestDocumentExtractionIntegration:
    """Contract: document attachments are extracted or fall through to label."""

    @pytest.mark.asyncio
    async def test_text_document_injected(self, tmp_path):
        """Text file attachment → [document: file.txt] with content in text."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.documents_enabled = True
        daemon.config.documents_max_chars = 30000
        daemon.config.documents_max_file_bytes = 10_000_000
        daemon.config.documents_text_extensions = [".txt"]

        doc_path = tmp_path / "notes.txt"
        doc_path.write_text("Meeting notes here")

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="Got it")

        from attachments import Attachment

        att = Attachment(
            content_type="text/plain",
            local_path=str(doc_path),
            filename="notes.txt",
            size=doc_path.stat().st_size,
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="check this",
                sender="user",
                talker="user",
                channel="telegram",
                attachments=[att],
            )

        call_text = session.add_user_message.call_args[0][0]
        assert "[document: notes.txt, saved:" in call_text
        assert "Meeting notes here" in call_text

    @pytest.mark.asyncio
    async def test_non_readable_falls_to_label(self, tmp_path):
        """Non-extractable file → [attachment: file, type] label."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.documents_enabled = True
        daemon.config.documents_max_chars = 30000
        daemon.config.documents_max_file_bytes = 10_000_000
        daemon.config.documents_text_extensions = [".txt"]

        doc_path = tmp_path / "design.psd"
        doc_path.write_bytes(b"\x00" * 50)

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="ok")

        from attachments import Attachment

        att = Attachment(
            content_type="application/octet-stream",
            local_path=str(doc_path),
            filename="design.psd",
            size=50,
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="",
                sender="user",
                talker="user",
                channel="telegram",
                attachments=[att],
            )

        call_text = session.add_user_message.call_args[0][0]
        assert "[attachment: design.psd, application/octet-stream, saved:" in call_text

    @pytest.mark.asyncio
    async def test_documents_disabled_falls_to_label(self, tmp_path):
        """documents_enabled=False → all documents get label-only."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.documents_enabled = False

        doc_path = tmp_path / "readme.txt"
        doc_path.write_text("This should not be extracted")

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="ok")

        from attachments import Attachment

        att = Attachment(
            content_type="text/plain",
            local_path=str(doc_path),
            filename="readme.txt",
            size=doc_path.stat().st_size,
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="",
                sender="user",
                talker="user",
                channel="telegram",
                attachments=[att],
            )

        call_text = session.add_user_message.call_args[0][0]
        assert "[attachment: readme.txt, text/plain, saved:" in call_text
        assert "This should not be extracted" not in call_text

    @pytest.mark.asyncio
    async def test_oversized_document_falls_to_label(self, tmp_path):
        """File exceeding max_file_bytes → label-only."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.documents_enabled = True
        daemon.config.documents_max_chars = 30000
        daemon.config.documents_max_file_bytes = 50  # very small limit
        daemon.config.documents_text_extensions = [".txt"]

        doc_path = tmp_path / "big.txt"
        doc_path.write_text("x" * 200)

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="ok")

        from attachments import Attachment

        att = Attachment(
            content_type="text/plain",
            local_path=str(doc_path),
            filename="big.txt",
            size=200,
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="",
                sender="user",
                talker="user",
                channel="telegram",
                attachments=[att],
            )

        call_text = session.add_user_message.call_args[0][0]
        assert "[attachment: big.txt, text/plain, saved:" in call_text

    @pytest.mark.asyncio
    async def test_extraction_error_falls_to_label(self, tmp_path):
        """Extraction exception → graceful fallback to label."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.documents_enabled = True
        daemon.config.documents_max_chars = 30000
        daemon.config.documents_max_file_bytes = 10_000_000
        daemon.config.documents_text_extensions = [".txt"]

        doc_path = tmp_path / "bad.txt"
        doc_path.write_text("content")

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="ok")

        from attachments import Attachment

        att = Attachment(
            content_type="text/plain",
            local_path=str(doc_path),
            filename="bad.txt",
            size=7,
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            with patch(
                "pipeline.extract_document_text", side_effect=OSError("disk error")
            ):
                await daemon._process_message(
                    text="",
                    sender="user",
                    talker="user",
                    channel="telegram",
                    attachments=[att],
                )

        call_text = session.add_user_message.call_args[0][0]
        assert "[attachment: bad.txt, text/plain, saved:" in call_text


# ─── PDF Label Emission ──────────────────────────────────────────


class TestPdfLabelEmission:
    """PDFs get a label only — the path plus the back-room hand-off, no inline read."""

    @pytest.mark.asyncio
    async def test_pdf_gets_label_with_path(self, tmp_path):
        """PDF attachment → [pdf: filename, saved: /path] label."""
        daemon, provider, session = _make_daemon(tmp_path)

        pdf_path = tmp_path / "report.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="ok")

        from attachments import Attachment

        att = Attachment(
            content_type="application/pdf",
            local_path=str(pdf_path),
            filename="report.pdf",
            size=100,
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="check this",
                sender="user",
                talker="user",
                channel="telegram",
                attachments=[att],
            )

        call_text = session.add_user_message.call_args[0][0]
        assert "[pdf: report.pdf, saved:" in call_text
        assert str(pdf_path) in call_text
        # File contents are a sub-agent's job, never an instruction to read the
        # file inline: a "use pdf_read to extract text" hint in the user's
        # message would sit after the workspace's rule and win over it.
        assert "use pdf_read to extract text" not in call_text
        assert call_text.endswith(
            "— back-room work: a sub-agent reads it with pdf_read or ocr "
            "and hands back what matters]"
        )

    @pytest.mark.asyncio
    async def test_pdf_label_regardless_of_documents_enabled(self, tmp_path):
        """PDF label emitted even when documents_enabled=False."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.documents_enabled = False

        pdf_path = tmp_path / "report.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="ok")

        from attachments import Attachment

        att = Attachment(
            content_type="application/pdf",
            local_path=str(pdf_path),
            filename="report.pdf",
            size=100,
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="",
                sender="user",
                talker="user",
                channel="telegram",
                attachments=[att],
            )

        call_text = session.add_user_message.call_args[0][0]
        assert "[pdf: report.pdf, saved:" in call_text

    @pytest.mark.asyncio
    async def test_pdf_detected_by_extension(self, tmp_path):
        """PDF detected by .pdf extension even with generic MIME type."""
        daemon, provider, session = _make_daemon(tmp_path)

        pdf_path = tmp_path / "report.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="ok")

        from attachments import Attachment

        att = Attachment(
            content_type="application/octet-stream",
            local_path=str(pdf_path),
            filename="report.pdf",
            size=100,
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="",
                sender="user",
                talker="user",
                channel="telegram",
                attachments=[att],
            )

        call_text = session.add_user_message.call_args[0][0]
        assert "[pdf: report.pdf, saved:" in call_text

    @pytest.mark.asyncio
    async def test_pdf_no_text_extraction_attempted(self, tmp_path):
        """PDF attachment does not call extract_document_text."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.documents_enabled = True
        daemon.config.documents_max_chars = 30000
        daemon.config.documents_max_file_bytes = 10_000_000

        pdf_path = tmp_path / "doc.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="ok")

        from attachments import Attachment

        att = Attachment(
            content_type="application/pdf",
            local_path=str(pdf_path),
            filename="doc.pdf",
            size=100,
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            with patch("pipeline.extract_document_text") as mock_extract:
                await daemon._process_message(
                    text="",
                    sender="user",
                    talker="user",
                    channel="telegram",
                    attachments=[att],
                )

        mock_extract.assert_not_called()
        call_text = session.add_user_message.call_args[0][0]
        assert "[pdf: doc.pdf, saved:" in call_text


# ─── Image Dimension Check ───────────────────────────────────────


@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("PIL"),
    reason="Pillow not installed",
)
class TestImageFitting:
    """Verify _fit_image scales dimensions and reduces quality."""

    def test_dimensions_scaled_down(self):
        """Image exceeding max_dimension is scaled to fit."""
        from io import BytesIO

        from PIL import Image

        from attachments import fit_image as _fit_image

        img = Image.new("RGB", (10000, 5000), color="red")
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=95)
        data = buf.getvalue()

        result = _fit_image(data, "image/jpeg", 5 * 1024 * 1024, 1568)
        with Image.open(BytesIO(result)) as fitted:
            assert max(fitted.size) <= 1568

    def test_small_image_unchanged(self):
        """Image within all limits is returned as-is."""
        from io import BytesIO

        from PIL import Image

        from attachments import fit_image as _fit_image

        img = Image.new("RGB", (800, 600), color="blue")
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=90)
        data = buf.getvalue()

        result = _fit_image(data, "image/jpeg", 5 * 1024 * 1024, 1568)
        assert result == data

    def test_jpeg_quality_reduction(self):
        """Large JPEG gets quality reduced to fit under byte limit."""
        # Create a noisy image that compresses poorly
        import random
        from io import BytesIO

        from PIL import Image

        from attachments import fit_image as _fit_image

        img = Image.new("RGB", (1500, 1200))
        pixels = img.load()
        rng = random.Random(42)
        for y in range(1200):
            for x in range(1500):
                pixels[x, y] = (
                    rng.randint(0, 255),
                    rng.randint(0, 255),
                    rng.randint(0, 255),
                )
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=98)
        data = buf.getvalue()

        # Set a tight limit so quality reduction kicks in
        limit = len(data) // 2
        result = _fit_image(data, "image/jpeg", limit, 1568)
        assert len(result) <= limit

    def test_png_too_large_raises(self):
        """PNG that can't be compressed raises _ImageTooLarge."""
        from io import BytesIO

        from PIL import Image

        from attachments import fit_image as _fit_image, ImageTooLarge as _ImageTooLarge

        img = Image.new("RGB", (1000, 800), color="red")
        buf = BytesIO()
        img.save(buf, format="PNG")
        data = buf.getvalue()

        # Set absurdly low limit — PNG is lossless, can't reduce quality
        with pytest.raises(_ImageTooLarge):
            _fit_image(data, "image/png", 100, 1568)

    def test_b64_size_check_catches_inflated_png(self):
        """PNG that's <= max_bytes raw but > max_bytes base64 must raise.

        Regression for a silent drop: Anthropic's
        image size cap is enforced on the base64-encoded payload, not the
        raw bytes. A 4.9 MiB raw PNG produces ~6.5 MiB base64 and is
        rejected by the API. fit_image must compare in encoded space so
        such an image surfaces as ImageTooLarge instead of silently
        flowing through to the provider.
        """
        import random
        from io import BytesIO

        from PIL import Image

        from attachments import fit_image as _fit_image, ImageTooLarge as _ImageTooLarge

        # Build a noisy PNG that won't compress well — 1200x1200 random RGB
        # lands at ~4.3 MiB raw / ~5.7 MiB base64, the bug's exact zone.
        img = Image.new("RGB", (1200, 1200))
        pixels = img.load()
        rng = random.Random(42)
        for y in range(1200):
            for x in range(1200):
                pixels[x, y] = (
                    rng.randint(0, 255),
                    rng.randint(0, 255),
                    rng.randint(0, 255),
                )
        buf = BytesIO()
        img.save(buf, format="PNG")
        data = buf.getvalue()

        # Confirm the bug shape: raw fits, base64 doesn't.
        raw_len = len(data)
        b64_len = ((raw_len + 2) // 3) * 4
        assert raw_len <= 5 * 1024 * 1024, (
            f"test fixture must be <=5MiB raw; got {raw_len}"
        )
        assert b64_len > 5 * 1024 * 1024, (
            f"test fixture must be >5MiB base64; got {b64_len}"
        )

        # Old behavior: returned data silently (raw <= max_bytes).
        # New behavior: raises because base64 exceeds the cap.
        with pytest.raises(_ImageTooLarge):
            _fit_image(data, "image/png", 5 * 1024 * 1024, 1568)

    def test_png_exif_chunk_of_repeated_markers_is_refused_within_a_second(self):
        """A PNG whose eXIf chunk repeats the 6-byte Exif marker is refused in well under a second.

        fit_image runs on the daemon's event loop and exif_transpose reads the
        EXIF; Pillow up to 12.3.0 stripped each marker by copying the rest of
        the chunk (GHSA-g4qv-2jxx-769h), so a 900 KB chunk took seconds of CPU.
        Pillow 13 strips at most two markers and reads the third as the TIFF
        header, which it refuses: _process_image reports the file unreadable.
        """
        import struct
        import zlib

        from attachments import fit_image as _fit_image

        def chunk(kind: bytes, body: bytes) -> bytes:
            return (
                struct.pack(">I", len(body))
                + kind
                + body
                + struct.pack(">I", zlib.crc32(kind + body))
            )

        data = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"eXIf", b"Exif\x00\x00" * 150_000)
            + chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
            + chunk(b"IEND", b"")
        )

        start = time.monotonic()
        with pytest.raises(SyntaxError, match="not a TIFF file"):
            _fit_image(data, "image/png", 5 * 1024 * 1024, 1568)
        elapsed = time.monotonic() - start

        assert elapsed < 1.0, f"fit_image took {elapsed:.2f}s on a 1x1 PNG"

    def test_phone_photo_scaled_to_max_dimension(self):
        """4000x3000 phone photo gets scaled to 1568px longest side."""
        from io import BytesIO

        from PIL import Image

        from attachments import fit_image as _fit_image

        img = Image.new("RGB", (4000, 3000), color="green")
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=90)
        data = buf.getvalue()

        result = _fit_image(data, "image/jpeg", 5 * 1024 * 1024, 1568)
        with Image.open(BytesIO(result)) as fitted:
            assert max(fitted.size) <= 1568
            # Aspect ratio preserved
            assert abs(fitted.size[0] / fitted.size[1] - 4 / 3) < 0.01

    def test_custom_max_dimension(self):
        """Custom max_dimension=768 scales a 1024x768 image."""
        from io import BytesIO

        from PIL import Image

        from attachments import fit_image as _fit_image

        img = Image.new("RGB", (1024, 768), color="yellow")
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=90)
        data = buf.getvalue()

        result = _fit_image(data, "image/jpeg", 5 * 1024 * 1024, 768)
        with Image.open(BytesIO(result)) as fitted:
            assert max(fitted.size) <= 768

    @pytest.mark.asyncio
    async def test_oversized_image_sent_after_fitting(self, tmp_path):
        """Integration: oversized image is fitted and sent, not rejected."""
        from PIL import Image

        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.vision_max_image_bytes = 5 * 1024 * 1024
        daemon.config.vision_max_dimension = 1568

        img = Image.new("RGB", (10000, 8000), color="green")
        img_path = tmp_path / "huge.jpg"
        img.save(str(img_path), format="JPEG", quality=95)

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="I see green")

        from attachments import Attachment

        att = Attachment(
            content_type="image/jpeg",
            local_path=str(img_path),
            filename="huge.jpg",
            size=img_path.stat().st_size,
        )

        with patch("pipeline.run_agentic_loop", return_value=response):
            await daemon._process_message(
                text="look",
                sender="user",
                talker="user",
                channel="telegram",
                attachments=[att],
            )

        call_text = session.add_user_message.call_args[0][0]
        assert "[image, saved:" in call_text
        assert "too large" not in call_text


# ─── Message-Level Retry ─────────────────────────────────────────


# ─── Auto-close system sessions ─────────────────────────────────


class TestAutoCloseSystemSessions:
    """System-sourced sessions are one-shot — auto-closed after processing."""

    @pytest.mark.asyncio
    async def test_system_source_triggers_close(self, tmp_path):
        """talker='system' → close_session called after processing."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.pool = _maintenance_pool()
        daemon.session_mgr.close_session = AsyncMock(return_value=True)
        response = _make_response(text="done")

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="maintain",
                sender="maintenance",
                talker="system",
            )

        daemon.session_mgr.close_session.assert_called_once_with("system:maintenance")

    @pytest.mark.asyncio
    async def test_telegram_source_not_closed(self, tmp_path):
        """source='telegram' → close_session NOT called."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.session_mgr.close_session = AsyncMock(return_value=True)
        response = _make_response(text="hello")

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hi",
                sender="Nicolas",
                talker="user",
                channel="telegram",
            )

        daemon.session_mgr.close_session.assert_not_called()

    @pytest.mark.asyncio
    async def test_http_source_not_closed(self, tmp_path):
        """source='http' → close_session NOT called (HTTP has follow-ups)."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.session_mgr.close_session = AsyncMock(return_value=True)
        response = _make_response(text="ok")

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="check",
                sender="http-n8n",
                talker="operator",
            )

        daemon.session_mgr.close_session.assert_not_called()

    @pytest.mark.asyncio
    async def test_cli_source_not_closed(self, tmp_path):
        """source='cli' → close_session NOT called."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.session_mgr.close_session = AsyncMock(return_value=True)
        response = _make_response(text="ok")

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hello",
                sender="Claudio",
                talker="operator",
            )

        daemon.session_mgr.close_session.assert_not_called()

    @pytest.mark.asyncio
    async def test_system_error_still_closes(self, tmp_path):
        """Agentic loop error → system session still auto-closed to prevent accumulation."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.pool = _maintenance_pool()
        daemon.session_mgr.close_session = AsyncMock(return_value=True)

        async def fake_loop(**kwargs):
            raise RuntimeError("API down")

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="maintain",
                sender="maintenance",
                talker="system",
            )

        # System sessions must auto-close even on error — otherwise they
        # accumulate messages and blow past context limits on next trigger.
        daemon.session_mgr.close_session.assert_awaited_once_with("system:maintenance")


# ─── Primary Sender Routing ─────────────────────────────────────


class TestEphemeralAutoClose:
    """system/agent sessions auto-close after processing."""

    @pytest.mark.asyncio
    async def test_fresh_system_session_still_autoclosed(self, tmp_path):
        """System events creating fresh sessions still auto-close."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.pool = _maintenance_pool()
        # No pre-existing sessions
        daemon.session_mgr._sessions = {}
        daemon.session_mgr._index = {}
        response = _make_response(text="done")

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="maintain",
                sender="maintenance",
                talker="system",
            )

        daemon.session_mgr.close_session.assert_called_once_with("system:maintenance")

    @pytest.mark.asyncio
    async def test_error_path_fresh_session_still_autoclosed(self, tmp_path):
        """Error path: fresh system session still auto-closed."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.pool = _maintenance_pool()
        daemon.session_mgr._sessions = {}
        daemon.session_mgr._index = {}

        async def fake_loop(**kwargs):
            raise RuntimeError("API down")

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="maintain",
                sender="maintenance",
                talker="system",
            )

        daemon.session_mgr.close_session.assert_awaited_once_with("system:maintenance")

    @pytest.mark.asyncio
    async def test_telegram_source_unaffected(self, tmp_path):
        """Telegram messages never auto-close regardless of pre-existence."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.session_mgr._sessions = {"Nicolas": session}
        daemon.session_mgr._index = {"Nicolas": {"session_id": session.id}}
        response = _make_response(text="hello")

        async def fake_loop(**kwargs):
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="hi",
                sender="Nicolas",
                talker="user",
                channel="telegram",
            )

        daemon.session_mgr.close_session.assert_not_called()


# ─── Forced Compact ─────────────────────────────────────────────


class TestForcedCompact:
    """Tests for _handle_compact and force_compact flag."""

    @pytest.mark.asyncio
    async def test_handle_compact_runs_diary_with_no_open_session(self, tmp_path):
        """The diary turn runs on a quiet night and leaves no session behind.

        The weekly reset closes the user session on purpose and nothing
        re-opens it until the user messages, so gating the whole pass on a live
        session lost the diary, the MEMORY.md upkeep and the CONTEXT.md
        refresh on every quiet night.
        """
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.session_mgr._index = {}
        daemon.session_mgr.has_session = AsyncMock(return_value=False)
        # list_contacts already returns [] from _make_daemon defaults
        daemon._process_message = AsyncMock()

        result = await daemon._handle_compact()

        assert result["status"] == "completed"
        assert result["session"] == session.id

        daemon._process_message.assert_awaited_once()
        call_kwargs = daemon._process_message.call_args.kwargs
        assert call_kwargs["session_key"] == f"user:{daemon.config.user_name}"
        assert call_kwargs["talker"] == "user"

        # A session opened purely to carry the diary turn must not survive it —
        # leaving it open silently repeals the weekly reset.
        daemon.session_mgr.close_session.assert_awaited_once_with(
            f"user:{daemon.config.user_name}"
        )

    @pytest.mark.asyncio
    async def test_handle_compact_reports_a_failed_diary_turn(self, tmp_path):
        """A diary turn whose model call failed is not reported as completed.

        A reader of ``status`` in lucyd-compact.log checks that the diary
        ran; "completed" either way would hide a failure.
        """
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.session_mgr.has_session = AsyncMock(return_value=False)
        daemon._process_message = AsyncMock(return_value=False)

        result = await daemon._handle_compact()

        assert result["status"] == "failed"
        daemon.session_mgr.close_session.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_handle_compact_targets_user_key_not_other_sessions(self, tmp_path):
        """Only user:* is targeted — other live sessions don't redirect the pass."""
        daemon, provider, session = _make_daemon(tmp_path)
        evo_session = MagicMock()
        evo_session.messages = [{"role": "user"}] * 100
        daemon.session_mgr._index = {
            "system:maintenance": evo_session,
            "system:automation": evo_session,
        }
        daemon.session_mgr.list_contacts = AsyncMock(
            return_value=["system:maintenance", "system:automation"]
        )
        daemon.session_mgr.has_session = AsyncMock(return_value=False)
        daemon._process_message = AsyncMock()

        result = await daemon._handle_compact()

        assert result["status"] == "completed"
        call_kwargs = daemon._process_message.call_args.kwargs
        assert call_kwargs["session_key"] == f"user:{daemon.config.user_name}"

    @pytest.mark.asyncio
    async def test_handle_compact_labels_its_cost_daily_maintenance(self, tmp_path):
        """The diary turn must be separable from conversation in metering.

        It dispatches as the user, into the user's own session, so every row
        it writes reads as something the user typed. Without its own call_type
        the autonomous-vs-human spend split cannot be computed at all.
        """
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.session_mgr.has_session = AsyncMock(return_value=False)
        daemon._process_message = AsyncMock()

        await daemon._handle_compact()

        call_kwargs = daemon._process_message.call_args.kwargs
        assert call_kwargs["call_type"] == "daily_maintenance"
        # The session is deliberately NOT moved — the compaction half needs
        # the real user session, so call_type is the only separator.
        assert call_kwargs["session_key"] == f"user:{daemon.config.user_name}"

    @pytest.mark.asyncio
    async def test_handle_compact_leaves_preexisting_session_open(self, tmp_path):
        """A live user session is compacted in place — the pass never closes it."""
        daemon, provider, session = _make_daemon(tmp_path)
        user_key = f"user:{daemon.config.user_name}"
        daemon.session_mgr.has_session = AsyncMock(return_value=True)
        daemon.session_mgr.list_contacts = AsyncMock(return_value=[user_key])
        daemon._process_message = AsyncMock()

        result = await daemon._handle_compact()

        assert result["status"] == "completed"
        daemon._process_message.assert_awaited_once()
        daemon.session_mgr.close_session.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_handle_compact_targets_single_user_session(self, tmp_path):
        """Compact targets the single user session, ignoring any other sessions."""
        daemon, provider, session = _make_daemon(tmp_path)

        user_session = MagicMock()
        user_session.messages = [{"role": "user"}] * 50
        user_session.id = "user-sess"
        user_session.compaction_count = 0

        user_key = f"user:{daemon.config.user_name}"
        daemon.session_mgr._index = {user_key: {"session_id": "user-sess"}}
        daemon.session_mgr.list_contacts = AsyncMock(return_value=[user_key])
        daemon.session_mgr.get_or_create = AsyncMock(return_value=user_session)

        async def the_night(
            **_: object,
        ) -> bool:  # the turn compacts the 50 rows it owes
            user_session.compaction_count += 1
            return True

        daemon._process_message = AsyncMock(side_effect=the_night)

        result = await daemon._handle_compact()
        assert result["status"] == "completed"
        assert result["session"] == "user-sess"

        daemon._process_message.assert_awaited_once()
        call_kwargs = daemon._process_message.call_args.kwargs
        assert call_kwargs["force_compact"] is True
        assert call_kwargs["sender"] == daemon.config.user_name
        assert call_kwargs["talker"] == "user"

    @pytest.mark.asyncio
    async def test_an_empty_diary_prompt_dispatches_no_turn_and_still_compacts(
        self, tmp_path
    ):
        """An unset diary_prompt must not buy a turn, and must not cost the compaction.

        ``[behavior.compaction] diary_prompt`` defaults to "". Sent unchecked
        it reaches the model as the ``[timestamp]`` ``_setup_session`` prefixes
        and nothing else — a paid turn carrying no instruction. The compaction
        is the half the nightly cron exists for and is owed either way.
        """
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.diary_prompt = ""
        daemon.config.consolidation_enabled = False
        daemon.session_mgr.has_session = AsyncMock(return_value=True)
        daemon.session_mgr.compact_session = AsyncMock()

        with patch("pipeline.run_agentic_loop") as agentic_loop:
            result = await daemon._handle_compact()

        agentic_loop.assert_not_called()
        session.add_user_message.assert_not_awaited()
        daemon.session_mgr.compact_session.assert_awaited_once()
        assert result == {"status": "completed", "session": session.id}

    @pytest.mark.asyncio
    async def test_an_empty_diary_prompt_is_logged_with_its_config_key(
        self, tmp_path, caplog
    ):
        """An operator who wanted a diary learns from the log why there is none."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.diary_prompt = ""
        daemon.config.consolidation_enabled = False
        daemon.session_mgr.has_session = AsyncMock(return_value=True)
        daemon.session_mgr.compact_session = AsyncMock()

        with caplog.at_level("INFO", logger="lucyd"):
            await daemon._handle_compact()

        assert any(
            "[behavior.compaction] diary_prompt" in r.getMessage()
            for r in caplog.records
        ), [r.getMessage() for r in caplog.records]

    @pytest.mark.asyncio
    async def test_compaction_only_still_harvests_before_it_summarizes(self, tmp_path):
        """A diary-less night gets the whole compaction, not a stripped one.

        Compaction destroys conversation and the harvest is what rescues the
        facts out of it first; dropping the turn must not drop that half. It
        also still runs as an ended day (``mid_conversation=False``), which is
        how the brief grades what it finds.
        """
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.diary_prompt = ""
        daemon.config.consolidation_enabled = True
        daemon.pool = MagicMock()
        daemon.session_mgr.has_session = AsyncMock(return_value=True)
        session.compaction_count = 0
        order: list[str] = []
        harvest_kwargs: dict = {}

        async def fake_harvest(*args, **kwargs):
            order.append("harvest")
            harvest_kwargs.update(kwargs)
            return {"ok_to_compact": True, "harvested": False}

        async def fake_compact(*args, **kwargs):
            order.append("compact")

        daemon.session_mgr.compact_session = AsyncMock(side_effect=fake_compact)

        with (
            patch("pipeline.run_agentic_loop") as agentic_loop,
            patch("operations.harvest_conversation", side_effect=fake_harvest),
        ):
            await daemon._handle_compact()

        agentic_loop.assert_not_called()
        assert order == ["harvest", "compact"]
        assert harvest_kwargs["mid_conversation"] is False

    @pytest.mark.asyncio
    async def test_a_configured_diary_prompt_runs_the_turn_exactly_as_before(
        self, tmp_path
    ):
        """The configured path is untouched: the turn carries the compaction.

        A deployment with a diary prompt must see the same single dispatch,
        with the same text, envelope and cost label — and must never take the
        compaction-only path, whose compaction runs outside a turn.
        """
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.diary_prompt = (
            "Write a memory log for {date} to memory/{date}.md."
        )
        daemon.session_mgr.has_session = AsyncMock(return_value=True)
        daemon._process_message = AsyncMock(return_value=True)
        daemon._ensure_pipeline()
        daemon.pipeline.compact_only = AsyncMock()

        result = await daemon._handle_compact()

        today = datetime.now(daemon.config.user_tz).date().isoformat()
        daemon._process_message.assert_awaited_once()
        call_kwargs = daemon._process_message.call_args.kwargs
        assert (
            call_kwargs["text"]
            == f"Write a memory log for {today} to memory/{today}.md."
        )
        assert call_kwargs["sender"] == daemon.config.user_name
        assert call_kwargs["talker"] == "user"
        assert call_kwargs["force_compact"] is True
        assert call_kwargs["reply_to"] == "silent"
        assert call_kwargs["session_key"] == f"user:{daemon.config.user_name}"
        assert call_kwargs["call_type"] == "daily_maintenance"
        daemon.pipeline.compact_only.assert_not_awaited()
        assert result == {"status": "completed", "session": session.id}

    @pytest.mark.asyncio
    async def test_force_compact_triggers_compaction_under_threshold(self, tmp_path):
        """force_compact=True triggers compaction even under token threshold."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = False
        # Session is under compaction threshold
        session.needs_compaction = MagicMock(return_value=False)
        session.last_input_tokens = 10000

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append(
                {"role": "user", "content": text, "synthetic": synthetic}
            )

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="diary written")

        async def fake_loop(**kwargs):
            session.messages.append(response.to_internal_message("test-model"))
            return response

        compacted = []

        captured_prompts = []

        async def fake_compact(sess, prov, prompt, **kwargs):
            compacted.append(True)
            captured_prompts.append(prompt)

        daemon.session_mgr.compact_session = AsyncMock(side_effect=fake_compact)
        daemon.config.compaction_prompt = (
            "Compact for {agent_name}, limit {max_tokens}."
        )
        daemon.config.compaction_max_tokens = 2048

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="Write diary",
                sender="Nicolas",
                talker="system",
                force_compact=True,
            )

        assert len(compacted) == 1, "Compaction should fire despite under threshold"
        assert "2048" in captured_prompts[0], (
            "max_tokens placeholder should be resolved"
        )
        assert "{max_tokens}" not in captured_prompts[0], (
            "placeholder should not remain raw"
        )

    @pytest.mark.asyncio
    async def test_force_compact_marks_the_user_row_synthetic(self, tmp_path):
        """The diary cron's prompt lands as role='user' without the user having
        written anything — the pipeline must mark it framework-authored, or the
        idle measure reads the cron as the user talking (at most ~20 h of
        reportable silence, however long they were actually gone)."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = False
        session.needs_compaction = MagicMock(return_value=False)

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append(
                {"role": "user", "content": text, "synthetic": synthetic}
            )

        session.add_user_message = AsyncMock(side_effect=fake_add_user)
        response = _make_response(text="diary written")

        async def fake_loop(**kwargs):
            session.messages.append(response.to_internal_message("test-model"))
            return response

        daemon.session_mgr.compact_session = AsyncMock()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="Write diary",
                sender="Nicolas",
                talker="user",
                force_compact=True,
            )
        assert session.add_user_message.call_args.kwargs["synthetic"] is True

    @pytest.mark.asyncio
    async def test_ordinary_turn_is_not_marked_synthetic(self, tmp_path):
        """A real inbound message must never carry the framework-authored mark."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = False
        session.needs_compaction = MagicMock(return_value=False)

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append(
                {"role": "user", "content": text, "synthetic": synthetic}
            )

        session.add_user_message = AsyncMock(side_effect=fake_add_user)
        response = _make_response(text="hey you")

        async def fake_loop(**kwargs):
            session.messages.append(response.to_internal_message("test-model"))
            return response

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="evening",
                sender="Nicolas",
                talker="user",
            )
        assert session.add_user_message.call_args.kwargs["synthetic"] is False

    @pytest.mark.asyncio
    async def test_force_compact_does_not_auto_close(self, tmp_path):
        """force_compact=True with source=system should NOT auto-close session."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = False
        session.needs_compaction = MagicMock(return_value=False)

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append(
                {"role": "user", "content": text, "synthetic": synthetic}
            )

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="done")

        async def fake_loop(**kwargs):
            session.messages.append(response.to_internal_message("test-model"))
            return response

        daemon.session_mgr.compact_session = AsyncMock()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="compact diary",
                sender="Nicolas",
                talker="system",
                force_compact=True,
            )

        # Should NOT auto-close — this is the primary session
        daemon.session_mgr.close_session.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_force_compact_with_consolidation(self, tmp_path):
        """force_compact=True runs pre-compaction consolidation."""
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = True
        daemon.pool = MagicMock()
        session.needs_compaction = MagicMock(return_value=False)
        session.compaction_count = 0

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append(
                {"role": "user", "content": text, "synthetic": synthetic}
            )

        session.add_user_message = AsyncMock(side_effect=fake_add_user)

        response = _make_response(text="done")

        async def fake_loop(**kwargs):
            session.messages.append(response.to_internal_message("test-model"))
            return response

        daemon.session_mgr.compact_session = AsyncMock()

        consolidation_called = []

        async def fake_harvest(*args, **kwargs):
            consolidation_called.append(True)
            return {"ok_to_compact": True, "harvested": False}

        with (
            patch("pipeline.run_agentic_loop", side_effect=fake_loop),
            patch("operations.harvest_conversation", side_effect=fake_harvest),
        ):
            await daemon._process_message(
                text="compact diary",
                sender="Nicolas",
                talker="system",
                force_compact=True,
            )

        assert len(consolidation_called) == 1

    # ── The diary turn leaves no rows behind ──

    @staticmethod
    def _diary_turn_rows():
        """What the diary loop appends: a tool call, its result, the close."""
        return [
            {
                "role": "agent",
                "text": "",
                "tool_calls": [{"id": "d0", "name": "write", "arguments": {}}],
                "usage": {"input_tokens": 100, "output_tokens": 5},
            },
            {
                "role": "tool_result",
                "results": [
                    {"tool_call_id": "d0", "tool_name": "write", "content": "ok"}
                ],
            },
            {
                "role": "agent",
                "text": "diary written",
                "usage": {"input_tokens": 100, "output_tokens": 5},
            },
        ]

    def _rig_forced_turn(self, tmp_path, prior):
        daemon, provider, session = _make_daemon(tmp_path)
        daemon.config.consolidation_enabled = False
        session.needs_compaction = MagicMock(return_value=False)
        session.compaction_count = 0
        session.messages = list(prior)

        def fake_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append(
                {"role": "user", "content": text, "synthetic": synthetic}
            )

        session.add_user_message = AsyncMock(side_effect=fake_add_user)
        response = _make_response(text="diary written")

        async def fake_loop(**kwargs):
            session.messages.extend(self._diary_turn_rows())
            return response

        return daemon, session, fake_loop

    @pytest.mark.asyncio
    async def test_force_compact_discards_the_diary_turn_before_compaction(
        self, tmp_path
    ):
        """After the forced turn the session holds exactly what it held before
        it: the prompt and every row the diary loop appended are gone, and the
        compaction ran over that list — not over the turn."""
        prior = [
            {"role": "user", "content": "evening"},
            {
                "role": "agent",
                "text": "hey",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        ]
        daemon, session, fake_loop = self._rig_forced_turn(tmp_path, prior)
        seen_by_compaction = []

        async def fake_compact(sess, prov, prompt, **kwargs):
            seen_by_compaction.append(list(sess.messages))

        daemon.session_mgr.compact_session = AsyncMock(side_effect=fake_compact)

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="[AUTOMATED DAILY MAINTENANCE] write the diary",
                sender="Nicolas",
                talker="user",
                force_compact=True,
            )

        assert session.messages == prior
        session.truncate_messages.assert_awaited_once_with(2, reason="diary_turn")
        assert seen_by_compaction == [prior]
        # The rows were persisted (events on record) before being discarded.
        assert session.add_assistant_message.await_count == 2
        assert session.add_tool_results.await_count == 1

    @pytest.mark.asyncio
    async def test_force_compact_discard_precedes_the_harvest(self, tmp_path):
        """The harvest reads the session after the discard, so the diary turn
        never forms a span."""
        prior = [
            {"role": "user", "content": "evening"},
            {
                "role": "agent",
                "text": "hey",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        ]
        daemon, session, fake_loop = self._rig_forced_turn(tmp_path, prior)
        daemon.config.consolidation_enabled = True
        daemon.pool = MagicMock()
        daemon.session_mgr.compact_session = AsyncMock()
        seen_by_harvest = []

        async def fake_harvest(sess, *args, **kwargs):
            seen_by_harvest.append(list(sess.messages))
            return {"ok_to_compact": True, "harvested": False}

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with patch("operations.harvest_conversation", side_effect=fake_harvest):
                await daemon._process_message(
                    text="[AUTOMATED DAILY MAINTENANCE] write the diary",
                    sender="Nicolas",
                    talker="user",
                    force_compact=True,
                )

        assert seen_by_harvest == [prior]

    @pytest.mark.asyncio
    async def test_force_compact_on_an_empty_session_leaves_it_empty(self, tmp_path):
        """The quiet-night shape after the weekly reset: the diary opens the
        session for its own turn only, and nothing of it remains."""
        daemon, session, fake_loop = self._rig_forced_turn(tmp_path, [])
        daemon.session_mgr.compact_session = AsyncMock()

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="[AUTOMATED DAILY MAINTENANCE] write the diary",
                sender="Nicolas",
                talker="user",
                force_compact=True,
            )

        assert session.messages == []
        session.truncate_messages.assert_awaited_once_with(0, reason="diary_turn")

    @pytest.mark.asyncio
    async def test_ordinary_turn_keeps_its_rows(self, tmp_path):
        """A live turn's rows survive — the discard is
        the forced path's alone."""
        prior = [
            {"role": "user", "content": "evening"},
            {
                "role": "agent",
                "text": "hey",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        ]
        daemon, session, fake_loop = self._rig_forced_turn(tmp_path, prior)

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            await daemon._process_message(
                text="what did we say?",
                sender="Nicolas",
                talker="user",
            )

        session.truncate_messages.assert_not_awaited()
        assert len(session.messages) == len(prior) + 1 + 3
        assert session.messages[2]["role"] == "user"
        assert session.messages[2]["synthetic"] is False
        assert session.messages[2]["content"].endswith("what did we say?")
        assert session.messages[-1]["text"] == "diary written"

    @pytest.mark.asyncio
    async def test_force_compact_refuses_to_discard_a_non_prompt_row(self, tmp_path):
        """The discard is destructive: if the row it would cut from is not the
        synthetic prompt, it fails loud instead of truncating conversation."""
        prior = [
            {"role": "user", "content": "evening"},
            {
                "role": "agent",
                "text": "hey",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        ]
        daemon, session, fake_loop = self._rig_forced_turn(tmp_path, prior)
        daemon.session_mgr.compact_session = AsyncMock()

        def unmarked_add_user(
            text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
        ):
            session.messages.append({"role": "user", "content": text})

        session.add_user_message = AsyncMock(side_effect=unmarked_add_user)

        with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
            with pytest.raises(RuntimeError, match="refusing to discard"):
                await daemon._process_message(
                    text="[AUTOMATED DAILY MAINTENANCE] write the diary",
                    sender="Nicolas",
                    talker="user",
                    force_compact=True,
                )

        session.truncate_messages.assert_not_awaited()
        daemon.session_mgr.compact_session.assert_not_called()


# ─── Log Injection Prevention ────────────────────────────────────


class TestLogSafeSanitizer:
    """Verify lucyd module re-exports _log_safe from log_utils."""

    def test_reexports_log_safe(self):
        from lucyd import _log_safe
        from log_utils import _log_safe as canonical

        assert _log_safe is canonical
