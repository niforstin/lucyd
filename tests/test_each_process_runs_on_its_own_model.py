"""Each process that calls a model runs on the ``[models.<name>]`` section of its role.

Two sides (a deployment can let one model drive the persona and another, more
capable one the agent's thinking). The persona side is ``[models.primary]``:
it speaks to the user and writes in the agent's own voice (its turns, the diary,
the compaction summary, the reminders and self-tasks that speak to the user). The
mind side is ``[models.routing] mind``: it thinks behind the agent and never
speaks to the user (the maintenance pass and the harvest, the helpers). A role
runs on its own route when one is set, else on its side; an unset mind is
primary, so a config without routes runs everything on primary.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import maintain_state
import operations as ops
from config import MODEL_ROLES, Config, ConfigError
from context import ContextBuilder
from lucyd import LucydDaemon, PriorityMessageQueue
from pipeline import MessagePipeline
from providers import CacheScope, CostContext, ModelCapabilities
from providers.smoke_local import SmokeLocalProvider
from session import SessionManager
from tools import ToolRegistry
from tests.test_daemon_integration import _make_config
from tests.test_maintain import (
    _config as _maintain_config,
)
from tests.test_maintain import (
    _lock_factory,
    _pool,
    _session_mgr,
    data_dir,  # noqa: F401
    workspace,  # noqa: F401
)

_PERSONA_ROLES = sorted(r for r, side in MODEL_ROLES.items() if side == "persona")
_MIND_ROLES = sorted(r for r, side in MODEL_ROLES.items() if side == "mind")

_THINK = {
    "provider": "smoke-local",
    "model": "think-model",
    "cost_per_mtok": [7.0, 30.0],
    "currency": "EUR",
}
_CHEAP = {
    "provider": "smoke-local",
    "model": "cheap-model",
    "cost_per_mtok": [0.1, 0.4],
    "currency": "EUR",
}
_KEYLESS = {
    "provider": "anthropic",
    "model": "keyless-model",
    "api_key_env": "LUCYD_TEST_ABSENT_KEY",
    "cost_per_mtok": [99.0, 99.0],
}


def _config(minimal_toml_data: dict[str, Any], routing: dict[str, Any]) -> Config:
    data = minimal_toml_data
    data["models"]["think"] = dict(_THINK)
    data["models"]["cheap"] = dict(_CHEAP)
    data["models"]["routing"] = routing
    return Config(data)


# ─── Config: which section a role names ──────────────────────────


class TestARoleRunsOnItsSideUnlessRouted:
    def test_the_sides_are_the_persona_and_the_mind(self):
        assert set(MODEL_ROLES.values()) == {"persona", "mind"}
        assert {"diary", "compaction", "scheduled"} <= set(_PERSONA_ROLES)
        assert {"maintain", "subagent", "subagent_deep"} <= set(_MIND_ROLES)

    @pytest.mark.parametrize("role", _PERSONA_ROLES)
    def test_a_persona_role_runs_on_primary_whatever_the_mind(
        self, minimal_toml_data, role
    ):
        config = _config(minimal_toml_data, {"mind": "think"})
        assert config.model_section(role) == "primary"

    @pytest.mark.parametrize("role", _MIND_ROLES)
    def test_a_mind_role_runs_on_the_mind_route(self, minimal_toml_data, role):
        config = _config(minimal_toml_data, {"mind": "think"})
        assert config.model_section(role) == "think"

    @pytest.mark.parametrize("role", sorted(MODEL_ROLES))
    def test_without_routes_every_role_runs_on_primary(self, minimal_toml_data, role):
        config = _config(minimal_toml_data, {})
        assert config.model_section(role) == "primary"

    def test_a_roles_own_route_wins_over_its_side(self, minimal_toml_data):
        config = _config(
            minimal_toml_data,
            {"mind": "think", "subagent": "cheap", "diary": "think"},
        )
        assert config.model_section("subagent") == "cheap"
        assert config.model_section("subagent_deep") == "think"
        assert config.model_section("diary") == "think"
        assert config.model_section("compaction") == "primary"

    def test_primary_is_primary(self, minimal_toml_data):
        config = _config(minimal_toml_data, {"mind": "think"})
        assert config.model_section("primary") == "primary"


class TestARouteThatCannotWorkRefusesTheConfig:
    @pytest.mark.parametrize(
        "routing",
        [
            {"diaries": "think"},  # a typo: no such role
            {"subagent": {"deep": "think"}},  # TOML's subagent.deep = …
            {"primary": "think"},  # the persona side is [models.primary] itself
        ],
    )
    def test_a_key_that_names_no_role(self, minimal_toml_data, routing):
        with pytest.raises(ConfigError, match=r"\[models\.routing\]"):
            _config(minimal_toml_data, routing)

    @pytest.mark.parametrize("section", ["opus", "", "routing", "embeddings"])
    def test_a_value_that_names_no_chat_model_section(self, minimal_toml_data, section):
        if section == "embeddings":
            minimal_toml_data["models"]["embeddings"] = {
                "provider": "openai",
                "model": "text-embedding-3-small",
                "base_url": "http://embed.test/v1",
            }
        with pytest.raises(ConfigError, match=r"\[models\.routing\] maintain"):
            _config(minimal_toml_data, {"maintain": section})

    def test_a_route_to_primary_is_valid(self, minimal_toml_data):
        config = _config(minimal_toml_data, {"subagent": "primary", "mind": "think"})
        assert config.model_section("subagent") == "primary"


# ─── The daemon: provider and billing per role ───────────────────


@pytest.fixture
def make_daemon(minimal_toml_data, tmp_path, tmp_workspace, monkeypatch):
    monkeypatch.delenv("LUCYD_TEST_ABSENT_KEY", raising=False)
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)

    def _make(routing: dict[str, Any]) -> LucydDaemon:
        data = minimal_toml_data
        data["agent"]["workspace"] = str(tmp_workspace)
        data["paths"] = {"data_dir": str(tmp_path / "data")}
        data["models"]["keyless"] = dict(_KEYLESS)
        daemon = LucydDaemon(_config(data, routing))
        daemon._init_provider()
        return daemon

    return _make


class TestTheDaemonBuildsEachRolesProvider:
    @pytest.mark.parametrize("role", _MIND_ROLES)
    def test_the_mind_route_answers_and_bills_every_mind_role(self, make_daemon, role):
        daemon = make_daemon({"mind": "think"})

        assert daemon.get_provider(role).model == "think-model"
        cost = daemon.cost_context_for(role, "s-1", "agentic")
        assert (cost.model_name, cost.cost_rates) == ("think-model", [7.0, 30.0])

    @pytest.mark.parametrize("role", _PERSONA_ROLES)
    def test_a_persona_role_stays_on_primary_beside_a_mind_route(
        self, make_daemon, role
    ):
        daemon = make_daemon({"mind": "think"})

        assert daemon.get_provider(role) is daemon.provider

    def test_an_unusable_mind_route_runs_and_bills_on_primary(self, make_daemon):
        daemon = make_daemon({"mind": "keyless"})

        assert daemon.get_provider("maintain") is daemon.provider
        cost = daemon.cost_context_for("maintain", "s-2", "agentic")
        assert cost.model_name == daemon.config.model_config("primary")["model"]


class TestAQueuedTurnRunsOnTheRoleOfWhatItIs:
    """A reminder or self-task fires as an agent:self turn (``tools.reminder``)."""

    @staticmethod
    async def _roles(tmp_path: Path, items: list[dict[str, Any]]) -> dict[str, str]:
        roles: dict[str, str] = {}

        async def turn(*, text: str, role: str = "primary", **_: object) -> bool:
            roles[text] = role
            return True

        daemon = LucydDaemon(_make_config(tmp_path))
        daemon.pipeline = AsyncMock()
        daemon.pipeline.get_session_lock = lambda _key: asyncio.Lock()
        daemon.pipeline.error_counts = {}
        daemon._process_message = turn  # type: ignore[method-assign]
        for item in items:
            await daemon.queue.put(item)
        await daemon.queue.put(None)
        await asyncio.wait_for(daemon._message_loop(), timeout=5.0)
        return roles

    @pytest.mark.asyncio
    async def test_a_reminder_or_self_task_runs_on_the_scheduled_role(self, tmp_path):
        roles = await self._roles(
            tmp_path,
            [
                {"talker": "agent", "sender": "self", "text": "[Reminder] call"},
                {"talker": "agent", "sender": "self", "text": "[Scheduled task] x"},
            ],
        )
        assert roles == {
            "[Reminder] call": "scheduled",
            "[Scheduled task] x": "scheduled",
        }

    @pytest.mark.asyncio
    async def test_any_other_queued_turn_runs_on_primary(self, tmp_path):
        roles = await self._roles(
            tmp_path,
            [
                {"talker": "system", "sender": "automation", "text": "smoke"},
                {"talker": "system", "sender": "error", "text": "delivery failed"},
                {"talker": "agent", "sender": "other", "text": "a2a"},
            ],
        )
        assert set(roles.values()) == {"primary"}


# ─── The pipeline: a turn on its role's model ────────────────────


class _Model(SmokeLocalProvider):
    """An offline model with a cache lifetime, recording what it was sent."""

    def __init__(self, name: str, lifetime: float, window: int = 0) -> None:
        super().__init__(
            model=name,
            reply_text="done",
            capabilities=ModelCapabilities(
                supports_tools=False, max_context_tokens=window
            ),
        )
        self.lifetime = lifetime
        self.systems: list[list[dict[str, str]]] = []

    def cache_lifetime(self, scope: CacheScope) -> float:
        return self.lifetime

    def format_system(
        self, blocks: list[dict[str, str]], *, cache_scope: CacheScope = "loop"
    ) -> Any:
        self.systems.append([dict(b) for b in blocks])
        return super().format_system(blocks, cache_scope=cache_scope)


MARK = "- holding: the workshop date (asked: 2026-12-01)"


class _Harness:
    def __init__(self, pool: Any, tmp_path: Path, ws: Path, data: Any) -> None:
        data["agent"]["workspace"] = str(ws)
        data["agent"]["context"]["semi_stable"] = ["MEMORY.md", "CONTEXT.md"]
        (ws / "CONTEXT.md").write_text("# Context\n- holding: the date\n")
        data["paths"] = {"data_dir": str(tmp_path / "data")}
        self.config = Config(data)
        self.workspace = ws
        self.persona = _Model("persona-model", lifetime=3600.0)
        self.other = _Model("diary-model", lifetime=3600.0)
        self.billed: list[str] = []
        self.sessions = SessionManager(pool)
        self.pipeline = MessagePipeline(
            config=self.config,
            get_provider=lambda role: self.other if role == "diary" else self.persona,
            cost_context_for=self._bill,
            session_mgr=self.sessions,
            context_builder=ContextBuilder(
                workspace=ws,
                stable_files=self.config.context_stable,
                semi_stable_files=self.config.context_semi_stable,
                self_writes=maintain_state.self_writes_path(self.config.data_dir),
            ),
            tool_registry=ToolRegistry(),
            skill_loader=None,
            pool=pool,
            memory_interface=None,
            preprocessors=[],
            queue=PriorityMessageQueue(),
        )

    def _bill(self, role: str, _session: str, _call_type: str) -> CostContext:
        self.billed.append(role)
        return CostContext.none()

    async def turn(self, text: str, role: str = "primary") -> None:
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        await self.pipeline.process_message(
            text=text,
            sender="testuser",
            talker="user",
            response_future=future,
            role=role,
        )
        assert future.done()

    def edit(self, name: str, append: str) -> None:
        path = self.workspace / name
        path.write_text(path.read_text() + append)


@pytest.fixture
def harness(pool, tmp_path, tmp_workspace, minimal_toml_data, monkeypatch):
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)
    return _Harness(pool, tmp_path, tmp_workspace, minimal_toml_data)


class TestATurnRunsOnItsRolesModel:
    @pytest.mark.asyncio
    async def test_the_turn_is_sent_to_and_billed_at_its_roles_model(self, harness):
        await harness.turn("hello")
        await harness.turn("write the diary", role="diary")

        assert len(harness.persona.systems) == 1
        assert len(harness.other.systems) == 1
        assert harness.billed == ["primary", "diary"]

    @pytest.mark.asyncio
    async def test_its_rows_carry_the_model_that_wrote_them(self, harness):
        await harness.turn("hello")
        await harness.turn("write the diary", role="diary")

        session = await harness.sessions.get_or_create("user:testuser")
        agents = [m.get("model") for m in session.messages if m["role"] == "agent"]
        assert agents == ["persona-model", "diary-model"]


class TestEveryModelOfASessionSendsItsPrompt:
    """The prompt is the session's, rendered once (``MessagePipeline._turn_changes``), whatever model a turn runs on."""

    @pytest.mark.asyncio
    async def test_another_models_turn_sends_the_sessions_prompt_and_is_told_the_change(
        self, harness
    ):
        await harness.turn("hello")
        harness.edit("CONTEXT.md", MARK + "\n")
        await harness.turn("write the diary", role="diary")

        assert harness.other.systems[-1] == harness.persona.systems[0]
        session = await harness.sessions.get_or_create("user:testuser")
        assert f"+ {MARK}" in session.messages[-2].get("turn_changes", "")

    @pytest.mark.asyncio
    async def test_the_speaking_model_is_not_told_again_what_the_other_was_told(
        self, harness
    ):
        await harness.turn("hello")
        harness.edit("CONTEXT.md", MARK + "\n")
        await harness.turn("write the diary", role="diary")
        await harness.turn("and the date?")

        assert harness.persona.systems[-1] == harness.persona.systems[0]
        session = await harness.sessions.get_or_create("user:testuser")
        assert "turn_changes" not in session.messages[-2]


class TestTheContextBudgetIsTheRoleModels:
    @pytest.mark.asyncio
    async def test_a_turn_on_a_smaller_window_compacts_first(self, harness):
        harness.other = _Model("diary-model", lifetime=0.0, window=1000)
        harness.pipeline._get_provider = lambda role: (
            harness.other if role == "diary" else harness.persona
        )
        await harness.turn("hello " * 900)
        with patch.object(harness.pipeline, "_compact_session", AsyncMock()) as compact:
            await harness.turn("write the diary", role="diary")
        assert compact.await_count >= 1


class TestToolResultsAreCappedForTheRoleModelsWindow:
    @pytest.mark.asyncio
    async def test_the_loop_reads_results_sized_for_the_roles_window(self, harness):
        harness.other = _Model("diary-model", lifetime=0.0, window=8000)
        harness.other._capabilities.supports_tools = True
        harness.pipeline._get_provider = lambda role: (
            harness.other if role == "diary" else harness.persona
        )
        seen: dict[str, Any] = {}

        async def loop(**kwargs: Any) -> Any:
            seen.update(kwargs)
            raise RuntimeError("stop after the call was set up")

        with patch("pipeline.run_agentic_loop", loop):
            await harness.pipeline.process_message(
                text="write the diary", sender="testuser", talker="user", role="diary"
            )
        assert seen["tool_executor"].max_context_tokens == 8000


# ─── The callers: which role each asks for ───────────────────────


class TestTheMemoryPassesRunOnTheMaintainRole:
    @pytest.mark.asyncio
    async def test_the_maintenance_pass(self, workspace, data_dir):  # noqa: F811
        turn = AsyncMock(return_value=True)
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            await ops.handle_maintain(
                _maintain_config(workspace, data_dir),
                _pool(),
                None,
                _session_mgr(),
                turn,
                _lock_factory(),
            )
        assert turn.await_args.kwargs["role"] == "maintain"

    @pytest.mark.asyncio
    async def test_the_harvest(self, workspace, data_dir):  # noqa: F811
        session = AsyncMock()
        session.id, session.contact, session.compaction_count = "s", "user:Nicolas", 0
        session.messages = [
            {
                "role": "user",
                "content": "the first act works now",
                "_created_at": _dt.datetime.now(_dt.timezone.utc),
            },
            {"role": "agent", "text": "it does"},
        ]
        pool = _pool()
        pool.fetchrow = AsyncMock(return_value=None)
        turn = AsyncMock(return_value=True)
        with patch("consolidation.update_consolidation_state", new_callable=AsyncMock):
            await ops.harvest_conversation(
                session,
                _maintain_config(workspace, data_dir),
                pool,
                turn,
                _lock_factory(),
                mid_conversation=False,
            )
        assert turn.await_args.kwargs["role"] == "maintain"


class TestTheDiaryTurnRunsOnTheDiaryRole:
    @pytest.mark.asyncio
    async def test_the_nightly_diary_turn(self, tmp_path):
        sessions = MagicMock()
        sessions.has_session = AsyncMock(return_value=True)
        sessions.get_or_create = AsyncMock(
            return_value=SimpleNamespace(id="s1", messages=[], compaction_count=0)
        )
        config = SimpleNamespace(
            user_name="testuser",
            diary_prompt="[AUTOMATED DAILY MAINTENANCE] {date}",
            diary_index_days=0,
            user_tz=_dt.timezone.utc,
            workspace=tmp_path,
        )
        turn = AsyncMock(return_value=True)

        def lock(_key: str) -> MagicMock:
            return MagicMock(
                __aenter__=AsyncMock(), __aexit__=AsyncMock(return_value=False)
            )

        await ops.handle_compact(config, sessions, turn, lock, AsyncMock())
        assert turn.await_args.kwargs["role"] == "diary"
