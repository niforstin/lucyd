"""``[agent.skills.talkers]``: an always-on skill rides only the turns of the talkers it names.

``[agent.skills] always_on`` injects every listed skill into every turn of every talker: a large skill for drafting
text in the user's voice would ride every maintenance pass, deploy smoke and system event, none of which drafts as
the user. A ``talkers`` entry keeps a skill always-on for the talkers it lists; on another talker's turn the skill is
offered in the skills index like any on-demand one, so ``load_skill`` still reaches it. A skill with no entry, and
every skill without the table, rides every turn.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest

import skills
from config import Config, ConfigError, Talker
from context import ContextBuilder
from lucyd import PriorityMessageQueue
from pipeline import MessagePipeline, _MessageState
from providers import CostContext
from providers.smoke_local import SmokeLocalProvider
from session import Session, SessionManager
from skills import SkillLoader
from tools import ToolRegistry

_SKILLS = {
    "dub": ("Trigger when the user writes in German.", "Same voice, other language."),
    "voice": ("Trigger on requests like 'in my voice'.", "Write as the user writes."),
    "daily": ("Trigger on 'jour fixe'.", "Run the daily meeting."),
}


@pytest.fixture
def workspace(tmp_workspace: Path) -> Path:
    for name, (description, body) in _SKILLS.items():
        skill_dir = tmp_workspace / "skills" / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {description}\n---\n{body}\n"
        )
    return tmp_workspace


async def _system_prompt(
    workspace: Path,
    toml_data: dict[str, Any],
    talker: Talker,
    talkers: dict[str, list[str]] | None,
) -> str:
    """The system prompt ``MessagePipeline._build_context`` composes for a turn of *talker*."""
    toml_data["agent"]["workspace"] = str(workspace)
    toml_data["agent"]["skills"]["always_on"] = ["dub", "voice"]
    if talkers is not None:
        toml_data["agent"]["skills"]["talkers"] = talkers
    config = Config(toml_data)
    registry = ToolRegistry()
    assert registry.register(skills.TOOLS[0], source="built-in skills")
    provider = SmokeLocalProvider(model="test-model")
    pipeline = MessagePipeline(
        config=config,
        get_provider=lambda _role: provider,
        cost_context_for=lambda *_: CostContext.none(),
        session_mgr=MagicMock(spec=SessionManager),
        context_builder=ContextBuilder(
            workspace=workspace,
            stable_files=[],
            semi_stable_files=["MEMORY.md"],
            self_writes=workspace.parent / "self-writes.json",
        ),
        tool_registry=registry,
        skill_loader=SkillLoader(workspace),
        pool=cast(asyncpg.Pool, None),
        memory_interface=None,
        preprocessors=[],
        queue=PriorityMessageQueue(),
    )
    ctx = _MessageState(
        text="hi",
        sender="maintenance" if talker == "system" else "testuser",
        talker=talker,
        trace_id="t" * 32,
        session=cast(
            Session,
            SimpleNamespace(
                messages=[],
                id="s",
                compaction_count=0,
                prompt_sent=None,
                prompt_seen=None,
                save_prompt=AsyncMock(),
                record_turn=AsyncMock(),
            ),
        ),
    )
    await pipeline._build_context(ctx, provider)
    return str(ctx.fmt_system)


def _injected(system: str, name: str) -> bool:
    return f"## Skill: {name} [active — loaded automatically]" in system


def _indexed(system: str, name: str) -> bool:
    return f"- **{name}**: {_SKILLS[name][0]}" in system


class TestTheGate:
    async def test_a_gated_skill_rides_the_turns_of_its_talker(
        self, workspace, minimal_toml_data
    ):
        system = await _system_prompt(
            workspace, minimal_toml_data, "user", {"voice": ["user"]}
        )
        assert _injected(system, "voice") and not _indexed(system, "voice")

    async def test_another_talkers_turn_gets_it_in_the_index_instead(
        self, workspace, minimal_toml_data
    ):
        """A maintenance pass never drafts as the user: the body stays out, and load_skill still offers it."""
        system = await _system_prompt(
            workspace, minimal_toml_data, "system", {"voice": ["user"]}
        )
        assert not _injected(system, "voice")
        assert _indexed(system, "voice")
        assert _SKILLS["voice"][1] not in system

    async def test_a_skill_without_an_entry_rides_every_talker(
        self, workspace, minimal_toml_data
    ):
        system = await _system_prompt(
            workspace, minimal_toml_data, "system", {"voice": ["user"]}
        )
        assert _injected(system, "dub") and not _indexed(system, "dub")
        assert _indexed(system, "daily")

    @pytest.mark.parametrize("talker", ["user", "operator", "system", "agent"])
    async def test_without_the_table_every_always_on_skill_rides_every_talker(
        self,
        workspace,
        minimal_toml_data,
        talker,
    ):
        system = await _system_prompt(workspace, minimal_toml_data, talker, None)
        assert _injected(system, "dub") and _injected(system, "voice")


class TestTheKey:
    def test_its_default_is_no_entry(self, minimal_toml_data):
        assert Config(minimal_toml_data).skill_talkers == {}

    def test_a_skill_not_always_on_is_refused(self, minimal_toml_data):
        minimal_toml_data["agent"]["skills"]["talkers"] = {"daily": ["user"]}
        with pytest.raises(
            ConfigError,
            match=r"\[agent\.skills\.talkers\] daily is not in \[agent\.skills\] always_on",
        ):
            Config(minimal_toml_data)

    @pytest.mark.parametrize("gate", [["usr"], [], "user", [1], [["user"]]])
    def test_anything_but_a_list_of_talkers_is_refused(self, minimal_toml_data, gate):
        minimal_toml_data["agent"]["skills"]["talkers"] = {"compute-routing": gate}
        with pytest.raises(
            ConfigError,
            match=r"\[agent\.skills\.talkers\] compute-routing must list talkers",
        ):
            Config(minimal_toml_data)

    def test_a_table_that_is_not_a_table_is_refused(self, minimal_toml_data):
        minimal_toml_data["agent"]["skills"]["talkers"] = ["user"]
        with pytest.raises(
            ConfigError, match=r"\[agent\.skills\.talkers\] must be a table"
        ):
            Config(minimal_toml_data)
