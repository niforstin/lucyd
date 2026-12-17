"""Tests for skills.py — _parse_frontmatter() and SkillLoader."""

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest

import skills
from config import Config
from context import ContextBuilder
from lucyd import LucydDaemon, PriorityMessageQueue
from pipeline import MessagePipeline, _MessageState
from providers import CostContext
from providers.smoke_local import SmokeLocalProvider
from session import Session, SessionManager
from skills import SkillLoader, _parse_frontmatter, configure, tool_load_skill
from tools import ToolRegistry

# ─── Frontmatter Parser ─────────────────────────────────────────

_SRC = Path("skills/s/SKILL.md")


class TestParseFrontmatter:
    def test_simple_key_value(self):
        text = "---\nname: hello\n---\nbody"
        meta, body = _parse_frontmatter(text, _SRC)
        assert meta["name"] == "hello"
        assert body == "body"

    def test_double_quoted_value(self):
        text = '---\nname: "hello world"\n---\n'
        meta, _ = _parse_frontmatter(text, _SRC)
        assert meta["name"] == "hello world"

    def test_single_quoted_value(self):
        text = "---\nname: 'hello world'\n---\n"
        meta, _ = _parse_frontmatter(text, _SRC)
        assert meta["name"] == "hello world"

    def test_folded_block_scalar(self):
        text = "---\ndesc: >\n  line one\n  line two\n---\nbody"
        meta, body = _parse_frontmatter(text, _SRC)
        assert "line one" in meta["desc"]
        assert "line two" in meta["desc"]
        assert body == "body"

    def test_literal_block_scalar(self):
        text = "---\ndesc: |\n  line one\n  line two\n---\nbody"
        meta, body = _parse_frontmatter(text, _SRC)
        assert "line one" in meta["desc"]
        assert "\n" in meta["desc"]
        assert body == "body"

    def test_no_frontmatter_returns_empty_dict(self):
        text = "Just some text without frontmatter."
        meta, body = _parse_frontmatter(text, _SRC)
        assert meta == {}
        assert body == text

    def test_body_after_closing_fence(self):
        text = "---\nkey: val\n---\nFirst line\nSecond line"
        meta, body = _parse_frontmatter(text, _SRC)
        assert meta["key"] == "val"
        assert "First line" in body
        assert "Second line" in body

    def test_empty_frontmatter(self):
        text = "---\n---\nbody"
        meta, body = _parse_frontmatter(text, _SRC)
        assert meta == {}
        assert body == "body"

    def test_block_followed_by_new_key_ends_block(self):
        text = "---\ndesc: >\n  block text\nnext_key: val\n---\n"
        meta, _ = _parse_frontmatter(text, _SRC)
        assert "block text" in meta["desc"]
        assert meta["next_key"] == "val"


# ─── SkillLoader ─────────────────────────────────────────────────


class TestSkillLoader:
    def test_scan_finds_skills(self, skill_workspace):
        loader = SkillLoader(skill_workspace)
        loader.scan()
        names = loader.list_skill_names()
        assert "compute-routing" in names
        assert "bare-skill" in names

    def test_missing_dir_no_crash(self, tmp_path):
        loader = SkillLoader(tmp_path / "nonexistent")
        loader.scan()  # Should not raise
        assert loader.list_skill_names() == []

    def test_skips_non_dirs(self, skill_workspace):
        # Create a regular file in the skills directory
        (skill_workspace / "skills" / "not-a-dir.txt").write_text("nope")
        loader = SkillLoader(skill_workspace)
        loader.scan()
        assert "not-a-dir.txt" not in loader.list_skill_names()

    def test_get_skill_returns_dict(self, skill_workspace):
        loader = SkillLoader(skill_workspace)
        skill = loader.get_skill("compute-routing")
        assert skill is not None
        assert skill["name"] == "compute-routing"
        assert "description" in skill
        assert "body" in skill

    def test_get_skill_missing_returns_none(self, skill_workspace):
        loader = SkillLoader(skill_workspace)
        assert loader.get_skill("nonexistent") is None

    def test_list_skill_names(self, skill_workspace):
        loader = SkillLoader(skill_workspace)
        names = loader.list_skill_names()
        assert isinstance(names, list)
        assert len(names) == 2

    def test_build_index_formatting(self, skill_workspace):
        loader = SkillLoader(skill_workspace)
        index = loader.build_index([])
        assert "**compute-routing**" in index
        assert "Route compute tasks" in index

    def test_build_index_no_description_skill(self, skill_workspace):
        loader = SkillLoader(skill_workspace)
        index = loader.build_index([])
        # bare-skill has no description — should just show the name
        assert "**bare-skill**" in index

    def test_index_leaves_out_the_always_on_skills(self, skill_workspace):
        index = SkillLoader(skill_workspace).build_index(["compute-routing"])
        assert index == "- **bare-skill**"

    def test_get_skills_returns_the_named_records_in_the_order_given(
        self, skill_workspace
    ):
        records = SkillLoader(skill_workspace).get_skills(
            ["compute-routing", "ghost", "bare-skill"]
        )
        assert [r["name"] for r in records] == ["compute-routing", "bare-skill"]
        assert records[0]["description"] == "Route compute tasks to appropriate models"
        assert "Haiku" in records[0]["body"]

    def test_lazy_scan_on_first_access(self, skill_workspace):
        loader = SkillLoader(skill_workspace)
        assert not loader._loaded
        # Accessing skills triggers scan
        names = loader.list_skill_names()
        assert loader._loaded
        assert len(names) == 2


# ─── tool_load_skill (rescan-on-miss) ───────────────────────────


class TestToolLoadSkill:
    def test_loads_existing_skill(self, skill_workspace):
        loader = SkillLoader(skill_workspace)
        loader.scan()
        configure(skill_loader=loader)
        assert "Haiku" in tool_load_skill("compute-routing")

    def test_rescans_on_miss_for_skill_added_after_startup(self, skill_workspace):
        # Simulate the daemon's startup snapshot: scan, then a skill is added.
        loader = SkillLoader(skill_workspace)
        loader.scan()
        configure(skill_loader=loader)
        assert "late-skill" not in loader.list_skill_names()

        late = skill_workspace / "skills" / "late-skill"
        late.mkdir()
        (late / "SKILL.md").write_text(
            "---\nname: late-skill\n---\nBody added after the startup scan.\n"
        )

        # Without rescan-on-miss this would return the misleading "not found"
        # error while exec/read see the file live; the loader must refresh.
        result = tool_load_skill("late-skill")
        assert "Body added after the startup scan." in result
        assert "not found" not in result

    def test_genuinely_absent_skill_still_errors(self, skill_workspace):
        loader = SkillLoader(skill_workspace)
        loader.scan()
        configure(skill_loader=loader)
        result = tool_load_skill("does-not-exist")
        assert "not found" in result
        assert "compute-routing" in result  # available list still rendered


# ─── Frontmatter subset: parsed exactly, or warned about ─


def _load_one(workspace: Path, text: str) -> dict[str, str]:
    """Scan a workspace whose only skill directory, ``s``, holds ``text``."""
    skill_dir = workspace / "skills" / "s"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(text)
    loader = SkillLoader(workspace)
    names = loader.list_skill_names()
    assert len(names) == 1
    skill = loader.get_skill(names[0])
    assert skill is not None
    return skill


def _warnings(caplog: pytest.LogCaptureFixture, logger: str) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == logger and r.levelno == logging.WARNING
    ]


class TestFrontmatterSubset:
    """Only column-0 ``key: value`` lines and ``>`` / ``|`` block scalars are
    read. Anything else is left out of the metadata with one warning naming the
    file, so a skill is never silently renamed or mangled."""

    def test_nested_name_does_not_overwrite_top_level_name(self, tmp_path, caplog):
        text = "---\nname: top\nmetadata:\n  name: nested\n  owner: x\n---\nbody\n"
        with caplog.at_level(logging.WARNING, logger="skills"):
            skill = _load_one(tmp_path, text)
        assert skill["name"] == "top"
        warnings = _warnings(caplog, "skills")
        assert len(warnings) == 1
        assert "'metadata'" in warnings[0]
        assert skill["path"] in warnings[0]

    def test_key_holding_only_a_nested_mapping_is_left_out(self, tmp_path, caplog):
        text = "---\nname:\n  first: x\n---\nbody\n"
        with caplog.at_level(logging.WARNING, logger="skills"):
            skill = _load_one(tmp_path, text)
        assert skill["name"] == "s"
        warnings = _warnings(caplog, "skills")
        assert len(warnings) == 1
        assert "'name'" in warnings[0]

    def test_empty_name_falls_back_to_the_directory_name(self, tmp_path):
        text = "---\nname: # to be decided\n---\nbody\n"
        assert _load_one(tmp_path, text)["name"] == "s"

    def test_flow_collection_is_left_out_with_a_warning(self, tmp_path, caplog):
        text = "---\nname: s\ndescription: [a, b]\n---\nbody\n"
        with caplog.at_level(logging.WARNING, logger="skills"):
            skill = _load_one(tmp_path, text)
        assert skill["description"] == ""
        warnings = _warnings(caplog, "skills")
        assert len(warnings) == 1
        assert "'description'" in warnings[0]

    def test_list_items_are_ignored_with_one_warning_naming_their_keys(
        self, tmp_path, caplog
    ):
        text = "---\nname: x\ntags:\n  - a\n  - b\ncategories:\n- c\n---\nbody\n"
        with caplog.at_level(logging.WARNING, logger="skills"):
            skill = _load_one(tmp_path, text)
        assert skill["name"] == "x"
        warnings = _warnings(caplog, "skills")
        assert len(warnings) == 1
        assert "'tags'" in warnings[0]
        assert "'categories'" in warnings[0]

    def test_missing_closing_delimiter_cannot_rename_the_skill_from_its_body(
        self, tmp_path, caplog
    ):
        text = "---\nname: from-frontmatter\n\n# Body\nname: from-body\n"
        with caplog.at_level(logging.WARNING, logger="skills"):
            skill = _load_one(tmp_path, text)
        assert skill["name"] == "s"
        assert skill["body"] == text.strip()
        warnings = _warnings(caplog, "skills")
        assert len(warnings) == 1
        assert skill["path"] in warnings[0]
        assert "closing '---'" in warnings[0]

    def test_literal_block_is_dedented_by_its_first_line(self, tmp_path):
        text = "---\ndescription: |\n  first\n    indented\n  last\n---\n"
        assert _load_one(tmp_path, text)["description"] == "first\n  indented\nlast"

    def test_folded_block_turns_a_blank_line_into_a_line_break(self, tmp_path):
        text = "---\ndescription: >\n  one\n  two\n\n  three\n---\n"
        assert _load_one(tmp_path, text)["description"] == "one two\nthree"

    @pytest.mark.parametrize(
        ("header", "expected"),
        [
            (">-", "a b"),
            (">+", "a b"),
            ("|-", "a\nb"),
            ("|+", "a\nb"),
        ],
    )
    def test_chomping_indicator_opens_a_block_scalar(
        self, tmp_path, caplog, header, expected
    ):
        text = f"---\ndescription: {header}\n  a\n  b\n---\n"
        with caplog.at_level(logging.WARNING, logger="skills"):
            skill = _load_one(tmp_path, text)
        assert skill["description"] == expected
        assert _warnings(caplog, "skills") == []

    def test_comment_after_block_header_is_ignored(self, tmp_path):
        text = "---\ndescription: > # folded\n  a\n  b\n---\n"
        assert _load_one(tmp_path, text)["description"] == "a b"

    def test_space_hash_starts_a_comment_in_an_unquoted_value(self, tmp_path):
        text = "---\ndescription: Formats letters # internal note\n---\n"
        assert _load_one(tmp_path, text)["description"] == "Formats letters"

    def test_hash_not_after_whitespace_is_part_of_the_value(self, tmp_path):
        text = "---\ndescription: Writes C# and F#-style code\n---\n"
        assert _load_one(tmp_path, text)["description"] == "Writes C# and F#-style code"

    def test_quoted_value_keeps_its_hashes_and_drops_a_trailing_comment(self, tmp_path):
        text = '---\ndescription: "Step #2 # of the flow" # note\n---\n'
        assert _load_one(tmp_path, text)["description"] == "Step #2 # of the flow"

    def test_indented_delimiter_inside_literal_block_is_content(self, tmp_path):
        text = "---\ndescription: |\n  above\n  ---\n  below\n---\nbody\n"
        skill = _load_one(tmp_path, text)
        assert skill["description"] == "above\n---\nbelow"
        assert skill["body"] == "body"

    def test_repeated_key_warns_and_the_last_value_wins(self, tmp_path, caplog):
        text = "---\nname: first\nname: second\n---\n"
        with caplog.at_level(logging.WARNING, logger="skills"):
            skill = _load_one(tmp_path, text)
        assert skill["name"] == "second"
        warnings = _warnings(caplog, "skills")
        assert len(warnings) == 1
        assert "'name'" in warnings[0]

    def test_block_header_with_indentation_indicator_warns(self, tmp_path, caplog):
        text = "---\ndescription: |2\n  a\n---\n"
        with caplog.at_level(logging.WARNING, logger="skills"):
            skill = _load_one(tmp_path, text)
        assert skill["description"] == ""
        warnings = _warnings(caplog, "skills")
        assert len(warnings) == 1
        assert "'|2'" in warnings[0]

    def test_unclosed_quote_warns(self, tmp_path, caplog):
        text = '---\ndescription: "never closed\n---\n'
        with caplog.at_level(logging.WARNING, logger="skills"):
            _load_one(tmp_path, text)
        warnings = _warnings(caplog, "skills")
        assert len(warnings) == 1
        assert "'description'" in warnings[0]

    def test_line_that_is_not_a_key_value_pair_warns(self, tmp_path, caplog):
        text = "---\nname: s\njust some words\n---\n"
        with caplog.at_level(logging.WARNING, logger="skills"):
            _load_one(tmp_path, text)
        warnings = _warnings(caplog, "skills")
        assert len(warnings) == 1
        assert "just some words" in warnings[0]

    def test_supported_frontmatter_logs_no_warning(self, tmp_path, caplog):
        text = (
            "---\n"
            "# a comment line\n"
            "name: 'quoted'\n"
            "\n"
            "description: >\n"
            "  Folded over\n"
            "  two lines.\n"
            "notes: |\n"
            "  literal\n"
            "extra: plain value\n"
            "---\n"
            "body\n"
        )
        with caplog.at_level(logging.WARNING, logger="skills"):
            skill = _load_one(tmp_path, text)
        assert skill["name"] == "quoted"
        assert skill["description"] == "Folded over two lines."
        assert _warnings(caplog, "skills") == []


class TestSkillNamesAreChecked:
    def test_duplicate_name_warns_naming_both_directories_and_the_winner(
        self, tmp_path, caplog
    ):
        paths = []
        for directory in ("alpha", "beta"):
            skill_dir = tmp_path / "skills" / directory
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: shared\n---\n{directory} body\n"
            )
            paths.append(str(skill_dir / "SKILL.md"))
        loader = SkillLoader(tmp_path)
        with caplog.at_level(logging.WARNING, logger="skills"):
            loader.scan()
        skill = loader.get_skill("shared")
        assert skill is not None
        assert skill["path"] == paths[1]
        warnings = _warnings(caplog, "skills")
        assert len(warnings) == 1
        assert paths[0] in warnings[0]
        assert paths[1] in warnings[0]
        assert "'shared'" in warnings[0]

    def test_unknown_always_on_names_are_warned_once_at_startup(
        self, skill_workspace, caplog
    ):
        daemon = SimpleNamespace(
            config=SimpleNamespace(
                workspace=skill_workspace,
                skills_dir="skills",
                always_on_skills=["compute-routing", "ghost", "phantom"],
            )
        )
        with caplog.at_level(logging.WARNING, logger="lucyd"):
            LucydDaemon._init_skills(daemon)
        warnings = _warnings(caplog, "lucyd")
        assert len(warnings) == 1
        assert "'ghost'" in warnings[0]
        assert "'phantom'" in warnings[0]
        assert "compute-routing" not in warnings[0]

    def test_known_always_on_names_log_no_warning(self, skill_workspace, caplog):
        daemon = SimpleNamespace(
            config=SimpleNamespace(
                workspace=skill_workspace,
                skills_dir="skills",
                always_on_skills=["compute-routing"],
            )
        )
        with caplog.at_level(logging.WARNING, logger="lucyd"):
            LucydDaemon._init_skills(daemon)
        assert _warnings(caplog, "lucyd") == []


# ─── The skills in the system prompt ─────────────────────

_INDEX_HEADING = "## Skills Available for Loading"


def _add_skill(workspace: Path, name: str, description: str, body: str) -> None:
    skill_dir = workspace / "skills" / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n{body}\n"
    )


async def _system_prompt(
    workspace: Path,
    toml_data: dict[str, Any],
    *,
    always_on: list[str],
    load_skill: bool,
) -> str:
    """The system prompt ``MessagePipeline._build_context`` composes for a user turn."""
    toml_data["agent"]["workspace"] = str(workspace)
    toml_data["agent"]["skills"]["always_on"] = always_on
    config = Config(toml_data)
    registry = ToolRegistry()
    if load_skill:
        assert registry.register(skills.TOOLS[0], source="built-in skills")
    provider = SmokeLocalProvider(model="test-model")
    pipeline = MessagePipeline(
        config=config,
        get_provider=lambda _role: provider,
        cost_context_for=lambda *_: CostContext.none(),
        session_mgr=MagicMock(
            spec=SessionManager
        ),  # _build_context never opens a session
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
        sender="testuser",
        talker="user",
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


def _index_section(system: str) -> str:
    """The skills index: from its heading to the dynamic block that follows it."""
    return system[system.index(_INDEX_HEADING) : system.index("Talker: user")]


class TestSkillsInTheSystemPrompt:
    """An always-on skill is in the prompt already, so the index that offers
    skills to ``load_skill`` must not list it under "NOT loaded yet" — and its
    description, which usually says when the skill applies and sits in no
    body, must still reach the model. Without ``load_skill`` the index offers
    nothing the agent can take, so it is left out."""

    ALWAYS_ON = {
        "dub": (
            "Trigger when the user writes in German.",
            "Same voice, other language.",
        ),
        "voice": (
            "Trigger on requests like 'in my voice'.",
            "Write as the user writes.",
        ),
    }
    ON_DEMAND = {
        "daily": ("Trigger on 'jour fixe'.", "Run the daily meeting."),
        "keeper": ("Trigger on 'note that'.", "Keep the note."),
    }

    def _workspace(self, workspace: Path) -> Path:
        for name, (description, body) in {**self.ALWAYS_ON, **self.ON_DEMAND}.items():
            _add_skill(workspace, name, description, body)
        return workspace

    async def test_always_on_descriptions_reach_the_prompt_once_each_and_never_as_not_loaded(
        self,
        tmp_workspace,
        minimal_toml_data,
    ):
        system = await _system_prompt(
            self._workspace(tmp_workspace),
            minimal_toml_data,
            always_on=["dub", "voice"],
            load_skill=True,
        )
        index = _index_section(system)
        for name, (description, body) in self.ALWAYS_ON.items():
            assert f"**{name}**" not in index
            assert system.count(description) == 1
            assert (
                f"## Skill: {name} [active — loaded automatically]\n\n{description}\n\n{body}"
                in system
            )
        for name, (description, _) in self.ON_DEMAND.items():
            assert f"- **{name}**: {description}" in index

    async def test_without_load_skill_no_skill_is_offered_for_loading(
        self,
        tmp_workspace,
        minimal_toml_data,
    ):
        system = await _system_prompt(
            self._workspace(tmp_workspace),
            minimal_toml_data,
            always_on=["dub"],
            load_skill=False,
        )
        assert "load_skill" not in system
        assert _INDEX_HEADING not in system
        assert "NOT loaded" not in system
        for description, _ in self.ON_DEMAND.values():
            assert description not in system
        # An always-on skill needs no tool: it is injected all the same.
        assert "## Skill: dub [active — loaded automatically]" in system


class TestLoadSkillMissRescanRegeneratesTheCatalog:
    """A ``load_skill`` miss rescans the skills directory; the daemon's hook
    then brings TOOLS.md in line, so the catalog cannot drift from the index
    the next turn's prompt carries."""

    @pytest.fixture(autouse=True)
    def _restore_skills_module(self, monkeypatch):
        """``configure`` sets module globals; later tests must not inherit them."""
        monkeypatch.setattr(skills, "_skill_loader", skills._skill_loader)
        monkeypatch.setattr(skills, "_on_skills_rescanned", skills._on_skills_rescanned)

    def test_miss_rescan_calls_the_rescan_hook(self, skill_workspace):
        calls: list[str] = []
        loader = SkillLoader(skill_workspace)
        loader.scan()
        configure(
            skill_loader=loader, on_skills_rescanned=lambda: calls.append("rescanned")
        )
        _add_skill(skill_workspace, "late-skill", "Added after startup.", "Late body.")

        assert "Late body." in tool_load_skill("late-skill")
        assert calls == ["rescanned"]

    def test_a_hit_does_not_rescan(self, skill_workspace):
        calls: list[str] = []
        loader = SkillLoader(skill_workspace)
        loader.scan()
        configure(
            skill_loader=loader, on_skills_rescanned=lambda: calls.append("rescanned")
        )

        assert "Haiku" in tool_load_skill("compute-routing")
        assert calls == []
