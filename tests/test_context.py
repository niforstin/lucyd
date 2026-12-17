"""Tests for context.py — system prompt assembly from workspace files."""

import datetime as dt
import os
from pathlib import Path
from typing import Any

import maintain_state
from config import Pronouns
from context import ContextBuilder
from tools.filesystem import tool_edit, tool_write


# A sample [user] pronoun set; the trailer's wording for it is pinned here.
_HE = Pronouns("he", "him", "his")


def _trailer(recall: str, *, pronouns: Pronouns, **parts: Any) -> str:
    """The trailer a wire that sends the note as text gets (``ContextBuilder.trailer_for``)."""
    return ContextBuilder.trailer_for(
        ContextBuilder.build_turn_note(recall, **parts), pronouns
    )


class TestFullTier:
    def test_loads_stable_and_semi_stable(self, tmp_workspace):
        """Full tier loads all stable + semi-stable files."""
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md", "AGENTS.md", "USER.md", "IDENTITY.md", "TOOLS.md"],
            semi_stable_files=["MEMORY.md"],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        blocks = builder.build()

        # Should have stable, semi-stable, and dynamic blocks
        assert len(blocks) >= 2

        stable = blocks[0]
        assert stable["tier"] == "stable"
        assert "I am TestAgent" in stable["text"]
        assert "Behavior rules" in stable["text"]
        assert "TestUser" in stable["text"]

        semi = blocks[1]
        assert semi["tier"] == "semi_stable"
        assert "Long-term memories" in semi["text"]


class TestMissingFile:
    def test_missing_file_doesnt_crash(self, tmp_workspace):
        """One missing file doesn't crash — skip it, load the rest."""
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md", "NONEXISTENT.md", "AGENTS.md"],
            semi_stable_files=[],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        blocks = builder.build()
        assert len(blocks) >= 1
        stable = blocks[0]
        assert "I am TestAgent" in stable["text"]
        assert "Behavior rules" in stable["text"]


class TestTalkerAwareDynamic:
    def test_system_talker_adds_automation_framing(self, tmp_workspace):
        """talker=system produces automation framing."""
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md"],
            semi_stable_files=[],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        blocks = builder.build(talker="system")
        dynamic = blocks[-1]
        assert dynamic["tier"] == "dynamic"
        assert "automated infrastructure" in dynamic["text"]

    def test_user_talker_adds_user_framing(self, tmp_workspace):
        """talker=user produces user/conversation framing."""
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md"],
            semi_stable_files=[],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        blocks = builder.build(talker="user")
        dynamic = blocks[-1]
        assert "user" in dynamic["text"].lower()

    def test_user_framing_names_the_user_not_one_the_agent_serves(self, tmp_workspace):
        """The framing names the user plainly; a servant's framing never
        returns beside a persona that names the relation otherwise."""
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md"],
            semi_stable_files=[],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        dynamic = builder.build(talker="user")[-1]["text"]
        assert (
            "Talker: user. Messages come from the user, "
            "possibly via any of their whitelisted channels." in dynamic
        )
        assert "you serve" not in dynamic

    def test_user_talker_anchors_second_person_address(self, tmp_workspace):
        """talker=user pins the reply register to 2nd person so 3rd-person recall doesn't leak."""
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md"],
            semi_stable_files=[],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        blocks = builder.build(talker="user")
        dynamic = blocks[-1]["text"]
        assert "second person" in dynamic
        assert "third" in dynamic and "leak" in dynamic

    def test_operator_talker_adds_operator_framing(self, tmp_workspace):
        """talker=operator produces operator framing (no user memory)."""
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md"],
            semi_stable_files=[],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        blocks = builder.build(talker="operator")
        dynamic = blocks[-1]
        assert (
            "administrator" in dynamic["text"].lower()
            or "operator" in dynamic["text"].lower()
        )

    def test_agent_talker_adds_agent_framing(self, tmp_workspace):
        """talker=agent produces self-action framing."""
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md"],
            semi_stable_files=[],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        blocks = builder.build(talker="agent")
        dynamic = blocks[-1]
        assert "self-" in dynamic["text"] or "agent-to-agent" in dynamic["text"]


# ─── The background-pipeline line ─────

# One clause per harvester, and the sentence the deployed configuration
# renders is both of them. Written out rather than derived from the code under
# test: it is live text on a deployed agent, so a test that re-derived it would
# let any rewrite pass unnoticed.
_PIPELINE_BOTH = (
    "Background pipeline: your conversations are harvested into structured "
    "memory (facts + episodes) during maintenance passes and before "
    "compaction — no need to summarize a conversation mid-chat."
)
_PIPELINE_COMPACTION_ONLY = (
    "Background pipeline: your conversations are harvested into structured "
    "memory (facts + episodes) before compaction — no need to summarize a "
    "conversation mid-chat."
)
_PIPELINE_MAINTENANCE_ONLY = (
    "Background pipeline: your conversations are harvested into structured "
    "memory (facts + episodes) during maintenance passes — no need to "
    "summarize a conversation mid-chat."
)


class TestBackgroundPipelineLine:
    """The line names the harvesters this deployment actually runs.

    Two independent triggers, each with its own flag and each defaulting off:
    the self-maintenance pass (``[maintain] enabled``, which harvests whatever
    ``[memory.consolidation] enabled`` says) and the harvest before compaction
    and at session close (``[memory.consolidation] enabled``). Stated
    unconditionally, the line promised a default deployment that its
    conversations were being harvested — and told it, on that promise, not to
    summarize mid-chat.
    """

    @staticmethod
    def _dynamic(workspace: Path, *, consolidation: bool, maintain: bool) -> list[str]:
        """The dynamic block's lines; every part is one line."""
        return (
            ContextBuilder(
                workspace=workspace,
                stable_files=["SOUL.md"],
                semi_stable_files=[],
                self_writes=workspace.parent / "self-writes.json",
                consolidation_enabled=consolidation,
                maintain_enabled=maintain,
            )
            .build()[-1]["text"]
            .split("\n")
        )

    def test_both_triggers_render_the_deployed_sentence_verbatim(self, tmp_workspace):
        assert _PIPELINE_BOTH in self._dynamic(
            tmp_workspace, consolidation=True, maintain=True
        )

    def test_without_maintain_only_the_compaction_clause_is_named(self, tmp_workspace):
        """No maintenance pass runs, so the line may not name one — the harvest
        before compaction and session close still does."""
        lines = self._dynamic(tmp_workspace, consolidation=True, maintain=False)
        assert _PIPELINE_COMPACTION_ONLY in lines
        assert not any("maintenance" in line for line in lines)

    def test_without_consolidation_only_the_maintenance_clause_is_named(
        self, tmp_workspace
    ):
        """The maintenance pass harvests whatever this flag says
        (``operations.handle_maintain`` reads only ``maintain_enabled``), so
        the pass is still named — nothing harvests before compaction, so that
        clause goes."""
        lines = self._dynamic(tmp_workspace, consolidation=False, maintain=True)
        assert _PIPELINE_MAINTENANCE_ONLY in lines
        assert not any("compaction" in line for line in lines)

    def test_with_neither_trigger_there_is_no_line(self, tmp_workspace):
        """Nothing harvests at all, so nothing is claimed — and nothing is put
        in its place either: the memory tools describe themselves in their
        schemas, and a replacement instruction no deployment has run is a
        bigger risk than the silence."""
        lines = self._dynamic(tmp_workspace, consolidation=False, maintain=False)
        assert "Background pipeline" not in "\n".join(lines)
        assert lines == [
            line
            for line in self._dynamic(tmp_workspace, consolidation=True, maintain=True)
            if line != _PIPELINE_BOTH
        ]


_ROUTING_SKILL = {
    "name": "compute-routing",
    "description": "",
    "body": "Route compute to appropriate model.",
}


class TestSkillsAppended:
    def test_skills_after_workspace_files(self, tmp_workspace):
        """Skill content appears in semi-stable block after workspace files."""
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md"],
            semi_stable_files=["MEMORY.md"],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        blocks = builder.build(
            always_on_skills=[_ROUTING_SKILL],
        )

        semi = blocks[1]
        assert semi["tier"] == "semi_stable"
        # Memory content first, then skill
        mem_pos = semi["text"].find("Long-term memories")
        skill_pos = semi["text"].find("compute-routing")
        assert mem_pos < skill_pos

    def test_injected_skills_are_boundary_marked(self, tmp_workspace):
        """Injected skill content carries a file-style boundary marker.

        Without it the skills index reads as part of the last workspace
        file and gets round-tripped into agent-curated files on rewrite.
        """
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md"],
            semi_stable_files=["MEMORY.md"],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        blocks = builder.build(
            always_on_skills=[_ROUTING_SKILL],
            skill_index="- **foo**: does foo",
        )

        semi = blocks[1]["text"]
        mem_pos = semi.find("Long-term memories")
        body_marker = semi.find("--- skill: compute-routing (framework-injected")
        index_marker = semi.find("--- skills index (framework-injected")
        index_heading = semi.find("## Skills Available for Loading")
        assert mem_pos != -1 and body_marker != -1 and index_marker != -1
        assert mem_pos < body_marker < index_marker < index_heading


# ─── Context Reload ──────────────────────────────────────────────


class TestDynamicTierIsPerSession:
    """The system prompt sits ahead of the history cache breakpoint, so nothing
    in it may vary within a session. The clock is the user message's
    [timestamp] stamp; recall and the image note travel as the turn trailer."""

    def test_dynamic_block_carries_no_clock(self, tmp_workspace):
        text = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md"],
            semi_stable_files=[],
            self_writes=tmp_workspace.parent / "self-writes.json",
        ).build()[-1]["text"]
        assert "Current date/time" not in text
        assert dt.datetime.now().strftime("%Y") not in text

    def test_same_session_inputs_build_byte_identical_blocks(self, tmp_workspace):
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md"],
            semi_stable_files=["MEMORY.md"],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        kwargs = dict(
            talker="user",
            sender="nicolas",
            silent_tokens=["NO_REPLY"],
        )
        assert builder.build(**kwargs) == builder.build(**kwargs)

    def test_turn_trailer_carries_recall_behind_a_framework_marker(self):
        trailer = _trailer(
            "[Known facts]\nnicolas — lives in: Portugal",
            reports="",
            changed="",
            held="",
            has_images=False,
            pronouns=_HE,
        )
        assert trailer.startswith("[system: per-turn framework notes")
        assert "nicolas — lives in: Portugal" in trailer
        assert "Images are visible only" not in trailer

    def test_turn_trailer_header_states_the_mechanism_not_just_the_provenance(self):
        """The block lands as a user-role text block after every tool result, so the
        header must say it is the same block on every request of the turn and that
        the turn continues — the bare "not from the user" header was read as a new
        inbound system note and closed a turn unanswered."""
        header = _trailer(
            "[Known facts]\nx",
            reports="",
            changed="",
            held="",
            has_images=False,
            pronouns=_HE,
        ).split("\n")[0]
        assert header.startswith("[system: ") and header.endswith("]")
        assert "every request of this turn" in header
        assert "not a message from him" in header
        assert "never something to answer or close on" in header
        assert "the turn continues from his message above" in header
        assert "not from the user" not in header

    def test_turn_trailer_carries_the_image_note_on_image_turns(self):
        trailer = _trailer(
            "", reports="", changed="", held="", has_images=True, pronouns=_HE
        )
        assert "Images are visible only on the turn they are received" in trailer

    def test_image_note_keeps_the_record_out_of_the_reply(self):
        """An image leaves the conversation when its turn ends. A note that asked
        for its content "in text" would make the reply the record, so every picture
        would be described back to the user who sent it; the note says the reply
        owes no description and names memory as the place for what is wanted
        later."""
        note = ContextBuilder.build_turn_note(
            "", reports="", changed="", held="", has_images=True
        )
        assert note.startswith(
            "Note: Images are visible only on the turn they are received; "
            "from the next turn on, only words remain of them."
        )
        assert "Your reply does not have to describe an image" in note
        assert "what you will want from one later can go to memory" in note
        assert "Describe or summarize" not in note
        assert "in text" not in note

    def test_turn_trailer_is_empty_when_nothing_is_per_turn(self):
        assert (
            _trailer(
                "",
                reports="",
                changed="",
                held="",
                has_images=False,
                pronouns=_HE,
            )
            == ""
        )

    def test_turn_trailer_carries_the_session_reports_after_recall(self):
        reports = (
            "Sub-agent reports in your history this session:\n- research something"
        )
        trailer = _trailer(
            "[Known facts]\nx",
            reports=reports,
            changed="",
            held="",
            has_images=False,
            pronouns=_HE,
        )
        assert trailer.index("[Known facts]") < trailer.index(reports)

    def test_turn_trailer_carries_reports_without_recall(self):
        reports = (
            "Sub-agent reports in your history this session:\n- research something"
        )
        trailer = _trailer(
            "",
            reports=reports,
            changed="",
            held="",
            has_images=False,
            pronouns=_HE,
        )
        assert trailer.startswith("[system: per-turn framework notes")
        assert trailer.endswith(reports)

    def test_turn_trailer_carries_held_lines_between_recall_and_reports(self):
        held = "Lines you are holding for him in CONTEXT.md that this turn touches:\n- x — his message names X"
        reports = (
            "Sub-agent reports in your history this session:\n- research something"
        )
        trailer = _trailer(
            "[Known facts]\nx",
            reports=reports,
            changed="",
            held=held,
            has_images=False,
            pronouns=_HE,
        )
        assert (
            trailer.index("[Known facts]")
            < trailer.index(held)
            < trailer.index(reports)
        )

    def test_turn_trailer_carries_held_lines_alone(self):
        held = "Lines you are holding for him in CONTEXT.md that this turn touches:\n- x — his message names X"
        trailer = _trailer(
            "",
            reports="",
            changed="",
            held=held,
            has_images=False,
            pronouns=_HE,
        )
        assert trailer.startswith("[system: per-turn framework notes")
        assert trailer.endswith(held)

    def test_turn_trailer_carries_changed_files_after_the_reports(self):
        reports = (
            "Sub-agent reports in your history this session:\n- research something"
        )
        changed = "Files someone else changed after you last saw them this session:\n- notes/a.md"
        trailer = _trailer(
            "",
            reports=reports,
            changed=changed,
            held="",
            has_images=False,
            pronouns=_HE,
        )
        assert trailer.index(reports) < trailer.index(changed)
        assert trailer.endswith(changed)

    def test_turn_trailer_carries_changed_files_alone(self):
        changed = "Files someone else changed after you last saw them this session:\n- notes/a.md"
        trailer = _trailer(
            "",
            reports="",
            changed=changed,
            held="",
            has_images=False,
            pronouns=_HE,
        )
        assert trailer.startswith("[system: per-turn framework notes")
        assert trailer.endswith(changed)


class TestStableChangedSince:
    """stable_changed_since reports which identity files moved after an instant.

    The pipeline turns this into the identity-change cue on the first
    conversation turn / diary turn after an operator edit: the turn is told the changed lines
    (``MessagePipeline._turn_changes``), but not who changed them.
    """

    @staticmethod
    def _touch(path: Path, when: dt.datetime) -> None:
        os.utime(path, (when.timestamp(), when.timestamp()))

    def test_reports_files_modified_after_the_instant(self, tmp_workspace):
        now = dt.datetime.now(dt.timezone.utc)
        self._touch(tmp_workspace / "SOUL.md", now - dt.timedelta(hours=3))
        self._touch(tmp_workspace / "AGENTS.md", now - dt.timedelta(hours=1))
        self._touch(tmp_workspace / "USER.md", now - dt.timedelta(hours=3))
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md", "AGENTS.md", "USER.md"],
            semi_stable_files=["MEMORY.md"],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        changed = builder.stable_changed_since(now - dt.timedelta(hours=2))
        assert [name for name, _ in changed] == ["AGENTS.md"]
        when = changed[0][1]
        assert when.tzinfo is not None
        assert abs((when - (now - dt.timedelta(hours=1))).total_seconds()) < 1.0

    def test_nothing_newer_is_empty(self, tmp_workspace):
        now = dt.datetime.now(dt.timezone.utc)
        for name in ("SOUL.md", "AGENTS.md", "USER.md"):
            self._touch(tmp_workspace / name, now - dt.timedelta(days=2))
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md", "AGENTS.md", "USER.md"],
            semi_stable_files=[],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        assert builder.stable_changed_since(now - dt.timedelta(days=1)) == []

    def test_missing_file_is_skipped_like_read_files_skips_it(self, tmp_workspace):
        now = dt.datetime.now(dt.timezone.utc)
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md", "NONEXISTENT.md", "AGENTS.md"],
            semi_stable_files=[],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        changed = builder.stable_changed_since(now - dt.timedelta(days=1))
        assert [name for name, _ in changed] == ["SOUL.md", "AGENTS.md"]

    def test_order_follows_the_configured_stable_list(self, tmp_workspace):
        now = dt.datetime.now(dt.timezone.utc)
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["USER.md", "SOUL.md", "AGENTS.md"],
            semi_stable_files=[],
            self_writes=tmp_workspace.parent / "self-writes.json",
        )
        changed = builder.stable_changed_since(now - dt.timedelta(days=1))
        assert [name for name, _ in changed] == ["USER.md", "SOUL.md", "AGENTS.md"]

    # ── The agent's own edit is not a change ──
    # USER.md is the agent's to edit — in conversation, and the nightly diary
    # turn appends a Life Event to it. Measured on mtime alone, its own edit
    # would tell its next turn the file "changed after your last turn".

    @staticmethod
    def _agent(tmp_workspace: Path, agent_fs) -> tuple[ContextBuilder, dt.datetime]:
        """Stable files two days old, the user's last message an hour ago, the agent's tools wired."""
        now = dt.datetime.now(dt.timezone.utc)
        for name in ("SOUL.md", "AGENTS.md", "USER.md"):
            os.utime(
                tmp_workspace / name, ((now - dt.timedelta(days=2)).timestamp(),) * 2
            )
        data_dir = tmp_workspace.parent / "data"
        agent_fs(tmp_workspace, data_dir)
        builder = ContextBuilder(
            workspace=tmp_workspace,
            stable_files=["SOUL.md", "AGENTS.md", "USER.md"],
            semi_stable_files=["MEMORY.md"],
            self_writes=maintain_state.self_writes_path(data_dir),
        )
        return builder, now - dt.timedelta(hours=1)

    def test_the_agents_own_edit_is_not_a_change(self, tmp_workspace, agent_fs):
        builder, watermark = self._agent(tmp_workspace, agent_fs)
        assert tool_edit(
            str(tmp_workspace / "USER.md"),
            "TestUser.",
            "TestUser.\n\n## Life Events\n- moved to Porto",
        ).startswith("Edited")
        assert builder.stable_changed_since(watermark) == []

    def test_an_edit_after_the_agents_is_a_change(self, tmp_workspace, agent_fs):
        builder, watermark = self._agent(tmp_workspace, agent_fs)
        tool_edit(str(tmp_workspace / "USER.md"), "TestUser.", "TestUser, in Porto.")
        # The operator corrects the agent's line afterwards: a later mtime than the agent's.
        (tmp_workspace / "USER.md").write_text("# User\nTestUser, in Lisbon.")
        later = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=5)
        os.utime(tmp_workspace / "USER.md", (later.timestamp(), later.timestamp()))
        assert [name for name, _ in builder.stable_changed_since(watermark)] == [
            "USER.md"
        ]

    def test_the_agents_edit_leaves_an_operator_edit_of_another_file_flagged(
        self,
        tmp_workspace,
        agent_fs,
    ):
        builder, watermark = self._agent(tmp_workspace, agent_fs)
        (tmp_workspace / "AGENTS.md").write_text("# Agents\nA new rule.")
        tool_write(str(tmp_workspace / "USER.md"), "# User\nTestUser, in Porto.")
        assert [name for name, _ in builder.stable_changed_since(watermark)] == [
            "AGENTS.md"
        ]
