"""Tests for lucyd.py — _is_silent, PID file locking, _release_pid_file, TOOLS.md."""

import datetime as _dt
import json
import logging
import os
import signal
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

import maintain_state
import skills
from config import DEFAULT_PRONOUNS, Config, Pronouns, Talker
from context import ContextBuilder
from lucyd import LucydDaemon, _acquire_pid_file, _release_pid_file
from messages import Message, UserMessage, provider_text
from pipeline import (
    _VOICE_INBOUND_RE,
    _changed_since_seen,
    _changed_since_seen_note,
    _last_seen_by_name,
    _voice_reply_cue,
    _has_audio,
    _cache_scope_for,
    _identity_changed_cue,
    _last_diary_turn_at,
    _quiet_night_cue,
    _speakable,
    MessagePipeline,
    _brief_snippet,
    _compaction_identity_note,
    _held_lines_note,
    _history_tokens,
    _is_silent,
    _MessageState,
    _recent_user_context,
    _spawn_reports_note,
    _time_of_day_steer,
)
from memory import RECALL_FACT_FORMAT, facts_shown, listed_fact
from metering import MeteringDB
from providers import CostContext, LLMResponse, Usage
from session import Session, SessionManager, nothing_appended_since_compaction
from skills import SkillLoader
from tests.test_daemon_integration import _make_config
from tests.test_deployment_layout import SAMPLE_DIARY_DIR
from tests.test_session import (
    _TEST_COMPACTION,
    _TEST_COST,
    MockCompactionProvider,
    _create_session,
    _persist_turns,
)
from tests.test_shutdown_drain import _SignalRecorder
from tools import ToolRegistry, ToolSpec, is_voicing_reply
from tools.filesystem import tool_edit, tool_write

# The test user's pronouns (he/him/his, a sample configuration): the cue wording these tests pin renders with them.
_HE = Pronouns("he", "him", "his")
_VOICE_REPLY_CUE = _voice_reply_cue(_HE)


def _turn_text(session: SimpleNamespace) -> str:
    """The turn as the model reads it, off the row ``_setup_session`` persisted.

    The user's words and the turn's framework cues are two arguments of
    ``add_user_message``; ``provider_text`` is the one place they are put
    back together.
    """
    call = session.add_user_message.call_args
    row: UserMessage = {"role": "user", "content": call.args[0]}
    if call.kwargs["system_cue"]:
        row["system_cue"] = call.kwargs["system_cue"]
    return provider_text(row)


def _persisted_words(session: SimpleNamespace) -> str:
    """Only what the row's ``content`` holds — what every transcript replays."""
    return str(session.add_user_message.call_args.args[0])


class TestHistoryTokens:
    """_history_tokens counts the full request body, not just user+agent text."""

    def test_counts_user_and_agent_text(self):
        msgs = [
            {"role": "user", "content": "hello there friend"},
            {"role": "agent", "text": "hi back to you"},
        ]
        assert _history_tokens(msgs) > 0

    def test_counts_the_framework_cues_the_request_carries(self):
        """The cue is sent, so the context-budget estimate must weigh it."""
        bare = [{"role": "user", "content": "hello there friend"}]
        with_cue = [
            {
                "role": "user",
                "content": "hello there friend",
                "system_cue": "[system: context at 121,571 tokens (60% of capacity).]",
            }
        ]
        assert _history_tokens(with_cue) > _history_tokens(bare)

    def test_counts_tool_result_content(self):
        """A tool_result body must add to the total — the path the old math skipped."""
        without = [
            {"role": "user", "content": "fetch the page"},
            {
                "role": "agent",
                "text": "",
                "tool_calls": [
                    {"id": "t1", "name": "web_fetch", "arguments": {"url": "x"}}
                ],
            },
        ]
        with_result = [
            *without,
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "t1",
                        "tool_name": "web_fetch",
                        "content": "a very long page body " * 200,
                    }
                ],
            },
        ]
        assert _history_tokens(with_result) > _history_tokens(without) + 100

    def test_counts_tool_call_arguments(self):
        """A write with a large content arg counts even when agent text is empty."""
        small = [
            {
                "role": "agent",
                "text": "",
                "tool_calls": [
                    {"id": "t1", "name": "write", "arguments": {"path": "/a"}}
                ],
            }
        ]
        big = [
            {
                "role": "agent",
                "text": "",
                "tool_calls": [
                    {
                        "id": "t1",
                        "name": "write",
                        "arguments": {"path": "/a", "content": "x" * 5000},
                    }
                ],
            }
        ]
        assert _history_tokens(big) > _history_tokens(small) + 100


def _user_row(content: str, ts: float):
    return {
        "role": "user",
        "content": json.dumps({"role": "user", "content": content}),
        "ts": ts,
    }


def _agent_row(payload: dict, ts: float):
    return {
        "role": "agent",
        "content": json.dumps({"role": "agent", **payload}),
        "ts": ts,
    }


# ─── _brief_snippet (semantic-text extraction for the brief) ─────


class TestBriefSnippet:
    def test_user_voice_message_strips_metadata_keeps_content(self):
        # Real shape: [timestamp]\n[voice message, saved: /path]: <spoken text>.
        # The do-not-disturb clause sits PAST char 240 of the raw JSON — it must
        # survive because the budget applies to cleaned text.
        spoken = (
            "Hi, sorry for going quiet for a while, I am really busy "
            "with moving the workshop this week and the day just started for me and "
            "my back is aching already, but I still have a lot to do — "
            "it will be a busy one the full day."
        )
        raw = (
            "[Thu, 21. May 2026 - 08:48 UTC]\n"
            "[voice message, saved: /tmp/lucyd-http/1779_file_1001.oga]: " + spoken
        )
        out = _brief_snippet("user", json.dumps({"role": "user", "content": raw}))
        assert out.startswith("Hi, sorry for going quiet")
        assert "it will be a busy one the full day." in out  # load-bearing clause kept
        assert "saved:" not in out  # file path stripped
        assert ".oga" not in out
        assert "08:48 UTC" not in out  # timestamp header stripped

    def test_agent_tool_only_turn_yields_marker_not_empty(self):
        out = _brief_snippet(
            "agent",
            json.dumps(
                {
                    "role": "agent",
                    "tool_calls": [{"name": "tts"}, {"name": "memory_write"}],
                }
            ),
        )
        assert out == "[tool call: tts, memory_write]"

    def test_agent_text_preferred_over_thinking(self):
        out = _brief_snippet(
            "agent",
            json.dumps(
                {"role": "agent", "text": "sending now", "thinking": "internal note"}
            ),
        )
        assert out == "sending now"

    def test_agent_thinking_fallback_when_no_text(self):
        out = _brief_snippet(
            "agent", json.dumps({"role": "agent", "thinking": "weigh the timing"})
        )
        assert out == "(thinking) weigh the timing"

    def test_user_empty_after_strip_falls_back_to_attachment_marker(self):
        raw = "[Thu, 21. May 2026 - 08:48 UTC]\n[image, saved: /tmp/x.png]:"
        out = _brief_snippet("user", json.dumps({"role": "user", "content": raw}))
        assert out == "[attachment]"

    def test_snippet_budget_applied(self):
        long = "word " * 300
        out = _brief_snippet("user", json.dumps({"role": "user", "content": long}))
        assert len(out) <= 400

    def test_a_cue_field_never_reaches_the_snippet(self) -> None:
        # The cue is framework metadata, not something the user said — the
        # brief's 400-char budget is for the user's words. It rides its own
        # field and the snippet reads ``content``, so no stripping is involved.
        row = {
            "role": "user",
            "content": (
                "[Sun, 02. Aug 2026 - 17:39 CEST]\n"
                "[voice message, saved: /tmp/lucyd-http/1785600000000_file_1001.oga]: "
                "can you write that up into a note for the vault"
            ),
            "system_cue": _VOICE_REPLY_CUE,
        }
        out = _brief_snippet("user", json.dumps(row))
        assert out == "can you write that up into a note for the vault"
        assert "reply with voice" not in out


# ─── voice reply-modality cue ────────────────────────────────────


class TestVoiceInboundDetection:
    """The cue keys off the envelope the framework already builds.

    Both real inbound shapes must match: the transcription wrap from
    ``plugins.transcribe_audio_attachments`` and the critical-preprocessor
    fallback used when STT itself failed — the case where the user spoke and
    the agent could not even read it is the one where a voice reply matters most.
    """

    def test_matches_transcription_wrap(self) -> None:
        text = (
            "[voice message, saved: /tmp/lucyd-http/1785600000000_file_1001.oga]: Okay"
        )
        assert _VOICE_INBOUND_RE.search(text)

    def test_matches_stt_failure_fallback(self) -> None:
        # The fallback_text both STT plugins register, applied by
        # MessagePipeline._run_preprocessors.
        assert _VOICE_INBOUND_RE.search(
            "[voice message received — transcription unavailable]"
        )

    def test_matches_wrap_appended_after_a_typed_caption(self) -> None:
        # transcribe_audio_attachments appends the wrap on its own line when
        # the message also carried typed text, so the marker is not at index 0.
        text = "look at this\n[voice message, saved: /tmp/x.oga]: and here's why"
        assert _VOICE_INBOUND_RE.search(text)

    def test_does_not_match_ordinary_text_about_voice(self) -> None:
        assert not _VOICE_INBOUND_RE.search("send me a voice message when you get this")
        assert not _VOICE_INBOUND_RE.search("[image, saved: /tmp/x.png]: a photo")

    def test_cue_names_the_tool_and_what_the_framework_does(self) -> None:
        # A voice turn can be answered in text with a vaguer cue in view.
        # The cue names the exact call and tells the model
        # the consequence of not making it, because the framework enforces
        # the rule (_voice_backstop) and the model should know that rather
        # than discover it.
        assert "call tts" in _VOICE_REPLY_CUE
        assert "framework speaks it for you" in _VOICE_REPLY_CUE


_STABLE_FILES = ("SOUL.md", "AGENTS.md", "USER.md")


class TestVoiceCueInjection:
    """_setup_session appends the cue to a live voice turn and nothing else.

    Without the cue the envelope reaches the agent only as attachment
    metadata and nothing carries it into reply-modality guidance.
    """

    @staticmethod
    def _fake_pipeline(root: Path) -> tuple[SimpleNamespace, SimpleNamespace]:
        session = SimpleNamespace(
            id="sess-fake",
            model="",
            trace_id="",
            messages=[],
            add_user_message=AsyncMock(),
        )
        session_mgr = SimpleNamespace(
            has_session=AsyncMock(return_value=True),
            get_or_create=AsyncMock(return_value=session),
            save_state=AsyncMock(),
        )
        # Real workspace + builder: a user-talker turn stats the stable files
        # for the identity-change cue.
        # A fresh pair per call under the test's tmp_path (one test builds two).
        workspace = Path(tempfile.mkdtemp(prefix="ws-", dir=root))
        for name in _STABLE_FILES:
            (workspace / name).write_text(f"# {name}\n")
        # Real dir: a user-talker turn writes the idle watermark file.
        data_dir = Path(tempfile.mkdtemp(prefix="data-", dir=root))
        return SimpleNamespace(
            _session_mgr=session_mgr,
            _config=SimpleNamespace(
                user_name="nicolas",
                data_dir=data_dir,
                user_pronouns=_HE,
                maintain_enabled=True,
                diary_dir=SAMPLE_DIARY_DIR,
            ),
            _context_builder=ContextBuilder(
                workspace=workspace,
                stable_files=list(_STABLE_FILES),
                semi_stable_files=["MEMORY.md"],
                self_writes=maintain_state.self_writes_path(data_dir),
            ),
            _user_tz=_dt.timezone.utc,
            _pool=None,
            _current_session=None,
        ), session

    @pytest.fixture(autouse=True)
    def _root(self, tmp_path: Path) -> None:
        self._tmp = tmp_path

    async def _run_ctx(
        self,
        text: str,
        talker: Talker = "user",
    ) -> tuple[_MessageState, SimpleNamespace]:
        fake, session = self._fake_pipeline(self._tmp)
        ctx = _MessageState(
            text=text,
            sender="nicolas",
            talker=talker,
            trace_id="t",
            session_key=f"{talker}:nicolas",
        )
        # The two halves of the turn's session setup touch only the
        # attributes the stub provides; the cast keeps --strict honest
        # without building a real pipeline.
        await MessagePipeline._resolve_session(cast(MessagePipeline, fake), ctx)
        await MessagePipeline._setup_session(cast(MessagePipeline, fake), ctx)
        return ctx, session

    async def _run(self, text: str, talker: Talker = "user") -> str:
        return _turn_text((await self._run_ctx(text, talker))[1])

    @pytest.mark.asyncio
    async def test_voice_turn_marks_the_state_for_the_backstop(self) -> None:
        ctx, _ = await self._run_ctx("[voice message, saved: /tmp/a.oga]: hey")
        assert ctx.inbound_voice is True

    @pytest.mark.asyncio
    async def test_typed_turn_is_not_marked(self) -> None:
        ctx, _ = await self._run_ctx("hey")
        assert ctx.inbound_voice is False

    @pytest.mark.asyncio
    async def test_maintenance_brief_is_not_marked(self) -> None:
        ctx, _ = await self._run_ctx(
            "[voice message, saved: /tmp/a.oga]: hey", talker="system"
        )
        assert ctx.inbound_voice is False

    @pytest.mark.asyncio
    async def test_voice_turn_gets_the_cue(self) -> None:
        out = await self._run(
            "[voice message, saved: /tmp/lucyd-http/1700000000000_file_17.oga]: "
            "can you write that up into a note for the vault",
        )
        assert out.endswith(_VOICE_REPLY_CUE)
        # The spoken content and the envelope both survive untouched.
        assert "note for the vault" in out
        assert "[voice message, saved:" in out

    @pytest.mark.asyncio
    async def test_cue_is_persisted_beside_the_users_words_not_inside_them(
        self,
    ) -> None:
        """The row's ``content`` is the user's message alone."""
        ctx, session = await self._run_ctx(
            "[voice message, saved: /tmp/a.oga]: can you write that up",
        )
        assert "[system:" not in _persisted_words(session)
        assert "[system:" not in ctx.text
        assert (
            session.add_user_message.call_args.kwargs["system_cue"] == _VOICE_REPLY_CUE
        )

    @pytest.mark.asyncio
    async def test_typed_turn_gets_no_cue(self) -> None:
        out = await self._run("can you write that up into a note for the vault")
        assert _VOICE_REPLY_CUE not in out
        _, session = await self._run_ctx(
            "can you write that up into a note for the vault"
        )
        assert session.add_user_message.call_args.kwargs["system_cue"] == ""

    @pytest.mark.asyncio
    async def test_stt_failure_turn_still_gets_the_cue(self) -> None:
        out = await self._run("[voice message received — transcription unavailable]")
        assert out.endswith(_VOICE_REPLY_CUE)

    @pytest.mark.asyncio
    async def test_maintenance_brief_quoting_a_voice_turn_gets_no_cue(self) -> None:
        # system:maintenance briefs embed past conversation verbatim, so they
        # contain the envelope without being voice.
        brief = (
            "=== This pass ===\nNow: Sunday 2026-08-02 18:37 CEST\n"
            "[voice message, saved: /tmp/lucyd-http/1785600000000_file_1000.oga]: Okay"
        )
        out = await self._run(brief, talker="system")
        assert _VOICE_REPLY_CUE not in out

    @pytest.mark.asyncio
    async def test_cue_appended_once_not_per_marker(self) -> None:
        out = await self._run(
            "[voice message, saved: /tmp/a.oga]: first\n"
            "[voice message, saved: /tmp/b.oga]: second",
        )
        assert out.count(_VOICE_REPLY_CUE) == 1


class TestCueThroughTheDatabaseToTheHarvest:
    """End to end: the pipeline writes the row, the harvest reads it back.

    A harvest is instructed to write durable facts from what the user said, so
    a pre-destructive harvest brief must not carry the voice-reply or AGENTS.md
    cues inside the transcript of a voice note, as it would if ``_setup_session``
    concatenated them into the text it persisted.
    """

    @pytest.mark.asyncio
    async def test_the_transcript_is_the_users_words_and_the_request_is_not(
        self, pool, tmp_path: Path
    ) -> None:
        from consolidation import serialize_messages

        fake, _stub = TestVoiceCueInjection._fake_pipeline(tmp_path)
        await pool.execute(
            "INSERT INTO sessions.sessions (id, contact, model) VALUES ($1, $2, $3)",
            "cue-harvest",
            "user:nicolas",
            "test-model",
        )
        session = Session("cue-harvest", pool, contact="user:nicolas")
        fake._session_mgr.get_or_create = AsyncMock(return_value=session)
        fake._session_mgr.save_state = AsyncMock()

        ctx = _MessageState(
            text="[voice message, saved: /tmp/a.oga]: can you write that up into a note",
            sender="nicolas",
            talker="user",
            trace_id="t",
            session_key="user:nicolas",
        )
        await MessagePipeline._resolve_session(cast(MessagePipeline, fake), ctx)
        await MessagePipeline._setup_session(cast(MessagePipeline, fake), ctx)

        reloaded = Session("cue-harvest", pool)
        assert await reloaded.load() is True
        transcript, _ = serialize_messages(
            reloaded.messages,
            0,
            len(reloaded.messages),
            max_tokens=0,
            workspace=Path("/data/workspace"),
        )
        assert "can you write that up into a note" in transcript
        assert "reply with voice" not in transcript
        assert "[system:" not in transcript
        # The model still reads it.
        assert "reply with voice" in provider_text(reloaded.messages[0])


# ─── identity-change cue ─────────────────────────────────────────


_VIENNA = ZoneInfo("Europe/Vienna")
_CHANGE_AT = _dt.datetime(2026, 9, 5, 12, 5, tzinfo=_dt.timezone.utc)


class TestIdentityChangedCueText:
    """The cue states the fact (which file, when, since what) and where the diff is.

    An AGENTS.md/SOUL.md edit can reach the agent's durable records as the
    retired rule when neither the conversation turn nor the diary turn is told
    the file has changed.
    """

    def test_conversation_variant_names_file_time_and_anchor(self) -> None:
        cue = _identity_changed_cue(
            [("AGENTS.md", _CHANGE_AT)],
            _VIENNA,
            diary_turn=False,
            maintain_enabled=True,
        )
        # The change instant is rendered on the user's clock, in the turn-header
        # format, so the agent can place it against the [Sat, 05. Sep 2026 - 13:06 CEST] headers.
        assert cue.startswith(
            "[system: AGENTS.md (Sat, 05. Sep 2026 - 14:05 CEST) changed after your last turn."
        )
        assert (
            "What you said earlier in this conversation may follow the old text" in cue
        )
        assert "changelog at the bottom of MAINTAIN.md" in cue
        assert cue.endswith("restate a rule from that file.]")
        assert "\n" not in cue

    def test_two_files_render_both_and_pluralize(self) -> None:
        cue = _identity_changed_cue(
            [("AGENTS.md", _CHANGE_AT), ("SOUL.md", _CHANGE_AT)],
            _VIENNA,
            diary_turn=False,
            maintain_enabled=True,
        )
        assert (
            "AGENTS.md (Sat, 05. Sep 2026 - 14:05 CEST), SOUL.md (Sat, 05. Sep 2026 - 14:05 CEST)"
            in cue
        )
        assert cue.endswith("from those files.]")

    def test_diary_variant_anchors_on_the_previous_diary_turn(self) -> None:
        cue = _identity_changed_cue(
            [("AGENTS.md", _CHANGE_AT)], _VIENNA, diary_turn=True, maintain_enabled=True
        )
        assert "changed after the last diary turn." in cue
        assert "Conversation from before that may follow the old text" in cue
        assert cue.endswith("into what you write now.]")


class TestIdentityChangedCueStaysOutOfTheUsersWords:
    """Framework metadata, not the user's words: its own field on the row."""

    def test_brief_snippet_keeps_only_the_users_words(self) -> None:
        cue = _identity_changed_cue(
            [("AGENTS.md", _CHANGE_AT), ("SOUL.md", _CHANGE_AT)],
            _VIENNA,
            diary_turn=False,
            maintain_enabled=True,
        )
        row = {
            "role": "user",
            "content": (
                "[Sat, 05. Sep 2026 - 14:26 CEST]\n"
                "[voice message, saved: /tmp/lucyd-http/1.oga]: "
                "so what would you do with a short email"
            ),
            "system_cue": f"{_VOICE_REPLY_CUE}\n{cue}",
        }
        out = _brief_snippet("user", json.dumps(row))
        assert out == "so what would you do with a short email"


class TestIdentityChangedCueInjection:
    """_setup_session adds the cue once, to the first turn after the change.

    Conversation turns are anchored on the user's previous message (the
    receipt-time watermark, which survives compaction); the nightly diary turn
    is anchored on the previous diary turn's ``discard`` event. Without the cue
    neither path knows an identity file has changed.
    """

    @pytest.fixture(autouse=True)
    def _root(self, tmp_path: Path) -> None:
        self._tmp = tmp_path

    def _fake(self) -> tuple[SimpleNamespace, Path, Path]:
        fake, _session = TestVoiceCueInjection._fake_pipeline(self._tmp)
        return fake, fake._context_builder.workspace, fake._config.data_dir

    @staticmethod
    def _touch(workspace: Path, name: str, when: _dt.datetime) -> None:
        os.utime(workspace / name, (when.timestamp(), when.timestamp()))

    @staticmethod
    def _watermark(data_dir: Path, when: _dt.datetime) -> None:
        maintain_state.record_user_message(
            maintain_state.user_watermark_path(data_dir), when
        )

    @staticmethod
    async def _run(
        fake: SimpleNamespace,
        text: str,
        *,
        talker: Talker = "user",
        force_compact: bool = False,
    ) -> str:
        ctx = _MessageState(
            text=text,
            sender="nicolas",
            talker=talker,
            trace_id="t",
            session_key=f"{talker}:nicolas",
            force_compact=force_compact,
        )
        await MessagePipeline._resolve_session(cast(MessagePipeline, fake), ctx)
        await MessagePipeline._setup_session(cast(MessagePipeline, fake), ctx)
        return _turn_text(fake._session_mgr.get_or_create.return_value)

    @pytest.mark.asyncio
    async def test_file_changed_after_the_users_last_message_gets_the_cue(self) -> None:
        fake, ws, data_dir = self._fake()
        now = _dt.datetime.now(_dt.timezone.utc)
        for name in _STABLE_FILES:
            self._touch(ws, name, now - _dt.timedelta(hours=3))
        self._touch(ws, "AGENTS.md", now - _dt.timedelta(hours=1))
        self._watermark(data_dir, now - _dt.timedelta(hours=2))
        out = await self._run(fake, "so what would you do with a short email")
        assert "so what would you do with a short email" in out
        assert "[system: AGENTS.md (" in out
        assert "changed after your last turn." in out
        assert "SOUL.md" not in out and "USER.md" not in out

    @pytest.mark.asyncio
    async def test_file_changed_before_the_users_last_message_gets_no_cue(self) -> None:
        fake, ws, data_dir = self._fake()
        now = _dt.datetime.now(_dt.timezone.utc)
        for name in _STABLE_FILES:
            self._touch(ws, name, now - _dt.timedelta(hours=2))
        self._watermark(data_dir, now - _dt.timedelta(hours=1))
        out = await self._run(fake, "hey")
        assert "changed after" not in out

    @pytest.mark.asyncio
    async def test_no_watermark_means_no_anchor_and_no_cue(self) -> None:
        # First message since the watermark exists: nothing to compare against.
        fake, ws, _data_dir = self._fake()
        out = await self._run(fake, "hey")
        assert "changed after" not in out

    @pytest.mark.asyncio
    async def test_cue_fires_once_the_next_turn_is_clean(self) -> None:
        fake, ws, data_dir = self._fake()
        now = _dt.datetime.now(_dt.timezone.utc)
        for name in _STABLE_FILES:
            self._touch(ws, name, now - _dt.timedelta(hours=3))
        self._touch(ws, "SOUL.md", now - _dt.timedelta(hours=1))
        self._watermark(data_dir, now - _dt.timedelta(hours=2))
        first = await self._run(fake, "first")
        assert "[system: SOUL.md (" in first
        # The first turn recorded a fresh watermark, newer than the change.
        second = await self._run(fake, "second")
        assert "changed after" not in second

    @pytest.mark.asyncio
    async def test_non_user_session_gets_no_cue(self) -> None:
        # A maintenance brief carries its own changed-files list
        # (maintain_state.externally_changed); the cue is for the two memory
        # writers in the user session only.
        fake, ws, data_dir = self._fake()
        now = _dt.datetime.now(_dt.timezone.utc)
        self._touch(ws, "AGENTS.md", now)
        self._watermark(data_dir, now - _dt.timedelta(hours=2))
        out = await self._run(fake, "=== This pass ===", talker="system")
        assert "changed after" not in out

    @pytest.mark.asyncio
    async def test_diary_turn_anchors_on_the_previous_diary_turn_not_the_users_message(
        self,
    ) -> None:
        fake, ws, data_dir = self._fake()
        now = _dt.datetime.now(_dt.timezone.utc)
        for name in _STABLE_FILES:
            self._touch(ws, name, now - _dt.timedelta(days=3))
        # The rule changed in the afternoon, the user talked on past it, the
        # diary turn ran at night. The user's last message is NEWER than the change,
        # so the conversation anchor would say nothing changed — but the
        # diary summarizes the whole day, so it needs the previous diary turn.
        self._touch(ws, "AGENTS.md", now - _dt.timedelta(hours=16))
        self._watermark(data_dir, now - _dt.timedelta(hours=14))
        fake._pool = SimpleNamespace(
            fetchval=AsyncMock(return_value=now - _dt.timedelta(hours=24)),
        )
        out = await self._run(
            fake, "[AUTOMATED DAILY MAINTENANCE] ...", force_compact=True
        )
        assert "[system: AGENTS.md (" in out
        assert "changed after the last diary turn." in out
        args = fake._pool.fetchval.await_args.args
        assert args[1:] == ("user:nicolas", "diary_turn")

    @pytest.mark.asyncio
    async def test_diary_turn_with_no_prior_diary_turn_gets_no_cue(self) -> None:
        fake, ws, data_dir = self._fake()
        now = _dt.datetime.now(_dt.timezone.utc)
        self._touch(ws, "AGENTS.md", now)
        fake._pool = SimpleNamespace(fetchval=AsyncMock(return_value=None))
        out = await self._run(
            fake, "[AUTOMATED DAILY MAINTENANCE] ...", force_compact=True
        )
        assert "changed after" not in out


# ─── quiet-night cue ─────────────────────────────────────────────


_DIARY_AT = _dt.datetime(
    2026, 9, 8, 3, 52, 3, tzinfo=_dt.timezone.utc
)  # the previous diary turn's discard


def _write_at(path: Path, when: _dt.datetime) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    os.utime(path, (when.timestamp(), when.timestamp()))


class TestQuietNightCueText:
    def test_states_the_anchor_on_the_users_clock_and_the_carry_forward(self) -> None:
        cue = _quiet_night_cue(_DIARY_AT, _VIENNA, pronouns=_HE)
        assert cue.startswith(
            "[system: Nothing new since the last diary turn (Tue, 08. Sep 2026 - 05:52 CEST): "
        )
        assert "no message from him" in cue
        # The cue names no daily note: the framework keeps none.
        assert "daily note" not in cue
        # The phrase the deploy verification greps the prompt `message` event for.
        assert "carry CONTEXT.md forward unchanged" in cue
        assert '"Last refreshed" line moves' in cue
        assert cue.endswith("runs as usual.]")
        assert "\n" not in cue


def _spawn_call(call_id: str, prompt: str) -> dict[str, Any]:
    return {
        "role": "agent",
        "tool_calls": [
            {"id": call_id, "name": "sessions_spawn", "arguments": {"prompt": prompt}}
        ],
    }


def _spawn_result(
    call_id: str, content: str, at: _dt.datetime | None
) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "role": "tool_result",
        "results": [
            {"tool_call_id": call_id, "tool_name": "sessions_spawn", "content": content}
        ],
    }
    if at is not None:
        msg["_created_at"] = at
    return msg


_REPORT_AT = _dt.datetime(2026, 9, 14, 13, 30, 48, tzinfo=_dt.timezone.utc)


class TestSpawnReportsNote:
    """The sub-agent reports still in the session are named in the turn trailer.

    A report in the history that nothing points at is easily overlooked: the
    agent answers "I recall there's a form that might be ..." from memory while
    the report that named it sits a few turns back."""

    def test_names_each_report_by_arrival_time_and_the_task_it_was_given(
        self,
    ) -> None:
        messages = cast(
            list[Any],
            [
                {"role": "user", "content": "check the warranty rules"},
                _spawn_call(
                    "t1",
                    "Research task — consumer warranty rules for a second-hand bicycle\nUse web_search.",
                ),
                _spawn_result("t1", "Done. Here's the tight rundown: ...", _REPORT_AT),
                _spawn_call("t2", "Quick fact-check, single question."),
                _spawn_result("t2", "## Verdict", _REPORT_AT + _dt.timedelta(hours=1)),
            ],
        )
        note = _spawn_reports_note(messages, _VIENNA)
        lines = note.split("\n")
        assert lines[0].startswith("Sub-agent reports in your history this session")
        assert lines[1] == (
            "- Mon, 14. Sep 2026 - 15:30 CEST — Research task — consumer "
            "warranty rules for a second-hand bicycle"
        )
        assert (
            lines[2]
            == "- Mon, 14. Sep 2026 - 16:30 CEST — Quick fact-check, single question."
        )
        assert len(lines) == 3

    def test_no_spawn_in_history_is_no_note(self) -> None:
        messages = cast(
            list[Any],
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "agent",
                    "tool_calls": [
                        {"id": "r1", "name": "read", "arguments": {"path": "/x"}}
                    ],
                },
                {
                    "role": "tool_result",
                    "results": [
                        {"tool_call_id": "r1", "tool_name": "read", "content": "x"}
                    ],
                    "_created_at": _REPORT_AT,
                },
            ],
        )
        assert _spawn_reports_note(messages, _VIENNA) == ""

    def test_a_failed_spawn_produced_no_report_and_is_not_named(self) -> None:
        messages = cast(
            list[Any],
            [
                _spawn_call("t1", "research something"),
                _spawn_result(
                    "t1", "Error: Sub-agent timed out after 600.0s", _REPORT_AT
                ),
            ],
        )
        assert _spawn_reports_note(messages, _VIENNA) == ""

    def test_a_long_task_is_cut_at_the_label_length(self) -> None:
        messages = cast(
            list[Any],
            [
                _spawn_call("t1", "word " * 100),
                _spawn_result("t1", "report", _REPORT_AT),
            ],
        )
        label = _spawn_reports_note(messages, _VIENNA).split("\n")[1].split(" — ", 1)[1]
        assert label.endswith("…")
        assert len(label) <= 121

    def test_a_report_not_yet_stamped_is_named_without_a_time(self) -> None:
        messages = cast(
            list[Any],
            [
                _spawn_call("t1", "research something"),
                _spawn_result("t1", "report", None),
            ],
        )
        assert (
            _spawn_reports_note(messages, _VIENNA).split("\n")[1]
            == "- research something"
        )


# A sub-agent's report on a file comes back, the file is rebuilt after it, and
# the agent must not then describe the file from the older report.
_NEWSLETTER = "notes/artifacts/club-newsletter.md"
_NEWSLETTER_SEEN = _dt.datetime(2026, 10, 8, 18, 20, 12, tzinfo=_dt.timezone.utc)
_NEWSLETTER_REBUILT = _dt.datetime(2026, 10, 8, 19, 5, tzinfo=_dt.timezone.utc)
_NEWSLETTER_TASK = (
    "You are reviewing a club newsletter draft so that a revision brief can be "
    "written. Do NOT edit any file. Read only, then report.\n\nFILES\n- The draft: "
    "/data/workspace/notes/artifacts/club-newsletter.md (if not there, search "
    "/data/workspace/notes/artifacts/ for the newsletter draft and report the real path)."
)


async def _seeing_call(
    pool: Any,
    session_id: str,
    call_id: str,
    name: str,
    arguments: dict[str, Any],
    result: str,
    at: _dt.datetime,
) -> None:
    """One tool call and its result in ``sessions.events``, as ``Session`` writes them."""
    await pool.execute(
        "INSERT INTO sessions.events (session_id, event_type, payload, created_at) "
        "VALUES ($1, 'message', $2::jsonb, $3), ($1, 'tool_result', $4::jsonb, $3)",
        session_id,
        json.dumps(
            {
                "type": "message",
                "role": "agent",
                "text": "",
                "tool_calls": [{"id": call_id, "name": name, "arguments": arguments}],
            }
        ),
        at,
        json.dumps({"type": "tool_result", "tool_use_id": call_id, "content": result}),
    )


def _built(workspace: Path, rel: str, changed_at: _dt.datetime) -> None:
    path = workspace / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("built", encoding="utf-8")
    os.utime(path, (changed_at.timestamp(), changed_at.timestamp()))


class TestLastSeenByName:
    """When the agent last saw a file is read from the session's events, which
    a compaction leaves whole: its only read of a file may be a sub-agent report
    that a compaction has since folded."""

    @pytest.mark.asyncio
    async def test_a_sub_agent_task_naming_the_file_is_when_the_agent_saw_it(
        self, pool: Any
    ) -> None:
        await _create_session(pool, "seen-spawn", contact="user:nicolas")
        await _seeing_call(
            pool,
            "seen-spawn",
            "t1",
            "sessions_spawn",
            {"tools": ["read", "exec"], "prompt": _NEWSLETTER_TASK},
            "I made no edits. Here is the report.",
            _NEWSLETTER_SEEN,
        )
        seen = await _last_seen_by_name(pool, "seen-spawn")
        assert seen["club-newsletter.md"] == _NEWSLETTER_SEEN

    @pytest.mark.asyncio
    async def test_the_latest_seeing_call_wins(self, pool: Any) -> None:
        await _create_session(pool, "seen-latest", contact="user:nicolas")
        later = _NEWSLETTER_SEEN + _dt.timedelta(hours=2)
        await _seeing_call(
            pool,
            "seen-latest",
            "t1",
            "read",
            {"file_path": "/data/workspace/" + _NEWSLETTER},
            "# Newsletter",
            _NEWSLETTER_SEEN,
        )
        await _seeing_call(
            pool,
            "seen-latest",
            "t2",
            "exec",
            {
                "command": "cd /data/workspace/notes; grep -c '?' artifacts/club-newsletter.md"
            },
            "12",
            later,
        )
        assert (await _last_seen_by_name(pool, "seen-latest"))[
            "club-newsletter.md"
        ] == later

    @pytest.mark.asyncio
    async def test_a_failed_call_saw_nothing(self, pool: Any) -> None:
        await _create_session(pool, "seen-failed", contact="user:nicolas")
        await _seeing_call(
            pool,
            "seen-failed",
            "t1",
            "sessions_spawn",
            {"prompt": _NEWSLETTER_TASK},
            "Error: Sub-agent timed out after 600.0s",
            _NEWSLETTER_SEEN,
        )
        assert "club-newsletter.md" not in await _last_seen_by_name(pool, "seen-failed")

    @pytest.mark.asyncio
    async def test_a_call_that_writes_is_not_a_look(self, pool: Any) -> None:
        await _create_session(pool, "seen-write", contact="user:nicolas")
        await _seeing_call(
            pool,
            "seen-write",
            "t1",
            "write",
            {
                "file_path": "/data/workspace/notes/input/a.md",
                "content": "build: swap the word in club-newsletter.md",
            },
            "Wrote 40 bytes",
            _NEWSLETTER_SEEN,
        )
        assert "club-newsletter.md" not in await _last_seen_by_name(pool, "seen-write")

    @pytest.mark.asyncio
    async def test_a_name_ends_where_its_sentence_does(self, pool: Any) -> None:
        await _create_session(pool, "seen-sentence", contact="user:nicolas")
        await _seeing_call(
            pool,
            "seen-sentence",
            "t1",
            "sessions_spawn",
            {"prompt": "Proofread notes/artifacts/flyer-draft.md."},
            "Done.",
            _NEWSLETTER_SEEN,
        )
        assert "flyer-draft.md" in await _last_seen_by_name(pool, "seen-sentence")

    @pytest.mark.asyncio
    async def test_another_sessions_looks_do_not_count(self, pool: Any) -> None:
        await _create_session(pool, "seen-other", contact="system:maintenance")
        await _create_session(pool, "seen-mine", contact="user:nicolas")
        await _seeing_call(
            pool,
            "seen-other",
            "t1",
            "read",
            {"file_path": "/data/workspace/" + _NEWSLETTER},
            "# Newsletter",
            _NEWSLETTER_SEEN,
        )
        assert await _last_seen_by_name(pool, "seen-mine") == {}


class TestChangedSinceSeen:
    """A watched file someone else changed after the agent last saw it is listed."""

    def test_a_file_rebuilt_after_the_report_the_agent_read_is_listed(
        self, tmp_path: Path
    ) -> None:
        _built(tmp_path, _NEWSLETTER, _NEWSLETTER_REBUILT)
        changed = _changed_since_seen(
            tmp_path,
            ["notes/artifacts/"],
            tmp_path / "sw.json",
            {"club-newsletter.md": _NEWSLETTER_SEEN},
        )
        assert changed == [(_NEWSLETTER, _NEWSLETTER_REBUILT, _NEWSLETTER_SEEN)]

    def test_a_file_unchanged_since_the_agent_saw_it_is_not(
        self, tmp_path: Path
    ) -> None:
        _built(tmp_path, _NEWSLETTER, _NEWSLETTER_SEEN - _dt.timedelta(hours=1))
        assert (
            _changed_since_seen(
                tmp_path,
                ["notes/artifacts/"],
                tmp_path / "sw.json",
                {"club-newsletter.md": _NEWSLETTER_SEEN},
            )
            == []
        )

    def test_a_file_the_agent_never_saw_this_session_is_not(
        self, tmp_path: Path
    ) -> None:
        _built(tmp_path, _NEWSLETTER, _NEWSLETTER_REBUILT)
        _built(tmp_path, "notes/artifacts/flyer-draft.md", _NEWSLETTER_REBUILT)
        assert (
            _changed_since_seen(
                tmp_path,
                ["notes/artifacts/"],
                tmp_path / "sw.json",
                {"flyer-draft.md": _NEWSLETTER_REBUILT},
            )
            == []
        )

    def test_a_file_outside_the_watched_paths_is_not(self, tmp_path: Path) -> None:
        _built(tmp_path, "notes/input/club-newsletter.md", _NEWSLETTER_REBUILT)
        assert (
            _changed_since_seen(
                tmp_path,
                ["notes/artifacts/", "notes/sales.md"],
                tmp_path / "sw.json",
                {"club-newsletter.md": _NEWSLETTER_SEEN},
            )
            == []
        )

    def test_a_watched_file_named_on_its_own_is_listed(self, tmp_path: Path) -> None:
        _built(tmp_path, "notes/sales.md", _NEWSLETTER_REBUILT)
        changed = _changed_since_seen(
            tmp_path,
            ["notes/sales.md"],
            tmp_path / "sw.json",
            {"sales.md": _NEWSLETTER_SEEN},
        )
        assert [rel for rel, _, _ in changed] == ["notes/sales.md"]

    def test_a_file_still_as_the_agents_own_write_left_it_is_its_own(
        self, tmp_path: Path
    ) -> None:
        _built(tmp_path, _NEWSLETTER, _NEWSLETTER_REBUILT)
        self_writes = tmp_path / "sw.json"
        maintain_state.record_self_write(
            self_writes,
            tmp_path,
            tmp_path / _NEWSLETTER,
            (tmp_path / _NEWSLETTER).stat().st_mtime_ns,
        )
        assert (
            _changed_since_seen(
                tmp_path,
                ["notes/artifacts/"],
                self_writes,
                {"club-newsletter.md": _NEWSLETTER_SEEN},
            )
            == []
        )


class TestChangedSinceSeenNote:
    def test_names_the_file_when_it_changed_and_when_the_agent_last_saw_it(
        self,
    ) -> None:
        note = _changed_since_seen_note(
            [(_NEWSLETTER, _NEWSLETTER_REBUILT, _NEWSLETTER_SEEN)], _VIENNA
        )
        lines = note.split("\n")
        assert lines[0].startswith("Files someone else changed after you last saw them")
        assert "read the file again before you say what it contains" in lines[0]
        assert lines[1] == (
            "- notes/artifacts/club-newsletter.md — changed Thu, 08. Oct 2026 - "
            "21:05 CEST, last seen Thu, 08. Oct 2026 - 20:20 CEST"
        )
        assert len(lines) == 2

    def test_nothing_changed_is_no_note(self) -> None:
        assert _changed_since_seen_note([], _VIENNA) == ""

    def test_the_three_seen_most_recently_are_named(self) -> None:
        changed = [
            (
                f"notes/artifacts/{i}.md",
                _NEWSLETTER_REBUILT + _dt.timedelta(hours=5),
                _NEWSLETTER_SEEN + _dt.timedelta(hours=i),
            )
            for i in range(4)
        ]
        lines = _changed_since_seen_note(changed, _VIENNA).split("\n")[1:]
        assert [line.split(" — ")[0] for line in lines] == [
            "- notes/artifacts/3.md",
            "- notes/artifacts/2.md",
            "- notes/artifacts/1.md",
        ]


class TestChangedSinceSeenInTheTurn:
    """The agent's history no longer holds the report (the method reads only
    the session's events), and the file on disk is newer than it."""

    @staticmethod
    def _pipeline(pool: Any, workspace: Path, watched: list[str]) -> SimpleNamespace:
        return SimpleNamespace(
            _config=SimpleNamespace(context_watched_paths=watched),
            _pool=pool,
            _context_builder=SimpleNamespace(
                workspace=workspace, self_writes=workspace.parent / "sw.json"
            ),
            _user_tz=_VIENNA,
        )

    @staticmethod
    def _ctx(session_id: str) -> _MessageState:
        ctx = _MessageState(
            text="",
            sender="nicolas",
            talker="user",
            trace_id="tracetrace",
            session_key="user:nicolas",
        )
        ctx.session = cast(Session, SimpleNamespace(id=session_id, messages=[]))
        return ctx

    @pytest.mark.asyncio
    async def test_the_rebuilt_file_is_named(
        self, pool: Any, tmp_path: Path, caplog: Any
    ) -> None:
        await _create_session(pool, "seen-turn", contact="user:nicolas")
        await _seeing_call(
            pool,
            "seen-turn",
            "t1",
            "sessions_spawn",
            {"prompt": _NEWSLETTER_TASK},
            "I made no edits. Here is the report.",
            _NEWSLETTER_SEEN,
        )
        workspace = tmp_path / "workspace"
        _built(workspace, _NEWSLETTER, _NEWSLETTER_REBUILT)
        fake = self._pipeline(pool, workspace, ["notes/artifacts/"])
        with caplog.at_level(logging.INFO, logger="lucyd"):
            note = await MessagePipeline._build_changed_since_seen(
                cast(MessagePipeline, fake), self._ctx("seen-turn")
            )
        assert (
            "- notes/artifacts/club-newsletter.md — changed Thu, 08. Oct 2026 - 21:05 CEST"
            in note
        )
        assert (
            "Files changed since last seen named in the trailer: "
            "notes/artifacts/club-newsletter.md" in caplog.text
        )

    @pytest.mark.asyncio
    async def test_no_watched_paths_reads_nothing(self, tmp_path: Path) -> None:
        fake = self._pipeline(None, tmp_path, [])
        assert (
            await MessagePipeline._build_changed_since_seen(
                cast(MessagePipeline, fake), self._ctx("s")
            )
            == ""
        )


# Two sample lines an agent's CONTEXT.md holds for the user.
_HELD_PROMO = (
    "- **PROMO's \"first order only\" won't hold on a shop payment link.** My research "
    "found it Saturday afternoon and I never said so; since Sunday 13:00 the notes say it too."
)
_HELD_MATCHES = (
    "- **The October club matches (open question, asked: not yet):** the notes still have four "
    "on the calendar, Thu Oct 15 at 14:00, Oct 21, Oct 22 and Oct 28, kept separate from the "
    "November games by the user's own Oct 4 call. Ask plainly, once."
)


def _context_md(*bullets: str, heading: str = "## Holding for him") -> str:
    return "\n".join(
        [
            "# CONTEXT.md — the user, right now",
            "",
            "## In the middle of",
            "",
            "- **The offer:** a workshop seat at 120 net, 100 with PROMO, paid through the shop.",
            "",
            heading,
            "",
            *bullets,
            "",
        ]
    )


def _user_says(text: str, at: _dt.datetime) -> dict[str, Any]:
    stamp = at.astimezone(_VIENNA).strftime("%a, %d. %b %Y - %H:%M %Z")
    return {
        "role": "user",
        "content": f"[{stamp}]\n[voice message, saved: /tmp/x.oga]: {text}",
        "_created_at": at,
    }


def _held(
    messages: list[dict[str, Any]], context: str, pronouns: Pronouns = _HE
) -> str:
    now = messages[-1]["_created_at"]
    return _held_lines_note(
        context, cast(list[Message], messages), now, _VIENNA, pronouns
    )


_SUN_1605 = _dt.datetime(2026, 10, 11, 16, 5, 0, tzinfo=_dt.timezone.utc)


class TestHeldLinesNote:
    """A line the agent holds for the user rides the trailer when the user's turn touches it.

    A caveat can sit in the always-loaded CONTEXT.md through a whole
    conversation about its topic, and a dated question can go unasked. The
    opener is where the agent leads with what it holds; nothing else points
    at a held line after it."""

    def test_the_users_word_for_the_code_names_the_line_that_carries_it(
        self,
    ) -> None:
        messages = [
            _user_says(
                "I was just reading the letter again, I'm happy with it.", _SUN_1605
            ),
            _user_says(
                "And when they use the promo code from the flyer, they get 50 off.",
                _SUN_1605 + _dt.timedelta(minutes=8),
            ),
        ]
        note = _held(messages, _context_md(_HELD_PROMO, _HELD_MATCHES))
        lines = note.split("\n")
        assert lines[0].startswith("Lines you are holding for him")
        assert len(lines) == 2
        assert lines[1].startswith(
            "- PROMO's \"first order only\" won't hold on a shop"
        )
        assert lines[1].endswith("— his message names PROMO")

    def test_a_line_already_named_in_this_conversation_is_not_named_again(self) -> None:
        messages = [
            _user_says("The promo code from the flyer takes 50 off.", _SUN_1605),
            _user_says(
                "So with the promo code it's 100 straight.",
                _SUN_1605 + _dt.timedelta(minutes=5),
            ),
        ]
        assert _held(messages, _context_md(_HELD_PROMO)) == ""

    def test_the_next_conversation_names_it_again(self) -> None:
        messages = [
            _user_says("The promo code from the flyer takes 50 off.", _SUN_1605),
            _user_says(
                "Back. The promo code, once more.", _SUN_1605 + _dt.timedelta(hours=2)
            ),
        ]
        assert "PROMO" in _held(messages, _context_md(_HELD_PROMO))

    def test_a_line_dated_ahead_is_named_at_the_users_opener_and_once_in_that_conversation(
        self,
    ) -> None:
        mon_1930 = _dt.datetime(2026, 10, 12, 19, 30, tzinfo=_dt.timezone.utc)
        context = _context_md(_HELD_MATCHES)
        opener = [_user_says("Okay, I'm done for today.", mon_1930)]
        second = opener + [
            _user_says(
                "One more thing about dinner.", mon_1930 + _dt.timedelta(minutes=7)
            )
        ]
        third = second + [
            _user_says("Good night.", mon_1930 + _dt.timedelta(minutes=10))
        ]
        note = _held(opener, context)
        assert note.split("\n")[1].startswith(
            "- The October club matches (open question"
        )
        assert note.endswith("— dated 3 days ahead")
        assert _held(second, context) == ""
        assert _held(third, context) == ""

    def test_a_date_weeks_out_is_named_at_the_opener_with_the_days_left(self) -> None:
        line = (
            "- **The grant paperwork** has to be filed by Nov 21, or the year is lost."
        )
        opener = [_user_says("Morning. Coffee first.", _SUN_1605)]
        assert _held(opener, _context_md(line)).endswith("— dated 41 days ahead")

    def test_the_next_conversations_opener_names_a_dated_line_again(self) -> None:
        line = (
            "- **The grant paperwork** has to be filed by Nov 21, or the year is lost."
        )
        messages = [
            _user_says("Morning. Coffee first.", _SUN_1605),
            _user_says("Back from lunch.", _SUN_1605 + _dt.timedelta(hours=3)),
        ]
        assert _held(messages, _context_md(line)).endswith("— dated 41 days ahead")

    def test_dated_lines_take_the_openers_slots_before_a_term_match_nearest_first(
        self,
    ) -> None:
        context = _context_md(
            _HELD_PROMO,
            "- **The grant paperwork** has to be filed by Nov 21, or the year is lost.",
            "- **The domain** runs out on 2026-10-20 unless someone renews it.",
        )
        opener = [_user_says("The promo code from the flyer takes 50 off.", _SUN_1605)]
        lines = _held(opener, context).split("\n")
        assert len(lines) == 3
        assert lines[1].startswith("- The domain runs out")
        assert lines[1].endswith("— dated 9 days ahead")
        assert lines[2].startswith("- The grant paperwork")
        assert lines[2].endswith("— dated 41 days ahead")
        second = opener + [
            _user_says(
                "So with the promo code it's 100.",
                _SUN_1605 + _dt.timedelta(minutes=4),
            )
        ]
        assert _held(second, context).endswith("— his message names PROMO")

    def test_a_soon_dated_line_the_opener_had_no_slot_for_comes_on_the_users_second_turn(
        self,
    ) -> None:
        context = _context_md(
            "- **The domain** runs out on 2026-10-12 unless someone renews it.",
            "- **The PROMO code** expires 13.10. at midnight, local time.",
            "- **The room** for Oct 14 is only pencilled in.",
        )
        opener = [_user_says("Hi.", _SUN_1605)]
        assert len(_held(opener, context).split("\n")) == 3
        second = opener + [
            _user_says("What's next?", _SUN_1605 + _dt.timedelta(minutes=5))
        ]
        note = _held(second, context)
        assert note.split("\n")[1].startswith("- The room for Oct 14")
        assert note.endswith("— dated within 3 days")

    def test_a_date_of_today_or_before_is_not_named(self) -> None:
        context = _context_md(
            "- **The FAQ rewrite ordered Oct 11** hasn't landed in the notes yet.",
            "- **The letter** went out on Oct 4 and nobody answered.",
        )
        messages = [
            _user_says("Hi.", _SUN_1605),
            _user_says("What's next?", _SUN_1605 + _dt.timedelta(minutes=5)),
        ]
        assert _held(messages[:1], context) == ""
        assert _held(messages, context) == ""

    def test_the_german_day_month_form_is_a_date(self) -> None:
        line = "- **The PROMO code** expires 13.10. at midnight, local time."
        assert _held([_user_says("Hi.", _SUN_1605)], _context_md(line)).endswith(
            "— dated 2 days ahead"
        )

    def test_no_section_and_no_match_add_nothing(self) -> None:
        messages = [_user_says("The promo code from the flyer.", _SUN_1605)]
        assert _held(messages, _context_md(_HELD_PROMO, heading="## On my mind")) == ""
        assert (
            _held(
                [_user_says("How was your day?", _SUN_1605)], _context_md(_HELD_PROMO)
            )
            == ""
        )

    def test_at_most_two_lines_a_turn_and_the_rest_on_the_next_mention(self) -> None:
        context = _context_md(
            "- **Invoices:** with Paybox paid, the ledger writes the invoice.",
            "- **Booking texts** assume payment at booking, Paybox charges after.",
            "- **Refunds:** Paybox never refunds the hour.",
        )
        first = [_user_says("I set up Paybox today.", _SUN_1605)]
        assert len(_held(first, context).split("\n")) == 3
        second = first + [
            _user_says("Paybox again.", _SUN_1605 + _dt.timedelta(minutes=5))
        ]
        assert (
            _held(second, context).split("\n")[1].startswith("- Refunds: Paybox never")
        )

    def test_a_name_matches_only_as_written_a_code_in_any_case(self) -> None:
        context = _context_md("- **The rights report:** the Data Act question is open.")
        assert _held([_user_says("the data is all there", _SUN_1605)], context) == ""
        assert "names Data" in _held(
            [_user_says("what about the Data Act?", _SUN_1605)], context
        )

    def test_weekday_and_month_names_are_not_terms(self) -> None:
        context = _context_md(
            "- **Since Monday** the Service menu is off, until October."
        )
        assert (
            _held([_user_says("On Monday in October we start.", _SUN_1605)], context)
            == ""
        )

    def test_a_language_name_is_not_a_term(self) -> None:
        context = _context_md("- **The FAQ** reads as ironic to a German reader.")
        assert (
            _held(
                [_user_says("I'm saying a few sentences in German.", _SUN_1605)],
                context,
            )
            == ""
        )

    def test_the_users_timestamp_header_is_not_their_words(self) -> None:
        context = _context_md("- **Talk timing** in CEST, the Zoom room opens early.")
        assert _held([_user_says("hello there", _SUN_1605)], context) == ""

    def test_a_framework_row_is_not_a_user_turn(self) -> None:
        summary = {
            "role": "user",
            "content": "[Conversation summary]",
            "synthetic": True,
            "compaction": True,
            "_created_at": _dt.datetime(2026, 10, 12, 19, 29, tzinfo=_dt.timezone.utc),
        }
        opener = _user_says(
            "Okay, I'm done for today.",
            _dt.datetime(2026, 10, 12, 19, 30, tzinfo=_dt.timezone.utc),
        )
        # The user's message is the conversation's opener: were the summary a
        # user turn, it would have taken the line and left the opener nothing.
        assert _held([summary, opener], _context_md(_HELD_MATCHES)).endswith(
            "— dated 3 days ahead"
        )

    def test_the_section_and_header_follow_the_configured_pronouns(self) -> None:
        context = _context_md(_HELD_PROMO, heading="## Holding for them")
        note = _held(
            [_user_says("the promo code", _SUN_1605)], context, DEFAULT_PRONOUNS
        )
        assert note.startswith("Lines you are holding for them")
        assert note.endswith("— their message names PROMO")
        assert (
            _held(
                [_user_says("the promo code", _SUN_1605)],
                _context_md(_HELD_PROMO),
                DEFAULT_PRONOUNS,
            )
            == ""
        )


class TestQuietNightCueInjection:
    """The diary turn is told, as a measured fact, that nothing happened since the last one.

    Without the fact, a diary turn after days without a message can rewrite
    CONTEXT.md anyway (a silent-day line the prompt forbids, a mood re-derived
    from days-old material), while other quiet nights leave it byte-identical:
    stochastic under one prompt.
    """

    @pytest.fixture(autouse=True)
    def _root(self, tmp_path: Path) -> None:
        self._tmp = tmp_path

    def _quiet_night(self) -> tuple[SimpleNamespace, Path, Path, _dt.datetime]:
        """Nothing moved since the previous diary turn 24 h ago.

        Stable files and the user's last message are three days old; the
        previous diary turn's own files landed seconds before its discard
        event; the maintenance pass wrote its ledger at noon.
        """
        fake, _session = TestVoiceCueInjection._fake_pipeline(self._tmp)
        ws, data_dir = fake._context_builder.workspace, fake._config.data_dir
        now = _dt.datetime.now(_dt.timezone.utc)
        since = now - _dt.timedelta(hours=24)
        for name in _STABLE_FILES:
            os.utime(ws / name, ((now - _dt.timedelta(days=3)).timestamp(),) * 2)
        maintain_state.record_user_message(
            maintain_state.user_watermark_path(data_dir), now - _dt.timedelta(days=3)
        )
        _write_at(ws / "MEMORY.md", since - _dt.timedelta(seconds=46))
        _write_at(
            ws / "notes" / "diaries" / "2026-09-08.md",
            since - _dt.timedelta(seconds=46),
        )
        _write_at(ws / "CONTEXT.md", since - _dt.timedelta(seconds=6))
        _write_at(ws / "LEDGER.md", since + _dt.timedelta(hours=8))
        fake._pool = SimpleNamespace(fetchval=AsyncMock(return_value=since))
        return fake, ws, data_dir, since

    @staticmethod
    async def _run(fake: SimpleNamespace, *, force_compact: bool = True) -> str:
        text = "[AUTOMATED DAILY MAINTENANCE] ..." if force_compact else "hey"
        ctx = _MessageState(
            text=text,
            sender="nicolas",
            talker="user",
            trace_id="t",
            session_key="user:nicolas",
            force_compact=force_compact,
        )
        await MessagePipeline._resolve_session(cast(MessagePipeline, fake), ctx)
        await MessagePipeline._setup_session(cast(MessagePipeline, fake), ctx)
        return _turn_text(fake._session_mgr.get_or_create.return_value)

    @pytest.mark.asyncio
    async def test_quiet_diary_turn_gets_the_cue(self) -> None:
        fake, _ws, _data_dir, since = self._quiet_night()
        out = await self._run(fake)
        assert "[AUTOMATED DAILY MAINTENANCE] ..." in out
        assert "[system: Nothing new since the last diary turn (" in out
        assert "carry CONTEXT.md forward unchanged" in out
        assert out.count("[system: Nothing new") == 1
        assert fake._pool.fetchval.await_args.args[1:] == ("user:nicolas", "diary_turn")

    @pytest.mark.asyncio
    async def test_the_cue_is_not_part_of_the_diary_prompt_row(self) -> None:
        """The quiet-night cue is framework text, so the harvest and the
        compaction summarizer must not read it back as the prompt's words."""
        fake, _ws, _data_dir, _since = self._quiet_night()
        await self._run(fake)
        session = fake._session_mgr.get_or_create.return_value
        assert "Nothing new since" not in _persisted_words(session)
        assert (
            "Nothing new since"
            in session.add_user_message.call_args.kwargs["system_cue"]
        )

    @pytest.mark.asyncio
    async def test_a_user_message_after_the_last_diary_turn_means_no_cue(self) -> None:
        fake, _ws, data_dir, since = self._quiet_night()
        maintain_state.record_user_message(
            maintain_state.user_watermark_path(data_dir),
            since + _dt.timedelta(hours=10),
        )
        out = await self._run(fake)
        assert "Nothing new since" not in out

    @pytest.mark.asyncio
    async def test_a_daily_note_after_the_last_diary_turn_means_no_cue(self) -> None:
        # A note in a nested folder: the maintain diff walks the tree recursively.
        fake, ws, _data_dir, since = self._quiet_night()
        _write_at(
            ws / "notes" / "daily" / "2026-09-09.md",
            since + _dt.timedelta(hours=12),
        )
        out = await self._run(fake)
        assert "Nothing new since" not in out

    @pytest.mark.asyncio
    async def test_a_changed_identity_file_is_something_new(self) -> None:
        # The two diary-turn cues are exclusive: an AGENTS.md edit is itself
        # news, and the identity cue is the one that states it.
        fake, ws, _data_dir, since = self._quiet_night()
        os.utime(ws / "AGENTS.md", ((since + _dt.timedelta(hours=2)).timestamp(),) * 2)
        out = await self._run(fake)
        assert "changed after the last diary turn." in out
        assert "Nothing new since" not in out

    @pytest.mark.asyncio
    async def test_conversation_turn_never_gets_the_cue(self) -> None:
        # Same quiet workspace, but the user's message IS the news — the cue is
        # for the writer that runs without the user.
        fake, _ws, _data_dir, _since = self._quiet_night()
        out = await self._run(fake, force_compact=False)
        assert "hey" in out
        assert "Nothing new since" not in out

    @pytest.mark.asyncio
    async def test_no_prior_diary_turn_means_no_cue(self) -> None:
        fake, _ws, _data_dir, _since = self._quiet_night()
        fake._pool = SimpleNamespace(fetchval=AsyncMock(return_value=None))
        out = await self._run(fake)
        assert "Nothing new since" not in out

    @pytest.mark.asyncio
    async def test_the_agents_own_write_after_the_last_diary_turn_is_still_a_quiet_night(
        self,
        agent_fs,
    ) -> None:
        # A note the agent dropped into notes/input/ and a line it added to
        # USER.md are its own, not something that arrived.
        fake, ws, data_dir, _since = self._quiet_night()
        agent_fs(ws, data_dir)
        (ws / "notes" / "input").mkdir(parents=True)
        assert tool_write(
            str(ws / "notes" / "input" / "idea.md"), "an idea"
        ).startswith("Written")
        assert tool_edit(
            str(ws / "USER.md"), "# USER.md", "# USER.md\n- moved"
        ).startswith("Edited")
        out = await self._run(fake)
        assert "changed after" not in out
        assert "[system: Nothing new since the last diary turn (" in out


class TestTheAgentsOwnEditThroughTheDaemonWiring:
    """The agent's own edit is not a change, on the daemon's own wiring.

    ``_init_tools`` wires the filesystem tools and ``_init_context`` the
    builder from one config, so the agent's ``edit`` lands in the record the
    identity cue reads. Measured on mtime alone, the agent's own edit of
    USER.md would tell its next turn the file "changed after your last turn …
    changelog at the bottom of MAINTAIN.md".
    """

    @staticmethod
    async def _agent_edit_then_user_message(
        tmp_path: Path,
        *,
        edited_after_the_agent: bool,
    ) -> tuple[LucydDaemon, _dt.datetime, str]:
        ws = tmp_path / "workspace"
        ws.mkdir()
        for name in _STABLE_FILES:
            (ws / name).write_text(f"# {name}\n")
            os.utime(ws / name, (time.time() - 2 * 86400,) * 2)
        daemon = LucydDaemon(
            Config(
                {
                    "agent": {
                        "name": "Lucy",
                        "workspace": str(ws),
                        "context": {"stable": list(_STABLE_FILES), "semi_stable": []},
                    },
                    "user": {"name": "nicolas", "timezone": "Europe/Vienna"},
                    "models": {
                        "primary": {
                            "provider": "anthropic",
                            "model": "m",
                            "cost_per_mtok": [1.0, 1.0, 1.0, 1.0],
                        }
                    },
                    "paths": {"data_dir": str(tmp_path / "data")},
                    "tools": {
                        "enabled": ["read", "write", "edit"],
                        "filesystem": {"allowed_paths": [str(ws)]},
                    },
                },
                config_dir=tmp_path,
            )
        )
        daemon.session_mgr = MagicMock()
        daemon._init_context()
        daemon._init_tools()
        user_last = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(hours=1)
        maintain_state.record_user_message(
            maintain_state.user_watermark_path(daemon.config.data_dir), user_last
        )
        # The diary turn's Life Event, through the registry as the loop runs it.
        result = await daemon.tool_registry.execute(
            "edit",
            {
                "file_path": str(ws / "USER.md"),
                "old_string": "# USER.md",
                "new_string": "# USER.md\n## Life Events\n- moved to Lisbon",
            },
        )
        assert result["text"] == f"Edited {ws / 'USER.md'}"
        if edited_after_the_agent:
            (ws / "USER.md").write_text("# USER.md\n## Life Events\n- moved to Porto")
            os.utime(ws / "USER.md", (time.time() + 5,) * 2)
        session = SimpleNamespace(
            id="sess-fake",
            model="",
            trace_id="",
            messages=[],
            add_user_message=AsyncMock(),
        )
        fake = SimpleNamespace(
            _session_mgr=SimpleNamespace(
                has_session=AsyncMock(return_value=True),
                get_or_create=AsyncMock(return_value=session),
                save_state=AsyncMock(),
            ),
            _config=daemon.config,
            _context_builder=daemon.context_builder,
            _user_tz=_dt.timezone.utc,
            _pool=None,
            _current_session=None,
        )
        ctx = _MessageState(
            text="morning",
            sender="nicolas",
            talker="user",
            trace_id="t",
            session_key="user:nicolas",
        )
        await MessagePipeline._resolve_session(cast(MessagePipeline, fake), ctx)
        await MessagePipeline._setup_session(cast(MessagePipeline, fake), ctx)
        return daemon, user_last, _turn_text(session)

    @pytest.mark.asyncio
    async def test_the_agents_own_edit_gets_no_identity_cue(
        self, tmp_path: Path, agent_fs
    ) -> None:
        # agent_fs: puts tools.filesystem back after the daemon's own configure().
        daemon, user_last, text = await self._agent_edit_then_user_message(
            tmp_path, edited_after_the_agent=False
        )
        assert daemon.context_builder.stable_changed_since(user_last) == []
        assert "changed after" not in text

    @pytest.mark.asyncio
    async def test_an_edit_after_the_agents_gets_the_identity_cue(
        self, tmp_path: Path, agent_fs
    ) -> None:
        # agent_fs: puts tools.filesystem back after the daemon's own configure().
        daemon, user_last, text = await self._agent_edit_then_user_message(
            tmp_path, edited_after_the_agent=True
        )
        assert [
            n for n, _ in daemon.context_builder.stable_changed_since(user_last)
        ] == ["USER.md"]
        assert "[system: USER.md (" in text
        assert "changed after your last turn." in text


class TestLastDiaryTurnAt:
    """The previous diary turn is read off its own ``discard`` event, by contact."""

    @staticmethod
    async def _session(pool, sid: str, contact: str, *, closed: bool = False) -> None:
        await pool.execute(
            "INSERT INTO sessions.sessions (id, contact, model, closed_at) "
            "VALUES ($1, $2, 'test-model', $3)",
            sid,
            contact,
            _dt.datetime.now(_dt.timezone.utc) if closed else None,
        )

    @staticmethod
    async def _event(
        pool, sid: str, event_type: str, payload: dict[str, str], age: str
    ) -> None:
        await pool.execute(
            "INSERT INTO sessions.events (session_id, event_type, payload, created_at) "
            f"VALUES ($1, $2, $3::jsonb, NOW() - INTERVAL '{age}')",
            sid,
            event_type,
            json.dumps(payload),
        )

    @pytest.mark.asyncio
    async def test_newest_diary_discard_for_the_contact_across_sessions(
        self, pool
    ) -> None:
        # The weekly reset closes the session a diary turn ran in; the next
        # diary turn must still see it, so the read goes by contact.
        await self._session(pool, "diary-old", "user:Nicolas", closed=True)
        await self._session(pool, "diary-open", "user:Nicolas")
        await self._session(pool, "diary-other", "user:Someone")
        await self._event(
            pool,
            "diary-old",
            "discard",
            {"type": "discard", "reason": "diary_turn"},
            "2 days",
        )
        await self._event(
            pool,
            "diary-open",
            "discard",
            {"type": "discard", "reason": "diary_turn"},
            "1 day",
        )
        await self._event(
            pool,
            "diary-open",
            "discard",
            {"type": "discard", "reason": "something_else"},
            "1 hour",
        )
        await self._event(
            pool,
            "diary-open",
            "compaction",
            {"type": "compaction", "removed_messages": 3},
            "1 hour",
        )
        await self._event(
            pool,
            "diary-other",
            "discard",
            {"type": "discard", "reason": "diary_turn"},
            "1 minute",
        )
        last = await _last_diary_turn_at(pool, "user:Nicolas")
        assert last is not None
        age_h = (_dt.datetime.now(_dt.timezone.utc) - last).total_seconds() / 3600
        assert 23.9 <= age_h <= 24.1, (
            f"expected the 1-day-old diary discard, got {age_h:.2f} h"
        )

    @pytest.mark.asyncio
    async def test_none_when_no_diary_turn_is_on_record(self, pool) -> None:
        await self._session(pool, "diary-none", "user:Nicolas")
        await self._event(
            pool,
            "diary-none",
            "compaction",
            {"type": "compaction", "removed_messages": 3},
            "1 hour",
        )
        assert await _last_diary_turn_at(pool, "user:Nicolas") is None


# ─── voice backstop ───────────────────────────────────────────────


class TestSpeakable:
    def test_strips_markup_emoji_and_urls(self) -> None:
        text = (
            "**hey** — the _mini 2_ is the move 🚀\n- ~170 bucks\n"
            "- see https://example.com/x 🙂"
        )
        assert _speakable(text) == "hey — the mini 2 is the move 170 bucks see link"

    def test_plain_text_unchanged(self) -> None:
        assert _speakable("ok, looking into it") == "ok, looking into it"

    def test_only_emoji_is_empty(self) -> None:
        assert _speakable("🚀🙂") == ""

    def test_markdown_link_speaks_as_its_label(self) -> None:
        assert (
            _speakable("read [the review](https://x.io/r) first")
            == "read the review first"
        )

    def test_audio_tags_survive_for_the_voice(self) -> None:
        assert (
            _speakable("[sighs] **okay**… that one stung")
            == "[sighs] okay… that one stung"
        )


class TestHasAudio:
    def test_audio_suffixes(self) -> None:
        assert _has_audio(["/tmp/lucyd-tts-abc.mp3"])
        assert _has_audio(["/tmp/x.pdf", "/tmp/y.OGA"])

    def test_non_audio(self) -> None:
        assert not _has_audio(["/tmp/x.pdf", "/tmp/y.png"])
        assert not _has_audio([])


class _FakeRegistry:
    def __init__(
        self, tools: set[str], result: dict[str, object] | None = None
    ) -> None:
        self._tools = tools
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.voicing: list[bool] = []
        self.result = (
            result
            if result is not None
            else {
                "text": "Voice message delivered to Nicolas (1234 bytes).",
                "attachments": ["/tmp/lucyd-tts-backstop.mp3"],
            }
        )

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    async def execute(
        self, name: str, arguments: dict[str, object]
    ) -> dict[str, object]:
        self.calls.append((name, arguments))
        self.voicing.append(is_voicing_reply())
        return self.result


class TestVoiceBackstop:
    """A voice turn answered in text gets its text spoken by the framework.

    A rule that lives only in AGENTS.md and the per-turn cue gets skipped,
    typically right after a compaction removed every earlier tts call from
    view.
    """

    @staticmethod
    def _ctx(voice: bool = True) -> _MessageState:
        return _MessageState(
            text="",
            sender="nicolas",
            talker="user",
            trace_id="trace",
            inbound_voice=voice,
        )

    async def _run(
        self, ctx: _MessageState, reply: str, atts: list[str], registry: _FakeRegistry
    ) -> tuple[str, list[str]]:
        fake = SimpleNamespace(
            _tool_registry=registry, _config=SimpleNamespace(bridges_exit_socket="")
        )
        return await MessagePipeline._voice_backstop(
            cast(MessagePipeline, fake),
            ctx,
            reply,
            atts,
        )

    @pytest.mark.asyncio
    async def test_text_only_reply_to_voice_turn_is_spoken(self) -> None:
        reg = _FakeRegistry({"tts"})
        out = await self._run(
            self._ctx(), "**hey** — yeah, i noticed the skip 🚀", [], reg
        )
        assert reg.calls == [("tts", {"text": "hey — yeah, i noticed the skip"})]
        assert out == ("", ["/tmp/lucyd-tts-backstop.mp3"])

    @pytest.mark.asyncio
    async def test_the_tts_call_is_marked_as_voicing_a_written_reply_and_only_it(
        self,
    ) -> None:
        """The tts plugin's length check sends a script back to the model to
        shorten; the backstop's script is a reply already written, so the call
        carries the mark and the mark ends with it."""
        reg = _FakeRegistry({"tts"})
        await self._run(self._ctx(), "hey", [], reg)
        assert reg.voicing == [True]
        assert not is_voicing_reply()

    @pytest.mark.asyncio
    async def test_existing_audio_reply_is_left_alone(self) -> None:
        reg = _FakeRegistry({"tts"})
        atts = ["/tmp/lucyd-tts-own.mp3"]
        assert await self._run(self._ctx(), "NO_REPLY", atts, reg) == ("NO_REPLY", atts)
        assert reg.calls == []

    @pytest.mark.asyncio
    async def test_typed_turn_is_not_spoken(self) -> None:
        reg = _FakeRegistry({"tts"})
        assert await self._run(self._ctx(voice=False), "hey", [], reg) == ("hey", [])
        assert reg.calls == []

    @pytest.mark.asyncio
    async def test_no_tts_tool_leaves_text_delivery_intact(self) -> None:
        reg = _FakeRegistry(set())
        assert await self._run(self._ctx(), "hey", ["/tmp/x.pdf"], reg) == (
            "hey",
            ["/tmp/x.pdf"],
        )
        assert reg.calls == []

    @pytest.mark.asyncio
    async def test_tts_failure_never_blocks_the_reply(self) -> None:
        reg = _FakeRegistry(
            {"tts"}, result={"text": "Error: ElevenLabs quota", "attachments": []}
        )
        assert await self._run(self._ctx(), "hey", [], reg) == ("hey", [])
        assert len(reg.calls) == 1

    @pytest.mark.asyncio
    async def test_nothing_speakable_means_no_call(self) -> None:
        reg = _FakeRegistry({"tts"})
        assert await self._run(self._ctx(), "🚀🙂", [], reg) == ("🚀🙂", [])
        assert await self._run(self._ctx(), "   ", [], reg) == ("   ", [])
        assert reg.calls == []


class TestDeliverReplyAudioTags:
    """Audio tags are voice-only: the text reply never shows one.

    The voice backstop still receives them — a voice turn answered in text
    is spoken with the tags performed, while the caption the user reads is clean.
    """

    @staticmethod
    async def _deliver(
        reply: str,
        *,
        voice: bool,
        atts: list[str] | None = None,
        registry: _FakeRegistry | None = None,
    ) -> dict[str, object]:
        reg = registry or _FakeRegistry({"tts"})
        fake = SimpleNamespace(
            _config=SimpleNamespace(silent_tokens=["NO_REPLY"], bridges_exit_socket=""),
            _tool_registry=reg,
        )
        fake._voice_backstop = lambda c, r, a: MessagePipeline._voice_backstop(
            cast(MessagePipeline, fake), c, r, a
        )
        ctx = _MessageState(
            text="",
            sender="nicolas",
            talker="user",
            trace_id="trace",
            inbound_voice=voice,
        )
        ctx.session = cast(Session, SimpleNamespace(id="sess-1"))
        ctx.response = LLMResponse(
            text=reply,
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(),
            attachments=atts or [],
        )
        resolved: list[dict[str, object]] = []
        await MessagePipeline._deliver_reply(
            cast(MessagePipeline, fake), ctx, resolved.append
        )
        return resolved[0]

    @pytest.mark.asyncio
    async def test_text_reply_is_stripped(self) -> None:
        reg = _FakeRegistry({"tts"})
        out = await self._deliver(
            "[laughs] okay, fair [sighs].", voice=False, registry=reg
        )
        assert out["reply"] == "okay, fair."
        assert reg.calls == []

    @pytest.mark.asyncio
    async def test_backstop_speaks_the_tags_the_caption_drops(self) -> None:
        reg = _FakeRegistry({"tts"})
        out = await self._deliver(
            "[sighs] okay… that one stung.\n\n- the hook\n- [laughs] the ask",
            voice=True,
            registry=reg,
        )
        assert reg.calls == [("tts", {"text": "[sighs] okay… that one stung."})]
        assert out["reply"] == "- the hook\n- the ask"
        assert out["attachments"] == ["/tmp/lucyd-tts-backstop.mp3"]


class TestDeliverReplyBackstopText:
    """The backstop speaks the prose; the text keeps only what the user scrolls back to.

    A text-only reply to a voice turn that the backstop speaks must not also
    be delivered as the full text — every word twice (a long reply as a
    separate bubble past Telegram's 1024-char caption limit, a short one as
    the caption). Text beside voice is intended when it adds something (the
    reaction spoken, an outline as text); a restatement is the defect.
    """

    _deliver = staticmethod(TestDeliverReplyAudioTags._deliver)

    @pytest.mark.asyncio
    async def test_spoken_conversational_reply_sends_voice_only(self) -> None:
        reply = (
            "nice progress today, really.\n\n"
            "wrap it up for tonight. i'll be here when you pick it up again. 🚀"
        )
        reg = _FakeRegistry({"tts"})
        out = await self._deliver(reply, voice=True, registry=reg)
        assert reg.calls == [
            (
                "tts",
                {
                    "text": "nice progress today, really. wrap it up for "
                    "tonight. i'll be here when you pick it up "
                    "again."
                },
            )
        ]
        assert out["reply"] == ""
        assert out["attachments"] == ["/tmp/lucyd-tts-backstop.mp3"]

    @pytest.mark.asyncio
    async def test_list_goes_to_the_screen_not_the_voice(self) -> None:
        reply = (
            "okay, don't write a speech yet.\n\n"
            "the shape:\n1. hook\n2. story\n3. ask\n\n"
            "one section a night."
        )
        reg = _FakeRegistry({"tts"})
        out = await self._deliver(reply, voice=True, registry=reg)
        assert reg.calls == [
            ("tts", {"text": "okay, don't write a speech yet. one section a night."})
        ]
        assert out["reply"] == "the shape:\n1. hook\n2. story\n3. ask"
        assert out["attachments"] == ["/tmp/lucyd-tts-backstop.mp3"]

    @pytest.mark.asyncio
    async def test_code_block_stays_whole_across_blank_lines(self) -> None:
        reply = "run this:\n```\nls -la\n\nwc -l x\n```\n\ntell me what it says."
        reg = _FakeRegistry({"tts"})
        out = await self._deliver(reply, voice=True, registry=reg)
        assert reg.calls == [("tts", {"text": "tell me what it says."})]
        assert out["reply"] == "run this:\n```\nls -la\n\nwc -l x\n```"

    @pytest.mark.asyncio
    async def test_links_leave_the_prose_for_the_screen(self) -> None:
        reply = "read [the review](https://x.io/r) first, then https://y.io/s."
        reg = _FakeRegistry({"tts"})
        out = await self._deliver(reply, voice=True, registry=reg)
        assert reg.calls == [("tts", {"text": "read the review first, then link"})]
        assert out["reply"] == "https://x.io/r\n\nhttps://y.io/s"

    @pytest.mark.asyncio
    async def test_list_only_reply_is_spoken_and_kept(self) -> None:
        reply = "- the hook\n- the story\n- the ask"
        reg = _FakeRegistry({"tts"})
        out = await self._deliver(reply, voice=True, registry=reg)
        assert reg.calls == [("tts", {"text": "the hook the story the ask"})]
        assert out["reply"] == reply
        assert out["attachments"] == ["/tmp/lucyd-tts-backstop.mp3"]

    @pytest.mark.asyncio
    async def test_failed_backstop_keeps_the_text(self) -> None:
        reg = _FakeRegistry(
            {"tts"}, result={"text": "Error: ElevenLabs quota", "attachments": []}
        )
        out = await self._deliver("go to bed on this one.", voice=True, registry=reg)
        assert out["reply"] == "go to bed on this one."
        assert out["attachments"] == []

    @pytest.mark.asyncio
    async def test_typed_turn_keeps_the_text(self) -> None:
        out = await self._deliver("go to bed on this one.", voice=False)
        assert out["reply"] == "go to bed on this one."

    @pytest.mark.asyncio
    async def test_the_agents_own_voice_note_keeps_its_text(self) -> None:
        atts = ["/tmp/lucyd-tts-own.mp3"]
        out = await self._deliver("the order:\nhook, story, ask", voice=True, atts=atts)
        assert out["reply"] == "the order:\nhook, story, ask"
        assert out["attachments"] == atts

    @pytest.mark.asyncio
    async def test_voice_reply_closed_silent_is_unchanged(self) -> None:
        out = await self._deliver(
            "NO_REPLY", voice=True, atts=["/tmp/lucyd-tts-own.mp3"]
        )
        assert out["reply"] == ""
        assert out["attachments"] == ["/tmp/lucyd-tts-own.mp3"]


# ─── _time_of_day_steer (night-guard for fired turns) ────────────


# The [user] sleep_window default, parsed.
_NIGHT = (_dt.time(22, 0), _dt.time(8, 0))
_SAMPLE_STEER: dict[str, Any] = {"pronouns": _HE, "silent_token": "NO_REPLY"}


class TestTimeOfDaySteer:
    def test_sleeping_hour_adds_dont_disturb_steer(self):
        import datetime as dt

        for hour in (22, 23, 0, 4, 7):
            steer = _time_of_day_steer(
                dt.datetime(2026, 5, 26, hour, 0), _NIGHT, **_SAMPLE_STEER
            )
            assert "sleeping window (22:00–08:00)" in steer
            assert "NO_REPLY" in steer or "hold it" in steer

    def test_daytime_hour_has_no_dont_disturb_steer(self):
        import datetime as dt

        for hour in (8, 12, 14, 21):
            steer = _time_of_day_steer(
                dt.datetime(2026, 5, 26, hour, 0), _NIGHT, **_SAMPLE_STEER
            )
            assert "sleeping window" not in steer
            # still states the local time for awareness
            assert "local time" in steer

    def test_configured_window_moves_the_hours(self):
        """[user] sleep_window 23:30-06:15: the steer follows it to the minute."""
        window = (_dt.time(23, 30), _dt.time(6, 15))
        asleep = [(23, 30), (0, 0), (6, 14)]
        awake = [(22, 0), (23, 29), (6, 15), (7, 0)]
        for hour, minute in asleep:
            steer = _time_of_day_steer(
                _dt.datetime(2026, 9, 19, hour, minute), window, **_SAMPLE_STEER
            )
            assert "sleeping window (23:30–06:15)" in steer
        for hour, minute in awake:
            steer = _time_of_day_steer(
                _dt.datetime(2026, 9, 19, hour, minute), window, **_SAMPLE_STEER
            )
            assert "sleeping window" not in steer

    def test_a_window_inside_one_day_does_not_wrap(self):
        window = (_dt.time(1, 0), _dt.time(9, 0))
        assert "sleeping window" in _time_of_day_steer(
            _dt.datetime(2026, 9, 19, 3, 0), window, **_SAMPLE_STEER
        )
        assert "sleeping window" not in _time_of_day_steer(
            _dt.datetime(2026, 9, 19, 23, 0), window, **_SAMPLE_STEER
        )

    def test_no_window_only_states_the_time(self):
        for hour in (0, 4, 23):
            steer = _time_of_day_steer(
                _dt.datetime(2026, 9, 19, hour, 0), None, **_SAMPLE_STEER
            )
            assert steer == f"It is {hour:02d}:00 Saturday the user's local time."


# ─── _recent_user_context (situational brief for fired turns) ────


class TestRecentUserContext:
    @pytest.mark.asyncio
    async def test_no_rows_returns_standalone_directive(self):
        pool = AsyncMock()
        pool.fetch = AsyncMock(return_value=[])
        out = await _recent_user_context(
            pool,
            "user:nicolas",
            user_tz=_dt.timezone.utc,
            sleep_window=_NIGHT,
            **_SAMPLE_STEER,
        )
        assert "clean standalone" in out
        assert "No recent conversation" in out

    @pytest.mark.asyncio
    async def test_rows_yield_recency_tail_and_weave_directive(self):
        now = time.time()
        # pool.fetch returns newest-first; helper reverses to oldest→newest
        rows = [
            _agent_row({"text": "got it, sending now"}, now - 360),
            _user_row("how's the plan looking", now - 400),
        ]
        pool = AsyncMock()
        pool.fetch = AsyncMock(return_value=rows)
        out = await _recent_user_context(
            pool,
            "user:nicolas",
            user_tz=_dt.timezone.utc,
            sleep_window=_NIGHT,
            **_SAMPLE_STEER,
        )
        # recency derived from the newest row (~6 min)
        assert "6 min ago" in out
        # tail rendered oldest→newest
        assert out.index("how's the plan looking") < out.index("got it, sending now")
        # weave directive present
        assert "Weave" in out and "context-blind" in out

    @pytest.mark.asyncio
    async def test_synthetic_rows_are_not_quoted_as_the_users(self, pool):
        """A diary prompt row (synthetic) inside the window must not appear
        in the brief as "user: [AUTOMATED DAILY MAINTENANCE] …"."""
        await pool.execute(
            "INSERT INTO sessions.sessions (id, contact, model) VALUES ($1, $2, $3)",
            "brief-synthetic",
            "user:nicolas",
            "test-model",
        )
        await pool.execute(
            "INSERT INTO sessions.messages (session_id, role, content, ordinal, created_at) "
            """VALUES ($1, 'user', '{"role": "user", "content": "how is the plan looking"}', 0,
                       NOW() - INTERVAL '9 minutes'),
                      ($1, 'agent', '{"role": "agent", "text": "on it"}', 1,
                       NOW() - INTERVAL '8 minutes'),
                      ($1, 'user', '{"role": "user", "content": "[AUTOMATED DAILY MAINTENANCE] write the diary", "synthetic": true}', 2,
                       NOW() - INTERVAL '1 minute')""",
            "brief-synthetic",
        )
        out = await _recent_user_context(
            pool,
            "user:nicolas",
            user_tz=_dt.timezone.utc,
            sleep_window=_NIGHT,
            **_SAMPLE_STEER,
        )
        assert "AUTOMATED DAILY MAINTENANCE" not in out
        assert "how is the plan looking" in out
        assert (
            "8 min ago" in out
        )  # recency comes from the user's exchange, not the prompt row

    @pytest.mark.asyncio
    async def test_a_rows_framework_cue_is_not_quoted_as_the_users(self, pool):
        """The brief quotes the recent exchange; a cue on the row is not part
        of it. It rides its own field, which the snippet does not read."""
        await pool.execute(
            "INSERT INTO sessions.sessions (id, contact, model) VALUES ($1, $2, $3)",
            "brief-cue",
            "user:nicolas",
            "test-model",
        )
        await pool.execute(
            "INSERT INTO sessions.messages (session_id, role, content, ordinal, created_at) "
            """VALUES ($1, 'user', $2::jsonb, 0, NOW() - INTERVAL '9 minutes')""",
            "brief-cue",
            json.dumps(
                {
                    "role": "user",
                    "content": "how is the plan looking",
                    "system_cue": _voice_reply_cue(_HE),
                }
            ),
        )
        out = await _recent_user_context(
            pool,
            "user:nicolas",
            user_tz=_dt.timezone.utc,
            sleep_window=_NIGHT,
            **_SAMPLE_STEER,
        )
        assert "how is the plan looking" in out
        assert "reply with voice" not in out


# ─── _is_silent ──────────────────────────────────────────────────


class TestIsSilent:
    def test_starts_with_token(self):
        assert _is_silent("HEARTBEAT_OK", ["HEARTBEAT_OK"]) is True

    def test_ends_with_token(self):
        assert _is_silent("All good. HEARTBEAT_OK", ["HEARTBEAT_OK"]) is True

    def test_token_in_middle_not_silent(self):
        """Token in the middle of text should NOT match (only start/end)."""
        assert _is_silent("before HEARTBEAT_OK after", ["HEARTBEAT_OK"]) is False

    def test_trailing_punctuation_ok(self):
        assert _is_silent("HEARTBEAT_OK.", ["HEARTBEAT_OK"]) is True

    def test_empty_text_returns_false(self):
        assert _is_silent("", ["HEARTBEAT_OK"]) is False

    def test_empty_tokens_returns_false(self):
        assert _is_silent("anything", []) is False

    def test_no_match(self):
        assert _is_silent("Hello world", ["HEARTBEAT_OK", "NO_REPLY"]) is False

    def test_multiple_tokens(self):
        assert _is_silent("NO_REPLY", ["HEARTBEAT_OK", "NO_REPLY"]) is True

    def test_whitespace_prefix_stripped(self):
        assert _is_silent("  HEARTBEAT_OK", ["HEARTBEAT_OK"]) is True


# ─── PID File (flock-based) ──────────────────────────────────────


class TestPIDFile:
    def test_acquire_creates_file_with_pid(self, tmp_path):
        pid_file = tmp_path / "test.pid"
        _acquire_pid_file(pid_file)
        assert pid_file.exists()
        assert int(pid_file.read_text().strip()) == os.getpid()
        _release_pid_file(pid_file)

    def test_acquire_creates_parent_dir(self, tmp_path):
        pid_file = tmp_path / "deep" / "nested" / "test.pid"
        _acquire_pid_file(pid_file)
        assert pid_file.exists()
        _release_pid_file(pid_file)

    def test_release_deletes_file(self, tmp_path):
        pid_file = tmp_path / "test.pid"
        _acquire_pid_file(pid_file)
        _release_pid_file(pid_file)
        assert not pid_file.exists()

    def test_release_missing_no_error(self, tmp_path):
        pid_file = tmp_path / "nonexistent.pid"
        _release_pid_file(pid_file)  # Should not raise

    def test_second_acquire_exits_if_locked(self, tmp_path):
        """A locked PID file prevents a second acquire."""
        pid_file = tmp_path / "test.pid"
        _acquire_pid_file(pid_file)
        # Simulate second process trying to acquire the same lock
        with pytest.raises(SystemExit):
            _acquire_pid_file(pid_file)
        _release_pid_file(pid_file)

    def test_stale_pid_file_reacquired(self, tmp_path):
        """An unlocked PID file (stale) can be reacquired."""
        pid_file = tmp_path / "test.pid"
        # Create a PID file without holding the lock
        pid_file.write_text("999999999")
        _acquire_pid_file(pid_file)  # Should succeed — no lock held
        assert int(pid_file.read_text().strip()) == os.getpid()
        _release_pid_file(pid_file)


def _daemon_stub(workspace, tools):
    """Minimal stand-in carrying only what _write_tools_md reads."""
    return SimpleNamespace(
        tool_registry=SimpleNamespace(
            get_brief_descriptions=lambda: tools,
            tool_names=[name for name, _ in tools],
        ),
        skill_loader=None,
        config=SimpleNamespace(workspace=workspace),
    )


class TestWriteToolsMd:
    """The generated catalog is written only when it actually changed.

    The maintenance heartbeat reads workspace mtimes to decide whether a fire
    has new material (maintain_state.changed_workspace_files), so rewriting an
    identical TOOLS.md at every startup made the next pass treat the restart as
    real input and burn a full LLM reasoning pass on nothing.
    """

    def test_creates_the_file_when_absent(self, tmp_path):
        LucydDaemon._write_tools_md(_daemon_stub(tmp_path, [("read", "Read a file")]))
        assert "- **read**: Read a file" in (tmp_path / "TOOLS.md").read_text()

    def test_identical_catalog_leaves_mtime_untouched(self, tmp_path):
        """The regression: a no-op rewrite must not bump the mtime."""
        stub = _daemon_stub(tmp_path, [("read", "Read a file")])
        LucydDaemon._write_tools_md(stub)
        tools_md = tmp_path / "TOOLS.md"
        original = tools_md.read_text()
        os.utime(tools_md, (1_000_000, 1_000_000))

        LucydDaemon._write_tools_md(stub)

        assert tools_md.stat().st_mtime == 1_000_000
        assert tools_md.read_text() == original

    def test_changed_catalog_is_rewritten(self, tmp_path):
        """A real tool-set change still lands — and still moves the mtime."""
        LucydDaemon._write_tools_md(_daemon_stub(tmp_path, [("read", "Read a file")]))
        tools_md = tmp_path / "TOOLS.md"
        os.utime(tools_md, (1_000_000, 1_000_000))

        LucydDaemon._write_tools_md(
            _daemon_stub(tmp_path, [("read", "Read a file"), ("ocr", "Read an image")]),
        )

        assert "- **ocr**: Read an image" in tools_md.read_text()
        assert tools_md.stat().st_mtime > 1_000_000


class TestToolsMdSkills:
    """The `# Skills` part of TOOLS.md is the index ``load_skill`` offers.

    An always-on skill is already in every system prompt, so listing it under
    "Load with load_skill" is false; without ``load_skill`` registered the
    whole part is an instruction the agent cannot follow.
    """

    @staticmethod
    def _daemon(
        workspace: Path, *, always_on: list[str], load_skill: bool
    ) -> SimpleNamespace:
        registry = ToolRegistry()
        assert registry.register(
            ToolSpec(
                name="read",
                description="Read a file",
                input_schema={"type": "object"},
                function=lambda: "",
            ),
            source="test",
        )
        if load_skill:
            assert registry.register(skills.TOOLS[0], source="built-in skills")
        return SimpleNamespace(
            tool_registry=registry,
            skill_loader=SkillLoader(workspace),
            config=SimpleNamespace(workspace=workspace, always_on_skills=always_on),
        )

    def test_skills_part_lists_only_the_skills_load_skill_offers(self, skill_workspace):
        LucydDaemon._write_tools_md(
            self._daemon(
                skill_workspace, always_on=["compute-routing"], load_skill=True
            ),
        )
        text = (skill_workspace / "TOOLS.md").read_text()
        assert text.endswith(
            "# Skills\n\n"
            'Load with `load_skill(name="...")` when you need specialized instructions.\n\n'
            "- **bare-skill**\n"
        )
        assert "compute-routing" not in text

    def test_no_skills_part_without_load_skill(self, skill_workspace):
        LucydDaemon._write_tools_md(
            self._daemon(skill_workspace, always_on=[], load_skill=False),
        )
        assert (
            skill_workspace / "TOOLS.md"
        ).read_text() == "# Tools\n\n- **read**: Read a file\n"


class TestSkillRescanRegeneratesToolsMd:
    """SIGUSR1 and a ``load_skill`` miss rescan the skills directory. TOOLS.md
    follows the rescan, as the index in the next prompt does, instead of
    keeping the startup list until a restart."""

    @pytest.fixture(autouse=True)
    def _restore_skills_module(self, monkeypatch):
        """``_init_tools`` wires the skills module to this test's daemon; undo it."""
        monkeypatch.setattr(skills, "_skill_loader", skills._skill_loader)
        monkeypatch.setattr(skills, "_on_skills_rescanned", skills._on_skills_rescanned)

    @staticmethod
    def _daemon(tmp_path: Path) -> LucydDaemon:
        config = _make_config(
            tmp_path,
            tools={
                "enabled": ["load_skill"],
                "plugins_dir": str(tmp_path / "no-plugins"),
            },
        )
        (tmp_path / "workspace" / "skills").mkdir()
        daemon = LucydDaemon(config)
        daemon._init_skills()
        daemon._init_tools()
        daemon._write_tools_md()
        return daemon

    @staticmethod
    def _add_late_skill(tmp_path: Path) -> None:
        skill_dir = tmp_path / "workspace" / "skills" / "late-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: late-skill\ndescription: Added after startup\n---\nLate body.\n"
        )

    def test_sigusr1_rescans_skills_and_regenerates_tools_md(self, tmp_path, caplog):
        daemon = self._daemon(tmp_path)
        tools_md = tmp_path / "workspace" / "TOOLS.md"
        assert "late-skill" not in tools_md.read_text()
        self._add_late_skill(tmp_path)
        signals = _SignalRecorder()
        daemon._setup_signals(signals)

        with caplog.at_level(logging.INFO, logger="lucyd"):
            signals.deliver(signal.SIGUSR1)

        assert "- **late-skill**: Added after startup" in tools_md.read_text()
        assert "SIGUSR1: rescanning skills" in caplog.text
        assert "reloading workspace files" not in caplog.text

    def test_load_skill_miss_regenerates_tools_md(self, tmp_path):
        self._daemon(tmp_path)
        tools_md = tmp_path / "workspace" / "TOOLS.md"
        self._add_late_skill(tmp_path)

        assert "Late body." in skills.tool_load_skill("late-skill")

        assert "- **late-skill**: Added after startup" in tools_md.read_text()

    def test_unwritable_catalog_does_not_fail_the_rescan(self, tmp_path, caplog):
        daemon = self._daemon(tmp_path)
        self._add_late_skill(tmp_path)

        with (
            patch.object(Path, "write_text", side_effect=PermissionError("read-only")),
            caplog.at_level(logging.WARNING, logger="lucyd"),
        ):
            result = skills.tool_load_skill("late-skill")

        assert "Late body." in result
        assert "TOOLS.md" in caplog.text
        assert "read-only" in caplog.text
        assert daemon.skill_loader is not None
        assert "late-skill" in daemon.skill_loader.list_skill_names()


class TestCompactionIdentityNote:
    """The compaction summarizer is told when a stable identity file changed
    inside the span it is summarizing: otherwise a summary row can state a
    rule retired mid-span as the agent's current practice, "no exceptions" —
    faithful to the rows, blind to the change. The per-turn cue never reaches
    it (the diary turn is discarded before compaction), so the prompt gets the
    fact directly.
    """

    _BASE = "Summarize this for {agent_name}. Hard limit: {max_tokens} tokens."

    @staticmethod
    def _fake_pipeline(root: Path) -> tuple[SimpleNamespace, Path]:
        workspace = root / "workspace"
        workspace.mkdir()
        for name in _STABLE_FILES:
            (workspace / name).write_text(f"# {name}\n")
        data_dir = root / "data"
        data_dir.mkdir()
        fake = SimpleNamespace(
            _session_mgr=SimpleNamespace(compact_session=AsyncMock()),
            _config=SimpleNamespace(
                compaction_prompt=TestCompactionIdentityNote._BASE,
                agent_name="Lucy",
                compaction_max_tokens=2048,
            ),
            _context_builder=ContextBuilder(
                workspace=workspace,
                stable_files=list(_STABLE_FILES),
                semi_stable_files=["MEMORY.md"],
                self_writes=maintain_state.self_writes_path(data_dir),
            ),
            _user_tz=ZoneInfo("Europe/Vienna"),
            _get_provider=lambda name: object(),
            _cost_context_for=lambda _role, _session_id, _call_type: None,
        )
        return fake, workspace

    async def _prompt_for(
        self, fake: SimpleNamespace, messages: list[dict[str, object]]
    ) -> str:
        ctx = _MessageState(
            text="x",
            sender="nicolas",
            talker="user",
            trace_id="t",
            session_key="user:nicolas",
        )
        ctx.session = cast(Session, SimpleNamespace(id="s-compact", messages=messages))
        ctx.msg_count_before = len(messages)
        await MessagePipeline._compact_session(cast(MessagePipeline, fake), ctx, 0.3)
        prompt: str = fake._session_mgr.compact_session.call_args[0][2]
        return prompt

    @pytest.mark.asyncio
    async def test_the_summary_is_stamped_in_the_users_zone(
        self, tmp_path: Path
    ) -> None:
        """The summary row's write time is shown in the user's zone, as every other clock the model reads."""
        fake, _ = self._fake_pipeline(tmp_path)
        await self._prompt_for(fake, [{"role": "user", "content": "hi"}])
        assert fake._session_mgr.compact_session.call_args.kwargs[
            "user_tz"
        ] == ZoneInfo("Europe/Vienna")

    @pytest.mark.asyncio
    async def test_prompt_names_a_file_changed_after_the_oldest_summarized_row(
        self, tmp_path: Path
    ) -> None:
        fake, workspace = self._fake_pipeline(tmp_path)
        now = _dt.datetime.now(_dt.timezone.utc)
        # The span opens two hours ago; SOUL/USER predate it, AGENTS.md is edited inside it.
        before_the_span = (now - _dt.timedelta(hours=3)).timestamp()
        for name in _STABLE_FILES:
            os.utime(workspace / name, (before_the_span, before_the_span))
        (workspace / "AGENTS.md").write_text("# AGENTS.md\nnew rule\n")
        oldest = {
            "role": "user",
            "content": "hi",
            "_created_at": now - _dt.timedelta(hours=2),
        }
        prompt = await self._prompt_for(
            fake, [oldest, {"role": "agent", "text": "hey"}]
        )
        base = self._BASE.replace("{agent_name}", "Lucy").replace(
            "{max_tokens}", "2048"
        )
        assert prompt.startswith(base)
        note = prompt[len(base) :]
        assert "AGENTS.md (" in note and (" CEST)" in note or " CET)" in note)
        assert "as it stood" in note
        assert "SOUL.md" not in note and "USER.md" not in note

    @pytest.mark.asyncio
    async def test_prompt_is_untouched_when_nothing_changed_inside_the_span(
        self, tmp_path: Path
    ) -> None:
        fake, _workspace = self._fake_pipeline(tmp_path)
        after_the_files = _dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(seconds=5)
        oldest = {"role": "user", "content": "hi", "_created_at": after_the_files}
        prompt = await self._prompt_for(
            fake, [oldest, {"role": "agent", "text": "hey"}]
        )
        assert prompt == self._BASE.replace("{agent_name}", "Lucy").replace(
            "{max_tokens}", "2048"
        )

    @pytest.mark.asyncio
    async def test_prompt_is_untouched_when_the_oldest_row_has_no_stamp(
        self, tmp_path: Path
    ) -> None:
        # An in-flight row not yet persisted carries no _created_at; a session
        # that short has nothing to summarize and gets no note either.
        fake, _workspace = self._fake_pipeline(tmp_path)
        prompt = await self._prompt_for(fake, [{"role": "user", "content": "hi"}])
        assert prompt == self._BASE.replace("{agent_name}", "Lucy").replace(
            "{max_tokens}", "2048"
        )

    @pytest.mark.asyncio
    async def test_length_budget_reaches_the_prompt_and_never_caps_the_call(
        self, tmp_path: Path
    ) -> None:
        """``[behavior.compaction] max_tokens`` is the length the prompt names.

        Sent as the call's cap it would also cap the summarizer's thinking, and
        a summary from a model that thinks at length would come back cut at the cap.
        """
        fake, _workspace = self._fake_pipeline(tmp_path)
        prompt = await self._prompt_for(fake, [{"role": "user", "content": "hi"}])
        assert "Hard limit: 2048 tokens." in prompt
        assert "max_tokens" not in fake._session_mgr.compact_session.call_args.kwargs

    def test_note_carries_each_file_with_its_instant_on_the_users_clock(self) -> None:
        when = _dt.datetime(2026, 9, 5, 12, 5, tzinfo=_dt.timezone.utc)
        note = _compaction_identity_note(
            [("AGENTS.md", when)], ZoneInfo("Europe/Vienna")
        )
        assert "AGENTS.md (Sat, 05. Sep 2026 - 14:05 CEST)" in note
        assert "as it stood" in note and "never as current" in note
        assert "system prompt" in note


class TestCacheScopeForTurn:
    """The 1h TTL goes only where a human may come back within the hour."""

    def test_live_user_turn_is_conversation_scoped(self):
        assert _cache_scope_for("user", force_compact=False) == "conversation"

    def test_operator_chat_is_conversation_scoped(self):
        assert _cache_scope_for("operator", force_compact=False) == "conversation"

    def test_nightly_diary_in_the_user_session_is_loop_scoped(self):
        """The diary is a machine-paced loop with no reader inside the hour."""
        assert _cache_scope_for("user", force_compact=True) == "loop"

    def test_system_and_agent_turns_are_loop_scoped(self):
        assert _cache_scope_for("system", force_compact=False) == "loop"
        assert _cache_scope_for("agent", force_compact=False) == "loop"


class TestInitConversion:
    """_init_conversion builds the converter, or warns about what it cannot convert."""

    @staticmethod
    def _daemon(
        tmp_path: Path,
        *,
        currency: str,
        conversion: dict[str, Any] | None,
    ) -> LucydDaemon:
        ws = tmp_path / "workspace"
        ws.mkdir(exist_ok=True)
        data: dict[str, Any] = {
            "agent": {"name": "Lucy", "workspace": str(ws)},
            "user": {"name": "nicolas"},
            "models": {
                "primary": {"provider": "anthropic", "model": "m", "currency": currency}
            },
            "paths": {"data_dir": str(tmp_path / "data")},
        }
        if conversion is not None:
            data["conversion"] = conversion
        return LucydDaemon(Config(data, config_dir=tmp_path))

    def test_no_conversion_config_warns_which_models_stay_unconverted(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        daemon = self._daemon(tmp_path, currency="USD", conversion=None)
        with caplog.at_level(logging.WARNING, logger="lucyd"):
            daemon._init_conversion()
        assert daemon.converter is None
        assert [r.message for r in caplog.records if "primary (USD)" in r.message]

    def test_no_conversion_config_is_silent_when_every_model_bills_in_eur(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        daemon = self._daemon(tmp_path, currency="EUR", conversion=None)
        with caplog.at_level(logging.WARNING, logger="lucyd"):
            daemon._init_conversion()
        assert daemon.converter is None
        assert caplog.records == []

    def test_configured_api_url_builds_a_converter_with_the_configured_ttl(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        daemon = self._daemon(
            tmp_path,
            currency="USD",
            conversion={
                "api_url": "http://fx:8080/v2/rate/EUR/{currency}",
                "cache_ttl_seconds": 60,
            },
        )
        with caplog.at_level(logging.INFO, logger="lucyd"):
            daemon._init_conversion()
        assert daemon.converter is not None
        assert "cache_ttl=60s" in caplog.records[-1].message


class TestDiaryRefreshCheck:
    """The diary turn does not close without having written CONTEXT.md.

    When a maintenance pass after a post-midnight conversation has written
    today's diary and CONTEXT.md first, the diary turn can read the file,
    judge the refresh "all in order" and close without it, though the prompt
    says the refresh runs every night. Whether the file was written during
    the turn is a fact the framework can measure, so it is checked, not
    restated.
    """

    _TRACE = "3f2b9c10-4a5d-4e6f-8a7b-1c2d3e4f5a6b"
    _PROMPT = (
        "PART 4 — Refresh CONTEXT.md\nUse 'write' to OVERWRITE CONTEXT.md completely."
    )

    def _ask(
        self, workspace: Path, *, turn_started: float, prompt: str | None = None
    ) -> str | None:
        fake = SimpleNamespace(
            _config=SimpleNamespace(
                workspace=workspace,
                diary_prompt=self._PROMPT if prompt is None else prompt,
            ),
            _user_tz=ZoneInfo("Europe/Vienna"),
        )
        ctx = _MessageState(
            text="",
            sender="nicolas",
            talker="user",
            trace_id=self._TRACE,
            force_compact=True,
        )
        ctx.user_row_at = turn_started
        return MessagePipeline._diary_refresh_check(cast(MessagePipeline, fake), ctx)

    @staticmethod
    def _context_written_at(workspace: Path, at: float) -> None:
        path = workspace / "CONTEXT.md"
        path.write_text("# CONTEXT.md\n", encoding="utf-8")
        os.utime(path, (at, at))

    def test_a_file_written_before_the_turn_is_asked_for_once(
        self, tmp_path: Path
    ) -> None:
        # Written after midnight by the maintenance pass, the turn opened hours later.
        written = _dt.datetime(
            2026, 9, 23, 0, 2, 14, tzinfo=_dt.timezone.utc
        ).timestamp()
        started = _dt.datetime(
            2026, 9, 23, 3, 50, 1, tzinfo=_dt.timezone.utc
        ).timestamp()
        self._context_written_at(tmp_path, written)
        nudge = self._ask(tmp_path, turn_started=started)
        assert nudge is not None
        assert nudge.startswith("[system:") and nudge.endswith("]")
        assert "CONTEXT.md" in nudge
        assert (
            "Wed, 23. Sep 2026 - 02:02" in nudge
        )  # on the user's clock, like every stamp

    def test_a_file_written_during_the_turn_closes_untouched(
        self, tmp_path: Path
    ) -> None:
        started = time.time() - 60
        self._context_written_at(tmp_path, started + 30)
        assert self._ask(tmp_path, turn_started=started) is None

    def test_a_missing_file_is_asked_for(self, tmp_path: Path) -> None:
        nudge = self._ask(tmp_path, turn_started=time.time())
        assert nudge is not None and "does not exist" in nudge

    def test_a_turn_that_is_not_the_diary_turn_is_asked_nothing(
        self,
        tmp_path: Path,
    ) -> None:
        fake = SimpleNamespace(
            _diary_refresh_check=MagicMock(return_value="asked"),
        )
        ctx = _MessageState(
            text="", sender="nicolas", talker="user", trace_id=self._TRACE
        )
        response = LLMResponse(
            text="", tool_calls=[], stop_reason="end_turn", usage=Usage()
        )
        assert (
            MessagePipeline._final_nudge(cast(MessagePipeline, fake), ctx, response)
            is None
        )
        fake._diary_refresh_check.assert_not_called()

    def test_a_diary_prompt_that_asks_for_no_refresh_is_untouched(
        self, tmp_path: Path
    ) -> None:
        self._context_written_at(tmp_path, time.time() - 3600)
        assert (
            self._ask(
                tmp_path,
                turn_started=time.time(),
                prompt="PART 1 — Write today's diary log",
            )
            is None
        )

    def test_one_info_line_names_the_trace(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        self._context_written_at(tmp_path, time.time() - 3600)
        with caplog.at_level(logging.INFO, logger="lucyd"):
            self._ask(tmp_path, turn_started=time.time())
        lines = [r.getMessage() for r in caplog.records]
        assert len(lines) == 1
        assert "3f2b9c10" in lines[0] and "CONTEXT.md" in lines[0]

    def test_the_loop_nudge_asks_the_diary_turn(
        self,
        tmp_path: Path,
    ) -> None:
        self._context_written_at(tmp_path, time.time() - 3600)
        fake = SimpleNamespace(
            _config=SimpleNamespace(workspace=tmp_path, diary_prompt=self._PROMPT),
            _user_tz=ZoneInfo("Europe/Vienna"),
        )
        fake._diary_refresh_check = lambda c: MessagePipeline._diary_refresh_check(
            cast(MessagePipeline, fake), c
        )
        ctx = _MessageState(
            text="",
            sender="nicolas",
            talker="user",
            trace_id=self._TRACE,
            force_compact=True,
        )
        ctx.user_row_at = time.time()
        response = LLMResponse(
            text="", tool_calls=[], stop_reason="end_turn", usage=Usage()
        )
        nudge = MessagePipeline._final_nudge(cast(MessagePipeline, fake), ctx, response)
        assert nudge is not None and "CONTEXT.md" in nudge


class TestNeighboursReask:
    """A memory pass does not close on a write's listed live facts unread.

    A write's result can list a live fact the user's newer word has made
    untrue ("the editor did a full rebuild … This resolved the complaint"),
    and the pass's next thought goes elsewhere, leaving it live: the result's
    wording alone rarely gets it judged, one question at the close does.
    A forget answers the list only for the ids it names: a pass's twin walk
    forgets on every slot.
    """

    _TRACE = "7a1c3e90-2b4d-4f6a-8c1e-5d7f9b2a4c6e"
    _STALE = (
        "  acme — newsletter rebuild status: the editor did a "
        "full rebuild. This resolved the complaint. [#4202, 2026-10-03]"
    )
    _LENGTH = "  acme — target newsletter length: 2 pages maximum [#3101, 2026-05-31]"

    @staticmethod
    def _write(call_id: str, attribute: str) -> dict[str, Any]:
        return {
            "id": call_id,
            "name": "memory_write",
            "arguments": {
                "entity": "acme",
                "attribute": attribute,
                "value": "v",
            },
        }

    def _turn(self, *tail: Message) -> list[Message]:
        listed = (
            "Stored: acme.newsletter_length_target = v\n"
            "Live facts closest to it — any this one makes untrue or out of date, "
            f"retire now with memory_forget(ids=[…]); leave the ones still true:\n"
            f"{self._LENGTH}\n{self._STALE}"
        )
        return [
            cast(Message, {"role": "user", "content": "=== Catch up your memory ==="}),
            cast(
                Message,
                {
                    "role": "agent",
                    "tool_calls": [
                        self._write("w1", "newsletter_length_target"),
                        self._write("w2", "faq_rewrite"),
                        {
                            "id": "e1",
                            "name": "record_episode",
                            "arguments": {"summary": "s"},
                        },
                    ],
                },
            ),
            cast(
                Message,
                {
                    "role": "tool_result",
                    "results": [
                        {
                            "tool_call_id": "w1",
                            "tool_name": "memory_write",
                            "content": listed,
                        },
                        {
                            "tool_call_id": "w2",
                            "tool_name": "memory_write",
                            "content": "Stored: acme.faq_rewrite = v",
                        },
                        {
                            "tool_call_id": "e1",
                            "tool_name": "record_episode",
                            "content": "Episode #42 recorded. [#4202, 2026-10-03]",
                        },
                    ],
                },
            ),
            *tail,
        ]

    def _ask(
        self,
        messages: list[Message],
        *,
        user_msg_idx: int = 0,
        talker: Talker = "system",
    ) -> str | None:
        fake = SimpleNamespace()
        fake._neighbours_check = lambda c: MessagePipeline._neighbours_check(
            cast(MessagePipeline, fake), c
        )
        fake._gone_paths_check = MagicMock(return_value=None)
        fake._diary_refresh_check = MagicMock(return_value=None)
        ctx = _MessageState(
            text="", sender="maintenance", talker=talker, trace_id=self._TRACE
        )
        ctx.session = cast(Session, SimpleNamespace(id="s", messages=messages))
        ctx.user_msg_idx = user_msg_idx
        response = LLMResponse(
            text="Caught up.", tool_calls=[], stop_reason="end_turn", usage=Usage()
        )
        return MessagePipeline._final_nudge(cast(MessagePipeline, fake), ctx, response)

    def test_a_pass_that_retired_nothing_is_asked_about_every_listed_fact(self) -> None:
        nudge = self._ask(self._turn())
        assert nudge is not None
        assert nudge.startswith("[system:") and nudge.endswith("]")
        assert "#3101, #4202" in nudge  # in the order the results listed them
        assert "memory_forget(ids=[…])" in nudge

    @staticmethod
    def _forget(call_id: str, *ids: int) -> tuple[Message, Message]:
        return (
            cast(
                Message,
                {
                    "role": "agent",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "name": "memory_forget",
                            "arguments": {"ids": list(ids)},
                        }
                    ],
                },
            ),
            cast(
                Message,
                {
                    "role": "tool_result",
                    "results": [
                        {
                            "tool_call_id": call_id,
                            "tool_name": "memory_forget",
                            "content": "\n".join(f"Forgotten: #{i}" for i in ids),
                        }
                    ],
                },
            ),
        )

    def test_a_pass_that_retired_every_listed_fact_closes_untouched(self) -> None:
        assert self._ask(self._turn(*self._forget("f1", 3101, 4202))) is None

    def test_forgetting_facts_the_writes_did_not_list_does_not_answer_the_list(
        self,
    ) -> None:
        """A twin walk can forget many ids, none of them listed; the listed
        ones are still asked about."""
        nudge = self._ask(self._turn(*self._forget("f1", 7001, 7002, 7003)))
        assert nudge is not None
        assert "#3101, #4202" in nudge

    def test_the_cue_names_only_the_listed_facts_still_live(self) -> None:
        """A pass that retired one listed fact is asked only about the rest."""
        nudge = self._ask(self._turn(*self._forget("f1", 4202)))
        assert nudge is not None
        assert "still live: #3101." in nudge
        assert "#4202" not in nudge

    def test_a_fact_whose_decision_holds_but_whose_figure_moved_on_is_rewritten_not_kept(
        self,
    ) -> None:
        """A cue that says to keep a decision "even if a detail in it has aged"
        gets facts kept with an outdated figure in them, by passes that named
        them as aged themselves."""
        nudge = self._ask(self._turn())
        assert nudge is not None
        assert "even if a detail" not in nudge
        assert "memory_write it again as it stands now, then retire the old id" in nudge
        assert "Keep one as it is only when all of it still holds" in nudge

    def test_a_fact_the_pass_wrote_itself_is_not_asked_about(self) -> None:
        """A fact the pass wrote, listed as a neighbour by a later write of the
        same pass, is not asked about at the close."""
        turn = self._turn()
        results = cast(dict[str, Any], turn[2])["results"]
        results[1]["content"] = "Stored [#4202]: acme.faq_rewrite = v"
        nudge = self._ask(turn)
        assert nudge is not None
        assert "still live: #3101." in nudge

    def test_a_fact_an_update_of_the_turn_retired_is_not_asked_about(self) -> None:
        turn = self._turn()
        results = cast(dict[str, Any], turn[2])["results"]
        results[1]["content"] = (
            "Updated [#4400; retired #3101, #4202]: acme.faq_rewrite = v (was: w)"
        )
        assert self._ask(turn) is None

    def test_an_id_in_a_written_value_is_not_read_as_the_rows(self) -> None:
        turn = self._turn()
        results = cast(dict[str, Any], turn[2])["results"]
        results[1]["content"] = (
            "Stored [#4400]: acme.faq_rewrite = see [#3101; retired #4202]"
        )
        nudge = self._ask(turn)
        assert nudge is not None
        assert "#3101, #4202" in nudge

    def test_writes_that_listed_nothing_close_untouched(self) -> None:
        turn = self._turn()
        results = cast(dict[str, Any], turn[2])["results"]
        results[0]["content"] = "Stored: acme.newsletter_length_target = v"
        assert self._ask(turn) is None

    def test_only_this_turns_rows_are_read(self) -> None:
        earlier = self._turn(cast(Message, {"role": "agent", "text": "done"}))
        now = [
            cast(Message, {"role": "user", "content": "=== Catch up your memory ==="}),
            cast(Message, {"role": "agent", "text": "Caught up."}),
        ]
        assert self._ask(earlier + now, user_msg_idx=len(earlier)) is None

    def test_a_user_turn_is_not_asked_about_its_neighbours(self) -> None:
        assert self._ask(self._turn(), talker="user") is None

    def test_one_info_line_names_the_trace(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger="lucyd"):
            self._ask(self._turn())
        lines = [r.getMessage() for r in caplog.records]
        assert len(lines) == 1
        assert (
            "7a1c3e90" in lines[0]
            and "2 listed facts still live (#3101, #4202)" in lines[0]
        )


class TestNeighboursHeldFromUserTurns:
    """A stale fact a user turn listed and left live reaches the next maintenance pass's close.

    In user turns nothing asks at the close (the user's replies stay unquestioned), so a neighbour the agent sees
    is stale gets deferred "for the maintenance pass" — and a pass that re-asks only what its own writes listed is
    never told; the stale fact stays live through passes and diary turns. A user turn's listed ids are held in
    ``maintain/held-neighbours.json`` less what the turn forgot or wrote; a ``system:maintenance`` turn (a pass, a pre-compaction harvest) carries the ones still live
    into its close's re-ask, and they are released once that close has run.
    """

    _NEAR = (
        "Stored [#6150]: seeds.order = v\n"
        "Live facts closest to it — any this one makes untrue or out of date, "
        "retire now with memory_forget(ids=[…]); leave the ones still true:\n"
        "  garden — seedling status: the seedlings haven't sprouted yet [#6100, 2026-10-12]\n"
        "  seeds — variety: Cherry Belle [#6001, 2026-10-01]"
    )

    def _user_turn(self, *tail: Message) -> list[Message]:
        return [
            cast(Message, {"role": "user", "content": "the seeds arrived today"}),
            cast(
                Message,
                {
                    "role": "agent",
                    "tool_calls": [
                        {
                            "id": "w1",
                            "name": "memory_write",
                            "arguments": {
                                "entity": "seeds",
                                "attribute": "order",
                                "value": "v",
                            },
                        }
                    ],
                },
            ),
            cast(
                Message,
                {
                    "role": "tool_result",
                    "results": [
                        {
                            "tool_call_id": "w1",
                            "tool_name": "memory_write",
                            "content": self._NEAR,
                        }
                    ],
                },
            ),
            *tail,
        ]

    @staticmethod
    def _pipeline(data_dir: Path, pool: Any = None) -> SimpleNamespace:
        fake = SimpleNamespace(
            _config=SimpleNamespace(
                data_dir=data_dir, workspace=Path("/data/workspace")
            ),
            _pool=pool,
        )
        fake._neighbours_check = lambda c: MessagePipeline._neighbours_check(
            cast(MessagePipeline, fake), c
        )
        fake._save_held_neighbours = lambda c, change: (
            MessagePipeline._save_held_neighbours(
                cast(MessagePipeline, fake), c, change
            )
        )
        fake._gone_paths_check = MagicMock(return_value=None)
        return fake

    def _held(self, data_dir: Path) -> list[int]:
        return maintain_state.load_fact_ids(
            maintain_state.held_neighbours_path(data_dir)
        )

    def test_a_user_turn_holds_the_ids_it_listed_and_left_live(
        self, tmp_path: Path
    ) -> None:
        ctx = _MessageState(text="", sender="nicolas", talker="user", trace_id="t")
        ctx.session = cast(Session, SimpleNamespace(id="s", messages=self._user_turn()))
        MessagePipeline._hold_listed_neighbours(
            cast(MessagePipeline, self._pipeline(tmp_path)), ctx
        )
        assert self._held(tmp_path) == [6100, 6001]

    def test_what_a_user_turn_forgot_is_not_held_and_earlier_holds_stay(
        self, tmp_path: Path
    ) -> None:
        maintain_state.save_fact_ids(
            maintain_state.held_neighbours_path(tmp_path), [5600]
        )
        forget = (
            cast(
                Message,
                {
                    "role": "agent",
                    "tool_calls": [
                        {
                            "id": "f1",
                            "name": "memory_forget",
                            "arguments": {"ids": [6001]},
                        }
                    ],
                },
            ),
            cast(
                Message,
                {
                    "role": "tool_result",
                    "results": [
                        {
                            "tool_call_id": "f1",
                            "tool_name": "memory_forget",
                            "content": "Forgotten: #6001",
                        }
                    ],
                },
            ),
        )
        ctx = _MessageState(text="", sender="nicolas", talker="user", trace_id="t")
        ctx.session = cast(
            Session, SimpleNamespace(id="s", messages=self._user_turn(*forget))
        )
        MessagePipeline._hold_listed_neighbours(
            cast(MessagePipeline, self._pipeline(tmp_path)), ctx
        )
        assert self._held(tmp_path) == [5600, 6100]

    def test_a_hold_that_cannot_be_written_leaves_the_user_turn_whole(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        (tmp_path / "maintain").write_text("a file where the state directory belongs")
        ctx = _MessageState(text="", sender="nicolas", talker="user", trace_id="t")
        ctx.session = cast(Session, SimpleNamespace(id="s", messages=self._user_turn()))
        with caplog.at_level(logging.ERROR, logger="lucyd"):
            MessagePipeline._hold_listed_neighbours(
                cast(MessagePipeline, self._pipeline(tmp_path)), ctx
            )
        assert any(
            "Held neighbours not saved" in r.getMessage() for r in caplog.records
        )

    def _close(
        self,
        data_dir: Path,
        carried: list[int],
        rows: list[Message],
        carried_facts: dict[int, Any] | None = None,
    ) -> str | None:
        fake = self._pipeline(data_dir)
        fake._diary_refresh_check = MagicMock(return_value=None)
        ctx = _MessageState(
            text="",
            sender="maintenance",
            talker="system",
            trace_id="t",
            session_key="system:maintenance",
        )
        ctx.session = cast(Session, SimpleNamespace(id="s", messages=rows))
        ctx.carried_neighbours = carried
        ctx.carried_facts = carried_facts or {}
        response = LLMResponse(
            text="Caught up.", tool_calls=[], stop_reason="end_turn", usage=Usage()
        )
        return MessagePipeline._final_nudge(cast(MessagePipeline, fake), ctx, response)

    def test_the_next_pass_asks_about_a_held_id_and_releases_it(
        self, tmp_path: Path
    ) -> None:
        path = maintain_state.held_neighbours_path(tmp_path)
        maintain_state.save_fact_ids(path, [6100, 5600])
        pass_rows = [
            cast(Message, {"role": "user", "content": "=== Catch up your memory ==="}),
            cast(Message, {"role": "agent", "text": "Caught up."}),
        ]
        nudge = self._close(tmp_path, [6100], pass_rows)
        assert nudge is not None and "still live: #6100." in nudge
        assert "in the conversation since your last pass" in nudge
        assert self._held(tmp_path) == [5600], (
            "asked once: released; an id not carried stays held"
        )

    def test_a_held_id_the_pass_retired_is_not_asked_and_is_released(
        self, tmp_path: Path
    ) -> None:
        path = maintain_state.held_neighbours_path(tmp_path)
        maintain_state.save_fact_ids(path, [6100])
        rows = [
            cast(Message, {"role": "user", "content": "=== Catch up your memory ==="}),
            cast(
                Message,
                {
                    "role": "agent",
                    "tool_calls": [
                        {
                            "id": "f1",
                            "name": "memory_forget",
                            "arguments": {"ids": [6100]},
                        }
                    ],
                },
            ),
            cast(
                Message,
                {
                    "role": "tool_result",
                    "results": [
                        {
                            "tool_call_id": "f1",
                            "tool_name": "memory_forget",
                            "content": "Forgotten: #6100",
                        }
                    ],
                },
            ),
            cast(Message, {"role": "agent", "text": "Caught up."}),
        ]
        assert self._close(tmp_path, [6100], rows) is None
        assert self._held(tmp_path) == []

    # A held fact as _carry_held_neighbours reads it from knowledge.facts.
    _HELD_FACT: dict[str, Any] = {
        "id": 6100,
        "entity": "garden",
        "attribute": "seedling_status",
        "value": "the seedlings haven't sprouted yet",
        "confidence": 1.0,
        "created_at": _dt.datetime(2026, 10, 12, 9, 0, tzinfo=_dt.timezone.utc),
    }

    def _held_line(self) -> str:
        return listed_fact(
            cast(Any, self._HELD_FACT), (), RECALL_FACT_FORMAT, Path("/data/workspace")
        )

    def test_a_held_id_no_result_of_the_pass_showed_is_listed_whole(
        self, tmp_path: Path
    ) -> None:
        """A close that names only the ids carried from user turns leaves them
        unjudged: no tool of the agent reads a fact by id, so it would search
        by guessed topics and keep them unread."""
        pass_rows = [
            cast(Message, {"role": "user", "content": "=== Catch up your memory ==="}),
            cast(Message, {"role": "agent", "text": "Caught up."}),
        ]
        nudge = self._close(tmp_path, [6100], pass_rows, {6100: self._HELD_FACT})
        assert nudge is not None and "still live: #6100." in nudge
        assert f"\n{self._held_line()}\n" in nudge
        # The cue is no memory tool's result: a listing in the round it buys
        # writes the fact whole again rather than "(shown in full above)".
        cue = cast(Message, {"role": "user", "content": nudge, "synthetic": True})
        assert facts_shown([*pass_rows, cue]) == frozenset()

    def test_a_held_id_the_pass_showed_whole_is_named_by_id_only(
        self, tmp_path: Path
    ) -> None:
        search = [
            cast(
                Message,
                {
                    "role": "agent",
                    "tool_calls": [
                        {
                            "id": "s1",
                            "name": "memory_search",
                            "arguments": {"query": '"sprouted"'},
                        }
                    ],
                },
            ),
            cast(
                Message,
                {
                    "role": "tool_result",
                    "results": [
                        {
                            "tool_call_id": "s1",
                            "tool_name": "memory_search",
                            "content": f"[Facts containing]\n{self._held_line()}",
                        }
                    ],
                },
            ),
        ]
        pass_rows = [
            cast(Message, {"role": "user", "content": "=== Catch up your memory ==="}),
            *search,
            cast(Message, {"role": "agent", "text": "Caught up."}),
        ]
        nudge = self._close(tmp_path, [6100], pass_rows, {6100: self._HELD_FACT})
        assert nudge is not None and "still live: #6100." in nudge
        assert "haven't sprouted" not in nudge

    def test_a_listed_id_of_the_pass_itself_is_named_by_id_only(
        self, tmp_path: Path
    ) -> None:
        pass_rows = [
            cast(Message, {"role": "user", "content": "=== Catch up your memory ==="}),
            *self._user_turn()[1:],
            cast(Message, {"role": "agent", "text": "Caught up."}),
        ]
        nudge = self._close(tmp_path, [], pass_rows)
        assert nudge is not None and "still live: #6100, #6001." in nudge
        assert "\n  " not in nudge

    @pytest.mark.asyncio
    async def test_a_maintenance_turn_carries_the_held_ids_still_live(
        self, tmp_path: Path, pool: Any
    ) -> None:
        live = await pool.fetchval(
            "INSERT INTO knowledge.facts (entity, attribute, value) "
            "VALUES ('garden', 'seedling_status', 'none yet') RETURNING id"
        )
        gone = await pool.fetchval(
            "INSERT INTO knowledge.facts (entity, attribute, value, invalidated_at) "
            "VALUES ('garden', 'old', 'x', now()) RETURNING id"
        )
        path = maintain_state.held_neighbours_path(tmp_path)
        maintain_state.save_fact_ids(path, [gone, live])
        fake = self._pipeline(tmp_path, pool)
        smoke = _MessageState(
            text="",
            sender="automation",
            talker="system",
            trace_id="t",
            session_key="system:automation",
        )
        await MessagePipeline._carry_held_neighbours(cast(MessagePipeline, fake), smoke)
        assert smoke.carried_neighbours == [], "only a maintenance turn takes them up"
        ctx = _MessageState(
            text="",
            sender="maintenance",
            talker="system",
            trace_id="t",
            session_key="system:maintenance",
        )
        await MessagePipeline._carry_held_neighbours(cast(MessagePipeline, fake), ctx)
        assert ctx.carried_neighbours == [live]
        assert list(ctx.carried_facts) == [live]
        assert ctx.carried_facts[live]["value"] == "none yet"
        assert self._held(tmp_path) == [live], "a retired id is dropped from the hold"


class TestForcedCompactionNothingAppended:
    """A quiet night must not hand the summary back to the summarizer.

    Once a night has compacted, the session is ``[summary, marker, tail]``
    with the two prefix rows *newer* than the tail.  If nobody writes the next
    day, the forced pass runs on exactly that list: four rows clear
    ``min_messages``, the split lands at ``int(4 * 0.67) = 2``, and the old
    half it summarizes *is* the summary — one generation lossier every night
    until the tail is gone.  The test is structural: no row is newer than the
    summary row's own ``created_at``.  Postgres assigns those stamps, so these
    tests run against the real pool.
    """

    @staticmethod
    async def _compacted(pool: Any, session_id: str) -> tuple[Session, SessionManager]:
        """A session in the post-compaction shape, stamped by Postgres."""
        session = await _create_session(pool, session_id, contact="user:nicolas")
        await _persist_turns(session, 6)
        mgr = SessionManager(pool)
        await mgr.compact_session(
            session,
            MockCompactionProvider("Summary."),
            "Summarize.",
            cost=_TEST_COST,
            **_TEST_COMPACTION,
        )
        assert session.messages[0].get("compaction") is True
        return session, mgr

    @staticmethod
    def _pipeline(
        mgr: SessionManager,
        pool: Any,
        keeps: list[float],
        *,
        consolidation: bool = False,
    ) -> tuple[SimpleNamespace, MockCompactionProvider]:
        """Pipeline stub whose ``_compact_session`` really compacts and meters."""
        summarizer = MockCompactionProvider("Summary of the summary.")

        async def _compact(ctx: _MessageState, keep_pct: float) -> None:
            keeps.append(keep_pct)
            assert ctx.session is not None
            await mgr.compact_session(
                ctx.session,
                summarizer,
                "Summarize.",
                cost=CostContext(
                    metering=MeteringDB(pool),
                    session_id=ctx.session.id,
                    model_name="test",
                    cost_rates=[3.0, 15.0],
                    provider_name="test",
                ),
                **_TEST_COMPACTION,
            )

        fake = SimpleNamespace(
            _config=SimpleNamespace(
                compaction_threshold=150_000,
                consolidation_enabled=consolidation,
                compaction_keep_pct=0.33,
            ),
            _pool=pool,
            _session_mgr=mgr,
            _compact_session=_compact,
            process_message=AsyncMock(),
            get_session_lock=MagicMock(),
        )
        return fake, summarizer

    @staticmethod
    def _ctx(session: Session, *, force_compact: bool) -> _MessageState:
        ctx = _MessageState(
            text="",
            sender="nicolas",
            talker="user",
            trace_id="tracetrace",
            session_key="user:nicolas",
            force_compact=force_compact,
        )
        ctx.session = session
        ctx.msg_count_before = len(session.messages)
        return ctx

    @staticmethod
    async def _compaction_rows(pool: Any, session_id: str) -> int:
        count: int = await pool.fetchval(
            "SELECT COUNT(*) FROM metering.costs "
            "WHERE session_id = $1 AND call_type = 'compaction'",
            session_id,
        )
        return count

    @pytest.mark.asyncio
    async def test_quiet_night_is_skipped(self, pool: Any, caplog: Any) -> None:
        """Nothing appended since the last compaction → no second pass."""
        session, mgr = await self._compacted(pool, "test-forced-quiet")
        keeps: list[float] = []
        fake, summarizer = self._pipeline(mgr, pool, keeps)
        before = session.compaction_count
        shape = list(session.messages)

        with caplog.at_level(logging.INFO, logger="lucyd"):
            await MessagePipeline._run_compaction_if_needed(
                cast(MessagePipeline, fake), self._ctx(session, force_compact=True)
            )

        assert keeps == []
        assert summarizer.call_count == 0
        assert session.compaction_count == before
        assert session.messages == shape
        assert await self._compaction_rows(pool, session.id) == 0
        assert (
            "Forced compact: nothing appended since the last compaction — skipped"
            in caplog.text
        )

    @pytest.mark.asyncio
    async def test_one_newer_row_makes_it_run(self, pool: Any) -> None:
        """A single message since the last compaction is a conversation to fold."""
        session, mgr = await self._compacted(pool, "test-forced-one-row")
        session.messages.append({"role": "user", "content": "one more thing"})
        await session.save_state()
        keeps: list[float] = []
        fake, summarizer = self._pipeline(mgr, pool, keeps)
        before = session.compaction_count

        await MessagePipeline._run_compaction_if_needed(
            cast(MessagePipeline, fake), self._ctx(session, force_compact=True)
        )

        assert keeps == [0.33]
        assert summarizer.call_count == 1
        assert session.compaction_count == before + 1
        assert await self._compaction_rows(pool, session.id) == 1

    @pytest.mark.asyncio
    async def test_never_compacted_session_still_runs(self, pool: Any) -> None:
        """No summary row means no baseline to compare against — compact."""
        session = await _create_session(
            pool, "test-forced-first", contact="user:nicolas"
        )
        await _persist_turns(session, 6)
        mgr = SessionManager(pool)
        keeps: list[float] = []
        fake, summarizer = self._pipeline(mgr, pool, keeps)

        await MessagePipeline._run_compaction_if_needed(
            cast(MessagePipeline, fake), self._ctx(session, force_compact=True)
        )

        assert keeps == [0.33]
        assert summarizer.call_count == 1
        assert session.compaction_count == 1

    @pytest.mark.asyncio
    async def test_threshold_path_is_untouched(self, pool: Any) -> None:
        """The same shape over the token threshold still compacts.

        The guard is the forced path's alone: a threshold compaction fires
        because the live prompt is too big for the window, and skipping it
        would leave the next turn over budget.  ``last_input_tokens`` is read
        off the newest agent row's usage, which compaction strips, so the
        threshold verdict is stubbed the way the rest of the suite stubs it.
        """
        session, mgr = await self._compacted(pool, "test-threshold-shape")
        session.needs_compaction = MagicMock(return_value=True)
        keeps: list[float] = []
        fake, summarizer = self._pipeline(mgr, pool, keeps)
        before = session.compaction_count

        await MessagePipeline._run_compaction_if_needed(
            cast(MessagePipeline, fake), self._ctx(session, force_compact=False)
        )

        assert keeps == [0.33]
        assert summarizer.call_count == 1
        assert session.compaction_count == before + 1

    @pytest.mark.asyncio
    async def test_skipped_night_runs_no_harvest(self, pool: Any) -> None:
        """Nothing is about to be destroyed, so nothing needs harvesting.

        The harvest exists to rescue facts from rows compaction is about to
        summarize away; a skipped compaction destroys nothing, and the rows
        stay verbatim for whichever destructive event comes next.
        """
        session, mgr = await self._compacted(pool, "test-forced-no-harvest")
        keeps: list[float] = []
        fake, _summarizer = self._pipeline(mgr, pool, keeps, consolidation=True)

        with patch(
            "operations.harvest_conversation",
            new_callable=AsyncMock,
            return_value={"ok_to_compact": True, "harvested": False},
        ) as harvest:
            await MessagePipeline._run_compaction_if_needed(
                cast(MessagePipeline, fake), self._ctx(session, force_compact=True)
            )

        harvest.assert_not_awaited()
        assert keeps == []

    @pytest.mark.asyncio
    async def test_reloaded_session_is_skipped_too(self, pool: Any) -> None:
        """Same verdict after a daemon restart, where stamps come from load()."""
        session, mgr = await self._compacted(pool, "test-forced-reloaded")
        reloaded = Session("test-forced-reloaded", pool, contact="user:nicolas")
        assert await reloaded.load()
        keeps: list[float] = []
        fake, summarizer = self._pipeline(mgr, pool, keeps)

        await MessagePipeline._run_compaction_if_needed(
            cast(MessagePipeline, fake), self._ctx(reloaded, force_compact=True)
        )

        assert keeps == []
        assert summarizer.call_count == 0
        assert reloaded.compaction_count == 1


class TestNothingAppendedSinceCompaction:
    """The predicate itself, on the shapes a pool cannot produce."""

    _T = _dt.datetime(2026, 9, 20, 3, 52, tzinfo=_dt.timezone.utc)

    def _summary(self, **extra: object) -> dict[str, object]:
        return {
            "role": "user",
            "content": "[Previous conversation summary]",
            "synthetic": True,
            "compaction": True,
            **extra,
        }

    def test_unstamped_row_after_the_summary_counts_as_newer(self) -> None:
        """An unstamped row is an in-flight row, not an old one.

        It is the only row a persisted list can hold without a stamp — it has
        not reached Postgres yet — so it arrived after the summary by
        construction.  Reading it as old would skip a compaction that has new
        conversation to fold.
        """
        assert not nothing_appended_since_compaction(
            cast(
                list[UserMessage],
                [
                    self._summary(_created_at=self._T),
                    {"role": "user", "content": "typed just now"},
                ],
            )
        )

    def test_unstamped_summary_row_declines_to_judge(self) -> None:
        """No baseline, no skip — the compaction runs as it always did."""
        assert not nothing_appended_since_compaction(
            cast(
                list[UserMessage],
                [
                    self._summary(),
                    {"role": "user", "content": "older", "_created_at": self._T},
                ],
            )
        )

    def test_head_that_is_not_a_summary_is_never_a_baseline(self) -> None:
        assert not nothing_appended_since_compaction(
            cast(
                list[UserMessage],
                [
                    {"role": "user", "content": "hi", "_created_at": self._T},
                ],
            )
        )

    def test_empty_session_is_not_a_skip(self) -> None:
        assert not nothing_appended_since_compaction([])
