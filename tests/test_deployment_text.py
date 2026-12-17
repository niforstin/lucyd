"""Framework text the model reads names the user the way the deployment configures.

The cues, briefs, tool descriptions and tool results the framework writes into
a turn name no one deployment's user, pronouns, company, silent token or paths.
They render from configuration:

- ``[user] display_name`` — the name the text uses for the user (unset: ``[user] name``);
- ``[user] organization`` — the user's company, which the harvest brief names
  beside the agent as a separate entity (unset: the rule without a name);
- ``[user] pronouns`` — subject/object/possessive (unset: they/them/their), the
  verb agreeing where the pronoun is a sentence's subject;
- the first of ``[behavior] silent_tokens`` wherever a sentence names the token;
- ``[maintain] enabled`` for the identity-change cue's pointer to the changelog
  at the bottom of MAINTAIN.md.

A deployment that sets none of it reads they/them/their with agreeing verbs and
its own silent token, never a configured deployment's words.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import pytest

import bridge_client
import maintain_state
import operations as ops
import pipeline
from config import Config, Pronouns, Talker
from context import ContextBuilder
from messages import UserMessage, provider_text
from tests.test_deployment_layout import _merge
from tools import agents, filesystem, reminder, send_message


def _trailer(recall: str, *, pronouns: Pronouns, **parts: Any) -> str:
    """The trailer a wire that sends the note as text gets (``ContextBuilder.trailer_for``)."""
    return ContextBuilder.trailer_for(
        ContextBuilder.build_turn_note(recall, **parts), pronouns
    )


# The inputs every render uses.
_CEST_ZONE = ZoneInfo("Europe/Berlin")
_UTC = _dt.timezone.utc
_CHANGE_AT = _dt.datetime(2026, 9, 5, 12, 5, tzinfo=_UTC)
_DIARY_AT = _dt.datetime(2026, 9, 18, 1, 50, tzinfo=_UTC)
_T1624 = _dt.datetime(2026, 9, 3, 16, 24, tzinfo=_UTC)
_T1703 = _dt.datetime(2026, 9, 3, 17, 3, 11, tzinfo=_UTC)
_T1730 = _dt.datetime(2026, 9, 3, 17, 30, tzinfo=_UTC)
_EPISODE = {
    "id": 412,
    "date": "2026-09-10",
    "topics": "garden plans",
    "summary": "The Thursday chat about the garden, mostly by voice.",
}
_FACT_EARLY = {
    "entity": "nicolas",
    "attribute": "trip_2026-09-10",
    "value": "away Mon–Tue, back on Wed",
    "created_at": _T1624,
}
_FACT_LATE = {
    "entity": "nicolas",
    "attribute": "garden_plan",
    "value": "tomatoes by the fence…",
    "created_at": _T1730,
}
_CONFLICT = {
    "entity": "nicolas",
    "attribute": "home_city",
    "id1": 7,
    "val1": "Lisbon",
    "id2": 9,
    "val2": "Porto",
}
_STORED_VOICE_ROW = (
    "[Sun, 02. Aug 2026 - 17:39 CEST]\n"
    "[voice message, saved: /tmp/a.oga]: can you write that up\n"
)
_VOICE_TEXT = "[voice message, saved: /tmp/a.oga]: can you write that up"
_STABLE = ("SOUL.md", "AGENTS.md", "USER.md")

# A configured deployment's words (its pronouns, the sample names, its silent
# token, a NAS path) that a deployment setting none of it must never read.
_DEPLOYMENT_WORDS = re.compile(
    r"\b(he|him|his|nicolas|lucy|acme|NO_REPLY)\b|/mnt/share", re.IGNORECASE
)


# ─── Configs ─────────────────────────────────────────────────────


def _data(tmp_path: Path, *, user: str, agent: str, timezone: str) -> dict[str, Any]:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for name in _STABLE:
        (workspace / name).write_text(f"# {name}\n")
    (tmp_path / "data").mkdir()
    return {
        "agent": {
            "name": agent,
            "workspace": str(workspace),
            "context": {"stable": list(_STABLE)},
        },
        "user": {"name": user, "timezone": timezone},
        "models": {"primary": {"provider": "anthropic", "model": "m"}},
        "paths": {"data_dir": str(tmp_path / "data")},
    }


@pytest.fixture
def configured(tmp_path: Path) -> Config:
    """A deployment that sets [user] display_name, pronouns and organization,
    [maintain] enabled and [behavior] silent_tokens."""
    return Config(
        _merge(
            _data(tmp_path, user="nicolas", agent="Lucy", timezone="Europe/Berlin"),
            {
                "user": {
                    "display_name": "Nicolas",
                    "pronouns": "he/him/his",
                    "organization": "Acme",
                    "sleep_window": "22:00-08:00",
                },
                "maintain": {"enabled": True},
                "behavior": {"silent_tokens": ["NO_REPLY"]},
            },
        )
    )


def _neutral_data(tmp_path: Path) -> dict[str, Any]:
    """A deployment that sets no display_name, pronouns, organization or [maintain]."""
    return _merge(
        _data(tmp_path, user="Alex Doe", agent="Mira", timezone="UTC"),
        {
            "user": {"sleep_window": "22:00-08:00"},
            "behavior": {"silent_tokens": ["HUSH", "QUIET"]},
        },
    )


@pytest.fixture
def neutral(tmp_path: Path) -> Config:
    return Config(_neutral_data(tmp_path))


# ─── Rendering, through each string's own entry point ────────────


def _fake_pipeline(cfg: Config, pool: Any = None) -> SimpleNamespace:
    """The attributes the turn's session setup reads, around a real Config."""
    session = SimpleNamespace(
        id="sess-fake",
        model="",
        trace_id="",
        messages=[],
        add_user_message=AsyncMock(),
    )
    return SimpleNamespace(
        _session_mgr=SimpleNamespace(
            has_session=AsyncMock(return_value=True),
            get_or_create=AsyncMock(return_value=session),
            save_state=AsyncMock(),
        ),
        _config=cfg,
        _context_builder=ContextBuilder(
            workspace=cfg.workspace,
            stable_files=cfg.context_stable,
            semi_stable_files=[],
            self_writes=maintain_state.self_writes_path(cfg.data_dir),
        ),
        _user_tz=ZoneInfo(cfg.user_timezone),
        _pool=pool,
        _current_session=None,
    )


async def _setup(
    cfg: Config,
    text: str,
    *,
    talker: Talker = "user",
    pool: Any = None,
    force_compact: bool = False,
) -> str:
    """The turn _setup_session builds for *text*, as the model reads it.

    The user's words and the turn's framework cues are persisted apart
    (``UserMessage.system_cue``); ``provider_text`` is the one place they are
    put back together, so this reads the row ``add_user_message`` was handed.
    """
    sender = cfg.user_name if talker == "user" else "self"
    ctx = pipeline._MessageState(
        text=text,
        sender=sender,
        talker=talker,
        trace_id="t",
        session_key=f"{talker}:{sender}",
        force_compact=force_compact,
    )
    fake = _fake_pipeline(cfg, pool)
    await pipeline.MessagePipeline._resolve_session(
        cast(pipeline.MessagePipeline, fake), ctx
    )
    await pipeline.MessagePipeline._setup_session(
        cast(pipeline.MessagePipeline, fake), ctx
    )
    call = fake._session_mgr.get_or_create.return_value.add_user_message.call_args
    row: UserMessage = {"role": "user", "content": call.args[0]}
    if call.kwargs["system_cue"]:
        row["system_cue"] = call.kwargs["system_cue"]
    return provider_text(row)


async def _oversize(tmp_path: Path) -> str:
    """send_message's refusal of an attachment over the bridge cap, path elided."""
    big = tmp_path / "big.bin"
    big.write_bytes(b"\0" * (2 * 1024 * 1024))
    limits = {
        **bridge_client.BRIDGE_LIMITS["telegram"],
        "max_attachment_bytes": 1024 * 1024,
    }
    send_message.configure(
        bridges_primary="telegram",
        allowed_paths=[str(tmp_path)],
        http_client=AsyncMock(),
    )
    with patch.dict(bridge_client.BRIDGE_LIMITS, {"telegram": limits}):
        result = await send_message.tool_send_message(text="x", attachments=[str(big)])
    return str(result["text"]).replace(str(big), "{path}")


async def _render(cfg: Config, tmp_path: Path) -> dict[str, str]:
    """Every model-facing string the guards read, as *cfg* renders it."""
    pronouns = cfg.user_pronouns
    filesystem.configure(config=cfg)
    reminder.configure(config=cfg)
    send_message.configure(config=cfg)
    voice_cue = (await _setup(cfg, _VOICE_TEXT)).rsplit("\n", 1)[1]
    out = {
        "filesystem.guard_locked": filesystem._guard_locked(
            str(cfg.workspace / "AGENTS.md")
        ),
        "send_message.description": send_message.TOOLS[0].description,
        "send_message.oversize": await _oversize(tmp_path),
        "pipeline.voice_reply_cue": voice_cue,
        "pipeline.brief_snippet_voice_row": pipeline._brief_snippet(
            "user",
            json.dumps(
                {"role": "user", "content": _STORED_VOICE_ROW, "system_cue": voice_cue}
            ),
        ),
        "pipeline.quiet_night_cue": pipeline._quiet_night_cue(
            _DIARY_AT, _CEST_ZONE, pronouns=pronouns
        ),
        "pipeline.time_of_day_steer.asleep": pipeline._time_of_day_steer(
            _dt.datetime(2026, 9, 19, 23, 30),
            cfg.user_sleep_window,
            pronouns=pronouns,
            silent_token=cfg.silent_token,
        ),
        "pipeline.time_of_day_steer.awake": pipeline._time_of_day_steer(
            _dt.datetime(2026, 9, 19, 12, 0),
            cfg.user_sleep_window,
            pronouns=pronouns,
            silent_token=cfg.silent_token,
        ),
        "pipeline.identity_changed_cue.live": pipeline._identity_changed_cue(
            [("AGENTS.md", _CHANGE_AT)],
            _CEST_ZONE,
            diary_turn=False,
            maintain_enabled=cfg.maintain_enabled,
        ),
        "pipeline.identity_changed_cue.diary": pipeline._identity_changed_cue(
            [("AGENTS.md", _CHANGE_AT), ("SOUL.md", _CHANGE_AT)],
            _CEST_ZONE,
            diary_turn=True,
            maintain_enabled=cfg.maintain_enabled,
        ),
        "operations.harvest_brief.mid": ops._build_harvest_brief(
            "user: hi\nagent: hello",
            [_EPISODE],
            [_FACT_EARLY],
            mid_conversation=True,
            pronouns=pronouns,
            organization=cfg.user_organization,
        ),
        "operations.harvest_brief.end": ops._build_harvest_brief(
            "user: hi\nagent: hello",
            [],
            [],
            mid_conversation=False,
            pronouns=pronouns,
            organization=cfg.user_organization,
        ),
        "operations.facts_on_record_block": ops._facts_on_record_block(
            [_FACT_EARLY], pronouns
        ),
        "operations.conflicts_block": ops._conflicts_block([_CONFLICT], pronouns),
        "operations.facts_block": ops._facts_block(
            [_FACT_EARLY, _FACT_LATE], _T1703, pronouns
        ),
        "operations.maintain_brief": ops._build_maintain_brief(
            protocol="PROTOCOL BODY",
            now_local="Friday 2026-09-04 14:00 CEST",
            last_pass_at=_T1624,
            changed_files=["AGENTS.md", "MEMORY.md"],
            own_writes=frozenset(),
            diary_dir="notes/diaries",
            instruction_diffs={},
            new_facts=[_FACT_EARLY, _FACT_LATE],
            span_last_user_at=_T1703,
            conflicts=[_CONFLICT],
            twins=[],
            episodes=[_EPISODE],
            conversation="user: hi\nagent: hello",
            conversation_continues=False,
            idle_line="nicolas last messaged 40 minutes ago.",
            ledger_path=Path("/data/workspace/LEDGER.md"),
            pronouns=pronouns,
        ),
        "context.turn_trailer": _trailer(
            "[Known facts]\nnicolas — lives in: Portugal",
            reports="",
            changed="",
            held="",
            has_images=True,
            pronouns=pronouns,
        ),
        "agents.memory_conventions": "\n".join(agents._memory_conventions(cfg)),
    }
    for spec in reminder.TOOLS:
        out[f"reminder.{spec.name}.description"] = spec.description
        out[f"reminder.{spec.name}.input_schema"] = json.dumps(
            spec.input_schema, ensure_ascii=False, sort_keys=True
        )
    return out


# ─── A deployment that sets none of it ───────────────────────────


@pytest.mark.asyncio
async def test_unset_user_keys_render_no_word_of_a_configured_deployment(
    neutral: Config, tmp_path: Path
) -> None:
    rendered = await _render(neutral, tmp_path)
    # "nicolas" is in the fixed inputs (a fact's entity, the recall text, the
    # idle line), handed through verbatim; the framework's own words are checked.
    leaks = {
        key: found
        for key, text in rendered.items()
        if (found := _DEPLOYMENT_WORDS.findall(text.replace("nicolas", "")))
    }
    assert leaks == {}


@pytest.mark.asyncio
async def test_voice_cue_names_their_voice_message(neutral: Config) -> None:
    out = await _setup(neutral, _VOICE_TEXT)
    assert out.endswith(
        "\n[system: they sent this as a voice message — reply with voice: call tts with "
        "what you'd say, written for the ear. If you send text only, the framework speaks "
        "it for you as-is (markup and emoji stripped), so make sure it reads aloud well.]"
    )


@pytest.mark.asyncio
async def test_brief_snippet_keeps_the_cue_out_whichever_pronoun_rendered_it(
    neutral: Config,
) -> None:
    cue = (await _setup(neutral, _VOICE_TEXT)).rsplit("\n", 1)[1]
    row = json.dumps({"role": "user", "content": _STORED_VOICE_ROW, "system_cue": cue})
    assert pipeline._brief_snippet("user", row) == "can you write that up"
    # The user's own words about a voice message stay the user's words.
    own = json.dumps(
        {"role": "user", "content": "he sent this as a voice message, right?"}
    )
    assert (
        pipeline._brief_snippet("user", own)
        == "he sent this as a voice message, right?"
    )


@pytest.mark.asyncio
async def test_identity_cue_without_maintain_points_at_the_system_prompt(
    neutral: Config,
) -> None:
    now = _dt.datetime.now(_UTC)
    for name in _STABLE:
        stamp = (now - _dt.timedelta(hours=3)).timestamp()
        os.utime(neutral.workspace / name, (stamp, stamp))
    agents_at = (now - _dt.timedelta(hours=1)).timestamp()
    os.utime(neutral.workspace / "AGENTS.md", (agents_at, agents_at))
    maintain_state.record_user_message(
        maintain_state.user_watermark_path(neutral.data_dir),
        now - _dt.timedelta(hours=2),
    )
    cue = (await _setup(neutral, "what's the plan")).rsplit("\n", 1)[1]
    assert cue.startswith("[system: AGENTS.md (")
    assert "MAINTAIN.md" not in cue
    assert cue.endswith(
        " changed after your last turn. What you said earlier in this conversation may "
        "follow the old text — the current text is your system prompt with the changes "
        "this conversation was shown since; check it before you restate a rule from "
        "that file.]"
    )


def test_identity_cue_diary_variant_without_maintain() -> None:
    cue = pipeline._identity_changed_cue(
        [("SOUL.md", _CHANGE_AT)], _CEST_ZONE, diary_turn=True, maintain_enabled=False
    )
    assert cue == (
        "[system: SOUL.md (Sat, 05. Sep 2026 - 14:05 CEST) changed after the last diary "
        "turn. Conversation from before that may follow the old text — the current text "
        "is your system prompt with the changes this conversation was shown since; check "
        "it before you carry a rule from that file into what you write now.]"
    )


@pytest.mark.asyncio
async def test_quiet_night_cue_names_no_message_from_them(neutral: Config) -> None:
    now = _dt.datetime.now(_UTC)
    since = now - _dt.timedelta(hours=24)
    stamp = (since - _dt.timedelta(hours=1)).timestamp()
    for name in _STABLE:
        os.utime(neutral.workspace / name, (stamp, stamp))
    maintain_state.record_user_message(
        maintain_state.user_watermark_path(neutral.data_dir),
        since - _dt.timedelta(days=2),
    )
    pool = AsyncMock()
    pool.fetchval = AsyncMock(return_value=since)  # the previous diary turn
    out = await _setup(
        neutral, "[AUTOMATED DAILY MAINTENANCE]", pool=pool, force_compact=True
    )
    assert out.rsplit("\n", 1)[1] == (
        f"[system: Nothing new since the last diary turn ({since:%a, %d. %b %Y - %H:%M} "
        "UTC): no message from them, and no workspace file changed that your own passes "
        'did not write. So carry CONTEXT.md forward unchanged; only its "Last refreshed" '
        "line moves. The rest of this pass runs as usual.]"
    )


@pytest.mark.asyncio
async def test_fired_turn_in_their_sleep_window_holds_or_goes_silent_with_their_token(
    tmp_path: Path,
) -> None:
    now = _dt.datetime.now(_UTC)
    window = (
        f"{now - _dt.timedelta(hours=2):%H:%M}-{now + _dt.timedelta(hours=2):%H:%M}"
    )
    cfg = Config(_merge(_neutral_data(tmp_path), {"user": {"sleep_window": window}}))
    pool = AsyncMock()
    pool.fetch = AsyncMock(return_value=[])
    out = await _setup(cfg, "[Reminder] water the plants", talker="agent", pool=pool)
    start, end = window.split("-")
    assert (
        f" That is their sleeping window ({start}–{end}) — do NOT send a proactive "
        "message now unless it is genuinely urgent; hold it (reschedule for daytime) "
        "or HUSH.\n"
    ) in out


def test_sleep_window_steer_without_a_silent_token_only_holds(neutral: Config) -> None:
    steer = pipeline._time_of_day_steer(
        _dt.datetime(2026, 9, 19, 23, 30),
        neutral.user_sleep_window,
        pronouns=neutral.user_pronouns,
        silent_token="",
    )
    assert steer.endswith(
        "unless it is genuinely urgent; hold it (reschedule for daytime)."
    )


@pytest.mark.asyncio
async def test_harvest_brief_through_the_harvest_names_them(neutral: Config) -> None:
    session = AsyncMock()
    session.id = "sess-user"
    session.contact = f"user:{neutral.user_name}"
    session.compaction_count = 0
    session.messages = [
        {
            "role": "user",
            "content": "I was away Mon and Tue",
            "_created_at": _dt.datetime(2026, 9, 10, 7, 43, tzinfo=_UTC),
        },
        {"role": "agent", "text": "noted"},
    ]
    pool = AsyncMock()
    pool.fetchrow = AsyncMock(return_value=None)
    pool.fetch = AsyncMock(return_value=[])
    process_message = AsyncMock(return_value=True)
    locks: dict[str, asyncio.Lock] = {}

    def lock(key: str) -> asyncio.Lock:
        return locks.setdefault(key, asyncio.Lock())

    with patch("consolidation.update_consolidation_state", new_callable=AsyncMock):
        await ops.harvest_conversation(
            session, neutral, pool, process_message, lock, mid_conversation=True
        )
    assert process_message.await_args is not None
    brief: str = process_message.await_args.kwargs["text"]
    assert (
        "conversation ended — they may still be here, and the exchange may go on"
        in brief
    )
    assert "who's who: you, the framework you run on, and the people and" in brief
    assert not _DEPLOYMENT_WORDS.search(brief)


_WHO_IS_WHO_UNNAMED = (
    "- Durable facts -> memory_write, each under the right entity. You know\n"
    "  who's who: you, the framework you run on, and the people and\n"
    "  organizations you talk about are different things that relate —\n"
    "  never collapse them into one.\n"
    "- One episode -> record_episode:"
)


@pytest.mark.parametrize("mid_conversation", [True, False])
def test_harvest_brief_without_an_organization_states_the_rule_unnamed(
    neutral: Config,
    mid_conversation: bool,
) -> None:
    brief = ops._build_harvest_brief(
        "user: hi\nagent: hello",
        [],
        [],
        mid_conversation=mid_conversation,
        pronouns=neutral.user_pronouns,
        organization=neutral.user_organization,
    )
    assert _WHO_IS_WHO_UNNAMED in brief
    assert ", the company," not in brief


@pytest.mark.parametrize("mid_conversation", [True, False])
def test_harvest_brief_names_the_configured_organization_beside_the_agent(
    tmp_path: Path,
    mid_conversation: bool,
) -> None:
    cfg = Config(_merge(_neutral_data(tmp_path), {"user": {"organization": "Acme"}}))
    brief = ops._build_harvest_brief(
        "user: hi\nagent: hello",
        [],
        [],
        mid_conversation=mid_conversation,
        pronouns=cfg.user_pronouns,
        organization=cfg.user_organization,
    )
    assert (
        "- Durable facts -> memory_write, each under the right entity. You know\n"
        "  who's who: you, Acme, the company, and the framework are\n"
        "  different things that relate — never collapse them into one.\n"
        "- One episode -> record_episode:"
    ) in brief


def test_maintain_brief_blocks_and_the_trailer_name_them(neutral: Config) -> None:
    pronouns = neutral.user_pronouns
    facts = ops._facts_block([_FACT_EARLY, _FACT_LATE], _T1703, pronouns)
    assert "went on — they kept talking after these were written" in facts
    assert "Where what they said since supersedes one" in facts
    assert "written after their last message below" in facts
    assert "ask them — never guess" in ops._conflicts_block([_CONFLICT], pronouns)
    assert "Where what they said since changes one" in ops._facts_on_record_block(
        [_FACT_EARLY], pronouns
    )
    trailer = _trailer(
        "recall",
        reports="",
        changed="",
        held="",
        has_images=False,
        pronouns=pronouns,
    )
    assert "not a message from them, not a new event" in trailer
    assert "continues from their message above" in trailer


def test_locked_file_refusal_names_their_display_name(neutral: Config) -> None:
    filesystem.configure(config=neutral)
    assert filesystem._guard_locked(str(neutral.workspace / "SOUL.md")) == (
        "Error: SOUL.md is operator-owned; raise changes with Alex Doe, "
        "don't edit it directly."
    )


def test_scheduling_tools_agree_with_they(neutral: Config) -> None:
    reminder.configure(config=neutral)
    specs = {spec.name: spec for spec in reminder.TOOLS}
    remind = specs["remind_user"].description
    for phrase in (
        "Set a reminder the user asked for: they said 'remind me to X'",
        "or otherwise want to be brought back to something later.",
        "It is their item.",
        "the reminder reaches them only through send_message",
        "give the wall-clock time they want,",
    ):
        assert phrase in remind
    message = specs["remind_user"].input_schema["properties"]["message"]["description"]
    assert message.startswith("What they need reminded of (the substance/intent).")
    task = specs["schedule_self_task"].description
    for phrase in (
        "That turn sends them nothing",
        "opens no conversation with them",
        "no way to message them at a set time",
        "what you are holding for them",
        "when they next write to you",
        "does not concern them",
        "hold a one-line summary for them.",
    ):
        assert phrase in task
    for spec in reminder.TOOLS:
        assert not _DEPLOYMENT_WORDS.search(
            spec.description + json.dumps(spec.input_schema)
        )


@pytest.mark.parametrize("deployment", ["configured", "neutral"])
def test_self_task_offers_no_way_to_message_the_user(
    deployment: str,
    request: pytest.FixtureRequest,
) -> None:
    reminder.configure(config=request.getfixturevalue(deployment))
    (task,) = [s.description for s in reminder.TOOLS if s.name == "schedule_self_task"]
    assert "send_message" not in task
    assert "tts" not in task


def test_send_message_names_no_deployment_path() -> None:
    (spec,) = send_message.TOOLS
    assert "/mnt/share" not in spec.description
    assert "a shared location in your allowed paths" in spec.description


@pytest.mark.asyncio
async def test_send_message_oversize_refusal_names_no_deployment_path(
    tmp_path: Path,
) -> None:
    text = await _oversize(tmp_path)
    assert "/mnt/share" not in text and "Nextcloud" not in text
    assert (
        "Move the file to a shared location in allowed_paths the user can reach" in text
    )


def test_subagent_memory_conventions_use_their_entities(neutral: Config) -> None:
    agents._config = neutral
    preamble = agents._build_subagent_preamble(
        [{"name": "memory_search", "description": "search"}], deep=False
    )
    assert (
        "- Entity names: lowercase with underscores (e.g., 'alex_doe', 'mira')"
        in preamble.split("\n")
    )


def test_subagent_indexed_files_are_the_configured_patterns(tmp_path: Path) -> None:
    """The Indexed files line renders [memory.indexer] include_patterns.

    A sub-agent told the indexer covers 'memory/*.md, MEMORY.md' under a
    deployment that indexes its notes vault searches the wrong file set.
    """
    cfg = Config(
        _merge(
            _neutral_data(tmp_path),
            {
                "memory": {
                    "indexer": {"include_patterns": ["MEMORY.md", "notes/**/*.md"]}
                }
            },
        )
    )
    assert "- Indexed files: MEMORY.md, notes/**/*.md" in agents._memory_conventions(
        cfg
    )
