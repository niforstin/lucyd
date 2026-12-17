"""Periodic operations for the Lucyd daemon.

Handles indexing, consolidation, maintenance, compaction, and session
close consolidation. Each function takes explicit dependencies and is
called by thin daemon wrappers.

These operations are triggered by cron jobs (installed by the
container's entrypoint) that POST to the daemon's HTTP API with the bearer
token, by direct HTTP API calls, or by session lifecycle events. They
are independent of the message pipeline.
"""

from __future__ import annotations

import datetime as _dt
import logging
import uuid
from collections.abc import Callable, Awaitable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import asyncpg

import consolidation
import diary_index
import maintain_state
from config import USER_CLOCK_FMT, Config, Pronouns
from memory import FactTwins, _format_fact, fact_twins, run_maintenance
from metering import MeteringDB
from session import COMPACTION_MIN_MESSAGES, nothing_appended_since_compaction
from tools.indexer import (
    configure as indexer_configure,
    get_index_status,
    index_workspace,
)
from tools.memory_write import narrating

if TYPE_CHECKING:
    import asyncio

    from conversion import CurrencyConverter
    from messages import Message
    from session import Session, SessionManager

log = logging.getLogger("lucyd")

# The maintenance pass runs in its own dedicated session, never the user's.
_MAINTAIN_SESSION_KEY = "system:maintenance"
# The nightly diary turn runs inside the user's own session — it has to, since
# it also force-compacts it — so its cost is only separable from conversation
# by call_type. Queried as metering.costs.call_type.
_DAILY_MAINTENANCE_CALL_TYPE = "daily_maintenance"
# The model roles (config.MODEL_ROLES) of the turns dispatched here: the
# maintenance pass and the harvest judge what memory keeps; the diary turn
# writes in the agent's own voice.
_MAINTAIN_ROLE = "maintain"
_DIARY_ROLE = "diary"
# Share of the maintain role's model window one brief's conversation may fill
# (``_conversation_budget``): the rest holds the system prompt, the brief's
# other blocks and the pass's own tool loop. The budget counts cl100k tokens,
# which Anthropic counts up to 1.35 times higher.
_CONVERSATION_SHARE_OF_CONTEXT = 0.25
# The agent's ask-ledger, relative to the workspace (inside allowed_paths so
# the agent reads/appends it with its normal file tools). Workspace root, not the
# notes vault: the vault is the user's curated knowledge base (a deployment
# may have another process keep it) and holds no operational logs.
_LEDGER_RELPATH = "LEDGER.md"

# Guards against poisoning durable memory with claims that don't generalize.
# Injected into every harvest/maintenance brief: a transient or environment-
# specific "fact" (a tool that failed once, a value true only today) reads back
# as a permanent truth on the next recall and hardens into a self-imposed rule.
_MEMORY_HYGIENE_RULES = (
    "Before writing anything durable, check it generalizes:\n"
    "- Do NOT record transient failures or environment quirks as facts "
    '("web_fetch was down", "the build is broken"). They read back as '
    "permanent truths and become refusals.\n"
    "- Do NOT record a tool or capability as broken/unavailable — a failure is "
    "a moment, not a fact about the world.\n"
    "- Record durable truths about people, preferences, decisions, and "
    "relationships — things still true next week.\n"
    "- If you cannot tell whether it lasts, leave it out (or put the question on "
    "your ask-ledger). Never guess it into memory.\n"
)


def _tool_lines_note(pronouns: Pronouns) -> str:
    """What the ``[did]:`` and ``[back room]:`` lines of a harvest's conversation are.

    ``consolidation.serialize_messages`` writes them from the agent's tool
    calls. Said once, where each brief introduces that conversation, so each
    reads as the record it is: a pass that sees only the agent's words can rule
    a note the agent did write a false claim, and a caveat a sub-agent found
    that the agent never relayed would otherwise reach no harvest at all.
    """
    return (
        "In the conversation below, a [did]: line records one of your own tool "
        "calls: the tool, what it acted on, and the first line of what came back. "
        "It is what happened, not what you said happened — and a call made outside "
        "this stretch has no line here. A [back room]: line is a sub-agent you "
        "sent: your task, then the report it brought back. What it found that you "
        f"never passed on to {pronouns.object} is still yours to keep — a fact, or "
        f"a line you hold for {pronouns.object}.\n"
    )


# Proposal-only skill review (an operator opt-in). The retired
# auto-honer is NOT reinstated: the agent may PROPOSE a skill edit to its
# ask-ledger for a human to apply, but never edits files under skills/ itself.
_SKILL_PROPOSAL_RULE = (
    "Skill check (propose only): if a skill you loaded this period was wrong, "
    "incomplete, or the user corrected how you applied it, append a concrete "
    'proposed edit to your ask-ledger under a "## Skill proposals" heading — '
    "the skill name and the exact change you would make. Do NOT edit any file "
    "under skills/ yourself; proposals are reviewed and applied by hand.\n"
)


# ─── Memory Harvest (maintenance pass + pre-destructive) ─────────


def _build_harvest_brief(
    conversation: str,
    episodes: list[asyncpg.Record] | list[dict[str, Any]],
    facts: list[asyncpg.Record] | list[dict[str, Any]],
    *,
    mid_conversation: bool,
    pronouns: Pronouns,
    organization: str,
) -> str:
    """Lean harvest-only brief — used before compaction or session close.

    ``episodes`` and ``facts`` are what the stretch already put on record
    (``_episodes_on_record`` / ``_facts_on_record``); the brief names both
    so the harvest adds to them instead of writing them a second time.

    ``mid_conversation`` says what triggered the harvest. A threshold
    compaction fires because the context filled up, not because the user
    left — the exchange may go on after it — so the brief says so and asks
    for anything still in motion to be graded below full confidence or left
    for the pass that sees the end. Without that line the brief reads as
    end-of-conversation, and a harvest can record a fact at high confidence
    from the first half of a live exchange that the second half refutes. The
    forced nightly compaction and the session-close hook pass False —
    there the conversation really is over. Inform, never suppress: the
    harvest still runs and the agent still decides what is settled.

    ``organization`` (``[user] organization``) is named beside the agent in
    the who's-who line: where the agent and the user's company share a name,
    the harvest is the writer that would collapse the two into one entity.
    ``""`` states the rule without naming one.
    """
    who_is_who = (
        (
            f"  who's who: you, {organization}, the company, and the framework are\n"
            "  different things that relate — never collapse them into one.\n"
        )
        if organization
        else (
            "  who's who: you, the framework you run on, and the people and\n"
            "  organizations you talk about are different things that relate —\n"
            "  never collapse them into one.\n"
        )
    )
    in_progress = (
        (
            "This is happening because the context filled up, not because the\n"
            f"conversation ended — {pronouns.subject} may still be here, and the exchange may go on\n"
            "after this. Record what is settled. What is still moving, grade with\n"
            "the confidence it has earned so far (confidence below 1.0) or leave it\n"
            "for the pass that sees the end — a fact harvested from a half-finished\n"
            "exchange is provisional.\n"
        )
        if mid_conversation
        else ""
    )
    return (
        "=== Catch up your memory before this conversation is compressed ===\n"
        "This stretch of conversation is about to be compacted or closed.\n"
        f"{in_progress}"
        "Record what lasts before it goes, then you're done — nothing else this pass:\n"
        "- Durable facts -> memory_write, each under the right entity. You know\n"
        f"{who_is_who}"
        "- One episode -> record_episode: a short summary in your voice, the\n"
        "  topics, and the emotional tone. That's what carries\n"
        "  the thread and the mood forward so you don't wake up cold.\n\n"
        f"{_MEMORY_HYGIENE_RULES}"
        f"{_episodes_block(episodes)}"
        f"{_facts_on_record_block(facts, pronouns)}\n"
        f"{_tool_lines_note(pronouns)}"
        "Conversation since your last consolidation:\n"
        f"{conversation}\n"
    )


def _conversation_budget(config: Config) -> int:
    """The cl100k tokens of conversation one pass or harvest brief carries.

    A share of the window of the model the ``maintain`` role runs on; 0 when
    that section declares no ``max_context_tokens``, which carries the whole
    span (``consolidation.serialize_messages``).
    """
    section = config.model_config(config.model_section(_MAINTAIN_ROLE))
    window = int(section.get("max_context_tokens", 0))
    return int(window * _CONVERSATION_SHARE_OF_CONTEXT)


async def harvest_conversation(
    session: Session,
    config: Config,
    pool: asyncpg.Pool,
    process_message: Callable[..., Awaitable[bool]],
    get_session_lock: Callable[[str], asyncio.Lock],
    *,
    mid_conversation: bool,
) -> dict[str, Any]:
    """Harvest a session's unconsolidated messages via a focused agentic turn.

    Fired before a destructive event (compaction or session close) so the agent
    records facts + an episode from messages about to become inaccessible — the
    same job the scheduled maintenance pass does, scoped to just the harvest.
    User sessions only (others don't feed memory). Advances the shared
    consolidation watermark on success.

    A span holding no message the user actually wrote (``consolidation.
    span_has_user_message``: the nightly diary turn, an outbound of the agent's
    own the user has not answered) is consumed — the watermark advances past
    it — without spending a turn:
    harvesting it files an episode about the housekeeping job into the
    episodic memory the harvest exists to protect. The watermark still has to
    move: the session-close hook (``daemon._consolidate_on_close``) harvests
    the same span moments later and would otherwise pick up exactly what this
    call declined, relocating the cost instead of removing it.

    ``mid_conversation`` is the caller's knowledge of *why* the destructive
    event is happening: True for a threshold compaction (the context filled
    up mid-exchange), False when the day or the session is over (the forced
    nightly compaction, the session-close hook). Keyword-only with no default
    so every caller states it — the brief grades facts differently in the two
    cases (``_build_harvest_brief``).

    A span longer than the brief's conversation budget
    (``consolidation.serialize_messages``) is harvested in consecutive slices,
    one turn each, all in this call: both callers are destructive — compaction
    summarizes the span away, and a closed session is never harvested again —
    so no later harvest could pick up a remainder. The watermark advances to
    the end of each slice once that slice's turn has completed, never past
    what a completed turn was shown.

    Returns ``{"ok_to_compact": bool, "harvested": bool}``. ``ok_to_compact`` is
    False only when there were unconsolidated messages but a harvest turn
    failed — the caller must then skip compaction rather than discard them.
    A turn fails when ``process_message`` reports it did not complete (the
    pipeline catches a model error and returns False rather than raising) as
    well as when it raises; either way the watermark stays at the end of the
    last completed slice, so the next harvest re-presents the rest.
    ``harvested`` is True once any slice's turn has completed.
    """
    contact = getattr(session, "contact", "")
    if not contact.startswith("user:"):
        return {"ok_to_compact": True, "harvested": False}

    # Read the unconsolidated range, dispatch, and advance the watermark all under
    # the maintenance lock. /maintain runs concurrently with the message loop and
    # harvests the same user session; serializing the read-modify-write here means
    # whichever harvester acquires the lock second sees the watermark the first
    # advanced, so a span is never harvested twice (and the watermark never
    # regresses). The watermark advances to each slice's end — never to a
    # re-read len — so a concurrent append past end_idx is left for the next
    # harvest.
    async with get_session_lock(_MAINTAIN_SESSION_KEY):
        start_idx, end_idx = await consolidation.get_unprocessed_range(
            session.id,
            session.messages,
            session.compaction_count,
            pool,
        )
        if end_idx <= start_idx:
            return {"ok_to_compact": True, "harvested": False}
        if not consolidation.span_has_user_message(
            session.messages, start_idx, end_idx
        ):
            log.info(
                "Harvest declined for session %s (%d messages) — the span is "
                "the agent's own scheduled output, not conversation",
                session.id,
                end_idx - start_idx,
            )
            await consolidation.update_consolidation_state(
                session.id,
                session.compaction_count,
                end_idx,
                pool,
            )
            return {"ok_to_compact": True, "harvested": False}
        harvested = False
        while start_idx < end_idx:
            conversation, slice_end = consolidation.serialize_messages(
                session.messages,
                start_idx,
                end_idx,
                max_tokens=_conversation_budget(config),
                workspace=config.workspace,
            )
            if not conversation.strip():
                # Only a first slice can be empty: a later one opens on the row
                # that did not fit the slice before it.
                return {"ok_to_compact": True, "harvested": False}
            # Re-read per slice, so a later slice's brief names what the
            # earlier ones just put on record.
            episodes = await _episodes_on_record(
                session.messages, start_idx, slice_end, pool
            )
            facts = await _facts_on_record(session.messages, start_idx, slice_end, pool)

            tid = str(uuid.uuid4())
            log.info(
                "[%s] Pre-destructive harvest dispatching for session %s "
                "(%d chars, messages %d-%d, span ends at %d)",
                tid[:8],
                session.id,
                len(conversation),
                start_idx,
                slice_end,
                end_idx,
            )
            narrated = consolidation.span_start_date(
                session.messages,
                start_idx,
                slice_end,
                _dt.datetime.now(_dt.timezone.utc).date(),
            )
            try:
                with narrating(narrated):
                    completed = await process_message(
                        text=_build_harvest_brief(
                            conversation,
                            episodes,
                            facts,
                            mid_conversation=mid_conversation,
                            pronouns=config.user_pronouns,
                            organization=config.user_organization,
                        ),
                        sender="maintenance",
                        talker="system",
                        reply_to="silent",
                        session_key=_MAINTAIN_SESSION_KEY,
                        trace_id=tid,
                        role=_MAINTAIN_ROLE,
                    )
            except (TimeoutError, RuntimeError, OSError) as e:
                log.error(
                    "[%s] Pre-destructive harvest failed, blocking destructive op: %s",
                    tid[:8],
                    e,
                    exc_info=True,
                )
                return {"ok_to_compact": False, "harvested": harvested}
            if not completed:
                # The pipeline has logged the cause ("Agentic loop failed: ...").
                log.error(
                    "[%s] Pre-destructive harvest turn did not complete for "
                    "session %s — blocking destructive op; messages from %d on "
                    "stay unconsolidated and the next compaction attempt "
                    "retries them",
                    tid[:8],
                    session.id,
                    start_idx,
                )
                return {"ok_to_compact": False, "harvested": harvested}

            await consolidation.update_consolidation_state(
                session.id,
                session.compaction_count,
                slice_end,
                pool,
            )
            harvested = True
            start_idx = slice_end
    return {"ok_to_compact": True, "harvested": harvested}


async def advance_consolidation_after_compaction(
    session: Session,
    pool: asyncpg.Pool,
    get_session_lock: Callable[[str], asyncio.Lock],
) -> None:
    """Re-point the consolidation watermark at a just-compacted message list.

    Compaction is not ``[summary] + brand-new messages``: it keeps a verbatim
    recent tail (``SessionManager.compact_session``). Every row of that tail
    already existed when the pre-destructive harvest ran, and the harvest
    consolidates through ``len(session.messages)``, so the rewritten list is
    consolidated end to end by construction. Without this the watermark still
    names the pre-compaction count, and ``get_unprocessed_range``'s
    post-compaction branch re-presents the whole retained tail to the next
    harvest — writing one conversation into durable memory a second time.

    Call only when the harvest ran and cleared the compaction; on the emergency
    context-budget path (no harvest) the retained tail may be unconsolidated,
    and re-presenting it is what keeps those facts from being lost.

    The contact gate precedes the lock deliberately: harvests dispatch their
    turn onto the maintenance session, so a non-user session can be compacting
    inside a call that already holds this non-reentrant lock.
    """
    contact = getattr(session, "contact", "")
    if not contact.startswith("user:"):
        return
    async with get_session_lock(_MAINTAIN_SESSION_KEY):
        await consolidation.update_consolidation_state(
            session.id,
            session.compaction_count,
            len(session.messages),
            pool,
        )


# ─── Indexing ────────────────────────────────────────────────────


async def handle_index(
    config: Config,
    pool: asyncpg.Pool,
    full: bool = False,
    metering: MeteringDB | None = None,
    converter: CurrencyConverter | None = None,
) -> dict[str, Any]:
    """Run workspace indexing."""
    indexer_configure(
        chunk_size=config.indexer_chunk_size,
        chunk_overlap=config.indexer_chunk_overlap,
        embed_batch_limit=config.indexer_embed_batch_limit,
        embedding_model=config.embedding_model,
        embedding_base_url=config.embedding_base_url,
        embedding_provider=config.embedding_provider,
        metering=metering,
        converter=converter,
        cost_rates=config.embedding_cost_rates,
        currency=config.embedding_currency,
    )

    summary: dict[str, Any] = await index_workspace(
        workspace=config.workspace,
        pool=pool,
        api_key=config.embedding_api_key,
        force=full,
        embedding_timeout=config.embedding_timeout,
        include_patterns=config.indexer_include_patterns,
        exclude_dirs=set(config.indexer_exclude_dirs),
    )
    return summary


async def handle_index_status(
    config: Config,
    pool: asyncpg.Pool,
) -> dict[str, Any]:
    """Return workspace index status, pending measured against the model ``handle_index`` embeds with."""
    return await get_index_status(
        pool,
        config.workspace,
        model=config.embedding_model,
        include_patterns=config.indexer_include_patterns,
        exclude_dirs=set(config.indexer_exclude_dirs),
    )


# ─── Maintenance ─────────────────────────────────────────────────


async def _run_mechanical_maintenance(
    config: Config,
    pool: asyncpg.Pool,
    metering_db: MeteringDB | None,
) -> tuple[dict[str, Any], list[asyncpg.Record]]:
    """Fact-conflict detection, embedding-cache eviction, metering retention. Cheap; runs every call.

    Returns ``(stats, conflicts)``. Only the counts are logged and returned
    over HTTP; the conflict rows feed the maintenance brief so fact values
    stay out of log surfaces.
    """
    stats: dict[str, Any]
    stats, conflicts = await run_maintenance(pool)
    if metering_db:
        stats["metering_deleted"] = await metering_db.enforce_retention(
            config.metering_retention_months,
        )
    else:
        stats["metering_deleted"] = 0
    log.info("Maintenance stats: %s", stats)
    return stats, conflicts


def _format_idle(idle_minutes: float | None, user_name: str) -> str:
    """Render "<user name> last messaged N ago" for the brief header."""
    if idle_minutes is None:
        return f"{user_name} has no messages on record yet."
    if idle_minutes < 60:
        return f"{user_name} last messaged {int(idle_minutes)} minutes ago."
    return f"{user_name} last messaged {idle_minutes / 60:.1f} hours ago."


# The maintenance brief is a live LLM prompt surface (4x/day) — the flagged
# conflict pairs it surfaces are capped so token cost stays bounded, and each
# fact value is clipped so one pathological value can't blow the brief.
_MAX_CONFLICT_PAIRS = 15
_CONFLICT_VALUE_CHARS = 200
# Same budget discipline for the episodes-on-record block both harvest briefs
# carry: a span rarely starts more than a day back, so the cap only bites on a
# first-ever harvest. The summaries themselves render whole — see
# ``_episodes_block``.
_MAX_EPISODES_ON_RECORD = 10
# Row cap for ``_facts_on_record_block``: above what a normal day writes, so
# this bounds a runaway day, not a normal one; values render whole.
_MAX_FACTS_ON_RECORD = 20
# A flagged instruction file's diff is capped by line, never clipped by char:
# a hunk cut mid-line would misquote the file. The agent holds the whole
# current text, so the cap only costs it the tail of an unusually large
# rewrite.
_MAX_DIFF_LINES = 60
# The near-twin walk (``memory.fact_twins``). Cosine at which two live facts
# say nearly the same thing: in a sample of live facts against their nearest
# older one, pairs at >= 0.9 restated one fact under another attribute or
# entity, or carried a newer wording of it, while some pairs between 0.85 and
# 0.9 were distinct facts.
_TWIN_MIN_SIMILARITY = 0.9
# Groups per pass. Replayed with a real model and MAINTAIN.md, 50 groups were
# worked through with few wrong retirements (a date only the older wording
# carried); at 100, a run could reach the block and retire nothing.
_MAX_TWIN_GROUPS = 50
# Older twins listed under one fact: nearly every group has at most 6; the
# same cap as a write's neighbour list.
_TWINS_PER_FACT = 8
# Facts one step of the walk scans: enough to fill most steps' groups while a
# step costs a few seconds of database time.
_TWIN_SCAN_FACTS = 300


def _clip(value: str, limit: int = _CONFLICT_VALUE_CHARS) -> str:
    """Clip a value for a brief block."""
    if len(value) <= limit:
        return value
    return value[:limit] + "…"


async def _episodes_on_record(
    messages: list[Message],
    start_idx: int,
    end_idx: int,
    pool: asyncpg.Pool,
) -> list[asyncpg.Record]:
    """Episodes already recorded for the span about to be harvested."""
    today = _dt.datetime.now(_dt.timezone.utc).date()
    since = consolidation.span_start_date(messages, start_idx, end_idx, today)
    return await consolidation.episodes_on_record_since(
        since,
        pool,
        limit=_MAX_EPISODES_ON_RECORD,
    )


async def _facts_on_record(
    messages: list[Message],
    start_idx: int,
    end_idx: int,
    pool: asyncpg.Pool,
) -> list[asyncpg.Record]:
    """Live facts written since the day the span about to be harvested began.

    The same calendar-day predicate as ``_episodes_on_record``, not the
    span's own first stamp: a day can hold two harvests (a threshold
    compaction, then the nightly one), and the second span's stamps begin
    after what the first harvest wrote minutes before the conversation went
    on — exactly the facts a harvest of the remainder is most likely to
    restate. Over-inclusive by up to a day on purpose; the block informs,
    it never suppresses.
    """
    today = _dt.datetime.now(_dt.timezone.utc).date()
    since = consolidation.span_start_date(messages, start_idx, end_idx, today)
    return await maintain_state.facts_created_since(
        pool,
        _dt.datetime.combine(since, _dt.time.min, tzinfo=_dt.timezone.utc),
    )


def _episodes_block(episodes: list[asyncpg.Record] | list[dict[str, Any]]) -> str:
    """Render the episodes already on record for the span; empty when none.

    Inform, don't suppress: the harvest contracts (this file's harvest brief,
    MAINTAIN.md step 2) ask for an episode unconditionally, and an episode the
    agent recorded inline at the close of a conversation is invisible to the
    harvest that follows — the consolidation watermark serializes harvests
    against each other only. Naming what is already there lets the agent judge
    whether the inline record covered the span; a mechanical suppression
    would drop the half it didn't.

    Each summary renders whole. A clip (200 chars is enough to identify an
    episode, not to read it) can cut off exactly the superseded belief a
    pass is meant to catch. A maintenance pass is asked to check what it
    still carries against the changelog; the episodes it is handed are what
    it carries. Cost is bounded by the row cap.
    """
    if not episodes:
        return ""
    lines = "\n".join(
        f"  - #{r['id']} ({r['date']}) {r['topics']}: {r['summary']}" for r in episodes
    )
    return (
        "\nEpisodes already on record for this stretch (an inline record_episode "
        "of yours counts — it covers what it covers as fully as a harvest "
        "would). Record a new episode only for what these leave uncovered; if "
        "one already carries it, don't write it twice:\n"
        f"{lines}\n"
    )


def _facts_on_record_block(
    facts: list[asyncpg.Record] | list[dict[str, Any]],
    pronouns: Pronouns,
) -> str:
    """Render the facts already written for the span; empty when none.

    The episodes block's sibling. The harvest brief named same-stretch
    episodes and nothing about facts, so an inline ``memory_write`` was
    invisible to the harvest that followed it: facts the agent wrote inline
    on a context warning came back from the threshold harvest minutes later
    under new attribute names — pairs the conflict detector (same entity AND
    attribute) can never surface. Naming what is on record lets the agent update
    a fact in place (``upsert_fact`` keeps one live row per entity and
    attribute) instead of restating it beside itself.

    Values render whole, as the episodes do: a clipped fact reads as
    incomplete, and "completing" it under a new name is the defect. Cost is
    bounded by the row cap; the newest rows are the ones an inline write
    just produced, so those are the ones kept.
    """
    if not facts:
        return ""
    total = len(facts)
    shown = facts[-_MAX_FACTS_ON_RECORD:]
    scope = (
        f" ({total} total, showing the {len(shown)} newest)"
        if total > len(shown)
        else ""
    )
    lines = "\n".join(_fact_line(f) for f in shown)
    return (
        f"\nFacts already written for this stretch{scope} (an inline "
        "memory_write of yours counts — it is on record as fully as a "
        "harvest's would be). Write a new fact only for what these leave "
        f"out. Where what {pronouns.subject} said since changes one, update it under the SAME "
        "entity and attribute — a memory_write there replaces the old value "
        "— rather than restating it under a new name:\n"
        f"{lines}\n"
    )


def _conflicts_block(
    conflicts: list[asyncpg.Record] | list[dict[str, Any]],
    pronouns: Pronouns,
) -> str:
    """Render flagged fact pairs for the brief; empty string when none.

    Presentation only — nothing is invalidated mechanically. Finding the
    candidates is framework work; folding, superseding, or asking about them
    is the agent's call per its MAINTAIN.md protocol (steps 4-5).
    """
    if not conflicts:
        return ""
    total = len(conflicts)
    shown = conflicts[:_MAX_CONFLICT_PAIRS]
    scope = (
        f"{total} total, showing the {len(shown)} oldest"
        if total > len(shown)
        else f"{total} total"
    )
    lines = "\n".join(
        f"  - {r['entity']} · {r['attribute']} · "
        f'[#{r["id1"]}] "{_clip(r["val1"])}"  vs  [#{r["id2"]}] "{_clip(r["val2"])}"'
        for r in shown
    )
    return (
        f"\nFact pairs flagged as possible duplicates or contradictions "
        f"({scope}) — tend these per your protocol: fold clear duplicates "
        "now; when two values genuinely disagree and you can't tell which "
        f"is true, ask {pronouns.object} — never guess:\n"
        f"{lines}\n"
    )


def _twins_block(twins: list[FactTwins]) -> str:
    """Render the near-twin groups for the brief; empty string when none.

    The backlog no write showed the agent. Every ``memory_write`` lists the
    live facts closest in meaning to the one it stores, but the facts written
    before facts carried embeddings were never set beside their older
    wordings, so a store can hold many live facts with an older live one at
    cosine >= 0.9, often with the identical value. Recall by
    meaning draws both sides of such a pair into one ``[Known facts]`` block,
    where a duplicate costs a slot and a stale side contradicts the newer.

    Presentation only, like the conflict pairs: which side is stale is the
    agent's to judge. Each group is shown once — the walk moves past it when
    the pass completes — so a pair the agent keeps both sides of never comes
    back.
    """
    if not twins:
        return ""
    groups = "\n".join(_twin_group(t) for t in twins)
    return (
        f"\nOlder facts that say nearly the same thing ({len(twins)} to check, "
        "newest first; each is shown to you once). Under each fact, the older "
        "live facts closest to it in meaning, with how close (1.00 = the same "
        "meaning). Retire with memory_forget(ids=[…]) any that is untrue or "
        "out of date, and any that only restates another — keep whichever says "
        "more, the newer when they say the same. A detail only one of them "
        "carries (a date, an amount, a name) is a reason to keep it. Leave both "
        "when both are true:\n"
        f"{groups}\n"
    )


def _twin_group(twins: FactTwins) -> str:
    """One fact, then its older twins indented under it with their cosine."""
    older = "\n".join(
        f"      {r['similarity']:.2f} \u21c4 {_format_fact(r).strip()}"
        for r in twins.older
    )
    return f"  - {_format_fact(twins.newer).strip()}\n{older}"


async def _next_fact_twins(
    config: Config,
    pool: asyncpg.Pool,
    walk_path: Path,
) -> tuple[list[FactTwins], int | None]:
    """The walk's next groups; none without an embedding model to compare by."""
    if not config.embedding_model:
        return [], None
    return await fact_twins(
        pool,
        config.embedding_model,
        below=maintain_state.load_twin_walk(walk_path),
        scan=_TWIN_SCAN_FACTS,
        limit=_MAX_TWIN_GROUPS,
        min_similarity=_TWIN_MIN_SIMILARITY,
        per_fact=_TWINS_PER_FACT,
    )


def _changed_files_block(
    changed_files: list[str],
    own_writes: frozenset[str],
    diffs: dict[str, str],
    diary_dir: str,
) -> str:
    """Render the changed-files list split by who wrote each file.

    ``maintain_state.externally_changed`` already knows which of these the
    agent wrote itself — its scheduled passes' files, and *own_writes*, the
    ones still as its own ``write``/``edit`` left them (the gate narrows that
    further, to ``substantive_changes``, but the brief names every file
    someone else touched — the agent may still want to read one). Flattened into
    one list, a pass handed diary-cron files as "changed" with no ledger
    entry since its last pass concludes a maintenance run went unlogged and
    backfills one. Naming the author leaves nothing to account for. The
    heading ("Files of yours changed since last pass") is text a MAINTAIN.md
    may quote, so it heads both halves and the split is in the list beneath.

    A flagged instruction file (``maintain_state.INSTRUCTION_FILES``) carries
    its unified diff from the copy the previous pass saw, right under the
    flag. The agent holds the current text and never the old one, so the
    filename alone leaves it to guess what moved: a large AGENTS.md change can be
    dismissed as a refresh, and a second MAINTAIN.md edit read as the one
    reconciled minutes earlier. With no copy on record — the first pass after
    snapshots exist — the flag stands alone.
    """
    if not changed_files:
        return "  (none)"
    external = maintain_state.externally_changed(
        changed_files, own_writes, diary_dir=diary_dir
    )
    own = [f for f in changed_files if f not in external]
    ext_block = (
        "\n".join(_external_line(f, diffs) for f in external)
        if external
        else "    (none)"
    )
    own_block = "\n".join(f"    - {f}" for f in own) if own else "    (none)"
    return (
        "  changed by someone else \u2014 read these for the five:\n"
        f"{ext_block}\n"
        "  yours (the diary/compaction cron, an earlier maintenance pass, or "
        "you in conversation) \u2014 already on record, nothing to log for "
        "these:\n"
        f"{own_block}"
    )


def _external_line(name: str, diffs: dict[str, str]) -> str:
    """One externally changed file; an instruction file brings its diff along."""
    if name not in maintain_state.INSTRUCTION_FILES:
        return f"    - {name}"
    diff = diffs.get(name)
    if diff is None:
        return (
            f"    - {name} (no copy from an earlier pass on record, so what "
            "moved can't be shown this time)"
        )
    return (
        f"    - {name} \u2014 what moved since your last pass, old \u2192 new "
        "(you hold the whole current file; this is only the delta):\n"
        f"{_clipped_diff(diff)}"
    )


def _clipped_diff(diff: str) -> str:
    """Indent a diff under its file line and cap it at ``_MAX_DIFF_LINES``."""
    lines = diff.split("\n")
    shown = lines[:_MAX_DIFF_LINES]
    rendered = "\n".join(f"        {line}" for line in shown)
    if len(lines) > len(shown):
        rendered += f"\n        \u2026 +{len(lines) - len(shown)} more diff lines"
    return rendered


def _fact_line(fact: asyncpg.Record | dict[str, Any]) -> str:
    """One fact as the briefs list it — the whole value, never clipped."""
    return f"  - {fact['entity']} · {fact['attribute']} · {fact['value']}"


def _facts_block(
    new_facts: list[asyncpg.Record] | list[dict[str, Any]],
    span_last_user_at: _dt.datetime | None,
    pronouns: Pronouns,
) -> str:
    """The list under "Structured facts created since last pass".

    When the conversation the brief hands over went on after some of these
    were written, those are listed apart with the supersession instruction.
    A fact harvested from a conversation that had not ended — the
    pre-destructive harvest fires when the context fills, not when the user
    leaves — can be refuted by what the user said next, and a pass handed the
    fact and the
    refutation in one brief, unmarked, can close "everything consistent".
    The mechanical conflict detector pairs same entity AND same attribute
    only, so it cannot see this. Inform, never suppress — the agent judges whether
    the later conversation supersedes a fact.
    """
    if not new_facts:
        return "  (none)"
    if span_last_user_at is None:
        return "\n".join(_fact_line(f) for f in new_facts)
    before = [f for f in new_facts if f["created_at"] < span_last_user_at]
    if not before:
        return "\n".join(_fact_line(f) for f in new_facts)
    after = [f for f in new_facts if f["created_at"] >= span_last_user_at]
    parts = [
        f"  recorded BEFORE the conversation below went on — {pronouns.subject} kept talking "
        "after these were written, so read each one against it. Where what "
        f"{pronouns.subject} said since supersedes one, invalidate it (memory_forget) and "
        "write what is true now; a fact harvested from a conversation still "
        "in progress is provisional until it ends:",
        *(_fact_line(f) for f in before),
    ]
    if after:
        parts += [
            f"  written after {pronouns.possessive} last message below — nothing there can "
            "supersede these:",
            *(_fact_line(f) for f in after),
        ]
    return "\n".join(parts)


# Closes a brief whose conversation is cut at the serializer's budget. Without
# it the first part reads as the whole, and a pass can search memory for the
# part the next harvest is about to show it and write the diary from facts
# alone. No figure: a limit the framework holds is never shown to the agent.
_CONVERSATION_CONTINUES = (
    "(The conversation goes on past the last message above; the next pass or "
    "harvest brings you the rest, so what comes after it is not yours to "
    "record or to search for now.)"
)


def _build_maintain_brief(
    *,
    protocol: str,
    now_local: str,
    last_pass_at: _dt.datetime | None,
    changed_files: list[str],
    own_writes: frozenset[str],
    diary_dir: str,
    instruction_diffs: dict[str, str],
    new_facts: list[asyncpg.Record] | list[dict[str, Any]],
    span_last_user_at: _dt.datetime | None,
    conflicts: list[asyncpg.Record] | list[dict[str, Any]],
    twins: list[FactTwins],
    episodes: list[asyncpg.Record] | list[dict[str, Any]],
    conversation: str,
    conversation_continues: bool,
    idle_line: str,
    ledger_path: Path,
    pronouns: Pronouns,
) -> str:
    """Header (generated this pass) + the MAINTAIN.md protocol body.

    ``conversation_continues``: *conversation* is the first part of the span,
    cut at the serializer's budget, and the next harvest brings the rest.
    """
    last_pass = (
        f"{last_pass_at.astimezone(_dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
        if last_pass_at is not None
        else "never (first pass)"
    )
    files_block = _changed_files_block(
        changed_files, own_writes, instruction_diffs, diary_dir
    )
    facts_block = _facts_block(new_facts, span_last_user_at, pronouns)
    convo_block, convo_note = (
        (conversation, f"\n{_tool_lines_note(pronouns)}")
        if conversation.strip()
        else ("  (no new conversation since last pass)", "\n")
    )
    if conversation_continues:
        convo_block += f"\n{_CONVERSATION_CONTINUES}"
    header = (
        "=== This pass ===\n"
        f"Now: {now_local}\n"
        f"Last pass: {last_pass}\n"
        f"{idle_line}\n"
        f"Your ask-ledger: {ledger_path} — read it before you ask anything so "
        "you don't re-ask.\n"
        "\nFiles of yours changed since last pass:\n"
        f"{files_block}\n"
        "\nStructured facts created since last pass:\n"
        f"{facts_block}\n"
        f"{_conflicts_block(conflicts, pronouns)}"
        f"{_twins_block(twins)}"
        f"{_episodes_block(episodes)}"
        f"{convo_note}"
        "Conversation since your last pass — consolidate it (see your protocol):\n"
        f"{convo_block}\n"
        f"\n{_MEMORY_HYGIENE_RULES}"
        f"\n{_SKILL_PROPOSAL_RULE}"
        "\n=== Your maintenance protocol (MAINTAIN.md) ===\n"
    )
    return header + protocol


def _stamped(result: dict[str, Any]) -> dict[str, Any]:
    """Stamp a maintenance record with the instant its outcome was settled.

    The returned dict is the endpoint's response body, which the cron appends
    verbatim to ``lucyd-maintain.log``; the record otherwise carries no time of
    its own, leaving every reader to reconstruct one from cron-grid position
    and append order. Stamped on the way out rather than at dispatch so a pass
    that runs for minutes is dated by when it finished, not when it began.
    """
    result["recorded_at"] = maintain_state.format_iso_utc(
        _dt.datetime.now(_dt.timezone.utc),
    )
    return result


async def handle_maintain(
    config: Config,
    pool: asyncpg.Pool,
    metering_db: MeteringDB | None,
    session_mgr: SessionManager,
    process_message: Callable[..., Awaitable[bool]],
    get_session_lock: Callable[[str], asyncio.Lock],
) -> dict[str, Any]:
    """Run mechanical maintenance, then dispatch the self-maintenance pass.

    Mechanical maintenance (fact conflicts, cache eviction, metering retention) runs on every
    call — it is cheap. The LLM pass harvests the conversation since the last
    pass into facts + an episode and tends accrued memory — reading MAINTAIN.md
    as a ``system:maintenance`` turn with tools, in its own session. What else a
    pass does is the protocol's business. It is expensive, and two gates gate it:

    - **idle** (``maintain_idle_minutes``) — never run while the user is
      mid-conversation: the pass harvests that conversation and rewrites the
      workspace files the next turn loads.
    - **substance** (``maintain_quiet_hours``) — when the fire finds nothing new
      to work on, run at most once per window instead of on every fire.

    The crontab sets the maximum cadence; these gates set the real one.
    """
    stats, conflicts = await _run_mechanical_maintenance(config, pool, metering_db)
    result: dict[str, Any] = {"maintenance": stats}

    if not config.maintain_enabled:
        result["outcome"] = "disabled"
        return _stamped(result)

    path = maintain_state.state_path(config.data_dir)
    state = maintain_state.load_state(path)
    now = _dt.datetime.now(_dt.timezone.utc)

    protocol = _read_maintain_protocol(config.workspace)
    if protocol is None:
        result["outcome"] = "skipped"
        result["reason"] = "MAINTAIN.md missing"
        return _stamped(result)

    # Diff against when the last pass *finished*, not when it started: a pass
    # writes facts, its ledger and vault notes during its own run, and diffing
    # from the start instant handed all of it back to the next fire as new
    # material — waking it through `new_facts` and `external_changes` alike.
    changed_files = maintain_state.changed_workspace_files(
        config.workspace,
        state.diff_since,
    )
    # The instruction files the agent holds but cannot diff: resolve each flagged
    # one against the copy the previous pass saw. A file touched without an
    # edit drops out of the list here, before the substance gate reads it; a
    # changed one carries its diff into the brief.
    instruction_texts = maintain_state.read_instruction_files(config.workspace)
    snapshots = maintain_state.snapshot_dir(config.data_dir)
    changed_files, instruction_diffs = maintain_state.diff_instruction_files(
        snapshots,
        instruction_texts,
        changed_files,
    )
    # Which of them the agent's own write/edit left as they are — its own,
    # whatever their name: USER.md it edited in conversation, a note it
    # dropped in input/.
    own_writes = maintain_state.own_writes(
        config.workspace,
        maintain_state.self_writes_path(config.data_dir),
        changed_files,
    )
    new_facts = await maintain_state.facts_created_since(pool, state.diff_since)
    # include_synthetic=True: the 30-min gate below was assessed (and found
    # harmless) against the framework's own rows counting as user activity;
    # excluding them here would change when passes dispatch, which is its own
    # queue item. The brief's rendered idle line uses the honest measure.
    idle_minutes = await maintain_state.idle_minutes_since_user(
        pool,
        f"user:{config.user_name}",
        include_synthetic=True,
    )

    # Idle gate: never run the LLM pass while the user is mid-conversation. The
    # pass only fires once the user has been quiet for `maintain_idle_minutes`,
    # because it harvests that very conversation — grading a thread still in
    # motion — and rewrites the workspace files `[agent.context]` loads into the
    # next turn. (idle None = no user messages yet → nothing in motion, so the
    # pass still runs to tend memory.) Mechanical maintenance already ran above;
    # harvest isn't lost — the watermark only advances on a real pass, and
    # pre-compaction/close harvest still consolidates between passes.
    if idle_minutes is not None and idle_minutes < config.maintain_idle_minutes:
        log.info(
            "[maintain] LLM pass skipped — user active (idle=%.1f min < %d).",
            idle_minutes,
            config.maintain_idle_minutes,
        )
        result["outcome"] = "skipped_user_active"
        result["idle_minutes"] = round(idle_minutes, 1)
        return _stamped(result)

    # Harvest source: the user conversation not yet consolidated. Consolidation
    # is the agent's job now — it reads this and records durable facts
    # (memory_write) + one episode in its voice (record_episode), rather than a
    # neutral extractor guessing entities. Shares the consolidation watermark
    # with the pre-compaction/close harvest, so a message is never consolidated
    # twice or missed: the lock below serializes the two harvesters, and
    # advance_consolidation_after_compaction re-points the watermark at the
    # rewritten list so the verbatim tail compaction keeps is not re-presented
    # here as though it were new.
    # Read the harvest range, dispatch the pass, and advance the watermark all
    # under the maintenance lock — same serialization as the pre-compaction
    # harvest (harvest_conversation), so the two can't double-harvest the same
    # span or regress each other's watermark. The watermark advances to where
    # the brief's conversation stops (set only when there was content): past a
    # concurrent user append it would skip, and past the serializer's budget it
    # would mark rows harvested that no pass was shown. One pass carries one
    # budget's worth; the rest waits for the next harvest — the next pass, or
    # the compaction/close harvest, which slices.
    user_key = f"user:{config.user_name}"
    tid = str(uuid.uuid4())
    async with get_session_lock(_MAINTAIN_SESSION_KEY):
        conversation = ""
        conversation_continues = False
        span_has_user = False
        span_last_user_at: _dt.datetime | None = None
        narrated: _dt.date | None = None
        advance_to: tuple[str, int, int] | None = None
        if user_key in await session_mgr.list_contacts():
            user_session = await session_mgr.get_or_create(user_key)
            start_idx, end_idx = await consolidation.get_unprocessed_range(
                user_session.id,
                user_session.messages,
                user_session.compaction_count,
                pool,
            )
            if end_idx > start_idx:
                conversation, carried_end = consolidation.serialize_messages(
                    user_session.messages,
                    start_idx,
                    end_idx,
                    max_tokens=_conversation_budget(config),
                    workspace=config.workspace,
                )
                conversation_continues = carried_end < end_idx
                if conversation_continues:
                    log.info(
                        "[maintain] Unconsolidated span of %d messages exceeds "
                        "the brief's budget — this pass carries messages %d-%d, "
                        "the rest waits for the next harvest",
                        end_idx - start_idx,
                        start_idx,
                        carried_end,
                    )
                # The whole span: is anything of the user's still unharvested.
                span_has_user = consolidation.span_has_user_message(
                    user_session.messages,
                    start_idx,
                    end_idx,
                )
                # The carried rows: the user's "last message below" in the brief.
                span_last_user_at = consolidation.span_last_user_at(
                    user_session.messages,
                    start_idx,
                    carried_end,
                )
                # The day an episode of this pass narrates: where its rows begin.
                narrated = consolidation.span_start_date(
                    user_session.messages,
                    start_idx,
                    carried_end,
                    _dt.datetime.now(_dt.timezone.utc).date(),
                )
                advance_to = (
                    user_session.id,
                    user_session.compaction_count,
                    carried_end,
                )

        # The near-twin walk's next step: past the idle gate (it costs seconds
        # of database time), under the lock so two calls can't show the same
        # step, and before the substance gate, which counts its groups as
        # material. A step that found no group showed the agent nothing, so its
        # place is kept at once — a stretch of facts without twins can't hold
        # the walk. A step with groups is kept only when the pass that shows
        # them completes.
        walk_path = maintain_state.twin_walk_path(config.data_dir)
        twins, walk_resume = await _next_fact_twins(config, pool, walk_path)
        if not twins and walk_resume is not None:
            maintain_state.save_twin_walk(walk_path, walk_resume)

        # Substance gate: a fire with nothing new to work on still costs a full
        # reasoning pass, and on a quiet stretch that is every fire. Rate-limit
        # the empty ones to one per `maintain_quiet_hours` rather than dropping
        # them — a pure cost gate: what an empty pass is for is the agent's
        # MAINTAIN.md's business, and the window only bounds how long a quiet
        # stretch waits for one. Anything real — unharvested conversation, new
        # facts stored outside its maintenance session, fact conflicts,
        # near-twin groups the walk found, or a workspace edit the agent did
        # not write itself (notably a note the user dropped into the vault
        # over the NFS/SMB share) — bypasses the gate and dispatches
        # immediately.
        #
        # Evaluated inside the lock, on the same `conversation` the brief would
        # carry, so a turn arriving mid-check can't be skipped. Returning here
        # leaves both the consolidation watermark and `last_pass_at` untouched,
        # so nothing is consumed by a fire that didn't run.
        #
        # The span counts as conversation only if the user actually wrote in
        # it. serialize_messages keeps agent rows on purpose (a tts reply's
        # spoken script), so a span holding nothing but the agent's own
        # scheduled output is non-empty text — and dispatching on it buys a
        # pass that harvests the agent's own message back and concludes nothing
        # happened. Skipping leaves the span unconsolidated (watermark
        # untouched, above), deliberately: if a reply arrives later the next
        # pass harvests the outbound and the reply together, and until then the
        # quiet-allowance pass still carries the span as context and consumes
        # it on dispatch. The agent's outbound is context, not a reason to run.
        # Not `externally_changed`: `[maintain] derived_paths` name output
        # another process derives from material the agent already has (a notes
        # keeper rewriting the vault on a schedule), which this pass cannot
        # work on (maintain_state.substantive_changes). Anything beside those
        # paths still dispatches immediately.
        external_changes = maintain_state.substantive_changes(
            changed_files,
            own_writes,
            diary_dir=config.diary_dir,
            derived_paths=config.maintain_derived_paths,
        )
        # Facts the maintenance session stored since the last pass finished are
        # a harvest's (a pass's own land before its finish): the harvest
        # before a compaction stored them from the conversation it was shown
        # and put each past its neighbours, so they are no work for a pass.
        # The brief still lists every new fact when the pass runs.
        facts_from_elsewhere = [
            f for f in new_facts if f["stored_by"] != _MAINTAIN_SESSION_KEY
        ]
        substantive = bool(
            (conversation and span_has_user)
            or facts_from_elsewhere
            or conflicts
            or twins
            or external_changes
        )
        since_last = maintain_state.hours_since(state.last_pass_at, now)
        if (
            not substantive
            and config.maintain_quiet_hours > 0
            and since_last is not None
            and since_last < config.maintain_quiet_hours
        ):
            log.info(
                "[maintain] LLM pass skipped — nothing new (%.1fh since last pass "
                "< %dh quiet window).",
                since_last,
                config.maintain_quiet_hours,
            )
            result["outcome"] = "skipped_nothing_new"
            # What the gate looked at, recorded on the skip as it is on the
            # `ran` path. Without it a skip record says only "nothing new",
            # which reads the same whether the gate was right or whether it
            # dropped a file of the user's: the list is the only evidence
            # separating "the keeper rewrote its own output" from "the user's
            # `input/` drop was ignored". `substantive_changes` narrows this list to decide
            # dispatch; the record keeps it whole, so the narrowing stays
            # auditable from the log alone.
            result["changed_files"] = changed_files
            result["hours_since_last_pass"] = round(since_last, 1)
            return _stamped(result)

        # Which clause of the gate above let this pass through. The gate skips
        # only when every clause holds, so the first one that fails is why the
        # pass ran. Recorded because "there was real work" and "nothing new but
        # the quiet window elapsed" otherwise produce identical `ran` records,
        # and telling them apart cost a code read plus a metering join on every
        # fire that graded the pass.
        if substantive:
            result["trigger"] = "substance"
        elif config.maintain_quiet_hours <= 0:
            result["trigger"] = "gate_disabled"
        elif since_last is None:
            result["trigger"] = "no_prior_pass"
        else:
            result["trigger"] = "quiet_allowance"

        # The brief's "last messaged" line is a factual claim about the user,
        # rendered into the LLM prompt with no threshold to hide inside — so it
        # uses the honest measure: framework-authored rows excluded (the gate's
        # inclusive measure could never report more than ~20 h of silence), and
        # merged with the receipt-time watermark, because compaction deletes
        # the user's real rows and the surviving-row MAX then overstates silence
        # without bound.
        real_idle_minutes = await maintain_state.displayed_idle_minutes(
            pool,
            user_key,
            maintain_state.user_watermark_path(config.data_dir),
        )
        # Only a span about to be harvested can be double-recorded, so the
        # episodes-on-record block rides the brief only when there is one.
        episodes: list[asyncpg.Record] = []
        if conversation and advance_to is not None:
            episodes = await _episodes_on_record(
                user_session.messages,
                start_idx,
                end_idx,
                pool,
            )
        brief = _build_maintain_brief(
            protocol=protocol,
            now_local=_dt.datetime.now(config.user_tz).strftime(USER_CLOCK_FMT),
            last_pass_at=state.last_pass_at,
            changed_files=changed_files,
            own_writes=own_writes,
            diary_dir=config.diary_dir,
            instruction_diffs=instruction_diffs,
            new_facts=new_facts,
            span_last_user_at=span_last_user_at,
            conflicts=conflicts,
            twins=twins,
            episodes=episodes,
            conversation=conversation,
            conversation_continues=conversation_continues,
            idle_line=_format_idle(real_idle_minutes, config.user_name),
            ledger_path=config.workspace / _LEDGER_RELPATH,
            pronouns=config.user_pronouns,
        )

        log.info(
            "[%s] Maintenance pass dispatching (changed=%d, new_facts=%d, twins=%d, "
            "convo=%d chars)",
            tid[:8],
            len(changed_files),
            len(new_facts),
            len(twins),
            len(conversation),
        )
        with narrating(narrated):
            completed = await process_message(
                text=brief,
                sender="maintenance",
                talker="system",
                reply_to="silent",
                session_key=_MAINTAIN_SESSION_KEY,
                trace_id=tid,
                role=_MAINTAIN_ROLE,
            )
        if not completed:
            # A pass whose turn failed did none of its work, so it consumes
            # nothing: watermark, marker, instruction snapshots and the twin
            # walk stay where they were, and the next fire re-presents the
            # same span, changes and groups. The pipeline has logged the cause.
            log.error(
                "[%s] Maintenance pass did not complete — marker and "
                "consolidation watermark unchanged; the next fire retries",
                tid[:8],
            )
            result["outcome"] = "failed"
            return _stamped(result)

        # Harvested span is consolidated — advance the watermark so the next pass
        # (or a pre-compaction/close harvest) won't re-present it.
        if advance_to is not None:
            await consolidation.update_consolidation_state(*advance_to, pool)
        # The groups it showed are settled — the walk moves past them.
        if twins and walk_resume is not None:
            maintain_state.save_twin_walk(walk_path, walk_resume)

    # Advance the marker only after a real pass completed. `now` (pass start)
    # stays the cadence marker so a long pass can't shift the `quiet_hours`
    # window off the cron slot; the completion instant is the diff cutoff.
    maintain_state.save_last_pass(
        path,
        started=now,
        completed=_dt.datetime.now(_dt.timezone.utc),
    )
    maintain_state.save_instruction_snapshots(snapshots, instruction_texts)
    result["outcome"] = "ran"
    result["changed_files"] = changed_files
    result["instruction_diffs"] = sorted(instruction_diffs)
    result["new_facts"] = len(new_facts)
    result["fact_twins"] = len(twins)
    result["harvested_chars"] = len(conversation)
    return _stamped(result)


def _read_maintain_protocol(workspace: Path) -> str | None:
    """Read MAINTAIN.md from the workspace. ``None`` if absent → skip the pass."""
    protocol_path = workspace / "MAINTAIN.md"
    try:
        return protocol_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        log.warning(
            "maintain: MAINTAIN.md missing at %s — skipping LLM pass", protocol_path
        )
        return None
    except OSError as e:
        log.warning("maintain: failed to read MAINTAIN.md (%s): %s", protocol_path, e)
        return None


# ─── Compaction ──────────────────────────────────────────────────


async def handle_compact(
    config: Config,
    session_mgr: SessionManager,
    process_message: Callable[..., Awaitable[bool]],
    get_session_lock: Callable[[str], asyncio.Lock],
    compact_only: Callable[[Session, str, str], Awaitable[None]],
) -> dict[str, Any]:
    """Prune the diary index, write the nightly diary, then force-compact the user session.

    Targets the single ``user:<config.user.name>`` session only — non-user
    sessions don't accumulate enough history to need nightly compaction,
    and in-flight pressure is handled by per-message compaction.

    The turn runs whether or not a session is already open. Only the
    compaction half needs one with history in it; what ``diary_prompt``
    asks for is owed every night, and a manual reset, or a weekly reset
    (``handle_session_reset``) with nothing to carry, leaves no open session
    behind. A session opened here is closed again afterwards, so a closed
    session stays closed until the user's next message.

    A deployment that configured no ``[behavior.compaction] diary_prompt``
    asks for no diary, and an empty prompt reaches the model as the
    ``[timestamp]`` the pipeline prefixes and nothing else — a paid turn
    carrying no instruction. There is then no turn to run and the compaction
    runs on its own (``MessagePipeline.compact_only``); the night's owed work
    is done, so the pass completes.

    With ``[behavior.compaction] diary_index_days`` set, the index entries
    that old go before the turn runs (``diary_index.prune``): date
    arithmetic and a block delete are the framework's, and the model left
    the step undone on two nights out of thirty after reading a 20k-token
    file. The turn then reads a file with nothing left to delete.
    """
    user_key = f"user:{config.user_name}"
    session_preexisted = await session_mgr.has_session(user_key)

    session = await session_mgr.get_or_create(user_key)
    tid = str(uuid.uuid4())
    # Whether tonight owes a compaction, read before the turn appends to the
    # list: the forced path skips one with nothing appended since the last
    # summary, and compact_session one too short to fold. Owed and not done
    # (the count did not move) is a failed night whatever the turn returned.
    owed = len(
        session.messages
    ) >= COMPACTION_MIN_MESSAGES and not nothing_appended_since_compaction(
        session.messages
    )
    compactions_before = session.compaction_count

    deleted: list[str] = []
    if config.diary_index_days > 0:
        cutoff = _dt.datetime.now(config.user_tz).date() - _dt.timedelta(
            days=config.diary_index_days
        )
        async with get_session_lock(user_key):
            deleted = diary_index.prune(config.workspace / diary_index.RELPATH, cutoff)
        tags = [
            entry[: entry.index("]") + 1] for entry in deleted
        ]  # the log names no entry text
        log.info(
            "[%s] Diary index: deleted %d entr%s dated %s or earlier from %s%s",
            tid[:8],
            len(deleted),
            "y" if len(deleted) == 1 else "ies",
            cutoff.isoformat(),
            diary_index.RELPATH,
            f" ({', '.join(tags)})" if tags else "",
        )

    if config.diary_prompt:
        today = _dt.datetime.now(config.user_tz).date().isoformat()
        diary_text = config.diary_prompt.replace("{date}", today)
        if deleted:
            diary_text += _AGED_OUT_NOTE.format(
                heading=diary_index.HEADING.lstrip("# "),
                days=config.diary_index_days,
                file=diary_index.RELPATH,
                entries="\n".join(deleted),
            )

        log.info(
            "[%s] Forced compact: diary + compaction for user session %s (%s)",
            tid[:8],
            session.id,
            "already open" if session_preexisted else "opened for the diary turn",
        )

        async with get_session_lock(user_key):
            completed = await process_message(
                text=diary_text,
                sender=config.user_name,
                talker="user",
                trace_id=tid,
                force_compact=True,
                reply_to="silent",
                session_key=user_key,
                call_type=_DAILY_MAINTENANCE_CALL_TYPE,
                role=_DIARY_ROLE,
            )
    else:
        log.info(
            "[%s] Forced compact: [behavior.compaction] diary_prompt is empty — "
            "compaction only, no diary turn, for user session %s (%s)",
            tid[:8],
            session.id,
            "already open" if session_preexisted else "opened for the compaction",
        )

        async with get_session_lock(user_key):
            await compact_only(session, tid, _DAILY_MAINTENANCE_CALL_TYPE)
        # No diary turn to fail: whether the compaction happened is read below.
        completed = True

    if not session_preexisted:
        async with get_session_lock(user_key):
            await session_mgr.close_session(user_key)

    # "failed" = the diary turn's model call failed: none of what the diary
    # prompt asks for, no compaction tonight (the cron's log carries this line).
    # "compaction_failed" = the diary turn ran, but the compaction it owed did
    # not rewrite the history: the summarizer raised, refused or came back cut
    # or empty, or the harvest before it did not complete.
    if not completed:
        status = "failed"
    elif owed and session.compaction_count == compactions_before:
        status = "compaction_failed"
        log.error(
            "[%s] Forced compact: the compaction owed tonight did not happen "
            "(session %s, %d messages) — reported compaction_failed",
            tid[:8],
            session.id,
            len(session.messages),
        )
    else:
        status = "completed"
    return {"status": status, "session": session.id}


# What the diary turn is told about the index entries the prune took before it
# (diary_index.prune): the agent's own lines, which it never saw go, and one
# can hold a rule the agent still keeps. It names no section of the agent's
# file and writes nothing into it: what to keep, and where, is the agent's.
_AGED_OUT_NOTE = (
    "\n\n[system: These {heading} entries passed {days} days and left {file} before this "
    "turn, as the framework does every night:\n{entries}\nIf one of them states a rule or a "
    "lesson you still hold, keep it in {file} in your own words; otherwise let it go.]"
)


async def handle_session_reset(
    config: Config,
    session_mgr: SessionManager,
    pool: asyncpg.Pool,
    get_session_lock: Callable[[str], asyncio.Lock],
) -> dict[str, Any]:
    """Reset the user session on the weekly schedule (Monday-morning cron).

    Closes the single ``user:<config.user.name>`` session, shedding a week of
    accumulated compaction drift (its summary), and opens the next one on the
    closed session's last rows (``SessionManager.roll_over``), so the week
    starts on the user's and the agent's own last words rather than on nothing.
    Gated to fire only once the day's diary maintenance has captured continuity,
    never mid-conversation, and never twice for the same week.
    """
    if not config.session_auto_reset_enabled:
        return {"outcome": "disabled"}

    user_key = f"user:{config.user_name}"
    row = await pool.fetchrow(
        "SELECT id, created_at FROM sessions.sessions "
        "WHERE contact = $1 AND closed_at IS NULL",
        user_key,
    )
    if row is None:
        return {"outcome": "no_session"}

    # Continuity first: only reset after today's diary maintenance has written
    # its entry, so the week's context is preserved before the slate is wiped.
    now = _dt.datetime.now(config.user_tz)
    if not (config.workspace / config.diary_dir / f"{now.date()}.md").is_file():
        return {"outcome": "waiting_for_diary"}

    # Idempotent across the morning retries: a session already opened this week
    # (Monday 00:00 on the user's clock onward) is left untouched.
    week_start = (now - _dt.timedelta(days=now.weekday())).replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )
    if row["created_at"] >= week_start:
        return {"outcome": "already_reset_this_week"}

    # Never cut a live conversation. include_synthetic=True keeps the assessed
    # semantics — see the note on the /maintain idle gate.
    idle = await maintain_state.idle_minutes_since_user(
        pool,
        user_key,
        include_synthetic=True,
    )
    if idle is None or idle < config.session_auto_reset_idle_minutes:
        return {"outcome": "user_active", "idle_minutes": round(idle or 0.0, 1)}

    async with get_session_lock(user_key):
        successor = await session_mgr.roll_over(user_key)
    opened = successor.id if successor is not None else None
    carried = len(successor.messages) if successor is not None else 0
    log.info(
        "Weekly session reset: closed %s (%s, idle %.0fm), opened %s on its last %d rows",
        user_key,
        row["id"],
        idle,
        opened or "none",
        carried,
    )
    return {
        "outcome": "reset",
        "closed_session": row["id"],
        "opened_session": opened,
        "carried_rows": carried,
    }
