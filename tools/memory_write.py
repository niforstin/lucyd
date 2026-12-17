"""Structured memory tools — memory_write, memory_forget, record_episode.

Agent-facing tools for direct fact management and episode recording.
Delegates to the same PostgreSQL knowledge schema used by consolidation and recall.
Offered on every turn but an operator's (``config.KEEPING_TALKERS``).
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timezone
from typing import (
    TYPE_CHECKING,
    Any,
)  # Any justified: episode payload is JSON-shaped (lists of strings)

import asyncpg

import metrics

from . import (
    ToolSpec,
    dispatching_context,
    dispatching_session,
    refuse_correction_scene,
)

from config import KEEPING_TALKERS
from consolidation import store_episode, upsert_fact
from memory import (
    _normalize_entity as _normalize,
    fact_embedding_text,
    facts_shown,
    listed_fact,
    resolve_entity,
    similar_facts,
)

if TYPE_CHECKING:
    from config import Config
    from memory import MemoryInterface

log = logging.getLogger(__name__)

_pool: asyncpg.Pool | None = None
# The embedder: a written fact is embedded so the write can name the live
# facts nearest it in meaning. None (or one without an endpoint) stores the
# fact unembedded — the index run embeds it later — and names no neighbours.
_memory: MemoryInterface | None = None
# The configured user's canonical entity key (normalized config.user.name).
# References to it are pinned to this key, never routed through the alias
# table — a stray yourname <-> yourname_fullname cycle must not be able to
# redirect a memory_write/forget on the user away from their own facts (a
# forget naming the user's entity verbatim would otherwise miss). Empty when no config is wired (standalone/test default).
_user_entity: str = ""
# The configured user's contact session key — provenance label for episodes
# recorded during the maintenance harvest (episodes.session_id is TEXT, no FK).
_user_session: str = ""


def configure(
    pool: asyncpg.Pool | None = None,
    config: Config | None = None,
    memory: MemoryInterface | None = None,
    **_: object,
) -> None:
    global _pool, _memory, _user_entity, _user_session
    _pool = pool
    _memory = memory
    _user_entity = _normalize(config.user_name) if config is not None else ""
    _user_session = f"user:{config.user_name}" if config is not None else ""


async def _resolve_entity(entity: str) -> str:
    """Resolve entity through alias table, falling back to normalization.

    The configured user entity is pinned: a reference that normalizes to it
    resolves to itself without consulting the alias table, so a cyclic alias
    edge can never redirect the user's own facts to a parallel key.
    """
    normalized = _normalize(entity)
    if _user_entity and normalized == _user_entity:
        return _user_entity
    if _pool is None:
        return normalized
    return await resolve_entity(entity, _pool)


async def _resolve_redirect(entity: str) -> tuple[str, str]:
    """Resolve an entity, plus a result clause naming the key that was asked.

    An alias hop the result doesn't mention reads as an answer about the
    wrong entity: asked to forget acme.launch_date and told "No current fact
    found for product.launch_date", the agent would record the fact as
    unreachable when it had been silently redirected. The clause is empty
    when resolution changed nothing beyond normalization.
    """
    requested = _normalize(entity)
    resolved = await _resolve_entity(entity)
    if resolved == requested:
        return resolved, ""
    return resolved, f" (asked: {requested})"


# How many live facts a write names as its nearest neighbours, and how close
# (cosine) one must be. On a typical store a write's nearest older fact sits
# around 0.76 and its 8th around 0.64 — a store keeps one fact under many
# attribute names — so at 0.65 a write names a few neighbours on average and
# sometimes none, while a fact that replaces an older one (a new price list)
# finds the facts stating the old one well above the bar.
_NEIGHBOURS_SHOWN = 8
_NEIGHBOUR_MIN_SIMILARITY = 0.65
# Where one claim of a written value ends: a sentence stop, whitespace, then
# a capital or a digit, so "e.g. one founder" stays whole. A stray split
# ("Art. 6") costs one more search, nothing else.
_CLAIM_END_RE = re.compile(r"(?<=[.!?])\s+(?=[\"„“(\[]?[A-ZÄÖÜ0-9])")


def _claims(value: str) -> list[str]:
    """The sentences of *value*, each once, in order."""
    return list(
        dict.fromkeys(
            claim
            for claim in (part.strip() for part in _CLAIM_END_RE.split(value))
            if claim
        )
    )


async def _neighbours(
    memory: MemoryInterface,
    pool: asyncpg.Pool,
    entity: str,
    attribute: str,
    value: str,
    embedding: list[float],
) -> list[asyncpg.Record]:
    """The live facts nearest a written fact: to its whole value and to each claim.

    A paragraph's embedding sits nearer other paragraphs than the short fact
    one of its sentences replaces. A written value often runs several
    sentences, and its lists then name few of the short facts that make up
    most of a store; a stored short fact that restates one sentence of a
    longer one can sit under the bar to the longer one's whole value, the
    more often the more sentences it has. So each sentence is embedded as the fact is (its recall line) and
    searched too; a sentence whose embedding fails adds nothing.
    """
    claims = _claims(value)
    claim_embeddings = (
        await asyncio.gather(
            *(
                memory.embed(fact_embedding_text(entity, attribute, claim))
                for claim in claims
            )
        )
        if len(claims) > 1
        else []
    )
    nearest: dict[int, asyncpg.Record] = {}
    for vector in [embedding, *(e for e in claim_embeddings if e)]:
        for row in await similar_facts(
            vector,
            memory.model,
            pool,
            limit=_NEIGHBOURS_SHOWN,
            min_similarity=_NEIGHBOUR_MIN_SIMILARITY,
            exclude=(entity, attribute),
        ):
            if (
                row["id"] not in nearest
                or row["similarity"] > nearest[row["id"]]["similarity"]
            ):
                nearest[row["id"]] = row
    return sorted(nearest.values(), key=lambda r: (-r["similarity"], r["id"]))[
        :_NEIGHBOURS_SHOWN
    ]


def _neighbours_note(neighbours: list[asyncpg.Record]) -> str:
    """The write result's list of nearby live facts, with how to retire one.

    A neighbour the context of the call already shows whole is named by its
    name and stamp (``memory.listed_fact``): a pass's writes list the same
    nearby facts again and again.
    """
    if not neighbours:
        return ""
    shown = facts_shown(dispatching_context())
    lines = "\n".join(listed_fact(n, shown) for n in neighbours)
    return (
        "\nLive facts closest to it — any this one makes untrue or out of date, "
        "retire now with memory_forget(ids=[…]); leave the ones still true:\n"
        f"{lines}"
    )


def _rows_tag(live_id: int, retired: list[int]) -> str:
    """The ``[#id; retired #…]`` a write result opens with: the row it left live, the rows it took out.

    The pass's close reads it (``pipeline._neighbours_left_live``): a neighbour list naming one of
    these is not a fact left standing, and an update's old id needs no memory_forget.
    """
    gone = f"; retired {', '.join(f'#{i}' for i in retired)}" if retired else ""
    return f"[#{live_id}{gone}]"


async def handle_memory_write(
    entity: str, attribute: str, value: str, confidence: float = 1.0
) -> str:
    """Store a fact in structured memory."""
    if _pool is None:
        return "Error: Structured memory not configured in this deployment. Use memory_search for vector lookup instead."

    if not 0.0 < confidence <= 1.0:
        return (
            f"Error: confidence must be above 0 and at most 1, got {confidence}. "
            "Omit it for facts stated to you; grade your own inferences 0.6-0.9."
        )

    refused = refuse_correction_scene(value, "Fact not stored")
    if refused:
        return refused

    entity, redirect = await _resolve_redirect(entity)
    attribute = _normalize(attribute)

    # Capture the live value(s) for reporting before the upsert. More than
    # one live row is the duplicate state the maintenance brief flags; the
    # upsert folds them into one and the result names what went.
    old_rows = await _pool.fetch(
        "SELECT id, value FROM knowledge.facts "
        "WHERE entity = $1 AND attribute = $2 AND invalidated_at IS NULL "
        "ORDER BY created_at, id",
        entity,
        attribute,
    )
    old_values = [r["value"] for r in old_rows]

    embedding: list[float] = []
    if _memory is not None and _memory.vector_enabled:
        embedding = await _memory.embed(fact_embedding_text(entity, attribute, value))
    result = await upsert_fact(
        entity,
        attribute,
        value,
        _pool,
        confidence=confidence,
        source_session=dispatching_session(),
        embedding=embedding,
        embedding_model=_memory.model if _memory is not None else "",
    )

    # upsert_fact leaves exactly one live row for the pair: the one this write is.
    live_id: int = await _pool.fetchval(
        "SELECT id FROM knowledge.facts "
        "WHERE entity = $1 AND attribute = $2 AND invalidated_at IS NULL",
        entity,
        attribute,
    )
    tag = _rows_tag(live_id, [r["id"] for r in old_rows if r["id"] != live_id])
    # The result names the pair and never repeats the value: the call that
    # carried it is in the context already, and that repeat would be a sizeable
    # share of all result characters.
    if result == "regraded":
        return (
            f"Already known {tag}: {entity}.{attribute} "
            f"(confidence updated to {confidence:g}){redirect}"
        )
    if result == "unchanged":
        return f"Already known {tag}: {entity}.{attribute}{redirect}"
    if metrics.ENABLED:
        metrics.MEMORY_OPS_TOTAL.labels(operation="fact_written").inc()
    graded = f" (confidence {confidence:g})" if confidence != 1.0 else ""
    neighbours = (
        await _neighbours(
            _memory,
            _pool,
            entity,
            attribute,
            value,
            embedding,
        )
        if embedding and _memory is not None
        else []
    )
    if result == "updated":
        was = " | ".join(v for v in old_values if v != value)
        folded = (
            f" — {len(old_values)} live rows folded into this one"
            if len(old_values) > 1
            else ""
        )
        return (
            f"Updated {tag}: {entity}.{attribute} (was: {was})"
            f"{folded}{graded}{redirect}{_neighbours_note(neighbours)}"
        )
    return f"Stored {tag}: {entity}.{attribute}{graded}{redirect}{_neighbours_note(neighbours)}"


# A fact can name others by id ("a June rule, also in facts #812/#830").
# Up to nine digits: fact ids are int4 (serial), and a longer number would
# fail the lookup after the facts were already forgotten.
_CITED_FACT_RE = re.compile(r"#(\d{1,9})\b")


async def _cited_note(values: list[str]) -> str:
    """The live facts the forgotten *values* name by id, with how to retire one.

    Forgetting an open question once the user settles it can leave the facts
    it named by id live: the facts carrying the old answer may sit under
    ``_NEIGHBOUR_MIN_SIMILARITY`` to the new one, so no write's list reaches
    them. A fact forgotten in the same call is no
    longer live, so it is never named.
    """
    assert _pool is not None  # checked by the caller
    cited = [int(i) for value in values for i in _CITED_FACT_RE.findall(value)]
    if not cited:
        return ""
    rows = await _pool.fetch(
        "SELECT id, entity, attribute, value, confidence, created_at "
        "FROM knowledge.facts "
        "WHERE id = ANY($1::int[]) AND invalidated_at IS NULL ORDER BY id",
        cited,
    )
    if not rows:
        return ""
    shown = facts_shown(dispatching_context())
    lines = "\n".join(listed_fact(r, shown) for r in rows)
    return (
        "\nLive facts it names by id — any the reason you forgot it also makes "
        "untrue or out of date, retire now with memory_forget(ids=[…]); leave "
        f"the ones still true:\n{lines}"
    )


async def _forget_ids(ids: list[int]) -> str:
    """Invalidate the live facts with these ids and name each one."""
    assert _pool is not None  # checked by the caller
    rows = await _pool.fetch(
        "UPDATE knowledge.facts SET invalidated_at = now() "
        "WHERE id = ANY($1::int[]) AND invalidated_at IS NULL "
        "RETURNING id, entity, attribute, value",
        ids,
    )
    forgotten = {r["id"]: r for r in rows}
    gone = {
        r["id"]
        for r in await _pool.fetch(
            "SELECT id FROM knowledge.facts "
            "WHERE id = ANY($1::int[]) AND invalidated_at IS NOT NULL",
            [i for i in ids if i not in forgotten],
        )
    }
    lines = []
    for fact_id in dict.fromkeys(ids):
        if fact_id in forgotten:
            r = forgotten[fact_id]
            lines.append(
                f"Forgotten: #{fact_id} {r['entity']}.{r['attribute']} = {r['value']}"
            )
        elif fact_id in gone:
            lines.append(f"Already forgotten: #{fact_id}")
        else:
            lines.append(f"No fact #{fact_id}")
    return "\n".join(lines) + await _cited_note([r["value"] for r in rows])


async def handle_memory_forget(
    entity: str = "",
    attribute: str = "",
    ids: list[int] | None = None,
) -> str:
    """Mark facts as no longer current — by id, or by entity and attribute."""
    if _pool is None:
        return "Error: Structured memory not configured in this deployment. Use memory_search for vector lookup instead."

    if ids:
        if entity or attribute:
            return "Error: give either ids, or entity and attribute — not both."
        return await _forget_ids(ids)
    if not (entity and attribute):
        return (
            "Error: name the facts to forget — ids=[…] (the #numbers memory_write "
            "and recall show), or an entity and an attribute."
        )

    entity, redirect = await _resolve_redirect(entity)
    attribute = _normalize(attribute)

    rows = await _pool.fetch(
        "UPDATE knowledge.facts SET invalidated_at = now() "
        "WHERE entity = $1 AND attribute = $2 AND invalidated_at IS NULL "
        "RETURNING value",
        entity,
        attribute,
    )

    if rows:
        cited = await _cited_note([r["value"] for r in rows])
        return f"Forgotten: {entity}.{attribute}{redirect}{cited}"

    # Zero rows is ambiguous: the fact may never have existed, or it may already
    # be invalidated. Reporting both as "not found" reads as a wrong key, and the
    # agent then records that it failed when it had in fact reached the goal state.
    invalidated: datetime | None = await _pool.fetchval(
        "SELECT invalidated_at FROM knowledge.facts "
        "WHERE entity = $1 AND attribute = $2 AND invalidated_at IS NOT NULL "
        "ORDER BY invalidated_at DESC LIMIT 1",
        entity,
        attribute,
    )
    if invalidated is not None:
        return (
            f"Already forgotten: {entity}.{attribute} "
            f"(invalidated {invalidated.date().isoformat()}){redirect}"
        )
    return f"No current fact found for {entity}.{attribute}{redirect}"


# The model sometimes closes `summary` with XML tool-call markup and writes the
# arguments that should follow it into the string, so they never arrive as
# kwargs: a record_episode call can store
# `...</summary>\n<parameter name="topics">[...]` as summary text with topics
# empty; no other tool is affected. Episodes are never rewritten, so both the
# markup and the lost tags are permanent — recover them at the boundary.
_SCAFFOLD_TAIL_RE = re.compile(r"</summary>\s*(?=<parameter name=)")
_SCAFFOLD_PARAM_RE = re.compile(
    r'<parameter name="(\w+)">(.*?)(?:</parameter>)?(?=<parameter name="|\Z)',
    re.DOTALL,
)


def _split_scaffolding(summary: str) -> tuple[str, dict[str, list[str]]]:
    """Split tool-call markup off a summary and decode the tags it swallowed.

    Returns the summary text and the string lists the markup carried; anything
    that isn't a list of strings is dropped rather than guessed at.
    """
    tail = _SCAFFOLD_TAIL_RE.search(summary)
    if tail is None:
        return summary, {}

    recovered: dict[str, list[str]] = {}
    for match in _SCAFFOLD_PARAM_RE.finditer(summary[tail.end() :]):
        try:
            value = json.loads(match.group(2))
        except json.JSONDecodeError:
            continue
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            recovered[match.group(1)] = [str(item) for item in value]
    return summary[: tail.start()].rstrip(), recovered


# The day the episodes a turn records narrate: the UTC day its harvested span
# began, set around a harvest turn (the maintenance pass, the pre-destructive
# harvest; ``operations``) by ``narrating``; unset on every other turn, which
# narrates today. record_episode calls run mostly in harvest turns, many of
# them after midnight UTC, where the write's own day is the morning after the
# conversation. A ContextVar like the
# dispatching values in ``tools``: the turn's tool calls run as tasks that
# copy its context, and a harvest nested in a user turn's compaction resets
# it when its turn returns.
_narrated_day: contextvars.ContextVar[date | None] = contextvars.ContextVar(
    "narrated_day",
    default=None,
)


@contextmanager
def narrating(day: date | None) -> Iterator[None]:
    """Date the episodes recorded inside the block *day* (UTC); ``None``: today."""
    token = _narrated_day.set(day)
    try:
        yield
    finally:
        _narrated_day.reset(token)


def narrated_day() -> date:
    """The day an episode recorded now narrates: the harvest's, else today (UTC)."""
    return _narrated_day.get() or datetime.now(timezone.utc).date()


async def handle_record_episode(
    summary: str,
    topics: list[str] | None = None,
    decisions: list[str] | None = None,
    emotional_tone: str = "",
) -> str:
    """Record an episode (a summary of recent conversation).

    Wraps store_episode so the maintenance harvest can capture conversational
    continuity — the summary and tone are what let a fresh session resume the
    thread and mood instead of starting cold.
    """
    if _pool is None:
        return "Error: Structured memory not configured in this deployment."

    summary, recovered = _split_scaffolding(summary)
    if recovered:
        log.warning(
            "record_episode: stripped tool-call markup from summary, recovered %s",
            sorted(recovered),
        )
        topics = topics or recovered.get("topics")
        decisions = decisions or recovered.get("decisions")

    refused = refuse_correction_scene(
        "\n".join([summary, *(decisions or [])]), "Episode not recorded"
    )
    if refused:
        return refused

    data: dict[str, Any] = {
        "episode": {
            "topics": topics or [],
            "decisions": decisions or [],
            "summary": summary,
            "emotional_tone": emotional_tone or "neutral",
        }
    }
    episode_id = await store_episode(
        data,
        _user_session or "maintain",
        _pool,
        day=narrated_day(),
    )
    if episode_id is None:
        return (
            "Episode not recorded — needs a summary plus at least one of "
            "topics, decisions, or a non-neutral tone."
        )
    return f"Episode #{episode_id} recorded."


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="memory_write",
        description=(
            "Store a fact in structured memory. Use for important information "
            "you want to recall reliably later. Facts are stored as "
            "entity-attribute-value triples. Facts stated to you directly are "
            "full confidence — omit confidence for those. Grade your own "
            "inferences and conclusions with confidence 0.6-0.9 by how solid "
            "they are; recall shows the grade beside the fact. "
            "A correction is stored as what it taught; a value that tells who "
            "caught what, or a verdict on yourself, is refused. The result "
            "names the live facts closest to the new one, so the ones it "
            "replaces can be retired."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "entity": {
                    "type": "string",
                    "description": "Who or what (lowercase, underscores for spaces). Normalized and alias-resolved automatically.",
                },
                "attribute": {
                    "type": "string",
                    "description": "What about them (lowercase, descriptive)",
                },
                "value": {
                    "type": "string",
                    "description": "The fact",
                },
                "confidence": {
                    "type": "number",
                    "description": "How solid this fact is, above 0 up to 1. Omit for facts stated to you (defaults to 1.0); grade your own inferences 0.6-0.9.",
                },
            },
            "required": ["entity", "attribute", "value"],
        },
        function=handle_memory_write,
        talkers=KEEPING_TALKERS,
    ),
    ToolSpec(
        name="memory_forget",
        description=(
            "Mark facts as no longer current — by their ids (the #numbers "
            "memory_write and recall show), or by entity and attribute. A "
            "forgotten fact is kept in history but no longer recalled."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Fact ids to retire, e.g. [6656, 7116].",
                },
                "entity": {
                    "type": "string",
                    "description": "Who or what (lowercase, underscores for spaces). Alias-resolved automatically. With attribute, instead of ids.",
                },
                "attribute": {
                    "type": "string",
                    "description": "What about them (lowercase, descriptive). With entity, instead of ids.",
                },
            },
        },
        function=handle_memory_forget,
        talkers=KEEPING_TALKERS,
    ),
    ToolSpec(
        name="record_episode",
        description=(
            "Record an episode: a short summary, in your own voice, of a stretch "
            "of recent conversation — so you carry its thread and mood into a "
            "fresh session instead of waking up cold. Include the emotional tone. "
            "A correction appears as what it taught; a summary that tells who "
            "caught what, or a verdict on yourself, is refused. "
            "Use this in your maintenance "
            "pass when consolidating what's happened since your last one."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "2-3 sentences in your voice: what happened and what it was about.",
                },
                "topics": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Short lowercase topic tags, for later keyword recall.",
                },
                "decisions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Any decisions reached.",
                },
                "emotional_tone": {
                    "type": "string",
                    "description": "One word or short phrase for the mood of the exchange.",
                },
            },
            "required": ["summary"],
        },
        function=handle_record_episode,
        talkers=KEEPING_TALKERS,
    ),
]
