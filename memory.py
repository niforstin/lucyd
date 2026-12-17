"""Memory interface — PostgreSQL tsvector + pgvector search + structured recall.

FTS-first, vector fallback. Keyword search handles ~80% of queries
without an API call. Vector is the fallback for semantic gaps.

Structured recall (v2): entity-attribute-value facts and episodes.
Budget-aware context injection via RecallBlock.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import time
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import asyncpg
import httpx

import metrics
from async_utils import run_blocking
from context import _estimate_tokens, truncate_to_tokens
from providers import Usage

if TYPE_CHECKING:
    from config import Config
    from conversion import CurrencyConverter
    from messages import Message
    from metering import MeteringDB

log = logging.getLogger(__name__)


class MemoryInterface:
    """PostgreSQL-backed long-term memory with tsvector FTS and pgvector search."""

    def __init__(
        self,
        pool: asyncpg.Pool,
        embedding_api_key: str = "",
        embedding_model: str = "",
        embedding_base_url: str = "",
        embedding_provider: str = "",
        *,
        embedding_timeout: int,
        embedding_cost_rates: list[float] | None = None,
        embedding_currency: str = "EUR",
        fts_min_results: int,
        workspace: Path | None = None,
        embedding_max_tokens: int = 0,
    ) -> None:
        self._pool = pool
        # Root that memory_get's workspace-relative paths resolve against. None
        # (tests, memory-less deployments) leaves only the indexed chunks.
        self.workspace = workspace
        self.api_key = embedding_api_key
        self.model = embedding_model
        self.base_url = embedding_base_url.rstrip("/")
        self.provider = embedding_provider
        self.embedding_timeout = embedding_timeout
        # The most tokens the model takes in one input; 0 = no limit
        # ([models.embeddings] max_context_tokens, Config.embedding_max_tokens).
        self.max_input_tokens = embedding_max_tokens
        self.cost_rates: list[float] = embedding_cost_rates or []
        self.currency: str = embedding_currency
        self.metering: MeteringDB | None = (
            None  # Set externally for embedding cost tracking
        )
        self.converter: CurrencyConverter | None = (
            None  # Set externally for FX conversion
        )
        self.fts_min_results = fts_min_results
        # base_url + model are what an embedding request needs; the key is
        # optional (a local server may want none). Announced once here rather
        # than per query: search() gates the vector leg on the same flag, so a
        # half-configured embedder is never reached from the per-turn path.
        self.vector_enabled = bool(self.base_url and self.model)
        if not self.vector_enabled:
            if self.base_url or self.model:
                log.error(
                    "Embeddings half-configured — [models.embeddings] %s is empty, "
                    "so memory search runs without its vector leg. Set both "
                    "base_url and model, or drop the section to turn vector "
                    "search off deliberately.",
                    "model" if self.base_url else "base_url",
                )
            else:
                log.info(
                    "No [models.embeddings] base_url/model — memory search is "
                    "FTS-only.",
                )

    async def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """Search memory: FTS first, vector fallback.

        ``top_k`` is the caller's: the explicit ``memory_search`` tool and
        per-turn recall want different depths, so there is no instance default.
        """
        _search_start = time.time()
        _search_type = "fts"

        try:
            fts_results = await self._fts_search(query, top_k)
            if len(fts_results) >= self.fts_min_results:
                return fts_results

            # Vector fallback
            if self.vector_enabled:
                _search_type = "combined"
                vector_results = await self._vector_search(query, top_k)
                seen = {r["id"] for r in fts_results}
                merged = list(fts_results)
                for vr in vector_results:
                    if vr["id"] not in seen:
                        merged.append(vr)
                return sorted(merged, key=lambda x: x.get("score", 0), reverse=True)[
                    :top_k
                ]

            return fts_results
        finally:
            if metrics.ENABLED:
                metrics.MEMORY_SEARCH_DURATION.labels(search_type=_search_type).observe(
                    time.time() - _search_start,
                )

    async def _fts_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """Full-text search via PostgreSQL tsvector.

        ts_rank returns a positive score (higher = more relevant).
        """
        if not query.strip():
            return []
        try:
            rows = await self._pool.fetch(
                """
                SELECT id, path, source, text,
                       ts_rank(search_vector, plainto_tsquery('english', $1)) AS score
                FROM search.chunks
                WHERE search_vector @@ plainto_tsquery('english', $1)
                ORDER BY score DESC
                LIMIT $2
                """,
                query,
                top_k,
            )
            return [dict(r) for r in rows]
        except (asyncpg.PostgresError, OSError, TimeoutError) as e:
            log.warning("FTS query failed: %s", e, exc_info=True)
            if metrics.ENABLED:
                metrics.ERRORS_TOTAL.labels(error_type="fts_search").inc()
            return []

    async def _vector_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """Embed query, search this model's stored embeddings via pgvector.

        The ``model`` predicate is load-bearing, not hygiene: ``search.chunks``
        keeps one unsized ``vector`` column for every embedder that ever ran,
        so after a model change the table holds two dimensionalities. Comparing
        across them makes pgvector fail the whole query with "different vector
        dimensions", which the handler below turns into zero hits; at an equal
        dimension there is no error and the other model's neighbours come back
        as if they meant something. Filtering to the current model leaves the
        not-yet-re-embedded files out of reach — smaller recall, correct recall
        — until the indexer re-embeds them (``tools.indexer.index_workspace``).
        """
        query_embedding = await self.embed(query)
        if not query_embedding:
            return []

        embedding_str = vector_literal(query_embedding)
        try:
            rows = await self._pool.fetch(
                """
                SELECT id, path, source, text,
                       1 - (embedding <=> $1::vector) AS score
                FROM search.chunks
                WHERE embedding IS NOT NULL AND model = $2
                ORDER BY embedding <=> $1::vector
                LIMIT $3
                """,
                embedding_str,
                self.model,
                top_k,
            )
            return [dict(r) for r in rows]
        except (asyncpg.PostgresError, OSError, TimeoutError) as e:
            log.warning("Vector search failed: %s", e, exc_info=True)
            if metrics.ENABLED:
                metrics.ERRORS_TOTAL.labels(error_type="vector_search").inc()
            return []

    async def embed(self, text: str) -> list[float]:
        """Get embedding via OpenAI-compatible API; ``[]`` when it can't.

        Empty on no embeddings endpoint or a failed call (logged here), so a
        caller degrades to whatever it does without a vector. A text over the
        model's input limit is embedded cut to it, and cached as cut: recall
        embeds the user's whole message, and one carrying a pasted document
        can exceed the model's limit, which answers 400 and would cost that
        turn recall by meaning.
        """
        if not self.vector_enabled:
            # search() gates the vector leg on the same flag, so only a direct
            # caller lands here; __init__ has already named the missing setting.
            log.warning(
                "Embedding requested with no embeddings endpoint configured "
                "(base_url=%r, model=%r)",
                self.base_url,
                self.model,
            )
            return []

        if self.max_input_tokens:
            text = truncate_to_tokens(text, self.max_input_tokens)
        cached = await self._get_cached_embedding(text)
        if cached:
            return cached

        url = f"{self.base_url}/embeddings"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            # A local embedding server authenticates nothing; sending it a
            # "Bearer " with no key is worse than sending no header.
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "input": text}

        t0 = time.time()
        try:

            def _request() -> dict[str, Any]:
                resp = httpx.post(
                    url, json=payload, headers=headers, timeout=self.embedding_timeout
                )
                resp.raise_for_status()
                return resp.json()  # type: ignore[no-any-return]  # httpx.Response.json() returns Any

            data: dict[str, Any] = await run_blocking(_request)
            embedding = data["data"][0]["embedding"]
            latency_ms = int((time.time() - t0) * 1000)

            usage_data = data.get("usage", {})
            usage = Usage(
                input_tokens=usage_data.get("prompt_tokens", 0),
            )
            metrics.record_api_call(
                self.model,
                self.provider,
                usage,
                latency_ms=latency_ms,
            )
            if self.metering:
                await self.metering.record(
                    session_id="embedding",
                    model=self.model,
                    provider=self.provider,
                    usage=usage,
                    cost_rates=self.cost_rates,
                    call_type="embedding",
                    latency_ms=latency_ms,
                    converter=self.converter,
                    currency=self.currency,
                )

            await self._cache_embedding(text, embedding)
            return list(embedding)
        except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError) as e:
            log.error("Embedding failed: %s", e, exc_info=True)
            if metrics.ENABLED:
                metrics.API_CALLS_TOTAL.labels(
                    model=self.model,
                    provider=self.provider,
                    status="error",
                ).inc()
                metrics.ERRORS_TOTAL.labels(error_type="embedding").inc()
            return []

    async def _get_cached_embedding(self, text: str) -> list[float]:
        """The cached embedding of *text*, ``[]`` on a miss; a hit marks its row used.

        Marked by ``updated_at``, the age ``run_maintenance`` evicts by, so a
        vector recall keeps reading stays cached.
        """
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        try:
            row = await self._pool.fetchrow(
                """UPDATE search.embedding_cache SET updated_at = now()
                   WHERE hash = $1 AND model = $2
                   RETURNING embedding::text""",
                text_hash,
                self.model,
            )
            if row:
                # pgvector returns text like '[0.1,0.2,...]'
                raw: str = row["embedding"]
                return [float(x) for x in raw.strip("[]").split(",")]
        except (asyncpg.PostgresError, OSError, TimeoutError, ValueError) as e:
            log.warning("Embedding cache lookup failed: %s", e, exc_info=True)
        return []

    async def _cache_embedding(self, text: str, embedding: list[float]) -> None:
        """Store embedding in PostgreSQL cache."""
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        embedding_str = vector_literal(embedding)
        try:
            await self._pool.execute(
                """INSERT INTO search.embedding_cache
                   (provider, model, provider_key,
                    hash, embedding, dims, updated_at)
                   VALUES ($1, $2, '', $3, $4::vector, $5, now())
                   ON CONFLICT (provider, model, provider_key, hash)
                   DO UPDATE SET embedding = EXCLUDED.embedding,
                                 dims = EXCLUDED.dims,
                                 updated_at = now()""",
                self.provider,
                self.model,
                text_hash,
                embedding_str,
                len(embedding),
            )
        except (asyncpg.PostgresError, OSError, TimeoutError) as e:
            log.warning("Failed to cache embedding: %s", e, exc_info=True)

    def _live_file(self, file_path: str) -> Path | None:
        """The on-disk file for a workspace-relative path, or None.

        None when no workspace is configured, the path resolves outside it
        (``..`` or a symlink out), or nothing is there — the chunk fallback
        handles those. An absolute path inside the workspace is accepted too.
        """
        if self.workspace is None:
            return None
        root = self.workspace.resolve()
        try:
            candidate = (root / file_path).resolve()
        except (OSError, RuntimeError):
            return None
        if not candidate.is_relative_to(root) or not candidate.is_file():
            return None
        return candidate

    async def get_file_snippet(
        self, file_path: str, start_line: int = 0, end_line: int = 50
    ) -> str:
        """Lines ``[start_line, end_line)`` (0-based) of a workspace file.

        Served from the file on disk whenever it exists inside the workspace;
        the indexed chunks are only the fallback for a file that is gone. The
        chunks are refreshed by the hourly indexer, so serving them for a
        file that is still on disk handed back the pre-edit text for up to an
        hour after every edit, so a turn could read its own MEMORY.md edits as
        "not applied" and spend extra turns proving the tool wrong. The disk is
        the truth for a path read; the index
        is for search.
        """
        live = self._live_file(file_path)
        if live is not None:
            try:
                lines = live.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                return f"Error: Cannot read binary file: {file_path}"
            except OSError as e:
                return f"Error: Cannot read {file_path}: {e}"
            start = max(start_line, 0)
            selected = lines[start:end_line]
            if not selected:
                return (
                    f"{file_path} has {len(lines)} lines; "
                    f"nothing in range {start_line}-{end_line}"
                )
            return "\n".join(selected)
        rows = await self._pool.fetch(
            """SELECT text, start_line, end_line FROM search.chunks
               WHERE path = $1 AND start_line < $2 AND end_line > $3
               ORDER BY start_line""",
            file_path,
            end_line,
            start_line,
        )
        if not rows:
            return f"No chunks found for {file_path} lines {start_line}-{end_line}"
        # Indexer chunks slide with overlap, so adjacent chunks share lines.
        # Concatenating their text verbatim would re-emit the overlap; stitch
        # by absolute line number (chunk line i maps to chunk.start_line + i)
        # so each line appears once.
        merged: list[str] = []
        next_line: int | None = None
        for row in rows:
            chunk_lines = row["text"].split("\n")
            skip = 0 if next_line is None else next_line - row["start_line"]
            if skip < len(chunk_lines):
                merged.extend(chunk_lines[max(skip, 0) :])
                next_line = row["start_line"] + len(chunk_lines)
        return "\n".join(merged)


# ─── Structured Recall (Memory v2) ──────────────────────────────

RECALL_PRIORITY_VECTOR = 35
RECALL_PRIORITY_EPISODES = 25
RECALL_PRIORITY_FACTS = 15
# A quoted memory_search's listing of the facts containing its text leads its
# result: below the vector chunks and episodes of the bare text it sits past the
# first few thousand characters a pass prints of each batched result, so a
# quoted query could reach the agent with no listing.
RECALL_PRIORITY_LISTING = 45
RECALL_FACT_FORMAT = "natural"
RECALL_SHOW_EMOTIONAL_TONE = True
RECALL_EPISODE_SECTION_HEADER = "Recent conversations"

# Vector matches pulled per automatic per-turn recall. Deliberately lighter than
# the explicit memory_search tool's default: per-turn recall fires on every user
# message and is budget-trimmed downstream, so it leans on a tight set rather
# than the full search depth.
_PER_TURN_VECTOR_TOP_K = 5


# Lowest similarity (cosine, query embedding vs fact embedding) at which a
# fact counts as relevant to a turn. Tuned for text-embedding-3-small: the
# best fact per user message typically sits around 0.44-0.58; below ~0.35 the
# hits are unrelated, while a fact on the very topic a message names can score
# just above it.
RECALL_FACT_MIN_SIMILARITY = 0.35


@dataclass
class RecallBlock:
    priority: int  # higher = keep longer
    section: str  # e.g. "[Known facts]"
    entries: list[str]  # formatted lines, best first; a budget cut keeps a prefix

    @property
    def text(self) -> str:
        return "\n".join(self.entries)


def _format_fact(
    f: asyncpg.Record | dict[str, str] | tuple[str, ...] | list[str],
    fmt: str = "natural",
    workspace: Path | None = None,
) -> str:
    """Format a fact from a Record, dict, tuple, or Row.

    Normalizes input to (entity, attribute, value) then formats. A row that
    carries ``id`` and ``created_at`` (every recall query selects both) ends
    in ``[#id, YYYY-MM-DD]``, plus ``confidence 0.8`` when it was graded
    below 1: the id is what ``memory_forget`` takes, the date is how two live
    facts that disagree say which one is newer, and the grade marks an
    inference of the agent's apart from something it was told. Given the agent's
    *workspace*, the stamp also says ``path gone`` when the fact names a path
    there that no longer exists (``names_a_gone_path``).
    """
    stamp = ""
    if isinstance(f, (tuple, list)):
        entity, attr, value = f[0], f[1], f[2]
    elif isinstance(f, dict) or hasattr(f, "keys"):
        # dict or asyncpg.Record (supports dict-like access)
        entity, attr, value = f["entity"], f["attribute"], f["value"]
        stamp = _stamp(f, workspace)
    else:
        raise TypeError(
            f"_format_fact: expected dict, Record, or tuple, got {type(f).__name__}"
        )
    return f"  {_fact_name(entity, attr, fmt)}: {value}{stamp}"


def _fact_name(entity: str, attribute: str, fmt: str) -> str:
    """A fact's name as its line shows it: ``entity.attribute`` compact, spaced natural."""
    if fmt == "compact":
        return f"{entity}.{attribute}"
    return f"{entity.replace('_', ' ')} — {attribute.replace('_', ' ')}"


def _stamp(f: asyncpg.Record | dict[str, str], workspace: Path | None = None) -> str:
    """`` [#id, YYYY-MM-DD]`` (plus the grade below 1, and ``path gone`` when *workspace*
    is given and the fact names a path there that is gone) of a row carrying id and
    created_at, else ""."""
    fact_id, created = f.get("id"), f.get("created_at")
    if fact_id is None or not isinstance(created, datetime):
        return ""
    confidence = f.get("confidence")
    graded = (
        f", confidence {confidence:.2g}"
        if isinstance(confidence, float) and confidence < 1.0
        else ""
    )
    gone = (
        f", {PATH_GONE}"
        if workspace is not None and names_a_gone_path(str(f["value"]), workspace)
        else ""
    )
    return f" [#{fact_id}, {created.date().isoformat()}{graded}{gone}]"


# What a fact's stamp says when the fact names a path in the agent's workspace
# that no longer exists. Without it recall shows such a fact as stored and the
# agent finds out only by trying the path, night after night, for a fact no
# turn that tried could retire.
PATH_GONE = "path gone"
# An absolute path as prose carries one: from a slash no word, dot or tilde
# precedes (not the path of a URL) to the first character a path in a sentence
# does not hold. A glob character ends it too: a pattern names no one file.
_PATH_IN_TEXT_RE = re.compile(r"(?<![\w.~:/-])/[^\s`'\"<>()\[\]{},;|*?]+")


def names_a_gone_path(value: str, workspace: Path) -> bool:
    """True when *value* names a path under *workspace* that is certainly gone.

    Only the workspace is judged: a path elsewhere may name another machine's
    filesystem (a user's network share is no path of the agent's, and a fact
    about it can be true). Gone means its first missing component is a whole directory level,
    or a last component that no entry of its parent starts with: prose cuts a
    path at its first space, and a vault name runs on past it ("Meeting Notes.md").
    """
    root = f"{str(workspace).rstrip('/')}/"
    for match in _PATH_IN_TEXT_RE.finditer(value):
        text = match.group().rstrip(".:!")
        if text.startswith(root) and _path_gone(Path(text)):
            return True
    return False


def _path_gone(path: Path) -> bool:
    """Whether *path* is certainly gone (``names_a_gone_path``); "cannot tell" is False."""
    if ".." in path.parts or path.exists():
        return False
    parent = Path(path.anchor)
    for depth, part in enumerate(path.parts[1:], start=2):
        if not (parent / part).exists():
            if depth < len(path.parts):
                return True  # a directory level is missing: no space can rescue it
            try:
                return not any(name.startswith(part) for name in os.listdir(parent))
            except OSError:
                return False
        parent = parent / part
    return False


# The tools whose results list facts in _format_fact's natural lines: the only
# lines that count as a fact shown whole. The agent's own text and a file or
# script output can carry a line of that shape whose value it changed.
# memory_search's vector chunks are its files too, and they rarely hold a
# whole-shaped line outside the [Known facts] block.
_FACT_LISTING_TOOLS = frozenset({"memory_write", "memory_forget", "memory_search"})
# A natural fact line ends in its stamp and starts "  <entity> — <attribute>: ".
# A fact's id never changes its value (consolidation.upsert_fact writes a new
# row; only the grade is set in place), so a whole line with the id shows it.
_WHOLE_STAMP_RE = re.compile(
    rf"\[#(\d+), \d{{4}}-\d{{2}}-\d{{2}}(?:, confidence [^\],\n]+)?(?:, {PATH_GONE})?\]$",
    re.M,
)
# What a listing writes after a fact's name and stamp in place of its value
# when the context shows it whole: text after the stamp, so this line never
# counts as the whole one (a compaction that drops the whole line leaves
# nothing that shows it, and the next listing writes it whole again).
SHOWN_ABOVE = "(shown in full above)"


def facts_shown(rows: Sequence[Message]) -> frozenset[int]:
    """The ids of the facts whose whole line a memory tool's result in *rows* holds.

    *rows* are what the model was sent with a tool call
    (``tools.dispatching_context``). In a long pass, a large share of the
    fact lines in tool results name a fact an earlier memory tool result of
    the pass already showed whole.
    """
    shown: set[int] = set()
    for row in rows:
        if row["role"] != "tool_result":
            continue
        for result in row["results"]:
            if result["tool_name"] not in _FACT_LISTING_TOOLS:
                continue
            text = result["content"]
            for match in _WHOLE_STAMP_RE.finditer(text):
                head = text[text.rfind("\n", 0, match.start()) + 1 : match.start()]
                if (
                    head.startswith("  ")
                    and head[2:3].strip()
                    and " — " in head
                    and ": " in head
                ):
                    shown.add(int(match.group(1)))
    return frozenset(shown)


def listed_fact(
    f: asyncpg.Record,
    shown: Collection[int],
    fmt: str = "natural",
    workspace: Path | None = None,
) -> str:
    """A fact listing's line for *f*: whole, or its name and stamp when *shown* holds its id.

    The stamp stays, so a reader of the ids a listing named
    (``pipeline._LISTED_FACT_RE``, the close's re-ask) still counts the fact.
    *workspace*: the agent's, for the stamp's ``path gone`` (``_format_fact``).
    """
    if f["id"] not in shown:
        return _format_fact(f, fmt, workspace)
    name = _fact_name(f["entity"], f["attribute"], fmt)
    return f"  {name}{_stamp(f, workspace)} {SHOWN_ABOVE}"


def fact_embedding_text(entity: str, attribute: str, value: str) -> str:
    """The text a fact is embedded as: its recall line, without indent or stamp."""
    return _format_fact((entity, attribute, value)).strip()


def vector_literal(embedding: list[float]) -> str:
    """pgvector's text form of an embedding, for a ``$n::vector`` parameter."""
    return "[" + ",".join(str(f) for f in embedding) + "]"


def _format_episode(
    e: asyncpg.Record | tuple[str, ...] | list[str], show_tone: bool = True
) -> str:
    """Format an episode for recall display.

    Accepts asyncpg.Record (dict-like) or tuple (date, summary, emotional_tone).
    """
    if isinstance(e, (tuple, list)):
        date, summary, tone = e[0], e[1], e[2]
    else:
        date, summary, tone = e["date"], e["summary"], e["emotional_tone"]
    if show_tone and tone and str(tone).lower() != "neutral":
        return f"  [{date}] {summary} (tone: {tone})"
    return f"  [{date}] {summary}"


def _normalize_entity(name: str) -> str:
    """Normalize an entity name to a canonical form for storage and lookup."""
    return name.lower().strip().replace(" ", "_")


async def resolve_entity(name: str, pool: asyncpg.Pool) -> str:
    """Resolve an entity name through the alias table."""
    normalized = _normalize_entity(name)
    row = await pool.fetchrow(
        "SELECT canonical FROM knowledge.entity_aliases WHERE alias = $1",
        normalized,
    )
    return str(row["canonical"]) if row else normalized


# Closed-class function words for the deployment's two conversational
# languages (EN + DE). A bare function word is grammar, never an entity
# mention — but extractor-era alias rows like he -> developer or
# i -> narrator_ai made recall resolve pronouns on nearly every turn and
# spend the [Known facts] budget on junk twin entities. Filtered from
# single-word candidates only: n-grams keep every word, so an alias like
# his_mother still matches through its bigram. Open-class common words
# (mom, nick, bill) stay candidates — legitimate single-word aliases exist.
_QUERY_STOPWORDS: frozenset[str] = frozenset(
    (
        # English pronouns, determiners, interrogatives
        "i me my mine myself you your yours yourself he him his himself she her "
        "hers herself it its itself we us our ours ourselves they them their "
        "theirs themselves this that these those who whom whose which what "
        "when where why how "
        # English articles, conjunctions, prepositions
        "a an the and or but if then else because as until while of at by for "
        "with about against between into through during before after above below "
        "to from up down in out on off over under again further once here there "
        # English quantifiers, particles, auxiliaries
        "all any both each few more most other some such no nor not only own "
        "same so than too very can will just should now am is are was were be "
        "been being have has had having do does did doing would could ought "
        # German pronouns (personal, possessive, reflexive)
        "ich du er sie es wir ihr mich dich ihn uns euch mir dir ihm ihnen sich "
        "mein meine meinen meinem meiner meins dein deine deinen deinem deiner "
        "sein seine seinen seinem seiner unser unsere unseren unserem eure eurer "
        # German articles, conjunctions, interrogatives
        "der die das den dem des ein eine einen einem einer eines und oder aber "
        "denn weil dass wenn als wie ob wer wen wem wessen wo warum wieso "
        "weshalb welche welcher welches "
        # German prepositions, auxiliaries, high-frequency particles
        "auf aus bei mit nach seit von zu für ohne um durch gegen über unter "
        "vor zwischen hinter neben im ins zum zur vom beim "
        "diese dieser dieses diesen diesem "
        "bin bist ist sind seid war warst waren hat "
        "habe hast haben hatte hatten wird werden wurde wurden werde kann kannst "
        "könnte muss musst soll sollte willst würde würdest mag darf "
        "nicht auch nur noch schon sehr dann da hier dort ja nein doch mal jetzt "
        "heute morgen gestern immer nie mehr weniger etwas nichts alles man kein "
        "keine keinen keinem keiner"
    ).split()
)


async def extract_query_entities(
    query: str,
    pool: asyncpg.Pool,
) -> set[str]:
    """Extract known entity names from a natural language query.

    Checks individual words, bigrams, and trigrams against both
    the facts table and the alias table. Single words that are
    closed-class function words are skipped; n-grams are not.
    """
    words = [w.strip("?.,!\"'()") for w in query.lower().replace("'s", "").split()]
    candidates = [w for w in words if w not in _QUERY_STOPWORDS]
    candidates.extend(f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
    candidates.extend(
        f"{words[i]}_{words[i + 1]}_{words[i + 2]}" for i in range(len(words) - 2)
    )
    # Candidates are already normalized (lowercased, underscore-joined, no
    # spaces), so they match the alias table's normalized keys directly — no
    # per-candidate resolve_entity round-trip needed.
    candidate_list = [c for c in dict.fromkeys(candidates) if c]
    if not candidate_list:
        return set()

    # Two set-based queries instead of two round-trips per candidate: which
    # candidates are live fact entities, and which are aliases pointing elsewhere.
    entities: set[str] = set()
    fact_rows = await pool.fetch(
        "SELECT DISTINCT entity FROM knowledge.facts "
        "WHERE entity = ANY($1::text[]) AND invalidated_at IS NULL",
        candidate_list,
    )
    entities.update(r["entity"] for r in fact_rows)

    alias_rows = await pool.fetch(
        "SELECT alias, canonical FROM knowledge.entity_aliases "
        "WHERE alias = ANY($1::text[])",
        candidate_list,
    )
    entities.update(r["canonical"] for r in alias_rows if r["canonical"] != r["alias"])

    return entities


async def lookup_facts(
    entities: set[str],
    pool: asyncpg.Pool,
    max_results: int = 20,
) -> list[asyncpg.Record]:
    """Direct fact lookup by entity names.

    Returns current (non-invalidated) facts. Updates accessed_at.

    Ordering is confidence first, then newest-written. Confidence alone leaves a
    huge tie — the primary entity can carry thousands of facts at confidence 1 — which
    ``LIMIT`` then resolves by whatever the plan happens to yield, in practice
    oldest-first. ``created_at`` is the recency key because a fact's
    ``created_at`` never moves in place: ``upsert_fact``, the only writer of a
    fact's value, invalidates and re-inserts on change, and re-assertion of an
    unchanged value touches only ``accessed_at`` (plus ``confidence`` on an
    explicit regrade). ``updated_at`` is no key at all — no statement writes
    it, so it holds the insert-time default and repeats ``created_at`` for
    every row. ``accessed_at`` is unusable too: this function writes it below,
    so recall would feed on itself. ``id`` makes the sort total for facts
    sharing a timestamp.
    """
    if not entities:
        return []

    entity_list = list(entities)
    placeholders = ", ".join(f"${i + 1}" for i in range(len(entity_list)))
    limit_idx = len(entity_list) + 1

    rows: list[asyncpg.Record] = await pool.fetch(
        f"SELECT id, entity, attribute, value, confidence, created_at "  # noqa: S608 — parameterized
        f"FROM knowledge.facts "
        f"WHERE entity IN ({placeholders}) "
        f"AND invalidated_at IS NULL "
        f"ORDER BY confidence DESC, created_at DESC, id DESC LIMIT ${limit_idx}",
        *entity_list,
        max_results,
    )

    if rows:
        ids = [r["id"] for r in rows]
        id_placeholders = ", ".join(f"${i + 1}" for i in range(len(ids)))
        await pool.execute(
            f"UPDATE knowledge.facts SET accessed_at = now() "  # noqa: S608 — parameterized
            f"WHERE id IN ({id_placeholders})",
            *ids,
        )

    return rows


async def facts_containing(
    text: str,
    pool: asyncpg.Pool,
    max_results: int,
) -> tuple[list[asyncpg.Record], int]:
    """Live facts whose entity, attribute or value contains ``text``, case-insensitive.

    The literal counterpart of ranking by meaning: a fact about something else
    that names a path, a handle or a name in passing is found by that text.
    ``strpos``, not ``LIKE``, so ``%`` and ``_`` in the text match themselves.
    Entity and attribute match as stored and as a listing shows them, ``_``
    read as a space (``_format_fact``): the name the agent reads is the handle
    it has (a quoted query with a space would otherwise miss a fact named
    with those words). The value matches as written.
    Newest first (``created_at``, then ``id``: why, ``lookup_facts``), at most
    ``max_results``; the second value is how many facts match in all.
    """
    rows: list[asyncpg.Record] = await pool.fetch(
        "SELECT id, entity, attribute, value, confidence, created_at, count(*) OVER () AS total "
        "FROM knowledge.facts "
        "WHERE invalidated_at IS NULL AND (strpos(lower(entity), lower($1)) > 0 "
        "OR strpos(lower(attribute), lower($1)) > 0 OR strpos(lower(value), lower($1)) > 0 "
        "OR strpos(lower(replace(entity, '_', ' ')), lower($1)) > 0 "
        "OR strpos(lower(replace(attribute, '_', ' ')), lower($1)) > 0) "
        "ORDER BY created_at DESC, id DESC LIMIT $2",
        text,
        max_results,
    )
    return rows, (int(rows[0]["total"]) if rows else 0)


async def similar_facts(
    embedding: list[float],
    model: str,
    pool: asyncpg.Pool,
    *,
    limit: int,
    min_similarity: float,
    exclude: tuple[str, str] | None = None,
) -> list[asyncpg.Record]:
    """Live facts nearest *embedding* in meaning, most similar first.

    Only rows embedded by *model* are compared — ``knowledge.facts.embedding``
    is one unsized column, so after a model change it holds two
    dimensionalities, the same reason ``_vector_search`` filters chunks by
    model; ``tools.indexer.embed_pending_facts`` re-embeds the rest. *exclude*
    leaves out one ``(entity, attribute)`` pair: the pair a write just stored.
    Each row carries ``similarity`` (cosine, 1.0 = same direction) and
    ``created_at``.
    """
    excluded_entity, excluded_attribute = (
        exclude if exclude is not None else (None, None)
    )
    rows: list[asyncpg.Record] = await pool.fetch(
        "SELECT id, entity, attribute, value, confidence, created_at, "
        "1 - (embedding <=> $1::vector) AS similarity "
        "FROM knowledge.facts "
        "WHERE invalidated_at IS NULL AND embedding_model = $2 "
        "AND ($3::text IS NULL OR NOT (entity = $3 AND attribute = $4)) "
        "AND 1 - (embedding <=> $1::vector) >= $5 "
        "ORDER BY embedding <=> $1::vector, id LIMIT $6",
        vector_literal(embedding),
        model,
        excluded_entity,
        excluded_attribute,
        min_similarity,
        limit,
    )
    return rows


def _unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector]


async def _facts_for_query(
    query: str,
    pool: asyncpg.Pool,
    memory_interface: MemoryInterface,
    limit: int,
    before: str,
) -> list[asyncpg.Record]:
    """The live facts recall shows for *query*, best first.

    By meaning when the deployment has an embedder: the facts closest to the
    query, above ``RECALL_FACT_MIN_SIMILARITY``. With *before* (the user's
    message before this one in the same conversation) the facts are ranked against
    the two together, each counting once whatever its vector's length: a
    message whose words drift from the conversation's subject keeps the
    subject's facts; one whose embedding call fails adds
    nothing. Without an embedder — or when the query's own embedding call
    fails (``MemoryInterface.embed`` logs it) — by entity name: the named
    entities' facts, highest confidence then newest.
    """
    if memory_interface.vector_enabled:
        embedding = await memory_interface.embed(query)
        if embedding and before:
            earlier = await memory_interface.embed(before)
            if earlier:
                embedding = [
                    a + b for a, b in zip(_unit(embedding), _unit(earlier), strict=True)
                ]
        if embedding:
            return await similar_facts(
                embedding,
                memory_interface.model,
                pool,
                limit=limit,
                min_similarity=RECALL_FACT_MIN_SIMILARITY,
            )
    entities = await extract_query_entities(query, pool)
    if not entities:
        return []
    return await lookup_facts(entities, pool, max_results=limit)


async def search_episodes(
    keywords: list[str],
    pool: asyncpg.Pool,
    max_results: int = 3,
    days_back: int | None = None,
) -> list[asyncpg.Record]:
    """Search episodes by topic keywords and optional date range."""
    conditions: list[str] = []
    params: list[str | int] = []
    idx = 1

    if days_back:
        conditions.append(f"date >= CURRENT_DATE - ${idx}::int")
        params.append(days_back)
        idx += 1

    keyword_conditions = []
    for kw in keywords:
        keyword_conditions.append(
            f"(topics::text ILIKE ${idx} OR summary ILIKE ${idx + 1})"
        )
        params.extend([f"%{kw}%", f"%{kw}%"])
        idx += 2
    if keyword_conditions:
        conditions.append(f"({' OR '.join(keyword_conditions)})")

    where = " AND ".join(conditions) if conditions else "TRUE"
    params.append(max_results)

    rows: list[asyncpg.Record] = await pool.fetch(
        f"SELECT id, session_id, date, topics, decisions, summary, emotional_tone "  # noqa: S608 — parameterized
        f"FROM knowledge.episodes "
        f"WHERE {where} "
        f"ORDER BY date DESC LIMIT ${idx}",
        *params,
    )
    return rows


async def recall(
    query: str,
    pool: asyncpg.Pool,
    memory_interface: MemoryInterface,
    config: Config,
    top_k: int = _PER_TURN_VECTOR_TOP_K,
    snippet_chars: int = 200,
    shown: Collection[int] = frozenset(),
    before: str = "",
) -> list[RecallBlock]:
    """Three-stage recall: facts -> episodes -> vector fallback.

    ``snippet_chars`` bounds each vector hit's preview (default 200 keeps the
    budget-trimmed per-turn path light; the explicit memory_search tool passes a
    larger value for depth). ``shown``: the facts the context of the
    memory_search call already shows whole (``facts_shown``), listed by name
    and stamp (``listed_fact``); the per-turn recall passes none. ``before``:
    the user's message before this one in the same conversation, which the facts
    stage ranks with the query (``_facts_for_query``); the per-turn recall
    passes it, ``memory_search`` none, and the episodes and vector stages
    search the query alone. Returns RecallBlocks ordered by priority
    (highest first).
    """
    blocks: list[RecallBlock] = []

    # Stage 1: Structured facts, closest in meaning to the query
    facts = await _facts_for_query(
        query, pool, memory_interface, config.recall_max_facts, before
    )
    if facts:
        blocks.append(
            RecallBlock(
                priority=RECALL_PRIORITY_FACTS,
                section="[Known facts]",
                entries=[
                    listed_fact(f, shown, RECALL_FACT_FORMAT, config.workspace)
                    for f in facts
                ],
            )
        )

    # Stage 2: Episode search
    max_ep = config.recall_max_episodes
    keywords = [w for w in query.lower().split() if len(w) > 3]
    if keywords:
        episodes = await search_episodes(keywords, pool, max_results=max_ep)
        if episodes:
            blocks.append(
                RecallBlock(
                    priority=RECALL_PRIORITY_EPISODES,
                    section=f"[{RECALL_EPISODE_SECTION_HEADER}]",
                    entries=[
                        _format_episode(e, RECALL_SHOW_EMOTIONAL_TONE) for e in episodes
                    ],
                )
            )

    # Stage 3: Vector search (results arrive ranked by score from search())
    vector_results = await memory_interface.search(query, top_k=top_k)
    if vector_results:
        blocks.append(
            RecallBlock(
                priority=RECALL_PRIORITY_VECTOR,
                section="[Memory search]",
                entries=[
                    f"  {r['text'][:snippet_chars]}" for r in vector_results[:top_k]
                ],
            )
        )

    blocks.sort(key=lambda b: b.priority, reverse=True)
    return blocks


def _fitting_prefix(entries: list[str], budget: float) -> tuple[list[str], int]:
    """The longest prefix of *entries* whose estimated tokens fit *budget*."""
    kept: list[str] = []
    used = 0
    for entry in entries:
        cost = _estimate_tokens(entry)
        if used + cost > budget:
            break
        kept.append(entry)
        used += cost
    return kept, used


def inject_recall(blocks: list[RecallBlock], max_tokens: int) -> str:
    """Apply token budget to recall blocks.

    Takes blocks highest priority first. A block that fits goes in whole; one
    that doesn't is cut to the leading entries that fit — entries are ranked
    best first, so the cut keeps the best — and only a block not even one
    entry of which fits is dropped: dropping an over-budget block whole
    would make the per-turn ``[Known facts]`` block vanish on many turns. A
    footer names what was loaded
    against the budget, what was cut, and what was dropped.

    When max_tokens is 0, all blocks are included (unlimited budget).
    """
    blocks = sorted(blocks, key=lambda b: b.priority, reverse=True)
    unlimited = max_tokens == 0
    result = []
    included_sections: list[str] = []
    cut_sections: list[str] = []
    dropped_sections: list[str] = []
    remaining: float = float("inf") if unlimited else max_tokens
    used = 0
    for block in blocks:
        name = block.section.strip("[]")
        kept, cost = _fitting_prefix(block.entries, remaining)
        if not kept:
            dropped_sections.append(name)
            continue
        result.append(block.section + "\n" + "\n".join(kept))
        included_sections.append(name)
        if len(kept) < len(block.entries):
            cut_sections.append(f"{name} ({len(kept)} of {len(block.entries)})")
        remaining -= cost
        used += cost

    if not result:
        log.debug(
            "Recall budget: no blocks included (0/%s cl100k tokens)",
            "unlimited" if unlimited else max_tokens,
        )
        return ""

    sections_str = ", ".join(included_sections)

    if unlimited:
        log.debug(
            "Recall budget: included=[%s] (%d cl100k tokens, no limit)",
            sections_str,
            used,
        )
    else:
        log.debug(
            "Recall budget: included=[%s] (%d/%d cl100k tokens), cut=[%s], dropped=[%s]",
            sections_str,
            used,
            max_tokens,
            ", ".join(cut_sections) if cut_sections else "none",
            ", ".join(dropped_sections) if dropped_sections else "none",
        )
    # What was loaded, never against what: the budget acts in code and is not
    # shown to the model.
    footer = f"[Memory loaded: {sections_str}]"
    if cut_sections:
        footer += (
            f"\n[Cut to fit: {', '.join(cut_sections)} — memory_search for the rest]"
        )
    if dropped_sections:
        dropped_str = ", ".join(dropped_sections)
        footer += f"\n[Dropped: {dropped_str} — use memory_search to access]"
    result.append(footer)
    return "\n\n".join(result)


# Days a cached embedding stays after its last use (a write or a lookup that hit
# it); the maintenance run evicts older rows. A miss costs one re-embedding;
# the cached query vectors are also the only offline source for replaying the
# user's turns' recall, and those drills read back up to 60 days.
_EMBEDDING_CACHE_DAYS = 90

EMPTY_RECALL_FALLBACK = (
    "No results found in structured memory or vector search. "
    "Try memory_get with a workspace-relative path (e.g., 'MEMORY.md', or a dated "
    "file under your diary directory) to check memory files directly."
)


async def run_maintenance(
    pool: asyncpg.Pool,
) -> tuple[dict[str, int], list[asyncpg.Record]]:
    """Run memory maintenance: fact-conflict detection and embedding-cache eviction.

    Deletes the cached embeddings no write or lookup used for
    ``_EMBEDDING_CACHE_DAYS``. Returns ``(stats, conflicts)``: a stats dict
    with counts for facts, episodes, conflicts and the evicted cache rows
    (``embedding_cache_deleted``), plus the conflict rows themselves
    (``entity, attribute, id1, val1, id2, val2``, oldest pair first) so the
    maintenance brief can surface them to the agent — detection is mechanical
    framework work; judging the pairs stays the agent's.
    """
    conflicts: list[asyncpg.Record] = await pool.fetch(
        """SELECT f1.entity, f1.attribute,
                  f1.id AS id1, f1.value AS val1,
                  f2.id AS id2, f2.value AS val2
           FROM knowledge.facts f1
           JOIN knowledge.facts f2 ON f1.entity = f2.entity
               AND f1.attribute = f2.attribute
               AND f1.id < f2.id
           WHERE f1.invalidated_at IS NULL
           AND f2.invalidated_at IS NULL
           ORDER BY f1.id, f2.id""",
    )

    fact_count = await pool.fetchval(
        "SELECT COUNT(*) FROM knowledge.facts WHERE invalidated_at IS NULL",
    )
    episode_count = await pool.fetchval("SELECT COUNT(*) FROM knowledge.episodes")

    # asyncpg answers "DELETE N".
    evicted: str = await pool.execute(
        "DELETE FROM search.embedding_cache WHERE updated_at < now() - make_interval(days => $1)",
        _EMBEDDING_CACHE_DAYS,
    )

    stats = {
        "facts": fact_count or 0,
        "episodes": episode_count or 0,
        "conflicts": len(conflicts),
        "embedding_cache_deleted": int(evicted.split()[-1]),
    }
    return stats, conflicts


@dataclass(frozen=True)
class FactTwins:
    """A live fact and the older live facts that say nearly the same thing.

    ``older`` is most similar first; each row carries ``similarity`` (cosine)
    beside the columns ``_format_fact`` stamps a line with.
    """

    newer: asyncpg.Record
    older: list[asyncpg.Record]


async def fact_twins(
    pool: asyncpg.Pool,
    model: str,
    *,
    below: int | None,
    scan: int,
    limit: int,
    min_similarity: float,
    per_fact: int,
) -> tuple[list[FactTwins], int | None]:
    """The next live facts, newest first, that have older live near-twins.

    One step of a walk down the store: the *scan* live facts embedded by
    *model* with an id below *below* (from the newest when ``None``), each
    paired with up to *per_fact* older live facts at cosine >=
    *min_similarity*. Ids are the write order, so "older" is a lower id.
    A twin already listed under an earlier group of the step is not listed
    again, and a fact left with none forms no group. Stops at *limit* groups.

    Returns the groups and the id the walk resumes below: the last group's
    fact when *limit* cut the scan short, else the lowest fact scanned —
    ``None`` when no live embedded fact is left below *below*.

    The twins are compared on ``l2_normalize``d copies computed once into a
    materialized CTE: the stored vectors live out of line (TOAST), and a
    comparison against the column reads each one back per pair, several
    times slower over a few thousand facts. On unit vectors
    the negated inner product is the cosine.
    """
    batch: list[asyncpg.Record] = await pool.fetch(
        "SELECT id, entity, attribute, value, confidence, created_at "
        "FROM knowledge.facts "
        "WHERE invalidated_at IS NULL AND embedding_model = $1 "
        "AND ($2::int IS NULL OR id < $2) "
        "ORDER BY id DESC LIMIT $3",
        model,
        below,
        scan,
    )
    if not batch:
        return [], None
    rows: list[asyncpg.Record] = await pool.fetch(
        """WITH live AS MATERIALIZED (
               SELECT id, entity, attribute, value, confidence, created_at,
                      l2_normalize(embedding) AS unit
                 FROM knowledge.facts
                WHERE invalidated_at IS NULL AND embedding_model = $1
                  AND id <= $2)
           SELECT n.id AS newer_id, o.*
             FROM live n
            CROSS JOIN LATERAL (
                  SELECT f.id, f.entity, f.attribute, f.value, f.confidence,
                         f.created_at, -(f.unit <#> n.unit) AS similarity
                    FROM live f
                   WHERE f.id < n.id AND -(f.unit <#> n.unit) >= $3
                   ORDER BY f.unit <#> n.unit, f.id
                   LIMIT $4) o
            WHERE n.id = ANY($5::int[])
            ORDER BY n.id DESC, o.similarity DESC, o.id""",
        model,
        batch[0]["id"],
        min_similarity,
        per_fact,
        [r["id"] for r in batch],
    )
    by_newer: dict[int, list[asyncpg.Record]] = {}
    for row in rows:
        by_newer.setdefault(row["newer_id"], []).append(row)
    groups: list[FactTwins] = []
    listed: set[int] = set()
    for fact in batch:
        older = [r for r in by_newer.get(fact["id"], []) if r["id"] not in listed]
        if not older:
            continue
        groups.append(FactTwins(newer=fact, older=older))
        listed.update(r["id"] for r in older)
        if len(groups) == limit:
            return groups, int(fact["id"])
    return groups, int(batch[-1]["id"])
