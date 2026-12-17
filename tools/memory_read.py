"""Memory tools — memory_search and memory_get.

Registered, like every built-in tool, when ``[tools] enabled`` names them.
memory_search uses structured recall (facts, episodes)
with vector fallback. memory_get reads a workspace file by path — from disk
when it exists, from the indexed chunks only when it is gone.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import asyncpg

import metrics
from memory import (
    EMPTY_RECALL_FALLBACK,
    RECALL_FACT_FORMAT,
    RECALL_PRIORITY_FACTS,
    RECALL_PRIORITY_LISTING,
    RecallBlock,
    facts_containing,
    facts_shown,
    inject_recall,
    listed_fact,
    recall,
)
from tools.indexer import effective_include_patterns

from . import ToolSpec, dispatching_context

if TYPE_CHECKING:
    from config import Config
    from memory import MemoryInterface

log = logging.getLogger(__name__)

# Set once at daemon startup via configure()
_memory: MemoryInterface | None = None
_pool: asyncpg.Pool | None = None
_config: Config | None = None


def configure(
    memory: MemoryInterface | None = None,
    pool: asyncpg.Pool | None = None,
    config: Config | None = None,
    **_: object,
) -> None:
    """Wire dependencies from daemon bootstrap."""
    global _memory, _pool, _config
    if memory is not None:
        _memory = memory
    if pool is not None:
        _pool = pool
    if config is not None:
        _config = config
        indexed = effective_include_patterns(config.indexer_include_patterns)
        TOOLS[:] = [
            replace(spec, description=_search_description(indexed))
            if spec.name == "memory_search"
            else spec
            for spec in TOOLS
        ]


def _search_description(indexed: list[str]) -> str:
    """The memory_search description, naming the files the indexer covers."""
    return (
        "Search long-term memory. Searches indexed workspace files "
        f"({', '.join(indexed)}) plus structured facts and episodes "
        "extracted from past sessions. Facts come closest-in-meaning first, "
        "each with its id and date — retire stale ones with memory_forget(ids=[…]). "
        'A query in double quotes ("projects/plan.md") lists instead every live fact that '
        "contains that exact text (a path, a name, a handle), newest first: the way "
        "to find what a change made stale."
    )


_MAX_TOP_K = 100


def _quoted(query: str) -> str:
    """The text inside the double quotes when the whole query is quoted, else ""."""
    q = query.strip()
    inner = q[1:-1] if len(q) > 2 and q[0] == q[-1] == '"' else ""
    return inner if inner.strip() else ""


async def _literal_facts_block(
    text: str,
    pool: asyncpg.Pool,
    top_k: int,
    shown: frozenset[int],
    workspace: Path,
) -> RecallBlock:
    """The facts block of a quoted query: every live fact containing ``text``, newest first,
    leading the result (``RECALL_PRIORITY_LISTING``).

    A fact in ``shown`` (the context of the call shows it whole) is listed by name and stamp;
    one naming a path in ``workspace`` that is gone says so in its stamp.
    """
    rows, total = await facts_containing(text, pool, top_k)
    entries = [listed_fact(f, shown, RECALL_FACT_FORMAT, workspace) for f in rows]
    if not rows:
        entries = [f'No live fact contains "{text}".']
    elif total > len(rows):
        entries.append(
            f'({total} live facts contain "{text}"; the newest {len(rows)} are shown, '
            f"top_k up to {_MAX_TOP_K}.)"
        )
    return RecallBlock(
        priority=RECALL_PRIORITY_LISTING, section="[Known facts]", entries=entries
    )


async def tool_memory_search(query: str, top_k: int = 10) -> str:
    """Search long-term memory using structured facts, episodes, and vector similarity."""
    if _memory is None:
        return (
            "Error: Memory not configured in this deployment. This tool is unavailable."
        )
    top_k = max(1, min(top_k, _MAX_TOP_K))

    # Try structured recall if configured. No token budget here: the per-turn
    # budget exists because recall rides every message, while this is a lookup
    # the agent asked for, bounded by top_k, max_facts_in_context and
    # max_episodes. Under that budget a search could come back without the
    # facts block at all.
    if _pool is not None and _config is not None:
        try:
            # A quoted query swaps the facts stage for the literal listing;
            # episodes and the vector stage search the text as usual.
            literal = _quoted(query)
            shown = facts_shown(dispatching_context())
            blocks = await recall(
                literal or query,
                _pool,
                _memory,
                _config,
                top_k,
                snippet_chars=_config.recall_snippet_chars,
                shown=shown,
            )
            if literal:
                listing = await _literal_facts_block(
                    literal, _pool, top_k, shown, _config.workspace
                )
                blocks = [listing] + [
                    b for b in blocks if b.priority != RECALL_PRIORITY_FACTS
                ]
            result = inject_recall(blocks, max_tokens=0)
            if metrics.ENABLED:
                metrics.MEMORY_OPS_TOTAL.labels(operation="recall_triggered").inc()
            if not result:
                return EMPTY_RECALL_FALLBACK
            return result
        except Exception:
            log.warning(
                "Structured recall failed, falling back to vector", exc_info=True
            )

    # Fallback to direct vector search
    try:
        results = await _memory.search(query, top_k=top_k)
        if not results:
            return "No memory results found."
        output = []
        for r in results:
            source = r.get("source", "unknown")
            text = r.get("text", "")
            score = r.get("score", 0)
            output.append(f"[{source}] (score: {score:.3f})\n{text}")
        return "\n\n---\n\n".join(output)
    except Exception as e:
        return f"Error searching memory: {e}"


async def tool_memory_get(
    file_path: str, start_line: int = 0, end_line: int = 50
) -> str:
    """Return a line range of a workspace file (live from disk; chunks if gone)."""
    if _memory is None:
        return (
            "Error: Memory not configured in this deployment. This tool is unavailable."
        )
    try:
        return str(await _memory.get_file_snippet(file_path, start_line, end_line))
    except Exception as e:
        return f"Error retrieving memory: {e}"


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="memory_search",
        description=_search_description(effective_include_patterns(None)),
        input_schema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query (keywords or natural language)",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Max results to return (default: 10)",
                    "default": 10,
                },
            },
            "required": ["query"],
        },
        function=tool_memory_search,
        ranked=True,
    ),
    ToolSpec(
        name="memory_get",
        description=(
            "Read a line range of a workspace file by workspace-relative path "
            "(e.g., 'MEMORY.md'). Returns the file as it is "
            "on disk right now, so edits made this turn are visible; the hourly "
            "search index is only the fallback for a file that no longer exists. "
            "start_line is 0-based, end_line exclusive; default 0–50 — raise "
            "end_line for longer files. Use memory_search to find file paths first."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Workspace-relative path (e.g., 'MEMORY.md'). NOT an absolute path.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "First line to return (0-based)",
                    "default": 0,
                },
                "end_line": {
                    "type": "integer",
                    "description": "Line to stop before (exclusive)",
                    "default": 50,
                },
            },
            "required": ["file_path"],
        },
        function=tool_memory_get,
    ),
]
