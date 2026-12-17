"""memory_search with a quoted query lists every live fact that contains the exact text.

A fact search ranked only by meaning (``memory._facts_for_query``) cannot
reach a fact about something else that names a path in passing by searching
for that path, so facts the agent is told to retire for naming it stay live.
A query wrapped in double quotes lists the live facts whose
entity, attribute or value contains the text, case-insensitive, newest first,
up to top_k, with a line for the total when more match; episodes and the vector
stage run as before, and an unquoted query is unchanged.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

from pathlib import Path
import pytest

import tools.memory_read as mod


class _Config:
    recall_max_facts = 20
    workspace = Path("/nonexistent/workspace")
    recall_max_dynamic_tokens = 1000
    recall_max_episodes = 3
    recall_snippet_chars = 800


async def _fact(
    pool: Any, entity: str, attribute: str, value: str, *, invalidated: bool = False
) -> int:
    fid: int = await pool.fetchval(
        "INSERT INTO knowledge.facts (entity, attribute, value, confidence, source_session, invalidated_at) "
        "VALUES ($1, $2, $3, 1.0, 'test', CASE WHEN $4 THEN now() END) RETURNING id",
        entity,
        attribute,
        value,
        invalidated,
    )
    return fid


@pytest.fixture
def wired(pool: Any, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    memory = AsyncMock(vector_enabled=False)
    memory.search.return_value = []
    monkeypatch.setattr(mod, "_memory", memory)
    monkeypatch.setattr(mod, "_pool", pool)
    monkeypatch.setattr(mod, "_config", _Config())
    return memory


async def test_a_quoted_query_lists_a_fact_that_only_names_the_text_in_passing(
    wired: AsyncMock, pool: Any
) -> None:
    rule = await _fact(
        pool,
        "style_guide_rule",
        "source_of_truth",
        "Source of truth for the tone rule: /mnt/archive/style.md",
    )
    procedure = await _fact(
        pool,
        "layout_procedure",
        "step",
        "ask Nicolas for a PDF export into /MNT/ARCHIVE first",
    )
    gone = await _fact(pool, "old_drop", "path", "/mnt/archive/drop", invalidated=True)
    await _fact(pool, "nicolas", "lives_in", "Lisbon")

    result = await mod.tool_memory_search('"/mnt/archive"')

    assert f"#{rule}," in result
    assert f"#{procedure}," in result
    assert f"#{gone}," not in result
    assert "Lisbon" not in result


async def test_the_total_is_named_when_more_facts_match_than_are_shown(
    wired: AsyncMock, pool: Any
) -> None:
    ids = [
        await _fact(
            pool, f"note_{i}", "path", f"kept under /data/workspace/notes/x{i}.md"
        )
        for i in range(5)
    ]

    result = await mod.tool_memory_search('"/data/workspace/notes/"', top_k=2)

    shown = [i for i in ids if f"#{i}," in result]
    assert shown == ids[-2:]  # newest first
    assert "5 live facts contain" in result


async def test_no_match_says_so(wired: AsyncMock, pool: Any) -> None:
    await _fact(pool, "nicolas", "lives_in", "Lisbon")

    result = await mod.tool_memory_search('"/mnt/nowhere"')

    assert 'No live fact contains "/mnt/nowhere"' in result


async def test_an_unquoted_query_does_not_take_the_literal_path(
    wired: AsyncMock, pool: Any
) -> None:
    rule = await _fact(
        pool,
        "style_guide_rule",
        "source_of_truth",
        "Source of truth for the tone rule: /mnt/archive/style.md",
    )

    result = await mod.tool_memory_search("/mnt/archive")

    assert f"#{rule}," not in result
    assert "live facts contain" not in result


async def test_a_quoted_query_finds_a_fact_by_the_name_the_listing_shows(
    wired: AsyncMock, pool: Any
) -> None:
    """A listing shows entity and attribute with spaces (``memory._format_fact``), the store keeps underscores:
    a pass that searches ``"newsletter state"`` or ``"recipe catalog"`` for facts it means to rewrite would get an
    empty listing for a fact named with those words. Either form of the name finds it; a value still matches as
    written."""
    state = await _fact(
        pool, "acme_systems", "newsletter_state_(sent)", "12 issues out"
    )
    catalog = await _fact(pool, "recipe_catalog", "count", "4")
    await _fact(pool, "nicolas", "note", "the newsletter_state is tracked elsewhere")

    shown = await mod.tool_memory_search('"newsletter state"')
    stored = await mod.tool_memory_search('"newsletter_state"')
    entity = await mod.tool_memory_search('"recipe catalog"')

    assert f"#{state}," in shown and f"#{state}," in stored
    assert f"#{catalog}," in entity
    assert "newsletter_state is tracked" not in shown, "a value matches only as written"


async def test_a_quoted_querys_listing_leads_its_result(
    wired: AsyncMock, pool: Any
) -> None:
    """A listing that came last, under the vector chunks and episodes of the
    bare text, is lost when a pass prints each result cut to its first few
    thousand characters: the agent would get no listing at all."""
    caveat = await _fact(pool, "lucy", "writing_rule", "say caveat only when it is one")
    await pool.execute(
        "INSERT INTO knowledge.episodes (session_id, date, topics, decisions, summary) "
        "VALUES ('s', CURRENT_DATE, '[\"caveat\"]', '[]', 'we talked about the caveat')"
    )
    wired.search.return_value = [
        {"text": "a vault note on the caveat " * 40, "score": 0.9}
    ]

    result = await mod.tool_memory_search('"caveat"')

    assert result.startswith("[Known facts]\n")
    assert f"#{caveat}," in result[:400]
    assert result.index("[Known facts]") < result.index("[Memory search]")
    assert result.index("[Known facts]") < result.index("[Recent conversations]")


async def test_an_unquoted_query_keeps_its_block_order(
    wired: AsyncMock, pool: Any
) -> None:
    await _fact(pool, "caveat", "meaning", "a warning added to a claim")
    wired.search.return_value = [{"text": "a vault note on the caveat", "score": 0.9}]

    result = await mod.tool_memory_search("caveat")

    assert result.index("[Memory search]") < result.index("[Known facts]")
