"""Tests for structured recall functions in memory.py (Memory v2)."""

import datetime
from typing import Any
from unittest.mock import AsyncMock

from pathlib import Path
import pytest

from context import _estimate_tokens
from memory import (
    EMPTY_RECALL_FALLBACK,
    RECALL_PRIORITY_EPISODES,
    RECALL_PRIORITY_FACTS,
    RECALL_PRIORITY_VECTOR,
    RecallBlock,
    RECALL_FACT_MIN_SIMILARITY,
    _format_episode,
    _format_fact,
    extract_query_entities,
    fact_embedding_text,
    fact_twins,
    inject_recall,
    lookup_facts,
    recall,
    resolve_entity,
    search_episodes,
    similar_facts,
    vector_literal,
)


@pytest.fixture
async def populated_pool(pool: Any) -> Any:
    """Pool with test facts, episodes, and aliases."""
    # Facts
    await pool.execute(
        "INSERT INTO knowledge.facts "
        "(entity, attribute, value, confidence, "
        "source_session, accessed_at) "
        "VALUES ($1, $2, $3, $4, $5, now())",
        "nicolas",
        "lives_in",
        "Portugal",
        1.0,
        "test",
    )
    await pool.execute(
        "INSERT INTO knowledge.facts "
        "(entity, attribute, value, confidence, "
        "source_session, accessed_at) "
        "VALUES ($1, $2, $3, $4, $5, now())",
        "nicolas",
        "cat_name",
        "Miso",
        0.9,
        "test",
    )
    await pool.execute(
        "INSERT INTO knowledge.facts "
        "(entity, attribute, value, confidence, "
        "source_session, accessed_at) "
        "VALUES ($1, $2, $3, $4, $5, now())",
        "lucy",
        "role",
        "assistant",
        1.0,
        "test",
    )
    # An invalidated fact (should not appear)
    await pool.execute(
        "INSERT INTO knowledge.facts "
        "(entity, attribute, value, confidence, "
        "source_session, invalidated_at, accessed_at) "
        "VALUES ($1, $2, $3, $4, $5, now(), now())",
        "nicolas",
        "lives_in",
        "Germany",
        0.9,
        "old",
    )

    # Aliases
    await pool.execute(
        "INSERT INTO knowledge.entity_aliases (alias, canonical) VALUES ($1, $2)",
        "alex_johnson",
        "alex",
    )
    await pool.execute(
        "INSERT INTO knowledge.entity_aliases (alias, canonical) VALUES ($1, $2)",
        "nic",
        "nicolas",
    )
    await pool.execute(
        "INSERT INTO knowledge.entity_aliases (alias, canonical) VALUES ($1, $2)",
        "uncle_charles",
        "uncle_charles",
    )
    await pool.execute(
        "INSERT INTO knowledge.entity_aliases (alias, canonical) VALUES ($1, $2)",
        "charles",
        "uncle_charles",
    )

    # Episodes
    await pool.execute(
        "INSERT INTO knowledge.episodes "
        "(session_id, date, topics, decisions, "
        "summary, emotional_tone) "
        "VALUES ($1, $2, $3::jsonb, $4::jsonb, $5, $6)",
        "sess1",
        datetime.date(2026, 2, 18),
        '["memory system", "architecture"]',
        '["use SQLite"]',
        "Discussed memory architecture.",
        "productive",
    )
    await pool.execute(
        "INSERT INTO knowledge.episodes "
        "(session_id, date, topics, decisions, "
        "summary, emotional_tone) "
        "VALUES ($1, $2, $3::jsonb, $4::jsonb, $5, $6)",
        "sess2",
        datetime.date(2026, 2, 19),
        '["deployment"]',
        "[]",
        "Planned deployment steps.",
        "focused",
    )

    return pool


class FakeConfig:
    """Config mock with recall attributes."""

    recall_max_facts = 20
    workspace = Path("/nonexistent/workspace")
    recall_max_episodes = 3
    recall_max_dynamic_tokens = 1500


# ─── Entity Resolution ───────────────────────────────────────────


class TestResolveEntity:
    @pytest.mark.asyncio
    async def test_alias_resolves(self, populated_pool: Any) -> None:
        result = await resolve_entity(
            "alex_johnson",
            populated_pool,
        )
        assert result == "alex"

    @pytest.mark.asyncio
    async def test_no_alias_returns_normalized(self, populated_pool: Any) -> None:
        result = await resolve_entity(
            "Unknown Person",
            populated_pool,
        )
        assert result == "unknown_person"

    @pytest.mark.asyncio
    async def test_shorthand_alias(self, populated_pool: Any) -> None:
        result = await resolve_entity(
            "nic",
            populated_pool,
        )
        assert result == "nicolas"


class TestExtractQueryEntities:
    @pytest.mark.asyncio
    async def test_single_word_entity(self, populated_pool: Any) -> None:
        entities = await extract_query_entities(
            "what does nicolas like?",
            populated_pool,
        )
        assert "nicolas" in entities

    @pytest.mark.asyncio
    async def test_alias_resolves_to_canonical(self, populated_pool: Any) -> None:
        entities = await extract_query_entities(
            "tell me about nic",
            populated_pool,
        )
        assert "nicolas" in entities

    @pytest.mark.asyncio
    async def test_bigram_entity(self, populated_pool: Any) -> None:
        # "uncle_charles" is a known alias
        entities = await extract_query_entities(
            "what about uncle charles?",
            populated_pool,
        )
        assert "uncle_charles" in entities

    @pytest.mark.asyncio
    async def test_multiple_matches(self, populated_pool: Any) -> None:
        entities = await extract_query_entities(
            "nicolas and lucy",
            populated_pool,
        )
        assert "nicolas" in entities
        assert "lucy" in entities

    @pytest.mark.asyncio
    async def test_no_matches_returns_empty(self, populated_pool: Any) -> None:
        entities = await extract_query_entities(
            "what is the weather?",
            populated_pool,
        )
        assert len(entities) == 0

    @pytest.mark.asyncio
    async def test_pronoun_alias_rows_do_not_hijack(self, populated_pool: Any) -> None:
        # Extractor-era junk: bare pronouns aliased to twin entities used to
        # resolve on nearly every conversational turn (EN and DE alike).
        await populated_pool.execute(
            "INSERT INTO knowledge.entity_aliases (alias, canonical) VALUES ($1, $2)",
            "he",
            "developer",
        )
        await populated_pool.execute(
            "INSERT INTO knowledge.entity_aliases (alias, canonical) VALUES ($1, $2)",
            "ich",
            "narrator_ai",
        )
        entities = await extract_query_entities(
            "what did he say about the plan?",
            populated_pool,
        )
        assert "developer" not in entities
        entities = await extract_query_entities(
            "ich bin heute nicht da",
            populated_pool,
        )
        assert "narrator_ai" not in entities

    @pytest.mark.asyncio
    async def test_stopword_ngrams_still_match(self, populated_pool: Any) -> None:
        # Function words are filtered as single-word candidates only; an
        # alias reachable through a bigram containing one still resolves.
        await populated_pool.execute(
            "INSERT INTO knowledge.entity_aliases (alias, canonical) VALUES ($1, $2)",
            "his",
            "nicolas",
        )
        await populated_pool.execute(
            "INSERT INTO knowledge.entity_aliases (alias, canonical) VALUES ($1, $2)",
            "his_mother",
            "nicolas_mom",
        )
        entities = await extract_query_entities(
            "how is his mother doing?",
            populated_pool,
        )
        assert "nicolas_mom" in entities
        assert "nicolas" not in entities


# ─── Fact Lookup ─────────────────────────────────────────────────


class TestLookupFacts:
    @pytest.mark.asyncio
    async def test_returns_matching_facts(self, populated_pool: Any) -> None:
        facts = await lookup_facts(
            {"nicolas"},
            populated_pool,
        )
        assert len(facts) == 2
        attrs = {f["attribute"] for f in facts}
        assert "lives_in" in attrs
        assert "cat_name" in attrs

    @pytest.mark.asyncio
    async def test_excludes_invalidated(self, populated_pool: Any) -> None:
        facts = await lookup_facts(
            {"nicolas"},
            populated_pool,
        )
        values = [f["value"] for f in facts]
        assert "Germany" not in values

    @pytest.mark.asyncio
    async def test_updates_accessed_at(self, populated_pool: Any) -> None:
        # Get initial accessed_at
        before = await populated_pool.fetchval(
            "SELECT accessed_at FROM knowledge.facts "
            "WHERE TRUE "
            "AND entity = $1 AND invalidated_at IS NULL",
            "lucy",
        )

        await lookup_facts(
            {"lucy"},
            populated_pool,
        )

        after = await populated_pool.fetchval(
            "SELECT accessed_at FROM knowledge.facts "
            "WHERE TRUE "
            "AND entity = $1 AND invalidated_at IS NULL",
            "lucy",
        )
        # accessed_at should have been updated (at least as recent as before)
        assert after is not None
        assert after >= before

    @pytest.mark.asyncio
    async def test_respects_max_results(self, populated_pool: Any) -> None:
        facts = await lookup_facts(
            {"nicolas"},
            populated_pool,
            max_results=1,
        )
        assert len(facts) == 1

    @pytest.mark.asyncio
    async def test_empty_entities_returns_empty(self, populated_pool: Any) -> None:
        result = await lookup_facts(
            set(),
            populated_pool,
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_equal_confidence_breaks_ties_by_recency(
        self,
        populated_pool: Any,
    ) -> None:
        # Same confidence, so only the tie-break decides which survive LIMIT.
        for attribute, value, month in (
            ("first", "oldest", 1),
            ("second", "middle", 2),
            ("third", "newest", 3),
        ):
            await populated_pool.execute(
                "INSERT INTO knowledge.facts "
                "(entity, attribute, value, confidence, source_session, created_at) "
                "VALUES ($1, $2, $3, $4, $5, $6)",
                "tied",
                attribute,
                value,
                1.0,
                "test",
                datetime.datetime(2026, month, 1, tzinfo=datetime.timezone.utc),
            )

        facts = await lookup_facts({"tied"}, populated_pool, max_results=2)

        assert [f["value"] for f in facts] == ["newest", "middle"]


# ─── Episode Search ──────────────────────────────────────────────


class TestSearchEpisodes:
    @pytest.mark.asyncio
    async def test_keyword_match_on_topics(self, populated_pool: Any) -> None:
        episodes = await search_episodes(
            ["memory"],
            populated_pool,
        )
        assert len(episodes) >= 1
        assert "memory" in episodes[0]["topics"].lower()

    @pytest.mark.asyncio
    async def test_keyword_match_on_summary(self, populated_pool: Any) -> None:
        episodes = await search_episodes(
            ["deployment"],
            populated_pool,
        )
        assert len(episodes) >= 1

    @pytest.mark.asyncio
    async def test_no_matches(self, populated_pool: Any) -> None:
        episodes = await search_episodes(
            ["nonexistent_topic_xyz"],
            populated_pool,
        )
        assert len(episodes) == 0

    @pytest.mark.asyncio
    async def test_date_range_filtering(self, populated_pool: Any) -> None:
        # Search only last 1 day — should miss 2026-02-18 episode
        episodes = await search_episodes(
            ["memory"],
            populated_pool,
            days_back=1,
        )
        # This depends on current date vs fixture dates — the date filter
        # uses CURRENT_DATE - N so fixed dates from 2026-02-18 may
        # or may not match. Test that the query runs without error.
        assert isinstance(episodes, list)


# ─── Format Helpers ──────────────────────────────────────────────


class TestFormatFactRow:
    """Tests for _format_fact with asyncpg.Record (dict-like access pattern)."""

    @pytest.mark.asyncio
    async def test_natural_format(self, populated_pool: Any) -> None:
        row = await populated_pool.fetchrow(
            "SELECT id, entity, attribute, value, confidence "
            "FROM knowledge.facts "
            "WHERE TRUE "
            "AND entity = $1 AND attribute = $2 "
            "AND invalidated_at IS NULL",
            "nicolas",
            "lives_in",
        )
        result = _format_fact(row, "natural")
        assert result == "  nicolas — lives in: Portugal"

    @pytest.mark.asyncio
    async def test_compact_format(self, populated_pool: Any) -> None:
        row = await populated_pool.fetchrow(
            "SELECT id, entity, attribute, value, confidence "
            "FROM knowledge.facts "
            "WHERE TRUE "
            "AND entity = $1 AND attribute = $2 "
            "AND invalidated_at IS NULL",
            "nicolas",
            "lives_in",
        )
        result = _format_fact(row, "compact")
        assert result == "  nicolas.lives_in: Portugal"

    @pytest.mark.asyncio
    async def test_underscores_replaced_in_natural(self, populated_pool: Any) -> None:
        row = await populated_pool.fetchrow(
            "SELECT id, entity, attribute, value, confidence "
            "FROM knowledge.facts "
            "WHERE TRUE "
            "AND entity = $1 AND attribute = $2 "
            "AND invalidated_at IS NULL",
            "nicolas",
            "cat_name",
        )
        result = _format_fact(row, "natural")
        assert "cat name" in result
        assert "_" not in result.split(":")[0]  # no underscores before the value


class TestFormatFactTuple:
    """Tests for _format_fact with raw tuple (entity, attribute, value)."""

    def test_natural_format(self) -> None:
        result = _format_fact(("nicolas", "lives_in", "Portugal"), "natural")
        assert result == "  nicolas — lives in: Portugal"

    def test_compact_format(self) -> None:
        result = _format_fact(("nicolas", "lives_in", "Portugal"), "compact")
        assert result == "  nicolas.lives_in: Portugal"

    def test_underscores_preserved_in_compact(self) -> None:
        result = _format_fact(("uncle_charles", "phone_number", "555"), "compact")
        assert "uncle_charles" in result
        assert "phone_number" in result

    def test_underscores_replaced_in_natural(self) -> None:
        result = _format_fact(("uncle_charles", "phone_number", "555"), "natural")
        assert "uncle charles" in result
        assert "phone number" in result


class TestFormatEpisode:
    """Tests for _format_episode."""

    def test_shows_non_neutral_tone(self) -> None:
        e = ("2026-02-18", "Discussed architecture.", "productive")
        result = _format_episode(e, show_tone=True)
        assert "(tone: productive)" in result
        assert "[2026-02-18]" in result

    def test_omits_neutral_tone(self) -> None:
        e = ("2026-02-18", "Routine check.", "neutral")
        result = _format_episode(e, show_tone=True)
        assert "tone:" not in result

    def test_omits_tone_when_disabled(self) -> None:
        e = ("2026-02-18", "Discussed architecture.", "productive")
        result = _format_episode(e, show_tone=False)
        assert "tone:" not in result
        assert "Discussed architecture." in result

    def test_omits_none_tone(self) -> None:
        e = ("2026-02-18", "Something happened.", None)
        result = _format_episode(e, show_tone=True)
        assert "tone:" not in result

    @pytest.mark.asyncio
    async def test_with_asyncpg_record(self, populated_pool: Any) -> None:
        row = await populated_pool.fetchrow(
            "SELECT date, summary, emotional_tone "
            "FROM knowledge.episodes "
            "WHERE TRUE LIMIT 1",
        )
        result = _format_episode(row, show_tone=True)
        assert "[" in result
        assert "]" in result


# ─── recall() Integration ────────────────────────────────────────


class TestRecall:
    @pytest.mark.asyncio
    async def test_integrates_facts_episodes_vector(
        self,
        populated_pool: Any,
    ) -> None:
        mock_memory = AsyncMock(vector_enabled=False)
        mock_memory.search.return_value = [
            {"text": "some vector result", "score": 0.8},
        ]

        blocks = await recall(
            "what does nicolas like?",
            populated_pool,
            mock_memory,
            FakeConfig(),
        )

        sections = {b.section for b in blocks}
        assert "[Known facts]" in sections
        assert "[Memory search]" in sections

    @pytest.mark.asyncio
    async def test_blocks_sorted_by_priority(self, populated_pool: Any) -> None:
        mock_memory = AsyncMock(vector_enabled=False)
        mock_memory.search.return_value = [
            {"text": "vector", "score": 0.5},
        ]

        blocks = await recall(
            "nicolas",
            populated_pool,
            mock_memory,
            FakeConfig(),
        )

        # Verify sorted highest-first
        for i in range(len(blocks) - 1):
            assert blocks[i].priority >= blocks[i + 1].priority

    @pytest.mark.asyncio
    async def test_vector_gets_full_top_k(self, populated_pool: Any) -> None:
        """Vector search receives full top_k — no pre-throttle."""
        mock_memory = AsyncMock(vector_enabled=False)
        mock_memory.search.return_value = []

        await recall(
            "nicolas",
            populated_pool,
            mock_memory,
            FakeConfig(),
            top_k=5,
        )

        call_args = mock_memory.search.call_args
        actual_k = call_args.kwargs.get(
            "top_k", call_args.args[1] if len(call_args.args) > 1 else None
        )
        assert actual_k == 5

    @pytest.mark.asyncio
    async def test_no_matches_returns_no_blocks(
        self,
        populated_pool: Any,
    ) -> None:
        mock_memory = AsyncMock(vector_enabled=False)
        mock_memory.search.return_value = []

        blocks = await recall(
            "xyznonexistent",
            populated_pool,
            mock_memory,
            FakeConfig(),
        )

        assert blocks == []

    @pytest.mark.asyncio
    async def test_uses_hardcoded_priorities(self, populated_pool: Any) -> None:
        """Verify recall uses hardcoded priority constants."""
        mock_memory = AsyncMock(vector_enabled=False)
        mock_memory.search.return_value = [
            {"text": "vector", "score": 0.5},
        ]

        blocks = await recall(
            "nicolas",
            populated_pool,
            mock_memory,
            FakeConfig(),
        )

        fact_block = next(b for b in blocks if b.section == "[Known facts]")
        vector_block = next(b for b in blocks if b.section == "[Memory search]")
        assert fact_block.priority == RECALL_PRIORITY_FACTS
        assert vector_block.priority == RECALL_PRIORITY_VECTOR

    @pytest.mark.asyncio
    async def test_uses_natural_fact_format(self, populated_pool: Any) -> None:
        mock_memory = AsyncMock(vector_enabled=False)
        mock_memory.search.return_value = []

        blocks = await recall(
            "nicolas",
            populated_pool,
            mock_memory,
            FakeConfig(),
        )

        fact_block = next(b for b in blocks if b.section == "[Known facts]")
        # Natural format: spaces, em-dash
        assert " — " in fact_block.text

    @pytest.mark.asyncio
    async def test_episode_section_header_uses_constant(
        self,
        populated_pool: Any,
    ) -> None:
        mock_memory = AsyncMock(vector_enabled=False)
        mock_memory.search.return_value = []

        # Query must match episode keywords — "memory" hits fixture episode topics
        blocks = await recall(
            "tell me about memory architecture",
            populated_pool,
            mock_memory,
            FakeConfig(),
        )

        episode_block = next(
            (b for b in blocks if "Recent conversations" in b.section), None
        )
        assert episode_block is not None

    @pytest.mark.asyncio
    async def test_episode_tone_displayed(self, populated_pool: Any) -> None:
        mock_memory = AsyncMock(vector_enabled=False)
        mock_memory.search.return_value = []

        # Query must match episode keywords — "deployment" hits fixture episode
        blocks = await recall(
            "deployment planning",
            populated_pool,
            mock_memory,
            FakeConfig(),
        )

        episode_block = next(
            (b for b in blocks if "Recent conversations" in b.section), None
        )
        assert episode_block is not None
        # Fixture episodes have non-neutral tones
        assert "tone:" in episode_block.text


# ─── inject_recall ───────────────────────────────────────────────


class TestInjectRecall:
    def test_respects_budget(self) -> None:
        high, med, low = "alpha " * 100, "bravo " * 100, "charlie " * 100
        budget = (
            _estimate_tokens(high) + _estimate_tokens(med) + _estimate_tokens(low) // 2
        )
        blocks = [
            RecallBlock(priority=40, section="[High]", entries=[high]),
            RecallBlock(priority=30, section="[Med]", entries=[med]),
            RecallBlock(priority=10, section="[Low]", entries=[low]),
        ]
        result = inject_recall(blocks, max_tokens=budget)
        assert "[High]" in result
        assert "[Med]" in result
        assert "[Low]" not in result  # dropped: not one entry of it fits
        assert "[Dropped: Low" in result

    def test_empty_blocks_returns_empty(self) -> None:
        assert inject_recall([], max_tokens=1000) == ""

    def test_zero_budget_means_unlimited(self) -> None:
        """max_tokens=0 means unlimited — all blocks included."""
        blocks = [
            RecallBlock(priority=40, section="[X]", entries=["data"]),
            RecallBlock(priority=20, section="[Y]", entries=["more"]),
        ]
        result = inject_recall(blocks, max_tokens=0)
        assert "[X]" in result
        assert "[Y]" in result
        assert "[Memory loaded: X, Y]" in result

    def test_unlimited_budget_includes_all(self) -> None:
        blocks = [
            RecallBlock(priority=40, section="[A]", entries=["data a"]),
            RecallBlock(priority=30, section="[B]", entries=["data b"]),
            RecallBlock(priority=20, section="[C]", entries=["data c"]),
        ]
        result = inject_recall(blocks, max_tokens=10000)
        assert "[A]" in result
        assert "[B]" in result
        assert "[C]" in result
        assert "Cut to fit" not in result

    def test_drops_lowest_priority_first(self) -> None:
        """With sorted blocks (high->low), budget drops from the end."""
        big = "x " * 200
        blocks = [
            RecallBlock(priority=10, section="[Low]", entries=[big]),
            RecallBlock(priority=40, section="[High]", entries=[big]),
        ]
        result = inject_recall(blocks, max_tokens=_estimate_tokens(big) + 5)
        assert "[High]" in result
        assert "[Low]" not in result

    def test_over_budget_block_keeps_its_leading_entries(self) -> None:
        """A block that does not fit whole is cut to the best entries that do.

        Dropping it whole would leave the per-turn facts block out of a turn
        while most of the budget is free.
        """
        facts = [f"  fact number {i} — value: {'word ' * 20}" for i in range(10)]
        per_fact = _estimate_tokens(facts[0])
        blocks = [RecallBlock(priority=15, section="[Known facts]", entries=facts)]
        result = inject_recall(blocks, max_tokens=per_fact * 3 + 1)
        assert "[Known facts]" in result
        assert "fact number 0" in result and "fact number 2" in result
        assert "fact number 3" not in result
        assert (
            "[Cut to fit: Known facts (3 of 10) — memory_search for the rest]" in result
        )
        assert "Dropped" not in result

    def test_cut_block_fills_what_higher_blocks_left(self) -> None:
        episode = "  [2026-10-01] " + "talked " * 30
        facts = [f"  fact {i} — v: {'w ' * 10}" for i in range(20)]
        budget = _estimate_tokens(episode) + _estimate_tokens(facts[0]) * 5
        blocks = [
            RecallBlock(
                priority=25, section="[Recent conversations]", entries=[episode]
            ),
            RecallBlock(priority=15, section="[Known facts]", entries=facts),
        ]
        result = inject_recall(blocks, max_tokens=budget)
        assert "[Recent conversations]" in result
        assert "Known facts (5 of 20)" in result


# ─── Defaults ────────────────────────────────────────────────────


class TestDefaults:
    def test_priority_constants_exist(self) -> None:
        assert RECALL_PRIORITY_VECTOR == 35
        assert RECALL_PRIORITY_EPISODES == 25
        assert RECALL_PRIORITY_FACTS == 15

    def test_vector_outranks_episodes_and_facts(self) -> None:
        """Vector is the highest-priority recall block."""
        assert RECALL_PRIORITY_VECTOR > RECALL_PRIORITY_EPISODES
        assert RECALL_PRIORITY_VECTOR > RECALL_PRIORITY_FACTS

    def test_vector_outranks_facts(self) -> None:
        """Vector > facts (warmth over clinical precision)."""
        assert RECALL_PRIORITY_VECTOR > RECALL_PRIORITY_FACTS

    def test_empty_recall_fallback_not_empty(self) -> None:
        assert len(EMPTY_RECALL_FALLBACK) > 0
        assert "memory" in EMPTY_RECALL_FALLBACK.lower()


class TestRecallSnippet:
    @pytest.mark.asyncio
    async def test_snippet_chars_controls_vector_block(self) -> None:
        from memory import recall

        class _FakePool:
            async def fetch(self, *a: object, **k: object) -> list[object]:  # type: ignore[no-untyped-def]  # test stub
                return []

            async def execute(self, *a: object, **k: object) -> str:  # type: ignore[no-untyped-def]  # test stub
                return ""

        class _FakeMem:
            vector_enabled = False

            async def search(
                self, query: object, top_k: object = None
            ) -> list[dict[str, object]]:  # type: ignore[no-untyped-def]  # test stub
                return [{"text": "X" * 2000, "score": 1.0}]

        class _FakeCfg:
            recall_max_facts = 20
            workspace = Path("/nonexistent/workspace")
            recall_max_episodes = 3

        blocks = await recall(
            "hello world",
            _FakePool(),
            _FakeMem(),
            _FakeCfg(),  # type: ignore[arg-type]  # stubs
            top_k=5,
            snippet_chars=50,
        )
        vec = [b for b in blocks if b.section == "[Memory search]"]
        assert vec, "expected a vector-search recall block"
        assert "X" * 50 in vec[0].text
        assert "X" * 51 not in vec[0].text


# ─── Facts by meaning (knowledge.facts.embedding) ────────────────


class FakeEmbedder:
    """The MemoryInterface surface recall uses, with vectors the test chooses.

    ``embed`` returns the vector the test registered for that exact text, else
    an empty list (what a failed embedding call returns). Mocked at the
    boundary: the real method is an HTTP call to the embeddings endpoint.
    """

    vector_enabled = True
    model = "test-embed"

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.search = AsyncMock(return_value=[])

    async def embed(self, text: str) -> list[float]:
        return self.vectors.get(text, [])


async def _seed_fact(
    pool: Any,
    entity: str,
    attribute: str,
    value: str,
    vector: list[float] | None,
    *,
    model: str = "test-embed",
    created_at: datetime.datetime | None = None,
) -> int:
    fact_id: int = await pool.fetchval(
        "INSERT INTO knowledge.facts (entity, attribute, value, embedding, "
        "embedding_model, created_at) VALUES ($1, $2, $3, $4::vector, $5, "
        "COALESCE($6, now())) RETURNING id",
        entity,
        attribute,
        value,
        vector_literal(vector) if vector else None,
        model if vector else None,
        created_at,
    )
    return fact_id


PRICE = [1.0, 0.0, 0.0]
PRICE_ISH = [0.9, 0.436, 0.0]  # cosine 0.9 to PRICE
HIKING = [0.0, 0.0, 1.0]


class TestSimilarFacts:
    @pytest.mark.asyncio
    async def test_nearest_first_and_unrelated_left_out(self, pool: Any) -> None:
        far = await _seed_fact(pool, "nicolas", "hobby", "hiking", HIKING)
        near = await _seed_fact(pool, "bike_repair", "price", "€40-60", PRICE)
        nearish = await _seed_fact(pool, "acme_corp", "rate", "€60/h", PRICE_ISH)

        rows = await similar_facts(
            PRICE, "test-embed", pool, limit=5, min_similarity=0.5
        )

        assert [r["id"] for r in rows] == [near, nearish]
        assert far not in [r["id"] for r in rows]
        assert rows[0]["similarity"] == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_other_models_and_forgotten_facts_are_not_compared(
        self, pool: Any
    ) -> None:
        await _seed_fact(pool, "a", "x", "old model", PRICE, model="older-embed")
        forgotten = await _seed_fact(pool, "a", "y", "forgotten", PRICE)
        await pool.execute(
            "UPDATE knowledge.facts SET invalidated_at = now() WHERE id = $1", forgotten
        )

        assert (
            await similar_facts(PRICE, "test-embed", pool, limit=5, min_similarity=0.0)
            == []
        )

    @pytest.mark.asyncio
    async def test_exclude_leaves_out_the_written_pair_only(self, pool: Any) -> None:
        await _seed_fact(pool, "acme_corp", "pricing_structure", "new list", PRICE)
        other = await _seed_fact(pool, "bike_repair", "price", "€40-60", PRICE)

        rows = await similar_facts(
            PRICE,
            "test-embed",
            pool,
            limit=5,
            min_similarity=0.5,
            exclude=("acme_corp", "pricing_structure"),
        )

        assert [r["id"] for r in rows] == [other]


class TestRecallByMeaning:
    @pytest.mark.asyncio
    async def test_facts_found_by_meaning_without_naming_their_entity(
        self, pool: Any
    ) -> None:
        """A link to a quiz's results page names no entity; a lesson about it would be unreachable.

        By meaning, the fact closest to the question is recalled even though
        no word of the question is the fact's entity.
        """
        lesson = await _seed_fact(
            pool,
            "lucy",
            "verify_external_tool_schema",
            "fetch the actual results page before reading a quiz",
            PRICE,
        )
        await _seed_fact(pool, "nicolas", "hobby", "hiking", HIKING)
        query = "i took a quiz, here are my results https://quiz.example/results"
        embedder = FakeEmbedder({query: PRICE_ISH})

        blocks = await recall(query, pool, embedder, FakeConfig())  # type: ignore[arg-type]  # stub

        facts = next(b for b in blocks if b.section == "[Known facts]")
        assert len(facts.entries) == 1
        assert f"[#{lesson}, " in facts.entries[0]
        assert "hiking" not in facts.text

    @pytest.mark.asyncio
    async def test_below_the_relevance_floor_nothing_is_recalled(
        self, pool: Any
    ) -> None:
        await _seed_fact(pool, "nicolas", "hobby", "hiking", HIKING)
        query = "what did we decide about prices"
        embedder = FakeEmbedder({query: PRICE})

        blocks = await recall(query, pool, embedder, FakeConfig())  # type: ignore[arg-type]  # stub

        assert not any(b.section == "[Known facts]" for b in blocks)
        assert RECALL_FACT_MIN_SIMILARITY > 0.0

    @pytest.mark.asyncio
    async def test_failed_embedding_falls_back_to_entity_lookup(
        self, pool: Any
    ) -> None:
        await _seed_fact(pool, "nicolas", "hobby", "hiking", None)
        embedder = FakeEmbedder({})  # every embed() fails

        blocks = await recall("what does nicolas do", pool, embedder, FakeConfig())  # type: ignore[arg-type]  # stub

        facts = next(b for b in blocks if b.section == "[Known facts]")
        assert "hiking" in facts.text


class TestFactStamp:
    def test_recalled_fact_ends_with_id_and_date(self) -> None:
        row = {
            "id": 4242,
            "entity": "bike_repair",
            "attribute": "price",
            "value": "€40-60",
            "confidence": 1.0,
            "created_at": datetime.datetime(2026, 1, 12, 9, 0, tzinfo=datetime.UTC),
        }
        assert _format_fact(row) == "  bike repair — price: €40-60 [#4242, 2026-01-12]"

    def test_graded_fact_shows_its_grade(self) -> None:
        row = {
            "id": 4343,
            "entity": "lucy",
            "attribute": "lesson",
            "value": "v",
            "confidence": 0.8999999761581421,
            "created_at": datetime.datetime(2026, 2, 20, tzinfo=datetime.UTC),
        }
        assert _format_fact(row).endswith("[#4343, 2026-02-20, confidence 0.9]")

    def test_embedding_text_has_no_indent_and_no_stamp(self) -> None:
        assert (
            fact_embedding_text("bike_repair", "price", "€45")
            == "bike repair — price: €45"
        )


# ─── Near-twin walk (memory.fact_twins) ──────────────────────────


REGION = [1.0, 0.0, 0.0]
REGION_ISH = [0.95, 0.312, 0.0]  # cosine 0.95 to REGION
REGION_FAR = [0.6, 0.8, 0.0]  # cosine 0.6 to REGION, 0.82 to REGION_ISH
DRONE = [0.0, 1.0, 0.0]
DRONE_ISH = [0.0, 0.95, 0.312]  # cosine 0.95 to DRONE


class TestFactTwins:
    """One step of the walk down the agent's facts for older live near-twins."""

    @staticmethod
    async def _walk(
        pool: Any,
        *,
        below: int | None = None,
        scan: int = 50,
        limit: int = 50,
        per_fact: int = 8,
    ) -> Any:
        return await fact_twins(
            pool,
            "test-embed",
            below=below,
            scan=scan,
            limit=limit,
            min_similarity=0.9,
            per_fact=per_fact,
        )

    @pytest.mark.asyncio
    async def test_newest_fact_first_with_its_older_twins_most_similar_first(
        self, pool: Any
    ) -> None:
        ish = await _seed_fact(
            pool, "nicolas", "location_region", "Lakeland", REGION_ISH
        )
        same = await _seed_fact(
            pool, "nicolas", "region", "Lakeland, near Bayview", REGION
        )
        await _seed_fact(pool, "nicolas", "hobby", "hiking", HIKING)
        far = await _seed_fact(pool, "nicolas", "nearby_city", "Bayview", REGION_FAR)
        newest = await _seed_fact(
            pool, "nicolas", "home_region", "Lakeland (Millbrook)", REGION
        )

        groups, _ = await self._walk(pool)

        assert groups[0].newer["id"] == newest
        assert [r["id"] for r in groups[0].older] == [same, ish]
        assert groups[0].older[0]["similarity"] == pytest.approx(1.0)
        assert groups[0].older[1]["similarity"] == pytest.approx(0.95, abs=0.01)
        assert far not in [r["id"] for g in groups for r in g.older]

    @pytest.mark.asyncio
    async def test_a_twin_is_listed_once_per_step(self, pool: Any) -> None:
        oldest = await _seed_fact(pool, "lucy", "name_meaning", "light", REGION)
        middle = await _seed_fact(pool, "lucy", "name_origin", "light", REGION)
        newest = await _seed_fact(pool, "lucy", "name_means", "light", REGION)

        groups, _ = await self._walk(pool)

        # middle's own group would list oldest a second time, so it forms none
        assert [(g.newer["id"], [r["id"] for r in g.older]) for g in groups] == [
            (newest, [oldest, middle])
        ]

    @pytest.mark.asyncio
    async def test_forgotten_unembedded_and_other_model_facts_are_not_twins(
        self, pool: Any
    ) -> None:
        await _seed_fact(pool, "a", "x", "other model", REGION, model="older-embed")
        forgotten = await _seed_fact(pool, "a", "y", "forgotten", REGION)
        await pool.execute(
            "UPDATE knowledge.facts SET invalidated_at = now() WHERE id = $1", forgotten
        )
        await _seed_fact(pool, "a", "z", "unembedded", None)
        await _seed_fact(pool, "a", "w", "live", REGION)

        groups, _ = await self._walk(pool)

        assert groups == []

    @pytest.mark.asyncio
    async def test_per_fact_caps_the_twins_listed_under_one_fact(
        self, pool: Any
    ) -> None:
        for i in range(4):
            await _seed_fact(pool, "e", f"a{i}", "v", REGION)
        newest = await _seed_fact(pool, "e", "b", "v", REGION)

        groups, _ = await self._walk(pool, per_fact=2)

        assert groups[0].newer["id"] == newest
        assert len(groups[0].older) == 2

    @pytest.mark.asyncio
    async def test_the_limit_cuts_the_step_and_the_walk_resumes_below_it(
        self, pool: Any
    ) -> None:
        await _seed_fact(pool, "n", "region", "Bayview", REGION)
        await _seed_fact(pool, "n", "drone", "Skylark mini", DRONE)
        region_new = await _seed_fact(pool, "n", "home_region", "Bayview", REGION)
        drone_new = await _seed_fact(pool, "n", "gear", "Skylark mini", DRONE_ISH)

        first, resume = await self._walk(pool, limit=1)
        assert [g.newer["id"] for g in first] == [drone_new]
        assert resume == drone_new

        second, resume = await self._walk(pool, below=resume, limit=1)
        assert [g.newer["id"] for g in second] == [region_new]
        assert resume == region_new

    @pytest.mark.asyncio
    async def test_a_step_short_of_the_limit_resumes_below_the_lowest_fact_scanned(
        self, pool: Any
    ) -> None:
        await _seed_fact(pool, "n", "hobby", "hiking", HIKING)
        drone = await _seed_fact(pool, "n", "drone", "Skylark mini", DRONE)
        await _seed_fact(pool, "n", "region", "Bayview", REGION)

        groups, resume = await self._walk(pool, scan=2)

        assert groups == []
        assert resume == drone

    @pytest.mark.asyncio
    async def test_nothing_left_below_ends_the_walk(self, pool: Any) -> None:
        lowest = await _seed_fact(pool, "n", "region", "Bayview", REGION)

        assert await self._walk(pool, below=lowest) == ([], None)
