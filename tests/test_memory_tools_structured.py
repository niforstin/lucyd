"""Tests for tools/memory_write.py — memory_write, memory_forget, record_episode."""

import datetime
import re

import pytest

from memory import fact_embedding_text, vector_literal
from pipeline import _neighbours_left_live
from tools.memory_write import (
    TOOLS,
    configure,
    handle_memory_forget,
    handle_memory_write,
    handle_record_episode,
)

# Match conftest.py constants — defined locally to avoid importing conftest as a module.


@pytest.fixture
async def mem_pool(pool):
    """asyncpg pool configured into the memory_write module."""
    configure(
        pool=pool,
    )
    yield pool
    configure(
        pool=None,
    )


@pytest.fixture
async def seeded_pool(mem_pool):
    """Pool with pre-existing facts and aliases for update/forget tests."""
    await mem_pool.execute(
        "INSERT INTO knowledge.facts (entity, attribute, value, confidence, source_session) "
        "VALUES ($1, $2, $3, $4, $5)",
        "nicolas",
        "lives_in",
        "Spain",
        0.9,
        "test",
    )
    await mem_pool.execute(
        "INSERT INTO knowledge.facts (entity, attribute, value, confidence, source_session) "
        "VALUES ($1, $2, $3, $4, $5)",
        "lucy",
        "role",
        "companion",
        1.0,
        "test",
    )
    # Alias for resolution test
    await mem_pool.execute(
        "INSERT INTO knowledge.entity_aliases (alias, canonical) VALUES ($1, $2)",
        "nic",
        "nicolas",
    )
    return mem_pool


class FakeEmbedder:
    """MemoryInterface's embedding surface, with vectors the test chooses.

    Mocked at the boundary (the real ``embed`` is an HTTP call). A text with
    no registered vector embeds to ``[]``, which is what a failed call returns.
    """

    vector_enabled = True
    model = "test-embed"

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.calls: list[str] = []

    async def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        return self.vectors.get(text, [])


PRICE = [1.0, 0.0, 0.0]
PRICE_ISH = [0.9, 0.436, 0.0]  # cosine 0.9 to PRICE
HIKING = [0.0, 0.0, 1.0]


def _untagged(result: str) -> str:
    """A write result without the ``[#id; retired …]`` its first line opens with (TestWriteNamesItsRow)."""
    return re.sub(r"^(Stored|Updated|Already known) \[[^\]]*\]: ", r"\1: ", result)


async def _seed(pool, entity, attribute, value, vector, created=None):
    return await pool.fetchval(
        "INSERT INTO knowledge.facts (entity, attribute, value, embedding, "
        "embedding_model, created_at) VALUES ($1, $2, $3, $4::vector, 'test-embed', "
        "COALESCE($5, now())) RETURNING id",
        entity,
        attribute,
        value,
        vector_literal(vector),
        created,
    )


@pytest.fixture
async def embedded_pool(pool):
    """memory_write wired to a pool and an embedder the test fills in."""
    embedder = FakeEmbedder({})
    configure(pool=pool, memory=embedder)
    yield pool, embedder
    configure(pool=None)


class TestWriteNamesNearbyFacts:
    """The write that replaces a fact shows the facts it may replace.

    A new price list stored under a new name (acme_systems.pricing_structure)
    leaves the facts stating the old prices live under other names
    (consulting_hour.price, .price_range, …) unless the write names them; a
    write that says only "Stored:" never reaches them.
    """

    @pytest.mark.asyncio
    async def test_write_lists_the_live_facts_closest_in_meaning(self, embedded_pool):
        pool, embedder = embedded_pool
        old = await _seed(
            pool,
            "consulting_hour",
            "price",
            "€120-140",
            PRICE_ISH,
            datetime.datetime(2026, 5, 31, tzinfo=datetime.UTC),
        )
        unrelated = await _seed(pool, "nicolas", "hobby", "hiking", HIKING)
        value = "Consulting hour €180"
        embedder.vectors[
            fact_embedding_text("acme_systems", "pricing_structure", value)
        ] = PRICE

        result = await handle_memory_write("acme_systems", "pricing_structure", value)

        assert _untagged(result).startswith("Stored: acme_systems.pricing_structure\n")
        assert "memory_forget(ids=[…])" in result
        assert f"consulting hour — price: €120-140 [#{old}, 2026-05-31]" in result
        assert f"#{unrelated}" not in result

    @pytest.mark.asyncio
    async def test_written_fact_is_stored_with_its_embedding(self, embedded_pool):
        pool, embedder = embedded_pool
        embedder.vectors[fact_embedding_text("nicolas", "hobby", "hiking")] = HIKING

        await handle_memory_write("nicolas", "hobby", "hiking")

        row = await pool.fetchrow(
            "SELECT embedding::text AS e, embedding_model FROM knowledge.facts "
            "WHERE entity = 'nicolas' AND attribute = 'hobby' AND invalidated_at IS NULL"
        )
        assert row["embedding_model"] == "test-embed"
        assert row["e"] == "[0,0,1]"

    @pytest.mark.asyncio
    async def test_the_written_pair_itself_is_not_listed(self, embedded_pool):
        pool, embedder = embedded_pool
        await _seed(pool, "consulting_hour", "price", "€120-140", PRICE)
        embedder.vectors[fact_embedding_text("consulting_hour", "price", "€180")] = (
            PRICE
        )

        result = await handle_memory_write("consulting_hour", "price", "€180")

        assert _untagged(result).startswith(
            "Updated: consulting_hour.price (was: €120-140)"
        )
        assert "Live facts closest" not in result

    @pytest.mark.asyncio
    async def test_failed_embedding_still_stores_and_names_nothing(self, embedded_pool):
        pool, _ = embedded_pool
        await _seed(pool, "consulting_hour", "price", "€120-140", PRICE)

        result = await handle_memory_write("acme_systems", "pricing_structure", "€180")

        assert _untagged(result) == "Stored: acme_systems.pricing_structure"
        row = await pool.fetchrow(
            "SELECT embedding, embedding_model FROM knowledge.facts "
            "WHERE attribute = 'pricing_structure'"
        )
        assert row["embedding"] is None and row["embedding_model"] is None

    @pytest.mark.asyncio
    async def test_without_an_embedder_the_write_is_unchanged(self, mem_pool):
        result = await handle_memory_write("nicolas", "hobby", "hiking")
        assert _untagged(result) == "Stored: nicolas.hobby"


# Unit vectors in three dimensions: a fact seeded at near(axis, s) sits at
# cosine s to that axis and at 0 to the other, so a test sets exactly which
# search (the whole value's or one claim's) can reach it, and how close.
WHOLE = [1.0, 0.0, 0.0]
CLAIM = [0.0, 1.0, 0.0]


def near(axis, s):
    rest = (1 - s * s) ** 0.5
    return [s, 0.0, rest] if axis is WHOLE else [0.0, s, rest]


TALKS = "acme_systems", "november_talks"
TALKS_VALUE = "The talks run on three Wednesdays in November. Each one takes up to 250 seats on Evently."
TALKS_CLAIMS = (
    "The talks run on three Wednesdays in November.",
    "Each one takes up to 250 seats on Evently.",
)


class TestWriteSearchesEachClaim:
    """A paragraph is searched sentence by sentence as well as whole.

    A paragraph's embedding sits nearer other paragraphs than the short fact
    one of its sentences replaces: a short fact restating one sentence of a
    longer fact often sits under the 0.65 bar to it, the more so the more
    sentences the paragraph has, so an old short fact (a cap of 10-15 seats
    per talk) stays live beside the new paragraph that replaces it.
    """

    def _register(self, embedder, whole, *claims):
        embedder.vectors[fact_embedding_text(*TALKS, TALKS_VALUE)] = whole
        for text, vector in zip(TALKS_CLAIMS, claims):
            embedder.vectors[fact_embedding_text(*TALKS, text)] = vector

    @pytest.mark.asyncio
    async def test_a_short_fact_one_sentence_restates_is_listed(self, embedded_pool):
        pool, embedder = embedded_pool
        cap = await _seed(
            pool, "evently", "capacity", "10-15 seats per talk", near(CLAIM, 0.9)
        )
        # The first sentence embeds like the whole value, so its search would
        # find the stored fact itself were the written pair not left out.
        self._register(embedder, WHOLE, WHOLE, CLAIM)

        result = await handle_memory_write(*TALKS, TALKS_VALUE)

        assert f"evently — capacity: 10-15 seats per talk [#{cap}," in result
        assert "acme systems — november talks:" not in result
        assert sorted(embedder.calls) == sorted(
            fact_embedding_text(*TALKS, text) for text in (TALKS_VALUE, *TALKS_CLAIMS)
        )

    @pytest.mark.asyncio
    async def test_a_single_sentence_value_is_embedded_once(self, embedded_pool):
        _, embedder = embedded_pool
        value = "Consulting hour €180 (e.g. for one founder), paid ahead by card."
        embedder.vectors[fact_embedding_text("consulting_hour", "price", value)] = WHOLE

        await handle_memory_write("consulting_hour", "price", value)

        assert embedder.calls == [
            fact_embedding_text("consulting_hour", "price", value)
        ]

    @pytest.mark.asyncio
    async def test_the_eight_nearest_across_all_searches_are_listed(
        self, embedded_pool
    ):
        pool, embedder = embedded_pool
        by_whole = {
            s: await _seed(pool, "w", f"a{s}", f"whole {s}", near(WHOLE, s))
            for s in (0.99, 0.95, 0.9, 0.8, 0.7)
        }
        by_claim = {
            s: await _seed(pool, "c", f"a{s}", f"claim {s}", near(CLAIM, s))
            for s in (0.98, 0.93, 0.85, 0.75, 0.66)
        }
        self._register(embedder, WHOLE, [], CLAIM)

        result = await handle_memory_write(*TALKS, TALKS_VALUE)

        listed = [int(i) for i in re.findall(r"\[#(\d+),", result)]
        assert listed == [
            by_whole[0.99],
            by_claim[0.98],
            by_whole[0.95],
            by_claim[0.93],
            by_whole[0.9],
            by_claim[0.85],
            by_whole[0.8],
            by_claim[0.75],
        ]

    @pytest.mark.asyncio
    async def test_a_fact_both_searches_reach_is_listed_once(self, embedded_pool):
        pool, embedder = embedded_pool
        both = await _seed(
            pool, "evently", "plan", "talks on Evently", [0.75, 0.66, 0.0]
        )
        self._register(embedder, WHOLE, [], CLAIM)

        result = await handle_memory_write(*TALKS, TALKS_VALUE)

        assert result.count(f"[#{both},") == 1

    @pytest.mark.asyncio
    async def test_failed_claim_embeddings_leave_the_whole_value_list(
        self, embedded_pool
    ):
        pool, embedder = embedded_pool
        old = await _seed(
            pool,
            "evently",
            "plan",
            "talks on Evently",
            near(WHOLE, 0.9),
            datetime.datetime(2026, 6, 5, tzinfo=datetime.UTC),
        )
        self._register(embedder, WHOLE)  # every sentence's embed() fails

        result = await handle_memory_write(*TALKS, TALKS_VALUE)

        assert result.endswith(f"evently — plan: talks on Evently [#{old}, 2026-06-05]")
        assert len(embedder.calls) == 3


class TestForgetByIds:
    @pytest.mark.asyncio
    async def test_ids_are_retired_and_each_is_named(self, mem_pool):
        a = await _seed(mem_pool, "consulting_hour", "price", "€120-140", PRICE)
        b = await _seed(mem_pool, "trade_workshop", "price_per_seat", "€320", PRICE)

        result = await handle_memory_forget(ids=[a, b])

        assert result == (
            f"Forgotten: #{a} consulting_hour.price = €120-140\n"
            f"Forgotten: #{b} trade_workshop.price_per_seat = €320"
        )
        live = await mem_pool.fetchval(
            "SELECT count(*) FROM knowledge.facts WHERE invalidated_at IS NULL"
        )
        assert live == 0

    @pytest.mark.asyncio
    async def test_already_forgotten_and_unknown_ids_are_told_apart(self, mem_pool):
        a = await _seed(mem_pool, "consulting_hour", "price", "€120-140", PRICE)
        await handle_memory_forget(ids=[a])

        result = await handle_memory_forget(ids=[a, 999999])

        assert result == f"Already forgotten: #{a}\nNo fact #999999"

    @pytest.mark.asyncio
    async def test_ids_and_a_key_together_are_refused(self, seeded_pool):
        result = await handle_memory_forget("nicolas", "lives_in", ids=[1])
        assert result.startswith("Error:")
        live = await seeded_pool.fetchval(
            "SELECT count(*) FROM knowledge.facts WHERE entity = 'nicolas' AND invalidated_at IS NULL"
        )
        assert live == 1

    @pytest.mark.asyncio
    async def test_nothing_named_is_refused(self, mem_pool):
        result = await handle_memory_forget()
        assert result.startswith("Error: name the facts to forget")


JUNE = datetime.datetime(2026, 6, 5, tzinfo=datetime.UTC)


async def _seed_june_cap(pool):
    """The two June facts carrying the 10–15-seat cap."""
    capacity = await _seed(
        pool,
        "evently",
        "capacity_signal",
        "limited capacity of 10–15 spots signals quality over scale",
        HIKING,
        JUNE,
    )
    tactics = await _seed(
        pool,
        "exclusivity_strategy",
        "online_tactics",
        "limited capacity on Evently (10–15 spots), waitlist before public "
        "launch, private/unlisted sessions accessible only via invitation code",
        HIKING,
        JUNE,
    )
    return capacity, tactics


def _cap_question(capacity, tactics):
    """An open question's value, naming the June cap facts by their ids."""
    return (
        "Found in the 2026-10-09 14:00 pass, updated 20:00: plans.md's Evently line still "
        "says live capacity is kept deliberately small, 10–15 spots per talk, to signal "
        f"quality over scale (a June 2026 rule, also in facts #{capacity}/#{tactics}). The "
        "newsletter goes to ~900 readers and invites to three talks (Nov 3/10/17), so a "
        "10–15 cap per talk means 30–45 seats in total. Whether the cap still stands is the "
        "user's call; held as an open question, not yet asked as of Oct 9 evening."
    )


class TestForgetNamesCitedFacts:
    """Forgetting a fact that names live facts by id shows those facts.

    Forgetting an open question (whether an old cap of 10–15 seats per talk
    still stands, once the user has set a new one) that names the two facts
    carrying the old cap by id must show them: a forget that answers only
    "Forgotten:", beside new writes that list neither (under the neighbour
    bar), leaves both live.
    """

    @pytest.mark.asyncio
    async def test_forgetting_the_cap_question_names_the_june_cap_facts(self, mem_pool):
        capacity, tactics = await _seed_june_cap(mem_pool)
        question = await _seed(
            mem_pool,
            "acme_systems",
            "evently_capacity_vs_letter_volume",
            _cap_question(capacity, tactics),
            PRICE,
        )

        result = await handle_memory_forget(ids=[question])

        assert result.startswith(
            f"Forgotten: #{question} acme_systems.evently_capacity_vs_letter_volume = "
        )
        assert "memory_forget(ids=[…])" in result
        assert (
            f"evently — capacity signal: limited capacity of 10–15 spots signals quality "
            f"over scale [#{capacity}, 2026-06-05]"
        ) in result
        assert f"[#{tactics}, 2026-06-05]" in result
        live = await mem_pool.fetchval(
            "SELECT count(*) FROM knowledge.facts WHERE id = ANY($1::int[]) "
            "AND invalidated_at IS NULL",
            [capacity, tactics],
        )
        assert live == 2

    @pytest.mark.asyncio
    async def test_forget_by_key_names_the_cited_facts(self, mem_pool):
        capacity, tactics = await _seed_june_cap(mem_pool)
        await _seed(
            mem_pool,
            "acme_systems",
            "evently_capacity_vs_letter_volume",
            _cap_question(capacity, tactics),
            PRICE,
        )

        result = await handle_memory_forget(
            "acme_systems", "evently_capacity_vs_letter_volume"
        )

        assert result.startswith(
            "Forgotten: acme_systems.evently_capacity_vs_letter_volume\n"
        )
        assert f"[#{capacity}, 2026-06-05]" in result
        assert f"[#{tactics}, 2026-06-05]" in result

    @pytest.mark.asyncio
    async def test_a_cited_fact_that_is_not_live_is_not_named(self, mem_pool):
        capacity, tactics = await _seed_june_cap(mem_pool)
        await handle_memory_forget(ids=[capacity])
        question = await _seed(
            mem_pool,
            "acme_systems",
            "evently_capacity_vs_letter_volume",
            _cap_question(capacity, tactics),
            PRICE,
        )

        result = await handle_memory_forget(ids=[question, tactics])

        assert result == (
            f"Forgotten: #{question} acme_systems.evently_capacity_vs_letter_volume = "
            f"{_cap_question(capacity, tactics)}\n"
            f"Forgotten: #{tactics} exclusivity_strategy.online_tactics = limited capacity "
            "on Evently (10–15 spots), waitlist before public launch, private/unlisted sessions "
            "accessible only via invitation code"
        )

    @pytest.mark.asyncio
    async def test_a_number_past_the_id_range_is_not_read_as_a_fact_id(self, mem_pool):
        fact = await _seed(
            mem_pool, "order", "reference", "order #99999999999 and #0", PRICE
        )

        result = await handle_memory_forget(ids=[fact])

        assert (
            result == f"Forgotten: #{fact} order.reference = order #99999999999 and #0"
        )


# --- memory_write --------------------------------------------------------


class TestMemoryWrite:
    @pytest.mark.asyncio
    async def test_creates_new_fact(self, mem_pool):
        result = await handle_memory_write("nicolas", "favorite_color", "blue")
        assert result.startswith("Stored [#")
        assert "nicolas.favorite_color" in result

        row = await mem_pool.fetchrow(
            "SELECT confidence, source_session FROM knowledge.facts "
            "WHERE TRUE "
            "AND entity = 'nicolas' AND attribute = 'favorite_color' AND invalidated_at IS NULL",
        )
        assert row["confidence"] == 1.0
        assert row["source_session"] == ""  # stored outside a turn

    @pytest.mark.asyncio
    async def test_deduplicates_same_value(self, seeded_pool):
        result = await handle_memory_write("nicolas", "lives_in", "Spain")
        assert "Already known" in result

        count = await seeded_pool.fetchval(
            "SELECT COUNT(*) FROM knowledge.facts "
            "WHERE TRUE "
            "AND entity = 'nicolas' AND attribute = 'lives_in' AND invalidated_at IS NULL",
        )
        assert count == 1

    @pytest.mark.asyncio
    async def test_updates_changed_value(self, seeded_pool):
        result = await handle_memory_write("nicolas", "lives_in", "France")
        assert result.startswith("Updated [#")
        assert "was: Spain" in result

        # Old fact invalidated
        old = await seeded_pool.fetchrow(
            "SELECT invalidated_at FROM knowledge.facts WHERE value = 'Spain'",
        )
        assert old["invalidated_at"] is not None

        # New fact active
        new = await seeded_pool.fetchrow(
            "SELECT value FROM knowledge.facts "
            "WHERE TRUE "
            "AND entity = 'nicolas' AND attribute = 'lives_in' AND invalidated_at IS NULL",
        )
        assert new["value"] == "France"

    @pytest.mark.asyncio
    async def test_two_live_rows_are_folded_and_named(self, seeded_pool):
        """A write that answers 'Already known' on a pair the brief flagged as
        duplicates leaves both rows live; the write folds them and says so."""
        await seeded_pool.execute(
            "INSERT INTO knowledge.facts (entity, attribute, value, confidence, source_session) "
            "VALUES ($1, $2, $3, $4, $5)",
            "nicolas",
            "lives_in",
            "España",
            1.0,
            "test",
        )
        result = await handle_memory_write("nicolas", "lives_in", "Spain")
        assert _untagged(result).startswith("Updated: nicolas.lives_in (was: España)")
        assert "2 live rows folded into this one" in result
        live = await seeded_pool.fetch(
            "SELECT value FROM knowledge.facts WHERE entity = 'nicolas' "
            "AND attribute = 'lives_in' AND invalidated_at IS NULL",
        )
        assert [r["value"] for r in live] == ["Spain"]

    @pytest.mark.asyncio
    async def test_resolves_alias(self, seeded_pool):
        result = await handle_memory_write("nic", "age", "30")
        assert "nicolas.age" in result  # resolved from "nic" alias
        assert "(asked: nic)" in result  # the redirect is named, not silent

    @pytest.mark.asyncio
    async def test_normalizes_entity(self, mem_pool):
        result = await handle_memory_write("Uncle Charles", "relation", "uncle")
        assert "uncle_charles" in result
        assert "asked:" not in result  # normalization alone is not a redirect

    @pytest.mark.asyncio
    async def test_not_configured_returns_error(self):
        configure(
            pool=None,
        )
        result = await handle_memory_write("test", "attr", "val")
        assert "Error" in result

    @pytest.mark.asyncio
    async def test_explicit_confidence_stored(self, mem_pool):
        result = await handle_memory_write(
            "nicolas", "next_project_guess", "a workshop follow-up", confidence=0.7
        )
        assert result.startswith("Stored [#")
        assert "confidence 0.7" in result
        row = await mem_pool.fetchrow(
            "SELECT confidence FROM knowledge.facts "
            "WHERE entity = 'nicolas' AND attribute = 'next_project_guess' "
            "AND invalidated_at IS NULL",
        )
        assert row["confidence"] == pytest.approx(0.7)

    @pytest.mark.asyncio
    async def test_out_of_range_confidence_rejected(self, mem_pool):
        for bad in (0.0, -0.2, 1.5):
            result = await handle_memory_write(
                "nicolas", "attr_x", "val", confidence=bad
            )
            assert "Error" in result
        count = await mem_pool.fetchval(
            "SELECT COUNT(*) FROM knowledge.facts WHERE attribute = 'attr_x'",
        )
        assert count == 0

    @pytest.mark.asyncio
    async def test_same_value_regrade_reported(self, seeded_pool):
        # Seeded at 0.9; re-asserting the same value at default full confidence
        # is a graded re-assertion and upgrades the row in place.
        result = await handle_memory_write("nicolas", "lives_in", "Spain")
        assert "Already known" in result
        assert "confidence updated to 1" in result
        row = await seeded_pool.fetchrow(
            "SELECT confidence FROM knowledge.facts "
            "WHERE entity = 'nicolas' AND attribute = 'lives_in' "
            "AND invalidated_at IS NULL",
        )
        assert row["confidence"] == 1.0


# --- memory_forget -------------------------------------------------------


class TestWriteNamesItsRow:
    """memory_write's first line names the live row it leaves and every row it retired.

    A result that says only "Stored:" or "Updated:" leaves the close's neighbour re-ask unable to
    tell a fact the pass has just written from one it has not, and a pass unable to see which ids
    an update retired sends ids to memory_forget that are already gone.
    """

    @staticmethod
    async def _live_id(pool, entity, attribute):
        return await pool.fetchval(
            "SELECT id FROM knowledge.facts WHERE entity = $1 AND attribute = $2 "
            "AND invalidated_at IS NULL",
            entity,
            attribute,
        )

    @pytest.mark.asyncio
    async def test_a_new_fact_names_its_id(self, mem_pool):
        result = await handle_memory_write("nicolas", "hobby", "hiking")
        new = await self._live_id(mem_pool, "nicolas", "hobby")
        assert result == f"Stored [#{new}]: nicolas.hobby"

    @pytest.mark.asyncio
    async def test_an_update_names_the_new_row_and_the_one_it_retired(
        self, seeded_pool
    ):
        old = await self._live_id(seeded_pool, "nicolas", "lives_in")
        result = await handle_memory_write("nicolas", "lives_in", "France")
        new = await self._live_id(seeded_pool, "nicolas", "lives_in")
        assert new != old
        assert result.startswith(
            f"Updated [#{new}; retired #{old}]: nicolas.lives_in (was: Spain)"
        )

    @pytest.mark.asyncio
    async def test_a_fold_keeps_the_matching_row_and_names_the_other(self, seeded_pool):
        kept = await self._live_id(seeded_pool, "nicolas", "lives_in")
        other = await seeded_pool.fetchval(
            "INSERT INTO knowledge.facts (entity, attribute, value, confidence, source_session) "
            "VALUES ('nicolas', 'lives_in', 'España', 1.0, 'test') RETURNING id"
        )
        result = await handle_memory_write("nicolas", "lives_in", "Spain")
        assert result.startswith(
            f"Updated [#{kept}; retired #{other}]: nicolas.lives_in (was: España)"
        )

    @pytest.mark.asyncio
    async def test_the_pass_close_reads_the_rows_these_results_name(self, mem_pool):
        """The contract with pipeline._neighbours_left_live, end to end on real results."""
        first = await handle_memory_write("nicolas", "hobby", "hiking")
        old = await self._live_id(mem_pool, "nicolas", "hobby")
        second = await handle_memory_write("nicolas", "hobby", "climbing")
        new = await self._live_id(mem_pool, "nicolas", "hobby")
        third = (
            f"{await handle_memory_write('nicolas', 'sport', 'bouldering')}\n"
            "Live facts closest to it — any this one makes untrue or out of date, retire now "
            "with memory_forget(ids=[…]); leave the ones still true:\n"
            f"  nicolas — hobby: hiking [#{old}, 2026-10-17]\n"
            f"  nicolas — hobby: climbing [#{new}, 2026-10-17]\n"
            "  nicolas — gym: Boulderbar [#77, 2026-10-01]"
        )
        rows = [
            {
                "role": "tool_result",
                "results": [
                    {"tool_call_id": f"w{i}", "tool_name": "memory_write", "content": c}
                    for i, c in enumerate((first, second, third))
                ],
            }
        ]
        assert _neighbours_left_live(rows) == [77]

    @pytest.mark.asyncio
    async def test_an_unchanged_fact_names_the_live_row(self, mem_pool):
        await handle_memory_write("nicolas", "hobby", "hiking")
        live = await self._live_id(mem_pool, "nicolas", "hobby")
        assert await handle_memory_write("nicolas", "hobby", "hiking") == (
            f"Already known [#{live}]: nicolas.hobby"
        )
        assert await handle_memory_write(
            "nicolas", "hobby", "hiking", confidence=0.8
        ) == (f"Already known [#{live}]: nicolas.hobby (confidence updated to 0.8)")


class TestMemoryForget:
    @pytest.mark.asyncio
    async def test_sets_invalidated_at(self, seeded_pool):
        result = await handle_memory_forget("nicolas", "lives_in")
        assert "Forgotten:" in result
        assert "asked:" not in result  # direct name, no redirect to report

        row = await seeded_pool.fetchrow(
            "SELECT invalidated_at FROM knowledge.facts "
            "WHERE TRUE "
            "AND entity = 'nicolas' AND attribute = 'lives_in'",
        )
        assert row["invalidated_at"] is not None

    @pytest.mark.asyncio
    async def test_no_match_returns_not_found(self, seeded_pool):
        result = await handle_memory_forget("nicolas", "nonexistent_attr")
        assert "No current fact found" in result

    @pytest.mark.asyncio
    async def test_already_invalidated_distinguished_from_missing(self, seeded_pool):
        """A second forget reports the goal state, not a lookup failure.

        Both cases match zero rows; reporting them identically let the agent
        conclude the attribute name was wrong when the fact was already gone.
        """
        await handle_memory_forget("nicolas", "lives_in")

        result = await handle_memory_forget("nicolas", "lives_in")
        assert "Already forgotten:" in result
        assert "nicolas.lives_in" in result
        assert "(invalidated " in result
        assert "No current fact found" not in result

    @pytest.mark.asyncio
    async def test_resolves_alias(self, seeded_pool):
        result = await handle_memory_forget("nic", "lives_in")
        assert "Forgotten:" in result
        assert "nicolas" in result
        assert "(asked: nic)" in result  # the redirect is named, not silent

    @pytest.mark.asyncio
    async def test_not_found_names_redirect(self, seeded_pool):
        """The incident shape: a redirected forget that finds nothing must say
        which entity it actually looked under AND which one was asked, or the
        agent reads the miss as a wrong key on the entity it asked about."""
        result = await handle_memory_forget("nic", "launch_date")
        assert "No current fact found for nicolas.launch_date" in result
        assert "(asked: nic)" in result

    @pytest.mark.asyncio
    async def test_not_configured_returns_error(self):
        configure(
            pool=None,
        )
        result = await handle_memory_forget("test", "attr")
        assert "Error" in result


# --- user-entity pin (entity-alias-cycle-corruption) ---------------------


class _StubConfig:
    """Minimal stand-in: configure() only reads config.user_name."""

    def __init__(self, user_name: str) -> None:
        self.user_name = user_name


@pytest.fixture
async def cyclic_user_pool(mem_pool):
    """A fact under the user entity plus a nicolas <-> nicolas_doe
    alias 2-cycle, a shape a corrupted alias table can take. Without the pin,
    _resolve_entity('nicolas') would hop to nicolas_doe (no fact)."""
    await mem_pool.execute(
        "INSERT INTO knowledge.facts (entity, attribute, value, confidence, source_session) "
        "VALUES ($1, $2, $3, $4, $5)",
        "nicolas",
        "streaming_gear_arrived",
        "2026-05-28",
        0.9,
        "test",
    )
    await mem_pool.execute(
        "INSERT INTO knowledge.entity_aliases (alias, canonical) VALUES "
        "('nicolas', 'nicolas_doe'), ('nicolas_doe', 'nicolas')",
    )
    return mem_pool


class TestUserEntityPin:
    @pytest.mark.asyncio
    async def test_forget_user_fact_bypasses_cyclic_alias(self, cyclic_user_pool):
        configure(pool=cyclic_user_pool, config=_StubConfig("nicolas"))
        try:
            result = await handle_memory_forget("nicolas", "streaming_gear_arrived")
            assert "Forgotten: nicolas.streaming_gear_arrived" in result
            row = await cyclic_user_pool.fetchrow(
                "SELECT invalidated_at FROM knowledge.facts "
                "WHERE entity = 'nicolas' AND attribute = 'streaming_gear_arrived'",
            )
            assert row["invalidated_at"] is not None
        finally:
            configure(pool=None, config=None)

    @pytest.mark.asyncio
    async def test_write_user_fact_lands_on_user_entity(self, cyclic_user_pool):
        configure(pool=cyclic_user_pool, config=_StubConfig("nicolas"))
        try:
            result = await handle_memory_write("nicolas", "favorite_color", "black")
            assert "nicolas.favorite_color" in result
            exists = await cyclic_user_pool.fetchval(
                "SELECT 1 FROM knowledge.facts "
                "WHERE entity = 'nicolas' AND attribute = 'favorite_color' "
                "AND invalidated_at IS NULL",
            )
            assert exists == 1
        finally:
            configure(pool=None, config=None)

    @pytest.mark.asyncio
    async def test_non_user_entity_still_alias_resolves(self, cyclic_user_pool):
        # The pin must not interfere with ordinary alias resolution for other
        # entities — 'nic' still resolves through the alias table to 'nicolas'.
        await cyclic_user_pool.execute(
            "INSERT INTO knowledge.entity_aliases (alias, canonical) VALUES ('nic', 'nicolas')",
        )
        configure(pool=cyclic_user_pool, config=_StubConfig("nicolas"))
        try:
            result = await handle_memory_write("nic", "age", "30")
            assert "nicolas.age" in result
        finally:
            configure(pool=None, config=None)


# --- A correction kept as a scene ----------------------------------------

# A fact and an episode of the shape a maintenance pass writes although the
# protocol it was briefed with says "harvest the procedure, never the scene".
_PROCEDURE = (
    "Procedural lesson (2026-09-30): when the user shares a link to a puzzle/tool result "
    "(e.g. a puzzle-site URL with query params), don't infer the clue numbering or "
    "scoring scheme from a similarly-named but different source (pulled one site's "
    "numbering for another site's link) and build a reaction on guessed data. Fetch "
    "the actual page, or wait for the user's screenshot/confirmation, before reacting "
    "substantively."
)
_SCENE = (
    " Caught this time when the user sent the real screenshot and the first reaction "
    "turned out built on the wrong scheme entirely."
)
_EPISODE = (
    "Nicolas sent me a crossword link for fun late Wednesday night; I built a "
    "whole reaction off the wrong clue numbering (wrong site variant) before they "
    "caught it with a screenshot of their finished grid. Once corrected, the real answer "
    "— a twelve-letter word, solved in minutes — led to a genuinely good exchange."
)


class TestCorrectionScene:
    """memory_write and record_episode refuse a correction kept as a scene:
    what it taught is stored, who caught what is not."""

    @pytest.mark.asyncio
    async def test_a_fact_that_keeps_the_scene_is_refused_and_not_stored(
        self, mem_pool
    ):
        result = await handle_memory_write(
            "lucy",
            "verify_external_tool_schema_before_reacting",
            _PROCEDURE + _SCENE,
            confidence=0.9,
        )
        assert result.startswith("Error: Fact not stored")
        assert '"caught this"' in result
        assert await mem_pool.fetchval("SELECT count(*) FROM knowledge.facts") == 0

    @pytest.mark.asyncio
    async def test_the_procedure_from_the_same_correction_is_stored(self, mem_pool):
        result = await handle_memory_write(
            "lucy",
            "verify_external_tool_schema_before_reacting",
            _PROCEDURE,
            confidence=0.9,
        )
        assert _untagged(result).startswith(
            "Stored: lucy.verify_external_tool_schema_before_reacting"
        )
        assert (
            await mem_pool.fetchval(
                "SELECT value FROM knowledge.facts WHERE invalidated_at IS NULL",
            )
            == _PROCEDURE
        )

    @pytest.mark.asyncio
    async def test_an_episode_that_keeps_the_scene_is_refused_and_not_recorded(
        self, mem_pool
    ):
        result = await handle_record_episode(
            _EPISODE,
            topics=["crossword", "mistake and correction"],
            emotional_tone="playful, then genuinely reflective",
        )
        assert result.startswith("Error: Episode not recorded")
        assert '"caught it"' in result
        assert await mem_pool.fetchval("SELECT count(*) FROM knowledge.episodes") == 0

    @pytest.mark.asyncio
    async def test_the_episode_without_the_scene_is_recorded(self, mem_pool):
        summary = _EPISODE.replace(
            "; I built a whole reaction off the wrong clue numbering (wrong site "
            "variant) before they caught it with a screenshot of their finished grid. "
            "Once corrected, the real answer",
            "; the real answer",
        )
        result = await handle_record_episode(
            summary,
            topics=["crossword"],
            emotional_tone="playful",
        )
        assert result.startswith("Episode #")
        assert (
            await mem_pool.fetchval("SELECT summary FROM knowledge.episodes") == summary
        )

    @pytest.mark.parametrize(
        "value",
        [
            "that's on me — should have waited for the page",
            "It was on me to check the source",
            "my own miss, not the keeper's",
            "I owned it clean and moved on",
            "I botched the first read",
            "They caught me hedging on whether they had finished",
            "I got it wrong at first",
        ],
    )
    @pytest.mark.asyncio
    async def test_each_scene_phrase_such_writes_use_is_refused(self, mem_pool, value):
        assert (await handle_memory_write("lucy", "lesson", value)).startswith(
            "Error: Fact not stored"
        )

    @pytest.mark.parametrize(
        "value",
        [
            "has a messed up hand",
            "caught a cold after the mountain tour",
            "they rely on me for the morning hand-over",
        ],
    )
    @pytest.mark.asyncio
    async def test_text_with_no_scene_phrase_is_stored(self, mem_pool, value):
        assert (await handle_memory_write("nicolas", "note", value)).startswith(
            "Stored [#"
        )


# --- Tool Definitions ----------------------------------------------------


class TestToolDefinitions:
    def test_three_tools_registered(self):
        assert len(TOOLS) == 3

    def test_tool_names(self):
        names = {t.name for t in TOOLS}
        assert names == {"memory_write", "memory_forget", "record_episode"}

    def test_tools_have_functions(self):
        for tool in TOOLS:
            assert callable(tool.function)

    def test_required_fields(self):
        from tools import ToolSpec

        for tool in TOOLS:
            assert isinstance(tool, ToolSpec)

    def test_memory_write_confidence_is_optional(self):
        spec = next(t for t in TOOLS if t.name == "memory_write")
        assert "confidence" in spec.input_schema["properties"]
        assert "confidence" not in spec.input_schema["required"]
