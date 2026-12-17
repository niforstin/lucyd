"""A memory tool's result carries no text the context of its call already holds.

A maintenance pass grows its prompt by its own tool results, and a memory_write
result that repeats the value its own call just carried makes up a large share
of them.
"""

import asyncio
import datetime
from unittest.mock import AsyncMock

from pathlib import Path
import pytest

import tools.memory_read as memory_read
from agentic import run_agentic_loop
from memory import fact_embedding_text, vector_literal
from pipeline import _neighbours_left_live
from providers import LLMResponse, ToolCall, Usage
from tools import ToolRegistry, ToolSpec, dispatching_context, set_dispatching_context
from tools.memory_write import configure, handle_memory_forget, handle_memory_write


@pytest.fixture
async def mem_pool(pool):
    """asyncpg pool configured into the memory_write module, no embedder."""
    configure(pool=pool)
    yield pool
    configure(pool=None)


async def _live_id(pool, entity: str, attribute: str) -> int:
    return await pool.fetchval(
        "SELECT id FROM knowledge.facts WHERE entity = $1 AND attribute = $2 "
        "AND invalidated_at IS NULL",
        entity,
        attribute,
    )


class TestWriteResultLeavesOutTheValueItsCallCarried:
    """The call's arguments are in the context; the result names the pair and its rows."""

    VALUE = (
        "Prefers long walks in the Wienerwald on Sunday mornings. "
        "Brings the cat's harness and never the leash."
    )

    @pytest.mark.asyncio
    async def test_a_stored_fact_names_its_row_and_pair_only(self, mem_pool):
        result = await handle_memory_write("nicolas", "sunday_walk", self.VALUE)
        new = await _live_id(mem_pool, "nicolas", "sunday_walk")
        assert result == f"Stored [#{new}]: nicolas.sunday_walk"

    @pytest.mark.asyncio
    async def test_an_update_names_the_value_it_replaced_and_not_the_new_one(
        self, mem_pool
    ):
        await handle_memory_write("nicolas", "lives_in", "Portugal")
        old = await _live_id(mem_pool, "nicolas", "lives_in")
        result = await handle_memory_write("nicolas", "lives_in", "Spain")
        new = await _live_id(mem_pool, "nicolas", "lives_in")
        assert (
            result
            == f"Updated [#{new}; retired #{old}]: nicolas.lives_in (was: Portugal)"
        )

    @pytest.mark.asyncio
    async def test_an_unchanged_fact_names_its_live_row_only(self, mem_pool):
        await handle_memory_write("nicolas", "hobby", self.VALUE)
        live = await _live_id(mem_pool, "nicolas", "hobby")
        assert await handle_memory_write("nicolas", "hobby", self.VALUE) == (
            f"Already known [#{live}]: nicolas.hobby"
        )
        assert await handle_memory_write(
            "nicolas", "hobby", self.VALUE, confidence=0.8
        ) == (f"Already known [#{live}]: nicolas.hobby (confidence updated to 0.8)")

    @pytest.mark.asyncio
    async def test_the_pass_close_still_reads_the_rows_the_head_names(self, mem_pool):
        """pipeline._WRITTEN_ROWS_RE matches the shorter head: a written row is never re-asked."""
        written = await handle_memory_write("nicolas", "sunday_walk", self.VALUE)
        rows = [
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "w0",
                        "tool_name": "memory_write",
                        "content": written
                        + "\nLive facts closest to it — any this one makes untrue or out "
                        "of date, retire now with memory_forget(ids=[…]); leave the ones still true:\n"
                        f"  nicolas — sunday walk: Saturdays [#{await _live_id(mem_pool, 'nicolas', 'sunday_walk')}, 2026-11-10]\n"
                        "  nicolas — cat: Ash [#77, 2026-10-01]",
                    }
                ],
            }
        ]
        assert _neighbours_left_live(rows) == [77]


# --- a listing names a fact the context already shows whole by its stamp only ---

PRICE = [1.0, 0.0, 0.0]
PRICE_ISH = [0.9, 0.436, 0.0]  # cosine 0.9 to PRICE
OLD_PRICE = "€120-140 an hour, billed by the quarter hour, travel on top"
MAY_31 = datetime.datetime(2026, 5, 31, tzinfo=datetime.UTC)


class FakeEmbedder:
    """MemoryInterface's embedding surface, with vectors the test chooses (a boundary mock)."""

    vector_enabled = True
    model = "test-embed"

    def __init__(self) -> None:
        self.vectors: dict[str, list[float]] = {}

    async def embed(self, text: str) -> list[float]:
        return self.vectors.get(text, [])


@pytest.fixture
async def embedded_pool(pool):
    embedder = FakeEmbedder()
    configure(pool=pool, memory=embedder)
    yield pool, embedder
    configure(pool=None)


@pytest.fixture
def search_wired(pool, monkeypatch):
    """memory_search on the test pool, no embedder: its facts stage looks facts up by entity name."""
    memory = AsyncMock(vector_enabled=False)
    memory.search.return_value = []

    class _Config:
        recall_max_facts = 20
        workspace = Path("/nonexistent/workspace")
        recall_max_episodes = 3
        recall_snippet_chars = 800

    monkeypatch.setattr(memory_read, "_memory", memory)
    monkeypatch.setattr(memory_read, "_pool", pool)
    monkeypatch.setattr(memory_read, "_config", _Config())
    return pool


async def _seed(
    pool, entity, attribute, value, vector=None, created=MAY_31, confidence=1.0
):
    return await pool.fetchval(
        "INSERT INTO knowledge.facts (entity, attribute, value, confidence, embedding, embedding_model, "
        "created_at, source_session) VALUES ($1, $2, $3, $4, $5::vector, $6, $7, 'test') RETURNING id",
        entity,
        attribute,
        value,
        confidence,
        vector_literal(vector) if vector else None,
        "test-embed" if vector else None,
        created,
    )


def _result(tool_name: str, content: str) -> dict:
    return {
        "role": "tool_result",
        "results": [
            {
                "tool_call_id": f"earlier-{tool_name}",
                "tool_name": tool_name,
                "content": content,
            }
        ],
    }


async def _dispatched(rows, call):
    """Await *call* as the loop runs a tool call: in its own task, with *rows* as its context."""

    async def run():
        set_dispatching_context(rows)
        return await call

    return await asyncio.create_task(run())


def _whole(fact_id: int) -> str:
    return f"  consulting hour — price: {OLD_PRICE} [#{fact_id}, 2026-05-31]"


def _short(fact_id: int) -> str:
    return f"  consulting hour — price [#{fact_id}, 2026-05-31] (shown in full above)"


class TestAListingNamesAFactTheContextShowsWholeByItsStampOnly:
    """Much of what memory tool results list in a pass are facts whose whole line
    an earlier memory tool result of the same pass already showed."""

    async def _write_near_the_old_price(self, embedded_pool, rows):
        pool, embedder = embedded_pool
        old = await _seed(pool, "consulting_hour", "price", OLD_PRICE, PRICE_ISH)
        value = "Consulting hour €180"
        embedder.vectors[
            fact_embedding_text("acme_systems", "pricing_structure", value)
        ] = PRICE
        result = await _dispatched(
            rows(old),
            handle_memory_write("acme_systems", "pricing_structure", value),
        )
        return old, result

    @pytest.mark.asyncio
    async def test_a_neighbour_an_earlier_result_showed_whole_is_named_by_its_stamp(
        self, embedded_pool
    ):
        old, result = await self._write_near_the_old_price(
            embedded_pool,
            lambda old: [_result("memory_search", f"[Known facts]\n{_whole(old)}")],
        )
        assert _short(old) in result.splitlines()
        assert OLD_PRICE not in result

    @pytest.mark.asyncio
    async def test_the_close_still_asks_about_a_neighbour_named_by_its_stamp(
        self, embedded_pool
    ):
        old, result = await self._write_near_the_old_price(
            embedded_pool,
            lambda old: [
                _result("memory_write", f"Stored [#5]: a.b\nLive facts:\n{_whole(old)}")
            ],
        )
        assert _short(old) in result.splitlines()
        assert _neighbours_left_live([_result("memory_write", result)]) == [old]

    @pytest.mark.asyncio
    async def test_a_fact_named_only_by_its_stamp_before_is_listed_whole_again(
        self, embedded_pool
    ):
        """A compaction can drop the whole line and keep a later short one: nothing then shows it."""
        old, result = await self._write_near_the_old_price(
            embedded_pool,
            lambda old: [
                _result("memory_write", f"Stored [#5]: a.b\nLive facts:\n{_short(old)}")
            ],
        )
        assert _whole(old) in result.splitlines()

    @pytest.mark.asyncio
    async def test_a_whole_line_outside_a_memory_tool_result_does_not_count(
        self, embedded_pool
    ):
        old, result = await self._write_near_the_old_price(
            embedded_pool,
            lambda old: [
                _result("read", _whole(old)),
                {"role": "agent", "text": _whole(old)},
                {"role": "user", "content": _whole(old)},
            ],
        )
        assert _whole(old) in result.splitlines()

    @pytest.mark.asyncio
    async def test_outside_the_loop_every_fact_is_listed_whole(self, embedded_pool):
        """/api/v1/tool/invoke runs a tool with no context: nothing counts as shown."""
        pool, embedder = embedded_pool
        old = await _seed(pool, "consulting_hour", "price", OLD_PRICE, PRICE_ISH)
        value = "Consulting hour €180"
        embedder.vectors[
            fact_embedding_text("acme_systems", "pricing_structure", value)
        ] = PRICE
        result = await handle_memory_write("acme_systems", "pricing_structure", value)
        assert _whole(old) in result.splitlines()

    @pytest.mark.asyncio
    async def test_memory_search_names_a_shown_fact_by_its_stamp_and_keeps_its_grade(
        self, search_wired
    ):
        pool = search_wired
        shown = await _seed(
            pool,
            "nicolas",
            "cat",
            "Ash, a grey rescue, sleeps on the router",
            confidence=0.8,
        )
        fresh = await _seed(
            pool, "nicolas", "tea", "Sencha, never after six in the evening"
        )
        whole = f"  nicolas — cat: Ash, a grey rescue, sleeps on the router [#{shown}, 2026-05-31, confidence 0.8]"
        result = await _dispatched(
            [_result("memory_write", f"Stored [#5]: a.b\nLive facts:\n{whole}")],
            memory_read.tool_memory_search("nicolas"),
        )
        lines = result.splitlines()
        assert (
            f"  nicolas — cat [#{shown}, 2026-05-31, confidence 0.8] (shown in full above)"
            in lines
        )
        assert (
            f"  nicolas — tea: Sencha, never after six in the evening [#{fresh}, 2026-05-31]"
            in lines
        )

    @pytest.mark.asyncio
    async def test_a_quoted_memory_search_names_a_shown_fact_by_its_stamp(
        self, search_wired
    ):
        pool = search_wired
        old = await _seed(pool, "consulting_hour", "price", OLD_PRICE)
        result = await _dispatched(
            [_result("memory_search", f"[Known facts]\n{_whole(old)}")],
            memory_read.tool_memory_search('"quarter hour"'),
        )
        assert _short(old) in result.splitlines()

    @pytest.mark.asyncio
    async def test_memory_forget_names_a_shown_cited_fact_by_its_stamp(
        self, embedded_pool
    ):
        pool, _ = embedded_pool
        old = await _seed(pool, "consulting_hour", "price", OLD_PRICE)
        await _seed(
            pool,
            "pricing",
            "open_question",
            f"does the hourly price #{old} still stand?",
        )
        result = await _dispatched(
            [_result("memory_search", f"[Known facts]\n{_whole(old)}")],
            handle_memory_forget("pricing", "open_question"),
        )
        assert _short(old) in result.splitlines()


class TestTheLoopPublishesItsContextToEachCall:
    @pytest.mark.asyncio
    async def test_a_tool_call_sees_the_rows_the_model_was_sent(self):
        seen: list[list[str]] = []

        def peek() -> str:
            seen.append([row["role"] for row in dispatching_context()])
            return "ok"

        reg = ToolRegistry()
        reg.register(
            ToolSpec(
                name="peek",
                description="peek",
                input_schema={"type": "object"},
                function=peek,
            ),
            source="test",
        )

        class _Provider:
            model = "test-model"

            def __init__(self) -> None:
                self.calls = 0

            def format_tools(self, tools, withheld=frozenset()):
                return tools

            def format_messages(self, messages, **_kwargs):
                return messages

            async def complete(self, system, messages, tools, **kwargs):
                self.calls += 1
                if self.calls <= 2:
                    return LLMResponse(
                        text=None,
                        tool_calls=[
                            ToolCall(id=f"tc-{self.calls}", name="peek", arguments={})
                        ],
                        stop_reason="tool_use",
                        usage=Usage(input_tokens=10, output_tokens=5),
                    )
                return LLMResponse(
                    text="done",
                    tool_calls=[],
                    stop_reason="end_turn",
                    usage=Usage(input_tokens=10, output_tokens=5),
                )

        messages = [{"role": "user", "content": "go"}]
        await run_agentic_loop(
            _Provider(),
            [],
            messages,
            [
                {
                    "name": "peek",
                    "description": "peek",
                    "input_schema": {"type": "object"},
                }
            ],
            reg,
        )
        assert seen == [["user", "agent"], ["user", "agent", "tool_result", "agent"]]
        assert dispatching_context() == ()
