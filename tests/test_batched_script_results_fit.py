"""A run_script whose output passes the limit keeps every inner call, each cut to its share.

A pass may batch memory_search queries in run_script and print each result.
Output cut to the output_truncation limit by head and tail alone would drop the
inner results in the middle whole, with a marker naming only a character count,
so the next turn could name no lost query and re-run none. A ranked result cut
head and tail also keeps its least relevant end over its most relevant middle.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

import tools.scripting as scripting
from tool_rpc import CapabilityStore
from tools import ToolRegistry, ToolSpec, _smart_truncate

_LIMIT = 60_000


def _result(query: str, size: int) -> str:
    """A ranked result: numbered lines, best first, ``size`` characters."""
    lines = []
    n = 0
    while sum(len(line) + 1 for line in lines) < size:
        n += 1
        lines.append(f"  {query} hit {n:04d}: " + "x" * 60)
    return "\n".join(lines)[:size]


def _queries() -> list[str]:
    return [f"query {i}" for i in range(1, 9)]


def _batch(store: CapabilityStore, nonce: str) -> str:
    """What a script printing 8 memory_search results of 20,000 characters writes,
    with each call recorded as the API's tool/invoke handler records it."""
    out = []
    for q in _queries():
        text = _result(q, 20_000)
        store.record(nonce, "memory_search", {"query": q, "top_k": 8}, text)
        out.append(f"=== {q} ===\n{text}\n")
    return "".join(out)


class TestEveryInnerCallReachesHer:
    def test_each_inner_result_keeps_its_head_and_a_marker_naming_its_call(
        self,
    ) -> None:
        store = CapabilityStore()
        nonce = store.mint(
            frozenset({"memory_search"}),
            ttl_seconds=60,
            session_id="s",
            talker="system",
        )
        output = _batch(store, nonce)

        fitted = scripting._fit_inner_results(output, store.calls(nonce), _LIMIT)

        assert len(fitted) <= _LIMIT
        for q in _queries():
            assert f"=== {q} ===" in fitted
            assert f"{q} hit 0001:" in fitted, "each result keeps its best lines"
            assert f'memory_search "{q}"' in fitted, "each cut names its call"

    def test_an_output_within_the_limit_is_left_whole(self) -> None:
        store = CapabilityStore()
        nonce = store.mint(
            frozenset({"memory_search"}),
            ttl_seconds=60,
            session_id="s",
            talker="system",
        )
        store.record(nonce, "memory_search", {"query": "a"}, "short")
        assert (
            scripting._fit_inner_results("short\n", store.calls(nonce), _LIMIT)
            == "short\n"
        )

    def test_results_the_script_did_not_print_whole_are_left_to_the_registry(
        self,
    ) -> None:
        store = CapabilityStore()
        nonce = store.mint(
            frozenset({"memory_search"}),
            ttl_seconds=60,
            session_id="s",
            talker="system",
        )
        sliced = []
        for q in _queries():
            text = _result(q, 20_000)
            store.record(nonce, "memory_search", {"query": q}, text)
            sliced.append(text[:9_000])
        output = "\n".join(sliced)
        assert (
            scripting._fit_inner_results(output, store.calls(nonce), _LIMIT) == output
        )

    @pytest.mark.asyncio
    async def test_run_script_returns_the_fitted_output(self, monkeypatch: Any) -> None:
        store = CapabilityStore()
        registry = ToolRegistry(truncation_limit=_LIMIT)

        async def _search(query: str, top_k: int = 8) -> str:
            return "unused"

        registry.register(
            ToolSpec(
                name="memory_search",
                description="search",
                input_schema={"type": "object", "properties": {}},
                function=_search,
            ),
            source="test",
        )
        monkeypatch.setattr(scripting, "_store", store)
        monkeypatch.setattr(scripting, "_registry", registry)
        monkeypatch.setattr(scripting, "_allowed", ("memory_search",))
        monkeypatch.setattr(scripting, "_guard", None)

        nonces: list[str] = []

        class _Proc:
            returncode = 0

            async def communicate(self) -> tuple[bytes, bytes]:
                nonces.extend(store._caps)
                return _batch(store, nonces[0]).encode(), b""

        async def _exec(*_args: Any, **_kwargs: Any) -> _Proc:
            return _Proc()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _exec)

        out = await scripting.tool_run_script("from lucyd_tools import memory_search")

        assert len(out) <= _LIMIT
        assert all(f'memory_search "{q}"' in out for q in _queries())
        assert store.calls(nonces[0]) == [], "the run's calls go with its capability"


class TestARankedResultKeepsItsHead:
    def test_a_ranked_result_over_the_limit_is_cut_head_only(self) -> None:
        text = _result("q", 100_000)

        cut = _smart_truncate(text, _LIMIT, tool_name="memory_search", head_only=True)

        assert len(cut) <= _LIMIT
        assert cut.startswith("  q hit 0001:")
        assert text[-200:] not in cut, "the least relevant end goes, not the middle"

    def test_memory_search_is_ranked(self) -> None:
        from tools.memory_read import TOOLS

        (spec,) = [s for s in TOOLS if s.name == "memory_search"]
        assert spec.ranked


def test_a_ranked_cut_never_keeps_more_than_its_limit_when_the_limit_is_tiny() -> None:
    """A limit smaller than the marker leaves no room for text: the head is
    empty, never the text minus a few characters (a negative slice)."""
    text = "x" * 1_000

    cut = _smart_truncate(text, 30, tool_name="memory_search", head_only=True)

    assert "x" * 31 not in cut
