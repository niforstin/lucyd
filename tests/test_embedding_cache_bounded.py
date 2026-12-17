"""The embedding cache stays bounded.

``search.embedding_cache`` gets a row for every distinct text embedded (every
turn's recall query, every chunk the indexer embeds, every fact); without an
eviction it grows into a large share of the database. A miss costs one
re-embedding, so the maintenance
run evicts what no lookup used for ``memory._EMBEDDING_CACHE_DAYS``; a hit
marks its row used, so what recall keeps reading stays.
"""

from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import patch

import memory
from memory import MemoryInterface, run_maintenance
from tests.test_memory import _MEM_DEFAULTS

_MODEL = "text-embedding-3-small"


async def _cached(pool: Any, text: str, days_ago: int) -> str:
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    await pool.execute(
        "INSERT INTO search.embedding_cache (provider, model, provider_key, hash, embedding, dims, updated_at) "
        "VALUES ('openai', $1, '', $2, '[0.1,0.2,0.3]'::vector, 3, now() - make_interval(days => $3))",
        _MODEL,
        text_hash,
        days_ago,
    )
    return text_hash


async def _hashes(pool: Any) -> set[str]:
    return {
        r["hash"] for r in await pool.fetch("SELECT hash FROM search.embedding_cache")
    }


async def test_maintenance_evicts_old_embedding_cache_rows(pool: Any) -> None:
    days = memory._EMBEDDING_CACHE_DAYS
    old = await _cached(pool, "a question from last spring", days + 1)
    recent = await _cached(pool, "a question from last month", days - 1)
    today = await _cached(pool, "a question from today", 0)

    stats, _ = await run_maintenance(pool)

    assert old not in await _hashes(pool)
    assert await _hashes(pool) == {recent, today}
    assert stats["embedding_cache_deleted"] == 1


async def test_a_cache_hit_keeps_its_row_from_eviction(pool: Any) -> None:
    kept = await _cached(
        pool, "what did the vet say", memory._EMBEDDING_CACHE_DAYS + 10
    )
    mem = MemoryInterface(
        pool=pool,
        embedding_api_key="key",
        embedding_model=_MODEL,
        embedding_base_url="https://api.example.com/v1",
        **_MEM_DEFAULTS,
    )

    with patch("memory.httpx.post") as post:
        vector = await mem.embed("what did the vet say")

    post.assert_not_called()
    assert vector == [0.1, 0.2, 0.3]
    assert await pool.fetchval(
        "SELECT updated_at > now() - interval '1 minute' FROM search.embedding_cache WHERE hash = $1",
        kept,
    ), "the hit left its row as old as before"
    stats, _ = await run_maintenance(pool)
    assert await _hashes(pool) == {kept}
    assert stats["embedding_cache_deleted"] == 0
