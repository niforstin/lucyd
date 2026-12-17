"""Tests for memory module — cache, vector search, overlap query."""

import hashlib

import asyncpg
import httpx
import pytest

from memory import MemoryInterface

# Must match conftest.py constants (conftest is not directly importable).

# Default keyword-only args for MemoryInterface in tests
_MEM_DEFAULTS = dict(
    embedding_timeout=15,
    fts_min_results=3,
)

# An embedder the vector leg will actually run on: base_url + model are what
# gate it, the key is optional — a local server may not want one.
_CONFIGURED_EMBEDDER = dict(
    embedding_api_key="key",
    embedding_model="text-embedding-3-small",
    embedding_base_url="https://api.example.com/v1",
)


@pytest.fixture
async def memory_db(pool):
    """Insert test chunks into PostgreSQL via the shared pool fixture."""
    await pool.execute(
        "INSERT INTO search.chunks (id, path, source, text, start_line, end_line, hash, model) "
        "VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
        "chunk1",
        "test.py",
        "file",
        "def hello():\n    print('hello')",
        1,
        10,
        "h1",
        "model",
    )
    await pool.execute(
        "INSERT INTO search.chunks (id, path, source, text, start_line, end_line, hash, model) "
        "VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
        "chunk2",
        "test.py",
        "file",
        "def world():\n    print('world')",
        11,
        20,
        "h2",
        "model",
    )
    await pool.execute(
        "INSERT INTO search.chunks (id, path, source, text, start_line, end_line, hash, model) "
        "VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
        "chunk3",
        "test.py",
        "file",
        "class Foo:\n    pass",
        45,
        60,
        "h3",
        "model",
    )
    return pool


class TestOverlapQuery:
    """get_file_snippet overlap detection."""

    @pytest.mark.asyncio
    async def test_overlap_finds_partial(self, memory_db):
        """Chunk 45-60 should be found when requesting lines 0-50."""
        mem = MemoryInterface(pool=memory_db, **_MEM_DEFAULTS)
        result = await mem.get_file_snippet("test.py", start_line=0, end_line=50)
        # chunk1 (1-10), chunk2 (11-20) fully inside, chunk3 (45-60) overlaps
        assert "hello" in result
        assert "world" in result
        assert "Foo" in result

    @pytest.mark.asyncio
    async def test_no_overlap(self, memory_db):
        """No chunks in range 100-200."""
        mem = MemoryInterface(pool=memory_db, **_MEM_DEFAULTS)
        result = await mem.get_file_snippet("test.py", start_line=100, end_line=200)
        assert "No chunks found" in result

    @pytest.mark.asyncio
    async def test_exact_range(self, memory_db):
        """Exact match on chunk boundaries."""
        mem = MemoryInterface(pool=memory_db, **_MEM_DEFAULTS)
        result = await mem.get_file_snippet("test.py", start_line=1, end_line=10)
        assert "hello" in result


@pytest.fixture
async def overlapping_chunks_db(pool):
    """Insert chunks that overlap each other on shared lines.

    The workspace indexer emits sliding-window chunks, so adjacent chunks
    share lines (here lines 4-5). Mirrors the real search.chunks layout.
    """
    await pool.execute(
        "INSERT INTO search.chunks (id, path, source, text, start_line, end_line, hash, model) "
        "VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
        "ov1",
        "ov.md",
        "file",
        "L1\nL2\nL3\nL4\nL5",
        1,
        5,
        "ho1",
        "model",
    )
    await pool.execute(
        "INSERT INTO search.chunks (id, path, source, text, start_line, end_line, hash, model) "
        "VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
        "ov2",
        "ov.md",
        "file",
        "L4\nL5\nL6\nL7\nL8",
        4,
        8,
        "ho2",
        "model",
    )
    return pool


class TestOverlapDedup:
    """get_file_snippet must not duplicate lines shared by overlapping chunks."""

    @pytest.mark.asyncio
    async def test_overlapping_chunks_emit_each_line_once(self, overlapping_chunks_db):
        """Lines 4-5 are in both chunks; the snippet must contain them once."""
        mem = MemoryInterface(pool=overlapping_chunks_db, **_MEM_DEFAULTS)
        result = await mem.get_file_snippet("ov.md", start_line=0, end_line=10)
        assert result == "L1\nL2\nL3\nL4\nL5\nL6\nL7\nL8"
        assert result.count("L4") == 1
        assert result.count("L5") == 1


class TestLiveFileSnippet:
    """memory_get serves the file on disk; chunks only when the file is gone.

    The chunks are an hourly snapshot. Served for a file that is still on
    disk, they would make the diary turn read its own MEMORY.md edits as "not
    applied" and burn turns proving otherwise.
    """

    @staticmethod
    async def _stale_chunk(pool, path: str, text: str) -> None:
        await pool.execute(
            "INSERT INTO search.chunks (id, path, source, text, start_line, end_line, hash, model) "
            "VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            f"stale-{path}",
            path,
            "memory",
            text,
            1,
            50,
            "h-stale",
            "model",
        )

    @pytest.mark.asyncio
    async def test_live_file_wins_over_stale_chunks(self, pool, tmp_path):
        (tmp_path / "MEMORY.md").write_text("# Memory\n- [2026-09-09] edited tonight\n")
        await self._stale_chunk(
            pool, "MEMORY.md", "# Memory\n- [2026-09-08] yesterday's snapshot"
        )
        mem = MemoryInterface(pool=pool, workspace=tmp_path, **_MEM_DEFAULTS)
        result = await mem.get_file_snippet("MEMORY.md", 0, 50)
        assert "edited tonight" in result
        assert "yesterday's snapshot" not in result

    @pytest.mark.asyncio
    async def test_chunks_when_file_is_gone(self, pool, tmp_path):
        await self._stale_chunk(pool, "memory/2026-01-01.md", "archived text")
        mem = MemoryInterface(pool=pool, workspace=tmp_path, **_MEM_DEFAULTS)
        result = await mem.get_file_snippet("memory/2026-01-01.md", 0, 50)
        assert result == "archived text"

    @pytest.mark.asyncio
    async def test_no_workspace_keeps_chunk_behaviour(self, pool, tmp_path):
        (tmp_path / "MEMORY.md").write_text("live\n")
        await self._stale_chunk(pool, "MEMORY.md", "from chunks")
        mem = MemoryInterface(pool=pool, **_MEM_DEFAULTS)
        assert await mem.get_file_snippet("MEMORY.md", 0, 50) == "from chunks"

    @pytest.mark.asyncio
    async def test_range_is_zero_based_and_end_exclusive(self, pool, tmp_path):
        (tmp_path / "n.md").write_text("\n".join(f"L{i}" for i in range(10)) + "\n")
        mem = MemoryInterface(pool=pool, workspace=tmp_path, **_MEM_DEFAULTS)
        assert await mem.get_file_snippet("n.md", 2, 5) == "L2\nL3\nL4"
        assert await mem.get_file_snippet("n.md", 0, 50) == "\n".join(
            f"L{i}" for i in range(10)
        )

    @pytest.mark.asyncio
    async def test_range_past_end_says_so(self, pool, tmp_path):
        (tmp_path / "n.md").write_text("one\ntwo\n")
        mem = MemoryInterface(pool=pool, workspace=tmp_path, **_MEM_DEFAULTS)
        result = await mem.get_file_snippet("n.md", 10, 20)
        assert "has 2 lines" in result and "10-20" in result

    @pytest.mark.asyncio
    async def test_absolute_path_inside_workspace_is_served(self, pool, tmp_path):
        (tmp_path / "MEMORY.md").write_text("live\n")
        mem = MemoryInterface(pool=pool, workspace=tmp_path, **_MEM_DEFAULTS)
        assert await mem.get_file_snippet(str(tmp_path / "MEMORY.md"), 0, 5) == "live"

    @pytest.mark.asyncio
    async def test_path_escaping_the_workspace_is_not_read(self, pool, tmp_path):
        outside = tmp_path.parent / "outside.txt"
        outside.write_text("secret\n")
        ws = tmp_path / "ws"
        ws.mkdir()
        mem = MemoryInterface(pool=pool, workspace=ws, **_MEM_DEFAULTS)
        result = await mem.get_file_snippet("../outside.txt", 0, 5)
        assert "secret" not in result
        assert "No chunks found" in result

    @pytest.mark.asyncio
    async def test_binary_file_is_refused(self, pool, tmp_path):
        (tmp_path / "avatar.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe")
        mem = MemoryInterface(pool=pool, workspace=tmp_path, **_MEM_DEFAULTS)
        assert "Cannot read binary file" in await mem.get_file_snippet(
            "avatar.png", 0, 5
        )


class TestToolDescriptionsAreTruthful:
    """The descriptions say what the tools do; neither steers onto a snapshot."""

    def test_memory_get_says_it_reads_the_disk(self):
        from tools.memory_read import TOOLS as mem_tools

        spec = next(t for t in mem_tools if t.name == "memory_get")
        assert "on disk" in spec.description
        assert "0-based" in spec.description and "exclusive" in spec.description

    def test_read_no_longer_steers_onto_memory_get(self):
        from tools.filesystem import TOOLS as fs_tools

        spec = next(t for t in fs_tools if t.name == "read")
        assert "memory_get" not in spec.description


# ─── TEST-8: Embedding API call (embed) ──────────────────────────


class TestEmbedAPI:
    """TEST-8: embed method — API call, caching, and error handling."""

    @pytest.mark.asyncio
    async def test_embed_calls_api_and_returns_embedding(self, memory_db):
        """Mock httpx.post returning valid embedding JSON; verify result."""
        from unittest.mock import MagicMock, patch

        fake_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "data": [{"embedding": fake_embedding}],
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 5, "total_tokens": 5},
        }

        mem = MemoryInterface(
            pool=memory_db,
            embedding_api_key="test-key-123",
            embedding_model="text-embedding-3-small",
            embedding_base_url="https://api.example.com/v1",
            **_MEM_DEFAULTS,
        )

        with patch("memory.httpx.post", return_value=mock_resp) as mock_post:
            result = await mem.embed("hello world")

        assert result == fake_embedding
        call_args = mock_post.call_args
        assert call_args[0][0] == "https://api.example.com/v1/embeddings"
        assert call_args[1]["headers"]["Authorization"] == "Bearer test-key-123"

    @pytest.mark.asyncio
    async def test_embed_caches_result_in_postgres(self, memory_db):
        """After an embed call, the embedding is cached in search.embedding_cache."""
        from unittest.mock import MagicMock, patch

        fake_embedding = [1.0, 2.0, 3.0]
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"data": [{"embedding": fake_embedding}]}

        mem = MemoryInterface(
            pool=memory_db,
            embedding_api_key="test-key",
            embedding_model="text-embedding-3-small",
            embedding_base_url="https://api.example.com/v1",
            **_MEM_DEFAULTS,
        )

        with patch("memory.httpx.post", return_value=mock_resp):
            result = await mem.embed("test caching")

        assert result == fake_embedding

        # Verify it was stored in search.embedding_cache
        text_hash = hashlib.sha256(b"test caching").hexdigest()
        row = await memory_db.fetchrow(
            "SELECT embedding::text, dims FROM search.embedding_cache WHERE hash = $1",
            text_hash,
        )

        assert row is not None
        # pgvector returns text like '[1,2,3]'
        cached_emb = [float(x) for x in row["embedding"].strip("[]").split(",")]
        assert cached_emb == fake_embedding
        assert row["dims"] == 3  # dims == len(embedding)

    @pytest.mark.asyncio
    async def test_embed_returns_cached_on_second_call(self, memory_db):
        """Second call for same text uses cache, not API."""
        from unittest.mock import MagicMock, patch

        fake_embedding = [0.5, 0.6, 0.7]
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"data": [{"embedding": fake_embedding}]}

        mem = MemoryInterface(
            pool=memory_db,
            embedding_api_key="test-key",
            embedding_model="text-embedding-3-small",
            embedding_base_url="https://api.example.com/v1",
            **_MEM_DEFAULTS,
        )

        with patch("memory.httpx.post", return_value=mock_resp) as mock_post:
            first = await mem.embed("cache me")
            second = await mem.embed("cache me")

        assert first == fake_embedding
        assert second == fake_embedding
        # httpx.post should only be called once — second call hits cache
        assert mock_post.call_count == 1

    @pytest.mark.asyncio
    async def test_embed_api_failure_returns_empty_list(self, memory_db):
        """When httpx.post raises, embed returns [] gracefully."""
        from unittest.mock import patch

        mem = MemoryInterface(
            pool=memory_db,
            embedding_api_key="test-key",
            embedding_model="text-embedding-3-small",
            embedding_base_url="https://api.example.com/v1",
            **_MEM_DEFAULTS,
        )

        with patch(
            "memory.httpx.post", side_effect=httpx.ConnectError("connection refused")
        ):
            result = await mem.embed("this will fail")

        assert result == []

    @pytest.mark.asyncio
    async def test_embed_timeout_returns_empty_list(self, memory_db):
        """When httpx.post times out, embed returns [] gracefully."""
        from unittest.mock import patch

        mem = MemoryInterface(
            pool=memory_db,
            embedding_api_key="test-key",
            embedding_model="text-embedding-3-small",
            embedding_base_url="https://api.example.com/v1",
            **_MEM_DEFAULTS,
        )

        with patch(
            "memory.httpx.post", side_effect=httpx.TimeoutException("timed out")
        ):
            result = await mem.embed("this will timeout")

        assert result == []

    @pytest.mark.asyncio
    async def test_embed_without_key_sends_no_authorization_header(self, memory_db):
        """A keyless server gets a keyless request, not ``Bearer ``.

        A header sent always would leave inventing a dummy key as the only way
        to reach a local embedding server.
        """
        from unittest.mock import MagicMock, patch

        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"data": [{"embedding": [0.1]}]}

        mem = MemoryInterface(
            pool=memory_db,
            embedding_api_key="",  # no key
            embedding_model="bge-m3",
            embedding_base_url="http://localhost:8080/v1",
            **_MEM_DEFAULTS,
        )

        with patch("memory.httpx.post", return_value=mock_resp) as mock_post:
            result = await mem.embed("no key test")

        assert result == [0.1]
        assert "Authorization" not in mock_post.call_args[1]["headers"]

    @pytest.mark.asyncio
    async def test_embed_without_endpoint_logs_and_returns_empty(
        self, memory_db, caplog
    ):
        """The unconfigured guard does not return [] silently: it logs."""
        import logging

        mem = MemoryInterface(
            pool=memory_db,
            embedding_api_key="test-key",
            embedding_model="",
            embedding_base_url="",
            **_MEM_DEFAULTS,
        )

        with caplog.at_level(logging.WARNING, logger="memory"):
            result = await mem.embed("nowhere to send this")

        assert result == []
        assert [r for r in caplog.records if r.levelno >= logging.WARNING]


class TestRecallFailureMetrics:
    """Recall degradation is counted, not just logged.

    All three paths return [] on failure and the turn proceeds on whatever
    recall survives — vector-only when FTS fails, keyword-only when the
    embedding or vector leg fails — so the log line was the only signal
    these ever produced.
    """

    @pytest.mark.asyncio
    async def test_embed_failure_increments_error_counter(self, memory_db):
        """A ConnectError from the embeddings API, the shape a real outage takes."""
        from unittest.mock import MagicMock, patch

        mem = MemoryInterface(
            pool=memory_db,
            embedding_api_key="test-key",
            embedding_model="text-embedding-3-small",
            embedding_base_url="https://api.example.com/v1",
            **_MEM_DEFAULTS,
        )
        mock_counter = MagicMock()

        with (
            patch(
                "memory.httpx.post",
                side_effect=httpx.ConnectError("[Errno 111] Connection refused"),
            ),
            patch("memory.metrics", MagicMock(ENABLED=True, ERRORS_TOTAL=mock_counter)),
        ):
            result = await mem.embed("this will fail")

        assert result == []
        mock_counter.labels.assert_called_once_with(error_type="embedding")
        mock_counter.labels.return_value.inc.assert_called_once()

    @pytest.mark.asyncio
    async def test_vector_search_failure_increments_error_counter(self):
        """A pgvector query error is counted even though embed succeeded."""
        from unittest.mock import AsyncMock, MagicMock, patch

        mock_pool = MagicMock()
        mock_pool.fetch = AsyncMock(
            side_effect=asyncpg.PostgresError("pgvector query failed")
        )
        mem = MemoryInterface(pool=mock_pool, **_MEM_DEFAULTS)
        mock_counter = MagicMock()

        with (
            patch.object(
                mem, "embed", new_callable=AsyncMock, return_value=[0.1, 0.2, 0.3]
            ),
            patch("memory.metrics", MagicMock(ENABLED=True, ERRORS_TOTAL=mock_counter)),
        ):
            result = await mem._vector_search("query", top_k=5)

        assert result == []
        mock_counter.labels.assert_called_once_with(error_type="vector_search")
        mock_counter.labels.return_value.inc.assert_called_once()

    @pytest.mark.asyncio
    async def test_fts_search_failure_increments_error_counter(self):
        """An FTS outage degrades search() to the vector leg alone, silently."""
        from unittest.mock import AsyncMock, MagicMock, patch

        mock_pool = MagicMock()
        mock_pool.fetch = AsyncMock(side_effect=asyncpg.PostgresError("tsquery failed"))
        mem = MemoryInterface(pool=mock_pool, **_MEM_DEFAULTS)
        mock_counter = MagicMock()

        with patch(
            "memory.metrics", MagicMock(ENABLED=True, ERRORS_TOTAL=mock_counter)
        ):
            result = await mem._fts_search("query", top_k=5)

        assert result == []
        mock_counter.labels.assert_called_once_with(error_type="fts_search")
        mock_counter.labels.return_value.inc.assert_called_once()

    @pytest.mark.asyncio
    async def test_metrics_disabled_does_not_touch_counter(self):
        """ERRORS_TOTAL is undefined when prometheus_client is absent (metrics.py:276)."""
        from unittest.mock import AsyncMock, MagicMock, patch

        mock_pool = MagicMock()
        mock_pool.fetch = AsyncMock(
            side_effect=asyncpg.PostgresError("pgvector query failed")
        )
        mem = MemoryInterface(pool=mock_pool, **_MEM_DEFAULTS)
        mock_counter = MagicMock()

        with (
            patch.object(
                mem, "embed", new_callable=AsyncMock, return_value=[0.1, 0.2, 0.3]
            ),
            patch(
                "memory.metrics", MagicMock(ENABLED=False, ERRORS_TOTAL=mock_counter)
            ),
        ):
            result = await mem._vector_search("query", top_k=5)

        assert result == []
        mock_counter.labels.assert_not_called()


class TestMemorySearchRoundTrip:
    """Round-trip: insert chunks → MemoryInterface.search() → results."""

    @pytest.mark.asyncio
    async def test_fts_search_returns_matching_chunks(self, memory_db):
        """FTS-first path: query matches chunk text, returns results without embeddings."""
        mi = MemoryInterface(pool=memory_db, **_MEM_DEFAULTS)
        results = await mi.search("hello", top_k=10)
        assert len(results) >= 1
        assert any("hello" in r["text"] for r in results)

    @pytest.mark.asyncio
    async def test_search_no_match_returns_empty(self, memory_db):
        """Query with no FTS matches and no embed_fn returns empty."""
        mi = MemoryInterface(pool=memory_db, **_MEM_DEFAULTS)
        results = await mi.search("zzz_nonexistent_term_zzz", top_k=10)
        assert results == []


class TestSearchAggregation:
    """search() aggregation: combining FTS + vector results with dedup and ordering.

    Mocks _fts_search and _vector_search to isolate the combining logic
    in search() — the part that merges, deduplicates by chunk ID, sorts
    by score, and caps at top_k.
    """

    @pytest.mark.asyncio
    async def test_fts_sufficient_skips_vector(self, pool):
        """When FTS returns >= 3 results, vector search is never called."""
        from unittest.mock import AsyncMock, patch

        mi = MemoryInterface(pool=pool, **_CONFIGURED_EMBEDDER, **_MEM_DEFAULTS)
        fts_results = [
            {"id": "a", "text": "alpha", "score": 0.9},
            {"id": "b", "text": "beta", "score": 0.8},
            {"id": "c", "text": "gamma", "score": 0.7},
        ]

        with (
            patch.object(
                mi, "_fts_search", new_callable=AsyncMock, return_value=fts_results
            ) as mock_fts,
            patch.object(mi, "_vector_search", new_callable=AsyncMock) as mock_vector,
        ):
            results = await mi.search("test query", top_k=10)

        mock_fts.assert_awaited_once()
        mock_vector.assert_not_awaited()
        assert results == fts_results

    @pytest.mark.asyncio
    async def test_fts_and_vector_combined(self, pool):
        """When FTS returns < 3, vector results are merged in."""
        from unittest.mock import AsyncMock, patch

        mi = MemoryInterface(pool=pool, **_CONFIGURED_EMBEDDER, **_MEM_DEFAULTS)
        fts_results = [
            {"id": "a", "text": "alpha", "score": 0.9},
        ]
        vector_results = [
            {"id": "x", "text": "xray", "score": 0.85},
            {"id": "y", "text": "yankee", "score": 0.6},
        ]

        with (
            patch.object(
                mi, "_fts_search", new_callable=AsyncMock, return_value=fts_results
            ),
            patch.object(
                mi,
                "_vector_search",
                new_callable=AsyncMock,
                return_value=vector_results,
            ),
        ):
            results = await mi.search("test query", top_k=10)

        ids = [r["id"] for r in results]
        assert "a" in ids
        assert "x" in ids
        assert "y" in ids
        assert len(results) == 3

    @pytest.mark.asyncio
    async def test_deduplication_by_chunk_id(self, pool):
        """Duplicate chunk IDs across FTS and vector are deduplicated."""
        from unittest.mock import AsyncMock, patch

        mi = MemoryInterface(pool=pool, **_CONFIGURED_EMBEDDER, **_MEM_DEFAULTS)
        # Same chunk "a" appears in both FTS and vector results
        fts_results = [
            {"id": "a", "text": "alpha from fts", "score": 0.5},
        ]
        vector_results = [
            {"id": "a", "text": "alpha from vector", "score": 0.95},
            {"id": "b", "text": "bravo", "score": 0.7},
        ]

        with (
            patch.object(
                mi, "_fts_search", new_callable=AsyncMock, return_value=fts_results
            ),
            patch.object(
                mi,
                "_vector_search",
                new_callable=AsyncMock,
                return_value=vector_results,
            ),
        ):
            results = await mi.search("test query", top_k=10)

        # "a" should appear exactly once — FTS version is kept (seen-set prefers FTS)
        ids = [r["id"] for r in results]
        assert ids.count("a") == 1
        assert len(results) == 2  # "a" (from FTS) + "b" (from vector)
        # The FTS version of "a" is kept since it's added first
        a_result = next(r for r in results if r["id"] == "a")
        assert a_result["text"] == "alpha from fts"

    @pytest.mark.asyncio
    async def test_merged_results_sorted_by_score_descending(self, pool):
        """After merging, results are sorted by score descending."""
        from unittest.mock import AsyncMock, patch

        mi = MemoryInterface(pool=pool, **_CONFIGURED_EMBEDDER, **_MEM_DEFAULTS)
        fts_results = [
            {"id": "low", "text": "low score", "score": 0.1},
            {"id": "mid", "text": "mid score", "score": 0.5},
        ]
        vector_results = [
            {"id": "high", "text": "high score", "score": 0.99},
            {"id": "medium", "text": "medium score", "score": 0.6},
        ]

        with (
            patch.object(
                mi, "_fts_search", new_callable=AsyncMock, return_value=fts_results
            ),
            patch.object(
                mi,
                "_vector_search",
                new_callable=AsyncMock,
                return_value=vector_results,
            ),
        ):
            results = await mi.search("test query", top_k=10)

        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)
        assert results[0]["id"] == "high"
        assert results[-1]["id"] == "low"

    @pytest.mark.asyncio
    async def test_merged_results_capped_at_top_k(self, pool):
        """Merged results are truncated to top_k."""
        from unittest.mock import AsyncMock, patch

        mi = MemoryInterface(pool=pool, **_CONFIGURED_EMBEDDER, **_MEM_DEFAULTS)
        fts_results = [
            {"id": "a", "text": "a", "score": 0.9},
            {"id": "b", "text": "b", "score": 0.8},
        ]
        vector_results = [
            {"id": "c", "text": "c", "score": 0.7},
            {"id": "d", "text": "d", "score": 0.6},
            {"id": "e", "text": "e", "score": 0.5},
        ]

        with (
            patch.object(
                mi, "_fts_search", new_callable=AsyncMock, return_value=fts_results
            ),
            patch.object(
                mi,
                "_vector_search",
                new_callable=AsyncMock,
                return_value=vector_results,
            ),
        ):
            results = await mi.search("test query", top_k=3)

        assert len(results) == 3
        # Should keep the 3 highest-scored
        ids = [r["id"] for r in results]
        assert "a" in ids
        assert "b" in ids
        assert "c" in ids
        assert "d" not in ids
        assert "e" not in ids

    @pytest.mark.asyncio
    async def test_fts_results_vector_empty(self, pool):
        """FTS returns results but vector returns empty — FTS results survive."""
        from unittest.mock import AsyncMock, patch

        mi = MemoryInterface(pool=pool, **_CONFIGURED_EMBEDDER, **_MEM_DEFAULTS)
        fts_results = [
            {"id": "a", "text": "alpha", "score": 0.5},
        ]

        with (
            patch.object(
                mi, "_fts_search", new_callable=AsyncMock, return_value=fts_results
            ),
            patch.object(mi, "_vector_search", new_callable=AsyncMock, return_value=[]),
        ):
            results = await mi.search("test query", top_k=10)

        assert len(results) == 1
        assert results[0]["id"] == "a"

    @pytest.mark.asyncio
    async def test_fts_empty_vector_returns_results(self, pool):
        """FTS returns empty, vector returns results — vector results survive."""
        from unittest.mock import AsyncMock, patch

        mi = MemoryInterface(pool=pool, **_CONFIGURED_EMBEDDER, **_MEM_DEFAULTS)
        vector_results = [
            {"id": "v1", "text": "vector hit", "score": 0.8},
            {"id": "v2", "text": "another", "score": 0.6},
        ]

        with (
            patch.object(mi, "_fts_search", new_callable=AsyncMock, return_value=[]),
            patch.object(
                mi,
                "_vector_search",
                new_callable=AsyncMock,
                return_value=vector_results,
            ),
        ):
            results = await mi.search("test query", top_k=10)

        assert len(results) == 2
        assert results[0]["id"] == "v1"
        assert results[1]["id"] == "v2"

    @pytest.mark.asyncio
    async def test_unconfigured_embedder_skips_vector(self, pool):
        """No embeddings endpoint means no vector leg, even when FTS < 3."""
        from unittest.mock import AsyncMock, patch

        mi = MemoryInterface(
            pool=pool,
            embedding_api_key="",
            embedding_model="",
            embedding_base_url="",
            **_MEM_DEFAULTS,
        )
        fts_results = [
            {"id": "a", "text": "alpha", "score": 0.5},
        ]

        with (
            patch.object(
                mi, "_fts_search", new_callable=AsyncMock, return_value=fts_results
            ) as mock_fts,
            patch.object(mi, "_vector_search", new_callable=AsyncMock) as mock_vector,
        ):
            results = await mi.search("test query", top_k=10)

        mock_fts.assert_awaited_once()
        mock_vector.assert_not_awaited()
        assert results == fts_results

    @pytest.mark.asyncio
    async def test_keyless_embedder_still_runs_vector(self, pool):
        """A local embedding server needs no key, so the key cannot be the gate.

        A gate of ``if self.api_key`` would let an ``api_key_env`` naming an
        empty variable turn vector search off without a word, and a keyless
        local server would have to be handed a dummy value to work at all.
        """
        from unittest.mock import AsyncMock, patch

        mi = MemoryInterface(
            pool=pool,
            embedding_api_key="",
            embedding_model="bge-m3",
            embedding_base_url="http://localhost:8080/v1",
            **_MEM_DEFAULTS,
        )
        fts_results = [
            {"id": "a", "text": "alpha", "score": 0.5},
        ]
        vector_results = [
            {"id": "v1", "text": "vector hit", "score": 0.8},
        ]

        with (
            patch.object(
                mi, "_fts_search", new_callable=AsyncMock, return_value=fts_results
            ),
            patch.object(
                mi,
                "_vector_search",
                new_callable=AsyncMock,
                return_value=vector_results,
            ) as mock_vector,
        ):
            results = await mi.search("test query", top_k=10)

        mock_vector.assert_awaited_once()
        assert [r["id"] for r in results] == ["v1", "a"]

    @pytest.mark.asyncio
    async def test_both_empty_returns_empty(self, pool):
        """Both FTS and vector return nothing — empty list."""
        from unittest.mock import AsyncMock, patch

        mi = MemoryInterface(pool=pool, **_CONFIGURED_EMBEDDER, **_MEM_DEFAULTS)

        with (
            patch.object(mi, "_fts_search", new_callable=AsyncMock, return_value=[]),
            patch.object(mi, "_vector_search", new_callable=AsyncMock, return_value=[]),
        ):
            results = await mi.search("test query", top_k=10)

        assert results == []

    @pytest.mark.asyncio
    async def test_fts_exactly_three_skips_vector(self, pool):
        """Boundary: exactly 3 FTS results means vector is NOT called."""
        from unittest.mock import AsyncMock, patch

        mi = MemoryInterface(pool=pool, **_CONFIGURED_EMBEDDER, **_MEM_DEFAULTS)
        fts_results = [
            {"id": "a", "text": "a", "score": 0.9},
            {"id": "b", "text": "b", "score": 0.8},
            {"id": "c", "text": "c", "score": 0.7},
        ]

        with (
            patch.object(
                mi, "_fts_search", new_callable=AsyncMock, return_value=fts_results
            ),
            patch.object(mi, "_vector_search", new_callable=AsyncMock) as mock_vector,
        ):
            results = await mi.search("test query", top_k=10)

        mock_vector.assert_not_awaited()
        assert len(results) == 3

    @pytest.mark.asyncio
    async def test_fts_two_triggers_vector(self, pool):
        """Boundary: exactly 2 FTS results triggers vector fallback."""
        from unittest.mock import AsyncMock, patch

        mi = MemoryInterface(pool=pool, **_CONFIGURED_EMBEDDER, **_MEM_DEFAULTS)
        fts_results = [
            {"id": "a", "text": "a", "score": 0.9},
            {"id": "b", "text": "b", "score": 0.8},
        ]
        vector_results = [
            {"id": "v1", "text": "vector", "score": 0.75},
        ]

        with (
            patch.object(
                mi, "_fts_search", new_callable=AsyncMock, return_value=fts_results
            ),
            patch.object(
                mi,
                "_vector_search",
                new_callable=AsyncMock,
                return_value=vector_results,
            ) as mock_vector,
        ):
            results = await mi.search("test query", top_k=10)

        mock_vector.assert_awaited_once()
        assert len(results) == 3

    @pytest.mark.asyncio
    async def test_dedup_all_overlapping(self, pool):
        """When vector returns only IDs already in FTS, no new results added."""
        from unittest.mock import AsyncMock, patch

        mi = MemoryInterface(pool=pool, **_CONFIGURED_EMBEDDER, **_MEM_DEFAULTS)
        fts_results = [
            {"id": "a", "text": "alpha", "score": 0.5},
            {"id": "b", "text": "bravo", "score": 0.4},
        ]
        vector_results = [
            {"id": "a", "text": "alpha again", "score": 0.99},
            {"id": "b", "text": "bravo again", "score": 0.88},
        ]

        with (
            patch.object(
                mi, "_fts_search", new_callable=AsyncMock, return_value=fts_results
            ),
            patch.object(
                mi,
                "_vector_search",
                new_callable=AsyncMock,
                return_value=vector_results,
            ),
        ):
            results = await mi.search("test query", top_k=10)

        # Only 2 unique IDs, both from FTS
        assert len(results) == 2
        ids = [r["id"] for r in results]
        assert sorted(ids) == ["a", "b"]

    @pytest.mark.asyncio
    async def test_missing_score_treated_as_zero(self, pool):
        """Results without 'score' key sort to the bottom."""
        from unittest.mock import AsyncMock, patch

        mi = MemoryInterface(pool=pool, **_CONFIGURED_EMBEDDER, **_MEM_DEFAULTS)
        fts_results = [
            {"id": "no-score", "text": "no score field"},  # no "score" key
        ]
        vector_results = [
            {"id": "has-score", "text": "has score", "score": 0.7},
        ]

        with (
            patch.object(
                mi, "_fts_search", new_callable=AsyncMock, return_value=fts_results
            ),
            patch.object(
                mi,
                "_vector_search",
                new_callable=AsyncMock,
                return_value=vector_results,
            ),
        ):
            results = await mi.search("test query", top_k=10)

        # "has-score" (0.7) should sort before "no-score" (defaults to 0)
        assert results[0]["id"] == "has-score"
        assert results[1]["id"] == "no-score"


# ─── Embedding configuration and the stored model ────────────────


class TestEmbedderConfigurationIsAnnounced:
    """An embedder that cannot embed says so at construction, once.

    Three states, three answers. Unconfigured (no base_url, no model) is a
    legal deployment — FTS-only memory search, so it is announced at INFO.
    Half-configured is an operator mistake the daemon cannot repair, and the
    only honest thing a search can do is run without the vector leg — so it is
    an ERROR. Neither is per-query: ``search`` gates on the same flag, so a
    misconfigured embedder cannot be reached from the per-turn path at all.
    """

    @staticmethod
    def _records(caplog, level):
        return [r for r in caplog.records if r.levelno == level]

    def test_no_endpoint_at_all_is_announced_as_fts_only(self, pool, caplog):
        import logging

        with caplog.at_level(logging.INFO, logger="memory"):
            MemoryInterface(
                pool=pool,
                embedding_api_key="",
                embedding_model="",
                embedding_base_url="",
                **_MEM_DEFAULTS,
            )

        (record,) = self._records(caplog, logging.INFO)
        assert "FTS" in record.getMessage()

    def test_base_url_without_model_is_an_error(self, pool, caplog):
        import logging

        with caplog.at_level(logging.INFO, logger="memory"):
            mem = MemoryInterface(
                pool=pool,
                embedding_api_key="k",
                embedding_model="",
                embedding_base_url="https://api.example.com/v1",
                **_MEM_DEFAULTS,
            )

        assert mem.vector_enabled is False
        (record,) = self._records(caplog, logging.ERROR)
        assert "model" in record.getMessage()

    def test_model_without_base_url_is_an_error(self, pool, caplog):
        import logging

        with caplog.at_level(logging.INFO, logger="memory"):
            mem = MemoryInterface(
                pool=pool,
                embedding_api_key="k",
                embedding_model="text-embedding-3-small",
                embedding_base_url="",
                **_MEM_DEFAULTS,
            )

        assert mem.vector_enabled is False
        (record,) = self._records(caplog, logging.ERROR)
        assert "base_url" in record.getMessage()

    def test_configured_embedder_is_silent(self, pool, caplog):
        import logging

        with caplog.at_level(logging.INFO, logger="memory"):
            mem = MemoryInterface(pool=pool, **_CONFIGURED_EMBEDDER, **_MEM_DEFAULTS)

        assert mem.vector_enabled is True
        assert caplog.records == []


class TestVectorSearchFiltersByModel:
    """A chunk embedded by another model must never reach the query.

    ``search.chunks.embedding`` is an unsized pgvector column, so a model swap
    leaves two dimensionalities in one table. Without a ``WHERE model = …``
    predicate the whole query dies on ``different vector dimensions`` —
    ``_vector_search`` catches it, logs a warning and returns [], so vector
    recall is silently dead until a full re-index. The equal-dimension case is
    worse: no error at all, just the other model's neighbours presented as
    this model's.
    """

    _MODEL = "text-embedding-3-small"
    _OTHER = "mistral-embed"

    @staticmethod
    async def _chunk(pool, chunk_id, model, embedding, text):
        await pool.execute(
            "INSERT INTO search.chunks "
            "(id, path, source, text, start_line, end_line, hash, model, embedding) "
            "VALUES ($1, $2, 'memory', $3, 1, 10, $4, $5, $6::vector)",
            chunk_id,
            f"{chunk_id}.md",
            text,
            f"h-{chunk_id}",
            model,
            "[" + ",".join(str(f) for f in embedding) + "]",
        )

    def _interface(self, pool):
        return MemoryInterface(
            pool=pool,
            embedding_api_key="key",
            embedding_model=self._MODEL,
            embedding_base_url="https://api.example.com/v1",
            **_MEM_DEFAULTS,
        )

    @pytest.mark.asyncio
    async def test_other_models_rows_do_not_break_the_query(self, pool, caplog):
        """The outage shape: 3-dim query, a 5-dim row in the table."""
        import logging
        from unittest.mock import AsyncMock, patch

        await self._chunk(
            pool, "current", self._MODEL, [1.0, 0.0, 0.0], "current model chunk"
        )
        await self._chunk(
            pool, "legacy", self._OTHER, [1.0, 0.0, 0.0, 0.0, 0.0], "legacy chunk"
        )
        mem = self._interface(pool)

        with (
            caplog.at_level(logging.WARNING, logger="memory"),
            patch.object(
                mem, "embed", new_callable=AsyncMock, return_value=[1.0, 0.0, 0.0]
            ),
        ):
            rows = await mem._vector_search("anything", top_k=10)

        assert [r["id"] for r in rows] == ["current"]
        assert "different vector dimensions" not in caplog.text

    @pytest.mark.asyncio
    async def test_other_models_rows_are_excluded_at_equal_dimensions(self, pool):
        """The silent case: same dimension, so pgvector never complains."""
        from unittest.mock import AsyncMock, patch

        await self._chunk(
            pool, "current", self._MODEL, [1.0, 0.0, 0.0], "current model chunk"
        )
        await self._chunk(pool, "legacy", self._OTHER, [0.0, 1.0, 0.0], "legacy chunk")
        mem = self._interface(pool)

        # The query vector is the legacy row exactly: without the predicate it
        # is the nearest neighbour and ranks first.
        with patch.object(
            mem, "embed", new_callable=AsyncMock, return_value=[0.0, 1.0, 0.0]
        ):
            rows = await mem._vector_search("anything", top_k=10)

        assert [r["id"] for r in rows] == ["current"]
