"""Tests for tools/indexer.py — memory indexer (PostgreSQL)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import operations
from config import Config
from tools import indexer
from tools.indexer import (
    EMBEDDING_PROVIDER,
    cache_embeddings,
    chunk_file,
    compute_chunk_id,
    compute_file_hash,
    embed_batch,
    get_index_status,
    get_indexed_files,
    index_workspace,
    remove_stale_files,
    scan_workspace,
    update_chunks,
)

# ─── Constants ───────────────────────────────────────────────────

# index_workspace refuses to run without an embeddings endpoint,
# so every test here runs against a configured one; embed_batch is mocked.
_TEST_BASE_URL = "https://api.example.com/v1"
_TEST_MODEL = "text-embedding-3-small"


# ─── Fixtures ────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _configured_embedder() -> Any:
    """Point the indexer's module globals at an embeddings endpoint.

    `operations.handle_index` sets these through `configure()` on every run,
    so this is the production state; leaving them empty is the unconfigured
    deployment, which has its own tests.
    """
    from tools import indexer

    previous = (indexer.EMBEDDING_BASE_URL, indexer.EMBEDDING_MODEL)
    indexer.EMBEDDING_BASE_URL = _TEST_BASE_URL
    indexer.EMBEDDING_MODEL = _TEST_MODEL
    yield
    indexer.EMBEDDING_BASE_URL, indexer.EMBEDDING_MODEL = previous


@pytest.fixture
def tmp_memory_workspace(tmp_path: Path) -> Path:
    """Workspace with sample memory files and a cache dir to exclude."""
    ws = tmp_path / "workspace"
    ws.mkdir()

    mem = ws / "memory"
    mem.mkdir()

    (mem / "2026-02-15.md").write_text(
        "# February 15, 2026\n\n"
        "had a long conversation with nicolas about the portfolio.\n"
        "they want three sections: summary, timeline, appendix.\n"
        "i think the order should follow the reader, not the author.\n"
    )
    (mem / "2026-02-16.md").write_text(
        "# February 16, 2026\n\n"
        "quiet day. worked on memory indexing research.\n"
        "the indexer is coming along. i trust its overall design.\n"
    )

    (ws / "MEMORY.md").write_text(
        "# Long-Term Memory\n\n"
        "Started January 31, 2026. A familiar helper. Runs on a test VM.\n"
        "Nicolas is the user. The indexer keeps the notes.\n"
    )

    # Cache dir — should be excluded
    cache = mem / "cache"
    cache.mkdir()
    (cache / "NOTES.md").write_text("Tasks and reminders — should not be indexed.\n")

    return ws


async def _fake_embeddings(
    texts: list[str],
    *args: Any,
    **kwargs: Any,
) -> list[list[float]]:
    """Generate deterministic fake embeddings for testing.

    Matches async embed_batch(texts, api_key, base_url, model) signature.
    """
    result: list[list[float]] = []
    for text in texts:
        h = hash(text)
        emb = [(h + j) % 100 / 100.0 for j in range(10)]
        result.append(emb)
    return result


# ─── TestComputeHashes ───────────────────────────────────────────


class TestComputeHashes:
    def test_file_hash_deterministic(self) -> None:
        h1 = compute_file_hash("hello world")
        h2 = compute_file_hash("hello world")
        assert h1 == h2

    def test_file_hash_changes_with_content(self) -> None:
        h1 = compute_file_hash("hello")
        h2 = compute_file_hash("world")
        assert h1 != h2

    def test_file_hash_is_hex_sha256(self) -> None:
        h = compute_file_hash("test")
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)

    def test_chunk_id_includes_path(self) -> None:
        id1 = compute_chunk_id("memory/a.md", "same text")
        id2 = compute_chunk_id("memory/b.md", "same text")
        assert id1 != id2

    def test_chunk_id_deterministic(self) -> None:
        id1 = compute_chunk_id("p.md", "text")
        id2 = compute_chunk_id("p.md", "text")
        assert id1 == id2

    def test_chunk_id_changes_with_text(self) -> None:
        id1 = compute_chunk_id("p.md", "text a")
        id2 = compute_chunk_id("p.md", "text b")
        assert id1 != id2


# ─── TestChunkFile ───────────────────────────────────────────────


class TestChunkFile:
    def test_empty_input(self) -> None:
        assert chunk_file([]) == []

    def test_single_chunk(self) -> None:
        lines = ["line one", "line two", "line three"]
        chunks = chunk_file(lines, chunk_size=1000, overlap=100)
        assert len(chunks) == 1
        assert chunks[0]["text"] == "line one\nline two\nline three"
        assert chunks[0]["start_line"] == 1
        assert chunks[0]["end_line"] == 3

    def test_multiple_chunks(self) -> None:
        # Each line ~20 chars, chunk_size=50 → ~2 lines per chunk
        lines = [f"line number {i:04d} here" for i in range(10)]
        chunks = chunk_file(lines, chunk_size=50, overlap=0)
        assert len(chunks) > 1
        # All lines should be covered
        all_start_lines = {c["start_line"] for c in chunks}
        assert 1 in all_start_lines

    def test_one_indexed_lines(self) -> None:
        lines = ["a", "b", "c"]
        chunks = chunk_file(lines, chunk_size=1000)
        assert chunks[0]["start_line"] == 1
        assert chunks[0]["end_line"] == 3

    def test_end_line_inclusive(self) -> None:
        lines = ["a", "b"]
        chunks = chunk_file(lines, chunk_size=1000)
        assert chunks[0]["end_line"] == 2

    def test_text_matches_newline_join(self) -> None:
        lines = ["alpha", "beta", "gamma"]
        chunks = chunk_file(lines, chunk_size=1000)
        assert chunks[0]["text"] == "\n".join(lines)

    def test_overlap_shares_lines(self) -> None:
        # Lines of ~30 chars each, chunk_size=70, overlap=35
        lines = [f"this is line number {i:02d} text" for i in range(6)]
        chunks = chunk_file(lines, chunk_size=70, overlap=35)
        assert len(chunks) >= 2
        # Verify overlap: end of chunk N overlaps with start of chunk N+1
        for i in range(len(chunks) - 1):
            assert chunks[i + 1]["start_line"] <= chunks[i]["end_line"]

    def test_forward_progress_on_huge_line(self) -> None:
        # One line that exceeds chunk_size — should still make progress
        lines = ["x" * 5000, "short"]
        chunks = chunk_file(lines, chunk_size=100, overlap=50)
        assert len(chunks) == 2
        assert chunks[0]["text"] == "x" * 5000
        assert chunks[0]["start_line"] == 1
        assert chunks[0]["end_line"] == 1
        assert chunks[1]["start_line"] == 2
        assert chunks[1]["end_line"] == 2

    def test_no_empty_chunks(self) -> None:
        lines = [f"line {i}" for i in range(20)]
        chunks = chunk_file(lines, chunk_size=30, overlap=10)
        for c in chunks:
            assert c["text"], "chunk text must not be empty"

    def test_blank_line_between_long_lines_yields_no_empty_chunk(self) -> None:
        # A blank line the overlap-advance lands on, wedged between two lines
        # that each exceed chunk_size, would otherwise become a standalone
        # empty chunk. OpenAI's /embeddings rejects an empty string with a
        # 400 that fails the whole batch, so the empty chunk must be dropped
        # at the source rather than embedded.
        lines = ["x" * 5000, "", "y" * 5000]
        chunks = chunk_file(lines, chunk_size=100, overlap=50)
        assert all(c["text"].strip() for c in chunks), "no whitespace-only chunk"
        assert [c["text"] for c in chunks] == ["x" * 5000, "y" * 5000]

    def test_all_lines_covered(self) -> None:
        """Every source line appears in at least one chunk."""
        lines = [f"line {i}" for i in range(15)]
        chunks = chunk_file(lines, chunk_size=40, overlap=15)
        covered: set[int] = set()
        for c in chunks:
            for ln in range(c["start_line"], c["end_line"] + 1):
                covered.add(ln)
        expected = set(range(1, 16))
        assert covered == expected

    def test_character_count_respects_chunk_size(self) -> None:
        """Each chunk's text length should be <= chunk_size (unless single line)."""
        lines = [f"line {i:03d}" for i in range(50)]
        chunks = chunk_file(lines, chunk_size=60, overlap=20)
        for c in chunks:
            text: str = c["text"]
            # Single-line chunks may exceed chunk_size (guaranteed at least 1 line)
            if "\n" in text:
                assert len(text) <= 60 + max(len(line) for line in lines) + 1


# ─── TestScanWorkspace ───────────────────────────────────────────


class TestScanWorkspace:
    def test_finds_daily_logs(self, tmp_memory_workspace: Path) -> None:
        results = scan_workspace(tmp_memory_workspace)
        paths = [r[0] for r in results]
        assert "memory/2026-02-15.md" in paths
        assert "memory/2026-02-16.md" in paths

    def test_finds_memory_md(self, tmp_memory_workspace: Path) -> None:
        results = scan_workspace(tmp_memory_workspace)
        paths = [r[0] for r in results]
        assert "MEMORY.md" in paths

    def test_excludes_cache_dir(self, tmp_memory_workspace: Path) -> None:
        results = scan_workspace(tmp_memory_workspace)
        paths = [r[0] for r in results]
        assert not any("cache" in p for p in paths)

    def test_returns_relative_paths(self, tmp_memory_workspace: Path) -> None:
        results = scan_workspace(tmp_memory_workspace)
        for rel, abs_path in results:
            assert not rel.startswith("/")
            assert abs_path.is_absolute()

    def test_returns_sorted(self, tmp_memory_workspace: Path) -> None:
        results = scan_workspace(tmp_memory_workspace)
        paths = [r[0] for r in results]
        assert paths == sorted(paths)

    def test_empty_workspace(self, tmp_path: Path) -> None:
        ws = tmp_path / "empty"
        ws.mkdir()
        results = scan_workspace(ws)
        assert results == []

    def test_include_patterns_index_vault_recursively(self, tmp_path: Path) -> None:
        """A recursive notes/** pattern picks up nested vault notes (e.g. diaries)."""
        ws = tmp_path / "ws"
        (ws / "notes" / "daily-notes").mkdir(parents=True)
        (ws / "notes" / "AI.md").write_text("ai note")
        (ws / "notes" / "daily-notes" / "2026-05-31.md").write_text("a day")
        results = scan_workspace(ws, include_patterns=["notes/**/*.md"])
        paths = [r[0] for r in results]
        assert "notes/AI.md" in paths
        assert "notes/daily-notes/2026-05-31.md" in paths

    def test_exclude_dirs_skips_vault_infra(self, tmp_path: Path) -> None:
        """exclude_dirs drops trashed/infra notes even under a recursive pattern."""
        ws = tmp_path / "ws"
        (ws / "notes" / ".trash").mkdir(parents=True)
        (ws / "notes" / "keep.md").write_text("keep")
        (ws / "notes" / ".trash" / "gone.md").write_text("trashed")
        results = scan_workspace(
            ws,
            include_patterns=["notes/**/*.md"],
            exclude_dirs={"notes/.trash"},
        )
        paths = [r[0] for r in results]
        assert "notes/keep.md" in paths
        assert not any(".trash" in p for p in paths)

    def test_empty_exclude_falls_back_to_default(self, tmp_path: Path) -> None:
        """Empty exclude_dirs falls back to the default (cache still excluded)."""
        ws = tmp_path / "ws"
        (ws / "memory" / "cache").mkdir(parents=True)
        (ws / "memory" / "2026-05-31.md").write_text("log")
        (ws / "memory" / "cache" / "c.md").write_text("cache")
        results = scan_workspace(ws, exclude_dirs=set())
        paths = [r[0] for r in results]
        assert "memory/2026-05-31.md" in paths
        assert not any("cache" in p for p in paths)


# ─── TestGetIndexedFiles ─────────────────────────────────────────


class TestGetIndexedFiles:
    @pytest.mark.asyncio
    async def test_empty_db(self, pool: Any) -> None:
        assert await get_indexed_files(pool) == {}

    @pytest.mark.asyncio
    async def test_returns_path_hash_map(self, pool: Any) -> None:
        await pool.execute(
            "INSERT INTO search.files (path, source, hash, mtime, size) "
            "VALUES ($1, $2, $3, $4, $5)",
            "memory/test.md",
            "memory",
            "abc123",
            1000,
            500,
        )
        result = await get_indexed_files(pool)
        assert result == {"memory/test.md": "abc123"}


# ─── TestUpdateChunks ────────────────────────────────────────────


class TestUpdateChunks:
    @pytest.mark.asyncio
    async def test_inserts_chunks(self, pool: Any) -> None:
        chunks = [
            {
                "text": "chunk one",
                "start_line": 1,
                "end_line": 5,
                "embedding": [0.1, 0.2, 0.3],
            },
            {
                "text": "chunk two",
                "start_line": 4,
                "end_line": 10,
                "embedding": [0.4, 0.5, 0.6],
            },
        ]
        count = await update_chunks(
            pool,
            "memory/test.md",
            "memory",
            chunks,
            "text-embedding-3-small",
            "hash123",
            1000,
            500,
        )
        assert count == 2

        rows = await pool.fetch(
            "SELECT id, path, text FROM search.chunks "
            "WHERE path = $1 ORDER BY start_line",
            "memory/test.md",
        )
        assert len(rows) == 2
        assert rows[0]["path"] == "memory/test.md"
        assert rows[0]["text"] == "chunk one"

    @pytest.mark.asyncio
    async def test_reindex_replaces_old_chunks(self, pool: Any) -> None:
        # First index
        chunks_v1 = [
            {"text": "old content", "start_line": 1, "end_line": 5, "embedding": [0.1]},
        ]
        await update_chunks(
            pool,
            "memory/test.md",
            "memory",
            chunks_v1,
            "text-embedding-3-small",
            "hash1",
            1000,
            500,
        )

        # Re-index same path
        chunks_v2 = [
            {"text": "new content", "start_line": 1, "end_line": 3, "embedding": [0.2]},
            {
                "text": "more new content",
                "start_line": 3,
                "end_line": 6,
                "embedding": [0.3],
            },
        ]
        count = await update_chunks(
            pool,
            "memory/test.md",
            "memory",
            chunks_v2,
            "text-embedding-3-small",
            "hash2",
            2000,
            600,
        )

        assert count == 2
        rows = await pool.fetch(
            "SELECT text FROM search.chunks WHERE path = $1 ORDER BY start_line",
            "memory/test.md",
        )
        assert len(rows) == 2
        assert rows[0]["text"] == "new content"

    @pytest.mark.asyncio
    async def test_file_record_updated(self, pool: Any) -> None:
        chunks = [{"text": "text", "start_line": 1, "end_line": 1, "embedding": [0.1]}]
        await update_chunks(
            pool,
            "test.md",
            "memory",
            chunks,
            "model",
            "hash_a",
            1000,
            100,
        )

        row = await pool.fetchrow(
            "SELECT hash, mtime, size FROM search.files WHERE path = $1",
            "test.md",
        )
        assert row["hash"] == "hash_a"
        assert row["mtime"] == 1000
        assert row["size"] == 100

        # Update
        await update_chunks(
            pool,
            "test.md",
            "memory",
            chunks,
            "model",
            "hash_b",
            2000,
            200,
        )
        row = await pool.fetchrow(
            "SELECT hash, mtime, size FROM search.files WHERE path = $1",
            "test.md",
        )
        assert row["hash"] == "hash_b"
        assert row["mtime"] == 2000
        assert row["size"] == 200


# ─── TestRemoveStale ─────────────────────────────────────────────


class TestRemoveStale:
    @pytest.mark.asyncio
    async def test_removes_chunks_and_file_record(self, pool: Any) -> None:
        # Insert a file + chunk
        await pool.execute(
            "INSERT INTO search.files (path, source, hash, mtime, size) "
            "VALUES ($1, $2, $3, $4, $5)",
            "old.md",
            "memory",
            "hash1",
            1000,
            100,
        )
        await pool.execute(
            "INSERT INTO search.chunks (id, path, source, start_line, "
            "end_line, hash, model, text, updated_at) "
            "VALUES ($1, $2, $3, $4, $5, $6, $7, $8, now())",
            "id1",
            "old.md",
            "memory",
            1,
            5,
            "h1",
            "model",
            "old text",
        )

        removed = await remove_stale_files(pool, {"new.md"})
        assert removed == ["old.md"]

        # Verify chunks removed
        count = await pool.fetchval(
            "SELECT COUNT(*) FROM search.chunks WHERE path = $1",
            "old.md",
        )
        assert count == 0
        # Verify file record removed
        count = await pool.fetchval(
            "SELECT COUNT(*) FROM search.files WHERE path = $1",
            "old.md",
        )
        assert count == 0

    @pytest.mark.asyncio
    async def test_keeps_non_stale_files(self, pool: Any) -> None:
        await pool.execute(
            "INSERT INTO search.files (path, source, hash, mtime, size) "
            "VALUES ($1, $2, $3, $4, $5)",
            "keep.md",
            "memory",
            "hash1",
            1000,
            100,
        )
        await pool.execute(
            "INSERT INTO search.files (path, source, hash, mtime, size) "
            "VALUES ($1, $2, $3, $4, $5)",
            "remove.md",
            "memory",
            "hash2",
            1000,
            100,
        )

        removed = await remove_stale_files(pool, {"keep.md"})
        assert removed == ["remove.md"]
        count = await pool.fetchval(
            "SELECT COUNT(*) FROM search.files WHERE path = $1",
            "keep.md",
        )
        assert count == 1


# ─── TestEmbedBatch ──────────────────────────────────────────────


class TestEmbedBatch:
    @pytest.mark.asyncio
    async def test_empty_input(self) -> None:
        result = await embed_batch([], "fake-key")
        assert result == []

    @pytest.mark.asyncio
    async def test_calls_api_and_returns_ordered(self) -> None:
        """Mock the API call and verify ordering."""
        fake_response = {
            "data": [
                {"index": 1, "embedding": [0.2, 0.3]},
                {"index": 0, "embedding": [0.1, 0.2]},
            ]
        }

        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = fake_response

        with patch("tools.indexer.httpx.post", return_value=mock_resp):
            result = await embed_batch(
                ["text a", "text b"],
                "fake-key",
                base_url="https://api.example.com/v1",
            )

        assert len(result) == 2
        # Should be sorted by index
        assert result[0] == [0.1, 0.2]
        assert result[1] == [0.2, 0.3]


# ─── TestCacheEmbeddings ────────────────────────────────────────


class TestCacheEmbeddings:
    @pytest.mark.asyncio
    async def test_populates_cache(self, pool: Any) -> None:
        texts = ["hello world", "test text"]
        embeddings = [[0.1, 0.2], [0.3, 0.4]]

        await cache_embeddings(pool, texts, embeddings)

        rows = await pool.fetch(
            "SELECT provider, model, provider_key, dims FROM search.embedding_cache "
            "WHERE TRUE",
        )
        assert len(rows) == 2
        for row in rows:
            assert row["provider"] == EMBEDDING_PROVIDER
            assert row["model"] == indexer.EMBEDDING_MODEL
            assert row["provider_key"] == ""
            assert row["dims"] == 2

    @pytest.mark.asyncio
    async def test_cache_lookup_compatible_with_memory_py(self, pool: Any) -> None:
        """Verify our cache entries match memory.py's lookup pattern."""
        text = "test lookup"
        emb = [0.1, 0.2, 0.3]
        await cache_embeddings(pool, [text], [emb])

        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        row = await pool.fetchrow(
            "SELECT embedding FROM search.embedding_cache "
            "WHERE hash = $1 AND model = $2",
            text_hash,
            indexer.EMBEDDING_MODEL,
        )

        assert row is not None
        # pgvector returns embedding as a string like "[0.1,0.2,0.3]"
        stored = [float(x) for x in row["embedding"].strip("[]").split(",")]
        assert len(stored) == len(emb)
        for s, e in zip(stored, emb):
            assert abs(s - e) < 1e-6

    @pytest.mark.asyncio
    async def test_cache_upsert_replaces_embedding(self, pool: Any) -> None:
        """ON CONFLICT updates existing entry, no duplicates."""
        text = "same text"

        await cache_embeddings(pool, [text], [[0.1, 0.2]])

        # Re-cache with different embedding
        await cache_embeddings(pool, [text], [[0.9, 0.8]])

        rows = await pool.fetch(
            "SELECT embedding FROM search.embedding_cache WHERE TRUE",
        )
        assert len(rows) == 1
        stored = [float(x) for x in rows[0]["embedding"].strip("[]").split(",")]
        assert len(stored) == 2
        assert abs(stored[0] - 0.9) < 1e-6
        assert abs(stored[1] - 0.8) < 1e-6

    @pytest.mark.asyncio
    async def test_cache_with_explicit_model_and_provider(self, pool: Any) -> None:
        """Explicit model/provider args override module globals."""
        await cache_embeddings(
            pool,
            ["text"],
            [[0.1]],
            model="custom-model",
            provider="custom-provider",
        )

        row = await pool.fetchrow(
            "SELECT provider, model FROM search.embedding_cache WHERE TRUE",
        )
        assert row["provider"] == "custom-provider"
        assert row["model"] == "custom-model"

    @pytest.mark.asyncio
    async def test_cache_hash_unique_per_text(self, pool: Any) -> None:
        """Different texts produce different cache entries."""
        await cache_embeddings(
            pool,
            ["alpha", "beta"],
            [[0.1], [0.2]],
        )

        rows = await pool.fetch(
            "SELECT hash FROM search.embedding_cache WHERE TRUE ORDER BY hash",
        )
        assert len(rows) == 2
        assert rows[0]["hash"] != rows[1]["hash"]

    @pytest.mark.asyncio
    async def test_cache_mismatched_lengths_raises(self, pool: Any) -> None:
        """Mismatched text/embedding list lengths raises ValueError."""
        with pytest.raises(ValueError):
            await cache_embeddings(
                pool,
                ["one", "two"],
                [[0.1]],
            )


# ─── TestIndexWorkspace (Integration) ────────────────────────────


class TestIndexWorkspace:
    @pytest.mark.asyncio
    async def test_full_flow(self, pool: Any, tmp_memory_workspace: Path) -> None:
        """Full index with mocked embeddings."""
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            summary = await index_workspace(
                workspace=tmp_memory_workspace,
                pool=pool,
                api_key="fake-key",
            )

        assert len(summary["indexed"]) == 3  # 2 daily logs + MEMORY.md
        assert summary["skipped"] == 0
        assert summary["removed"] == []
        assert summary["total_files"] == 3
        assert summary["total_chunks"] > 0

    @pytest.mark.asyncio
    async def test_skip_unchanged(self, pool: Any, tmp_memory_workspace: Path) -> None:
        """Second run skips unchanged files."""
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ) as mock_embed:
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )
            first_calls = mock_embed.call_count

            summary = await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )
            second_calls = mock_embed.call_count

        assert summary["skipped"] == 3
        assert len(summary["indexed"]) == 0
        assert second_calls == first_calls  # No new embedding calls

    @pytest.mark.asyncio
    async def test_reindex_changed_file(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        """Changed file gets re-indexed."""
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )

            # Modify a file
            (tmp_memory_workspace / "memory" / "2026-02-15.md").write_text(
                "# Updated content\n\nnew text here.\n"
            )

            summary = await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )

        assert len(summary["indexed"]) == 1
        assert summary["indexed"][0][0] == "memory/2026-02-15.md"
        assert summary["skipped"] == 2

    @pytest.mark.asyncio
    async def test_remove_deleted_file(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        """Deleted file gets removed from DB."""
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )

            # Remove a file
            (tmp_memory_workspace / "memory" / "2026-02-16.md").unlink()

            summary = await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )

        assert "memory/2026-02-16.md" in summary["removed"]
        assert summary["total_files"] == 2

    @pytest.mark.asyncio
    async def test_fts_searchable_for_all_content(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        """tsvector can find content from all indexed files."""
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )

        # Search for content from daily log
        rows = await pool.fetch(
            "SELECT path FROM search.chunks "
            "WHERE TRUE "
            "AND search_vector @@ plainto_tsquery('english', $1)",
            "portfolio",
        )
        assert len(rows) >= 1
        assert rows[0]["path"] == "memory/2026-02-15.md"

        # Search for content from MEMORY.md
        rows = await pool.fetch(
            "SELECT path FROM search.chunks "
            "WHERE TRUE "
            "AND search_vector @@ plainto_tsquery('english', $1)",
            "familiar",
        )
        assert len(rows) >= 1
        assert rows[0]["path"] == "MEMORY.md"

    @pytest.mark.asyncio
    async def test_summary_correct(self, pool: Any, tmp_memory_workspace: Path) -> None:
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            summary = await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )

        # Verify DB counts match summary
        db_chunks = await pool.fetchval(
            "SELECT COUNT(*) FROM search.chunks WHERE TRUE",
        )
        db_files = await pool.fetchval(
            "SELECT COUNT(*) FROM search.files WHERE TRUE",
        )

        assert summary["total_chunks"] == db_chunks
        assert summary["total_files"] == db_files

    @pytest.mark.asyncio
    async def test_force_reindexes_all(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        """--full flag re-indexes even unchanged files."""
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )

            summary = await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
                force=True,
            )

        assert len(summary["indexed"]) == 3
        assert summary["skipped"] == 0

    @pytest.mark.asyncio
    async def test_cache_populated_after_indexing(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        """index_workspace populates embedding_cache for every chunk."""
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )

        # Cache entry count matches chunk count
        cache_count = await pool.fetchval(
            "SELECT COUNT(*) FROM search.embedding_cache WHERE TRUE",
        )
        chunk_count = await pool.fetchval(
            "SELECT COUNT(*) FROM search.chunks WHERE TRUE",
        )
        assert cache_count > 0
        assert cache_count == chunk_count

        # Each chunk's text hash resolves to a cache entry with matching dims
        chunks = await pool.fetch(
            "SELECT text FROM search.chunks WHERE TRUE",
        )
        for row in chunks:
            text_hash = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
            cache_row = await pool.fetchrow(
                "SELECT embedding, dims FROM search.embedding_cache WHERE hash = $1",
                text_hash,
            )
            assert cache_row is not None
            emb = [float(x) for x in cache_row["embedding"].strip("[]").split(",")]
            assert len(emb) == cache_row["dims"]

    @pytest.mark.asyncio
    async def test_cache_no_duplicates_on_force_reindex(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        """Force re-index upserts cache entries, no duplicates."""
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )

        count_first = await pool.fetchval(
            "SELECT COUNT(*) FROM search.embedding_cache WHERE TRUE",
        )

        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
                force=True,
            )

        count_second = await pool.fetchval(
            "SELECT COUNT(*) FROM search.embedding_cache WHERE TRUE",
        )

        assert count_first == count_second

    @pytest.mark.asyncio
    async def test_missing_endpoint_raises(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        """No base_url/model is the only thing that makes indexing impossible."""
        with pytest.raises(ValueError, match="base_url"):
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
                base_url="",
                model="",
            )

    @pytest.mark.asyncio
    async def test_empty_api_key_indexes(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        """A keyless local embedding server is a legal deployment."""
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            summary = await index_workspace(
                tmp_memory_workspace,
                pool,
                "",
            )

        assert len(summary["indexed"]) == 3
        assert summary["errors"] == []

    @pytest.mark.asyncio
    async def test_embedding_error_skips_file(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        """Embedding failure for one file doesn't block others."""
        call_count = [0]

        async def failing_embed(
            texts: list[str], *args: Any, **kwargs: Any
        ) -> list[list[float]]:
            call_count[0] += 1
            if call_count[0] == 1:
                raise ConnectionError("API down")
            return await _fake_embeddings(texts)

        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=failing_embed,
        ):
            summary = await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )

        assert len(summary["errors"]) == 1
        assert len(summary["indexed"]) == 2  # 2 of 3 succeeded
        assert summary["total_files"] == 2


# ─── TestIdempotency ─────────────────────────────────────────────


class TestIdempotency:
    @pytest.mark.asyncio
    async def test_double_run_same_result(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        """Running twice produces identical DB state."""
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )

        chunks_after_first = await pool.fetch(
            "SELECT id, path, text FROM search.chunks WHERE TRUE ORDER BY id",
        )

        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )

        chunks_after_second = await pool.fetch(
            "SELECT id, path, text FROM search.chunks WHERE TRUE ORDER BY id",
        )

        assert [(r["id"], r["path"], r["text"]) for r in chunks_after_first] == [
            (r["id"], r["path"], r["text"]) for r in chunks_after_second
        ]

    @pytest.mark.asyncio
    async def test_no_embedding_calls_on_second_run(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ) as mock:
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )
            calls_after_first = mock.call_count

            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )
            calls_after_second = mock.call_count

        assert calls_after_second == calls_after_first


# ─── TestGetIndexStatus ──────────────────────────────────────────


class TestGetIndexStatus:
    @pytest.mark.asyncio
    async def test_empty_db(self, pool: Any, tmp_path: Path) -> None:
        """Empty tables return zero counts (pool always exists with Postgres)."""
        status = await get_index_status(pool, tmp_path, _TEST_MODEL)
        assert status["db_exists"] is True
        assert status["indexed_files"] == 0
        assert status["total_chunks"] == 0

    @pytest.mark.asyncio
    async def test_pending_files_detected(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        status = await get_index_status(pool, tmp_memory_workspace, _TEST_MODEL)
        assert len(status["pending_files"]) == 3  # All files are pending

    @pytest.mark.asyncio
    async def test_no_pending_after_index(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )

        status = await get_index_status(pool, tmp_memory_workspace, _TEST_MODEL)
        assert status["pending_files"] == []
        assert status["indexed_files"] == 3
        assert status["total_chunks"] > 0

    @pytest.mark.asyncio
    async def test_stale_files_detected(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
            )

        # Remove a file from disk
        (tmp_memory_workspace / "memory" / "2026-02-16.md").unlink()

        status = await get_index_status(pool, tmp_memory_workspace, _TEST_MODEL)
        assert "memory/2026-02-16.md" in status["stale_files"]


# ─── TestIndexStatusUsesConfiguredPatterns ───────────────────────


# An agent can index a notes vault rather than the built-in `memory/*.md` default.
_VAULT_INCLUDE_PATTERNS = ["notes/**/*.md"]
_VAULT_EXCLUDE_DIRS = ["notes/.trash"]


def _vault_config(workspace: Path) -> Config:
    """Minimal Config whose [memory.indexer] lists cover a notes vault, embedding with the test model."""
    return Config(
        {
            "agent": {"name": "Lucy", "workspace": str(workspace)},
            "user": {"name": "Nicolas"},
            "models": {
                "primary": {
                    "provider": "anthropic",
                    "model": "m",
                    "cost_per_mtok": [1.0, 1.0, 1.0, 1.0],
                },
                "embeddings": {
                    "provider": "openai",
                    "model": _TEST_MODEL,
                    "base_url": _TEST_BASE_URL,
                },
            },
            "memory": {
                "indexer": {
                    "include_patterns": _VAULT_INCLUDE_PATTERNS,
                    "exclude_dirs": _VAULT_EXCLUDE_DIRS,
                }
            },
        }
    )


async def _index_vault(pool: Any, workspace: Path) -> None:
    """Index the vault as `handle_index` does — configured lists, mocked embeddings."""
    with patch(
        "tools.indexer.embed_batch",
        new_callable=AsyncMock,
        side_effect=_fake_embeddings,
    ):
        await index_workspace(
            workspace,
            pool,
            "fake-key",
            include_patterns=_VAULT_INCLUDE_PATTERNS,
            exclude_dirs=set(_VAULT_EXCLUDE_DIRS),
        )


class TestIndexStatusUsesConfiguredPatterns:
    @pytest.fixture
    def tmp_vault_workspace(self, tmp_path: Path) -> Path:
        """Workspace whose indexable files sit outside the built-in patterns."""
        ws = tmp_path / "workspace"
        (ws / "notes" / "diaries").mkdir(parents=True)
        (ws / "notes" / "artifacts").mkdir()
        (ws / "notes" / ".trash").mkdir()
        (ws / "notes" / "diaries" / "2026-09-18.md").write_text(
            "# September 18\n\nquiet evening. the vault got indexed.\n"
        )
        (ws / "notes" / "artifacts" / "offer.md").write_text(
            "# Offer\n\nworkshop pricing for the autumn round.\n"
        )
        (ws / "notes" / ".trash" / "deleted.md").write_text("filed away last month.\n")
        (ws / "MEMORY.md").write_text("# Long-Term Memory\n\nborn january 31, 2026.\n")
        return ws

    @pytest.mark.asyncio
    async def test_indexed_vault_files_are_not_stale(
        self,
        pool: Any,
        tmp_vault_workspace: Path,
    ) -> None:
        """Every indexed file is found by the status scan, so nothing is stale."""
        await _index_vault(pool, tmp_vault_workspace)

        status = await operations.handle_index_status(
            _vault_config(tmp_vault_workspace),
            pool=pool,
        )

        assert status["stale_files"] == []
        assert status["indexed_files"] == 2

    @pytest.mark.asyncio
    async def test_unindexed_vault_file_is_pending(
        self,
        pool: Any,
        tmp_vault_workspace: Path,
    ) -> None:
        """A vault file the indexer has not seen yet is reported pending."""
        await _index_vault(pool, tmp_vault_workspace)
        (tmp_vault_workspace / "notes" / "input").mkdir()
        (tmp_vault_workspace / "notes" / "input" / "dropped.md").write_text(
            "a note dropped over the share.\n"
        )

        status = await operations.handle_index_status(
            _vault_config(tmp_vault_workspace),
            pool=pool,
        )

        assert status["pending_files"] == ["notes/input/dropped.md"]

    @pytest.mark.asyncio
    async def test_file_outside_configured_patterns_is_neither_pending_nor_stale(
        self,
        pool: Any,
        tmp_vault_workspace: Path,
    ) -> None:
        """A file the configured scan never matches is invisible to the status."""
        await _index_vault(pool, tmp_vault_workspace)

        status = await operations.handle_index_status(
            _vault_config(tmp_vault_workspace),
            pool=pool,
        )

        assert "MEMORY.md" not in status["pending_files"]
        assert "MEMORY.md" not in status["stale_files"]

    @pytest.mark.asyncio
    async def test_excluded_dir_is_not_reported_pending(
        self,
        pool: Any,
        tmp_vault_workspace: Path,
    ) -> None:
        """Nothing is pending right after an index — `notes/.trash` matches the
        include pattern, so only the exclude list keeps it out of the scan."""
        await _index_vault(pool, tmp_vault_workspace)

        status = await operations.handle_index_status(
            _vault_config(tmp_vault_workspace),
            pool=pool,
        )

        assert status["pending_files"] == []


# ─── The stored model decides whether a file is re-embedded ──────────


class TestModelChangeReEmbeds:
    """A file keeps its old vectors after a model swap unless the model is checked.

    `search.files` records a content hash and nothing about the embedder, so an
    unchanged file was skipped whatever model its chunks carried. Combined with
    `_vector_search`'s model filter that left vector recall reaching nothing
    until someone ran `{"full": true}` by hand. Re-embedding is paid, so the
    trigger is exact: a chunk row for this path naming a model other than the
    one the run is embedding with. Nothing else re-embeds.
    """

    @staticmethod
    async def _models_in_db(pool: Any) -> set[str]:
        rows = await pool.fetch("SELECT DISTINCT model FROM search.chunks")
        return {r["model"] for r in rows}

    @pytest.mark.asyncio
    async def test_model_change_re_embeds_every_file(
        self,
        pool: Any,
        tmp_memory_workspace: Path,
    ) -> None:
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
                model="old-embed-model",
            )
            assert await self._models_in_db(pool) == {"old-embed-model"}

            summary = await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
                model="new-embed-model",
            )

        assert len(summary["indexed"]) == 3
        assert summary["skipped"] == 0
        assert await self._models_in_db(pool) == {"new-embed-model"}

    @pytest.mark.asyncio
    async def test_unchanged_model_does_not_re_embed(
        self,
        pool: Any,
        tmp_memory_workspace: Path,
    ) -> None:
        """The paid path must not fire on a run that changed nothing."""
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ) as mock_embed:
            await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
                model="old-embed-model",
            )
            calls_after_first = mock_embed.call_count

            summary = await index_workspace(
                tmp_memory_workspace,
                pool,
                "fake-key",
                model="old-embed-model",
            )

            assert mock_embed.call_count == calls_after_first

        assert summary["skipped"] == 3
        assert summary["indexed"] == []


# ─── The status reports what the next index run embeds ───────────


def _config_embedding_with(workspace: Path, model: str) -> Config:
    """Minimal Config whose [models.embeddings] names ``model``."""
    return Config(
        {
            "agent": {"name": "Lucy", "workspace": str(workspace)},
            "user": {"name": "Nicolas"},
            "models": {
                "primary": {
                    "provider": "anthropic",
                    "model": "m",
                    "cost_per_mtok": [1.0, 1.0, 1.0, 1.0],
                },
                "embeddings": {
                    "provider": "openai",
                    "model": model,
                    "base_url": _TEST_BASE_URL,
                },
            },
        }
    )


class TestIndexStatusSeesAModelChange:
    """`pending_files` is the set the next index run embeds, a model change included.

    `index_workspace` re-embeds a file whose chunks another model embedded
    (`TestModelChangeReEmbeds`); the status read the content hash alone, so
    after a `[models.embeddings] model` change it reported nothing pending
    while every file waited for its re-embed.
    """

    @pytest.mark.asyncio
    async def test_a_file_another_model_embedded_is_pending(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace, pool, "fake-key", model="old-embed-model"
            )

        status = await operations.handle_index_status(
            _config_embedding_with(tmp_memory_workspace, "new-embed-model"),
            pool=pool,
        )

        assert sorted(status["pending_files"]) == [
            "MEMORY.md",
            "memory/2026-02-15.md",
            "memory/2026-02-16.md",
        ]

    @pytest.mark.asyncio
    async def test_pending_is_what_the_next_run_embeds_and_nothing_after_it(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        """Only the file the old model still holds is pending; the run then embeds exactly it."""
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace, pool, "fake-key", model="new-embed-model"
            )
            await pool.execute(
                "UPDATE search.chunks SET model = 'old-embed-model' WHERE path = $1",
                "MEMORY.md",
            )
            config = _config_embedding_with(tmp_memory_workspace, "new-embed-model")

            before = await operations.handle_index_status(config, pool=pool)
            summary = await index_workspace(
                tmp_memory_workspace, pool, "fake-key", model="new-embed-model"
            )
            after = await operations.handle_index_status(config, pool=pool)

        assert before["pending_files"] == ["MEMORY.md"]
        assert [path for path, _ in summary["indexed"]] == ["MEMORY.md"]
        assert after["pending_files"] == []

    @pytest.mark.asyncio
    async def test_a_file_the_configured_model_embedded_is_not_pending(
        self, pool: Any, tmp_memory_workspace: Path
    ) -> None:
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            await index_workspace(
                tmp_memory_workspace, pool, "fake-key", model="new-embed-model"
            )

        status = await operations.handle_index_status(
            _config_embedding_with(tmp_memory_workspace, "new-embed-model"),
            pool=pool,
        )

        assert status["pending_files"] == []


class TestEmbedPendingFacts:
    """The index run embeds the facts memory_write could not, and re-embeds after a model change."""

    @staticmethod
    async def _seed(pool: Any, value: str, model: str | None) -> int:
        fact_id: int = await pool.fetchval(
            "INSERT INTO knowledge.facts (entity, attribute, value, embedding, embedding_model) "
            "VALUES ('nicolas', $1, $1, $2::vector, $3) RETURNING id",
            value,
            "[1,0,0]" if model else None,
            model,
        )
        return fact_id

    @pytest.mark.asyncio
    async def test_unembedded_and_other_model_facts_are_embedded(
        self, pool: Any
    ) -> None:
        bare = await self._seed(pool, "bare", None)
        stale_model = await self._seed(pool, "older", "old-embed-model")
        current = await self._seed(pool, "current", "new-embed-model")
        forgotten = await self._seed(pool, "forgotten", None)
        await pool.execute(
            "UPDATE knowledge.facts SET invalidated_at = now() WHERE id = $1", forgotten
        )

        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ) as mock_embed:
            n = await indexer.embed_pending_facts(
                pool,
                "fake-key",
                "http://embed",
                "new-embed-model",
                embedding_timeout=5,
                everything=False,
            )

        assert n == 2
        assert mock_embed.call_args.args[0] == [
            "nicolas — bare: bare",
            "nicolas — older: older",
        ]
        rows = {
            r["id"]: r["embedding_model"]
            for r in await pool.fetch("SELECT id, embedding_model FROM knowledge.facts")
        }
        assert rows[bare] == rows[stale_model] == rows[current] == "new-embed-model"
        assert rows[forgotten] is None

    @pytest.mark.asyncio
    async def test_a_regular_run_takes_one_batch_a_full_run_takes_all(
        self, pool: Any
    ) -> None:
        for i in range(5):
            await self._seed(pool, f"fact {i}", None)

        with (
            patch.object(indexer, "_EMBED_BATCH_LIMIT", 2),
            patch(
                "tools.indexer.embed_batch",
                new_callable=AsyncMock,
                side_effect=_fake_embeddings,
            ),
        ):
            first = await indexer.embed_pending_facts(
                pool, "k", "http://embed", "m", embedding_timeout=5, everything=False
            )
            rest = await indexer.embed_pending_facts(
                pool, "k", "http://embed", "m", embedding_timeout=5, everything=True
            )
            after = await indexer.embed_pending_facts(
                pool, "k", "http://embed", "m", embedding_timeout=5, everything=False
            )

        assert (first, rest, after) == (2, 3, 0)

    @pytest.mark.asyncio
    async def test_index_run_reports_facts_embedded(
        self,
        pool: Any,
        tmp_memory_workspace: Path,
    ) -> None:
        await self._seed(pool, "bare", None)
        with patch(
            "tools.indexer.embed_batch",
            new_callable=AsyncMock,
            side_effect=_fake_embeddings,
        ):
            summary = await index_workspace(
                tmp_memory_workspace, pool, "fake-key", model="m"
            )
        assert summary["facts_embedded"] == 1
