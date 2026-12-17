"""Memory indexer — scan workspace, chunk, embed, write to PostgreSQL.

Incremental and idempotent. Designed to run from cron.
Populates the same Postgres tables that memory.py reads from.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import asyncpg
import httpx

import metrics
from memory import fact_embedding_text, vector_literal
from providers import Usage

if TYPE_CHECKING:
    from conversion import CurrencyConverter
    from metering import MeteringDB

log = logging.getLogger(__name__)


class EmbeddingsNotConfigured(ValueError):
    """Indexing was asked for on a deployment that has no embeddings endpoint.

    A deployment fact the operator resolves in ``lucyd.toml``, not a fault:
    ``POST /api/v1/index`` reports it as 503 rather than an internal error.
    """


# ─── Module config (set by configure(), defaults for standalone use) ──

CHUNK_SIZE_CHARS = 1600  # ~400 tokens at ~4 chars/token
CHUNK_OVERLAP_CHARS = 320  # ~80 tokens overlap
EMBEDDING_MODEL = ""
EMBEDDING_BASE_URL = ""
EMBEDDING_PROVIDER = ""  # embedding_cache provider column; provider label on the API-call metrics and metering row
SOURCE = "memory"
INCLUDE_PATTERNS = ["memory/*.md", "MEMORY.md"]
EXCLUDE_DIRS = {"memory/cache"}
_EMBED_BATCH_LIMIT = 100

# Cost tracking (set by configure, used by embed_batch)
_METERING: MeteringDB | None = None
_CONVERTER: CurrencyConverter | None = None
_COST_RATES: list[float] = []
_CURRENCY: str = "EUR"

# Pool (set by configure, used by index_workspace)
_POOL: asyncpg.Pool | None = None


def configure(
    chunk_size: int = 1600,
    chunk_overlap: int = 320,
    embed_batch_limit: int = 100,
    embedding_model: str = "",
    embedding_base_url: str = "",
    embedding_provider: str = "",
    metering: MeteringDB | None = None,
    converter: CurrencyConverter | None = None,
    cost_rates: list[float] | None = None,
    currency: str = "EUR",
    pool: asyncpg.Pool | None = None,
    **_: object,
) -> None:
    """Set the module config: chunking and batch size from ``[memory.indexer]``,
    the endpoint, provider label and cost rates from ``[models.embeddings]``."""
    global CHUNK_SIZE_CHARS, CHUNK_OVERLAP_CHARS, _EMBED_BATCH_LIMIT
    global EMBEDDING_MODEL, EMBEDDING_BASE_URL, EMBEDDING_PROVIDER
    global _METERING, _CONVERTER, _COST_RATES, _CURRENCY
    global _POOL
    CHUNK_SIZE_CHARS = chunk_size
    CHUNK_OVERLAP_CHARS = chunk_overlap
    _EMBED_BATCH_LIMIT = embed_batch_limit
    EMBEDDING_MODEL = embedding_model
    EMBEDDING_BASE_URL = embedding_base_url
    EMBEDDING_PROVIDER = embedding_provider
    _METERING = metering
    _CONVERTER = converter
    _COST_RATES = cost_rates or []
    _CURRENCY = currency
    _POOL = pool


# ─── Pure Functions ──────────────────────────────────────────────


def compute_file_hash(content: str) -> str:
    """SHA-256 of file content string. For files table change detection."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def compute_chunk_id(path: str, text: str) -> str:
    """Deterministic chunk ID: SHA-256 of 'path:text'."""
    return hashlib.sha256(f"{path}:{text}".encode()).hexdigest()


def chunk_file(
    lines: list[str],
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[dict[str, Any]]:
    """Split lines into overlapping chunks by character count.

    Returns [{"text": str, "start_line": int, "end_line": int}].
    Lines are 1-indexed, end_line inclusive. Splits on line boundaries
    only. Character count includes joining newlines.
    """
    if chunk_size is None:
        chunk_size = CHUNK_SIZE_CHARS
    if overlap is None:
        overlap = CHUNK_OVERLAP_CHARS

    if not lines:
        return []

    chunks = []
    start_idx = 0

    while start_idx < len(lines):
        chunk_lines: list[str] = []
        char_count = 0
        end_idx = start_idx

        while end_idx < len(lines):
            line = lines[end_idx]
            added = len(line) + (1 if chunk_lines else 0)
            if char_count + added > chunk_size and chunk_lines:
                break
            chunk_lines.append(line)
            char_count += added
            end_idx += 1

        text = "\n".join(chunk_lines)
        # Skip whitespace-only chunks: a blank-line run the overlap-advance
        # lands on can yield an empty string, which the embedding API rejects
        # (400) for the whole batch. An empty chunk carries no information.
        if text.strip():
            chunks.append(
                {
                    "text": text,
                    "start_line": start_idx + 1,
                    "end_line": start_idx + len(chunk_lines),
                }
            )

        if end_idx >= len(lines):
            break

        overlap_chars = 0
        overlap_start = end_idx
        for i in range(end_idx - 1, start_idx - 1, -1):
            line_cost = len(lines[i]) + 1
            if overlap_chars + line_cost > overlap:
                break
            overlap_chars += line_cost
            overlap_start = i

        start_idx = max(start_idx + 1, overlap_start)

    return chunks


def effective_include_patterns(configured: list[str] | None) -> list[str]:
    """The patterns a scan actually walks: the configured ones, else the built-in.

    The model-facing texts that name the indexed file set (``memory_search``'s
    description, a sub-agent's memory conventions) read it here, so what they
    promise is what ``scan_workspace`` covers.
    """
    return list(configured) if configured else list(INCLUDE_PATTERNS)


def scan_workspace(
    workspace: Path,
    include_patterns: list[str] | None = None,
    exclude_dirs: set[str] | None = None,
) -> list[tuple[str, Path]]:
    """Scan workspace for indexable memory files.

    Returns [(relative_path, absolute_path)] sorted by path.
    """
    patterns = effective_include_patterns(include_patterns)
    excludes = exclude_dirs if exclude_dirs else EXCLUDE_DIRS
    results: dict[str, Path] = {}
    for pattern in patterns:
        for p in workspace.glob(pattern):
            if not p.is_file():
                continue
            rel = str(p.relative_to(workspace))
            rel = rel.replace("\\", "/")
            if any(rel.startswith(d + "/") for d in excludes):
                continue
            results[rel] = p
    return sorted(results.items())


# ─── DB Functions (async, PostgreSQL) ────────────────────────────


async def get_indexed_files(pool: asyncpg.Pool) -> dict[str, str]:
    """Returns {path: content_hash} from search.files table."""
    rows = await pool.fetch("SELECT path, hash FROM search.files")
    return {row["path"]: row["hash"] for row in rows}


async def get_indexed_chunk_models(pool: asyncpg.Pool) -> dict[str, set[str]]:
    """Returns {path: {model, ...}} from search.chunks.

    A path normally maps to one model — ``update_chunks`` replaces a file's
    chunks wholesale — but the set is what the caller needs: the question is
    whether any stored chunk was embedded by something other than the model
    now in use.
    """
    rows = await pool.fetch("SELECT DISTINCT path, model FROM search.chunks")
    models: dict[str, set[str]] = {}
    for row in rows:
        models.setdefault(row["path"], set()).add(row["model"])
    return models


def _embedded_current(
    rel_path: str,
    file_hash: str,
    indexed: dict[str, str],
    chunk_models: dict[str, set[str]],
    model: str,
) -> bool:
    """Whether the index holds ``rel_path`` as it is: its content hash, every chunk by ``model``.

    The one test of what an index run skips and what the index status leaves
    out of ``pending_files``, so the status names what the next run embeds.
    """
    stored_models = chunk_models.get(rel_path, set())
    return indexed.get(rel_path) == file_hash and stored_models <= {model}


async def update_chunks(
    pool: asyncpg.Pool,
    path: str,
    source: str,
    chunks: list[dict[str, Any]],
    model: str,
    file_hash: str,
    file_mtime: int,
    file_size: int,
) -> int:
    """Replace all chunks for a file. tsvector is auto-maintained.

    Returns count of chunks inserted.
    """
    async with pool.acquire() as conn:
        async with conn.transaction():
            # Remove old chunks for this path
            await conn.execute(
                "DELETE FROM search.chunks WHERE path = $1",
                path,
            )

            # Insert new chunks
            for chunk in chunks:
                chunk_id = compute_chunk_id(path, chunk["text"])
                chunk_hash = compute_file_hash(chunk["text"])
                embedding = chunk.get("embedding")
                embedding_str: str | None = None
                if embedding:
                    embedding_str = "[" + ",".join(str(f) for f in embedding) + "]"

                await conn.execute(
                    """INSERT INTO search.chunks
                       (id, path, source,
                        start_line, end_line, hash, model, text,
                        embedding, updated_at)
                       VALUES ($1, $2, $3, $4, $5, $6, $7, $8,
                               $9::vector, now())""",
                    chunk_id,
                    path,
                    source,
                    chunk["start_line"],
                    chunk["end_line"],
                    chunk_hash,
                    model,
                    chunk["text"],
                    embedding_str,
                )

            # Upsert files table
            await conn.execute(
                """INSERT INTO search.files (path, source, hash, mtime, size)
                   VALUES ($1, $2, $3, $4, $5)
                   ON CONFLICT (path)
                   DO UPDATE SET hash = EXCLUDED.hash,
                                 mtime = EXCLUDED.mtime,
                                 size = EXCLUDED.size""",
                path,
                source,
                file_hash,
                file_mtime,
                file_size,
            )

    return len(chunks)


async def remove_stale_files(
    pool: asyncpg.Pool,
    current_paths: set[str],
) -> list[str]:
    """Remove files and chunks not in current_paths. Returns removed paths."""
    rows = await pool.fetch("SELECT path FROM search.files")
    removed = []
    for row in rows:
        db_path: str = row["path"]
        if db_path not in current_paths:
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "DELETE FROM search.chunks WHERE path = $1",
                        db_path,
                    )
                    await conn.execute(
                        "DELETE FROM search.files WHERE path = $1",
                        db_path,
                    )
            removed.append(db_path)
    return removed


# ─── Embedding Functions ────────────────────────────────────────


async def embed_batch(
    texts: list[str],
    api_key: str,
    base_url: str | None = None,
    model: str | None = None,
    embedding_timeout: int = 15,
) -> list[list[float]]:
    """Embed texts via OpenAI-compatible batch API.

    Returns list of embedding vectors in same order as input.
    Batches into groups of ``[memory.indexer] embed_batch_limit``.
    """
    if not texts:
        return []

    base_url = base_url if base_url is not None else EMBEDDING_BASE_URL
    model = model if model is not None else EMBEDDING_MODEL

    all_embeddings: list[tuple[int, list[float]]] = []

    for batch_start in range(0, len(texts), _EMBED_BATCH_LIMIT):
        batch = texts[batch_start : batch_start + _EMBED_BATCH_LIMIT]

        url = f"{base_url.rstrip('/')}/embeddings"

        # A keyless local embedding server gets a keyless request; sending it a
        # "Bearer " with no key is worse than sending no header at all.
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        try:
            resp = httpx.post(
                url,
                json={"model": model, "input": batch},
                headers=headers,
                timeout=embedding_timeout,
            )
            resp.raise_for_status()
        except Exception:
            if metrics.ENABLED:
                metrics.API_CALLS_TOTAL.labels(
                    model=model or "",
                    provider=EMBEDDING_PROVIDER,
                    status="error",
                ).inc()
            raise
        data = resp.json()

        for item in data["data"]:
            all_embeddings.append((batch_start + item["index"], item["embedding"]))

        # Record embedding call metrics + cost
        usage_data = data.get("usage", {})
        if usage_data:
            usage = Usage(input_tokens=usage_data.get("prompt_tokens", 0))
            metrics.record_api_call(
                model or "",
                EMBEDDING_PROVIDER,
                usage,
            )
            if _METERING and _COST_RATES:
                await _METERING.record(
                    session_id="indexer",
                    model=model or "",
                    provider=EMBEDDING_PROVIDER,
                    usage=usage,
                    cost_rates=_COST_RATES,
                    call_type="embedding",
                    converter=_CONVERTER,
                    currency=_CURRENCY,
                )

    all_embeddings.sort(key=lambda x: x[0])
    return [emb for _, emb in all_embeddings]


async def cache_embeddings(
    pool: asyncpg.Pool,
    texts: list[str],
    embeddings: list[list[float]],
    model: str | None = None,
    provider: str | None = None,
) -> None:
    """Populate embedding_cache so memory.py runtime hits cache."""
    model = model if model is not None else EMBEDDING_MODEL
    provider = provider if provider is not None else EMBEDDING_PROVIDER
    for text, embedding in zip(texts, embeddings, strict=True):
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        embedding_str = "[" + ",".join(str(f) for f in embedding) + "]"
        await pool.execute(
            """INSERT INTO search.embedding_cache
               (provider, model, provider_key,
                hash, embedding, dims, updated_at)
               VALUES ($1, $2, '', $3, $4::vector, $5, now())
               ON CONFLICT (provider, model, provider_key, hash)
               DO UPDATE SET embedding = EXCLUDED.embedding,
                             dims = EXCLUDED.dims,
                             updated_at = now()""",
            provider,
            model,
            text_hash,
            embedding_str,
            len(embedding),
        )


# ─── Fact embeddings ────────────────────────────────────────────


async def embed_pending_facts(
    pool: asyncpg.Pool,
    api_key: str,
    base_url: str,
    model: str,
    *,
    embedding_timeout: int,
    everything: bool,
) -> int:
    """Embed live facts that have no embedding by *model*; return how many.

    ``memory_write`` embeds a fact as it stores it, so this catches the rest:
    facts written before facts had embeddings, a write whose embedding call
    failed, and every fact after a model change (``memory.similar_facts``
    compares only rows of the current model). One batch per run unless
    *everything*: ``embed_batch`` posts synchronously, so the hourly run holds
    the event loop for one call at most; a full index run takes them all.
    """
    rows = await pool.fetch(
        "SELECT id, entity, attribute, value FROM knowledge.facts "
        "WHERE invalidated_at IS NULL "
        "AND (embedding IS NULL OR embedding_model IS DISTINCT FROM $1) "
        "ORDER BY id LIMIT $2",
        model,
        None if everything else _EMBED_BATCH_LIMIT,
    )
    if not rows:
        return 0
    texts = [fact_embedding_text(r["entity"], r["attribute"], r["value"]) for r in rows]
    embeddings = await embed_batch(
        texts,
        api_key,
        base_url,
        model,
        embedding_timeout=embedding_timeout,
    )
    await pool.executemany(
        "UPDATE knowledge.facts SET embedding = $2::vector, embedding_model = $3 "
        "WHERE id = $1",
        [
            (r["id"], vector_literal(e), model)
            for r, e in zip(rows, embeddings, strict=True)
        ],
    )
    return len(rows)


# ─── Main Entry Point ───────────────────────────────────────────


async def index_workspace(
    workspace: Path,
    pool: asyncpg.Pool,
    api_key: str,
    base_url: str | None = None,
    model: str | None = None,
    force: bool = False,
    embedding_timeout: int = 15,
    include_patterns: list[str] | None = None,
    exclude_dirs: set[str] | None = None,
) -> dict[str, Any]:
    """Scan workspace, chunk changed files, embed, and write to Postgres.

    A file is embedded when its content hash changed, when ``force`` is set, or
    when a chunk of it in ``search.chunks`` carries a model other than the one
    this run embeds with — that last case is what keeps a model swap from
    leaving vectors ``MemoryInterface._vector_search`` filters out forever.
    Nothing else re-embeds: embedding is a paid call, so an unchanged file
    under an unchanged model is skipped on every run.

    Returns summary dict with indexed/skipped/removed counts.
    """
    base_url = base_url if base_url is not None else EMBEDDING_BASE_URL
    model = model if model is not None else EMBEDDING_MODEL

    # The key is optional (a local server may want none); the endpoint is not.
    if not base_url or not model:
        raise EmbeddingsNotConfigured(
            "Workspace indexing needs an embeddings endpoint: set base_url and "
            "model under [models.embeddings] in lucyd.toml and restart the "
            f"daemon (base_url={base_url!r}, model={model!r})"
        )

    # 1. Scan workspace
    file_list = scan_workspace(
        workspace,
        include_patterns=include_patterns,
        exclude_dirs=exclude_dirs,
    )
    scanned_paths = {rel for rel, _ in file_list}

    # 2. Get current index state
    indexed = await get_indexed_files(pool)
    chunk_models = await get_indexed_chunk_models(pool)

    summary: dict[str, Any] = {
        "indexed": [],
        "skipped": 0,
        "removed": [],
        "errors": [],
        "facts_embedded": 0,
        "total_files": 0,
        "total_chunks": 0,
    }

    # 3. Process each file
    for rel_path, abs_path in file_list:
        try:
            content = abs_path.read_text(encoding="utf-8")
        except OSError as e:
            log.error("Failed to read %s: %s", rel_path, e)
            summary["errors"].append(f"{rel_path}: read error: {e}")
            continue

        file_hash = compute_file_hash(content)
        if not force and _embedded_current(
            rel_path, file_hash, indexed, chunk_models, model
        ):
            summary["skipped"] += 1
            continue

        other_models = chunk_models.get(rel_path, set()) - {model}
        if other_models:
            log.info(
                "Re-embedding %s: chunks were embedded by %s, now embedding with %s",
                rel_path,
                ", ".join(sorted(other_models)),
                model,
            )

        lines = content.splitlines()
        chunks = chunk_file(lines)

        if not chunks:
            summary["skipped"] += 1
            continue

        # Embed all chunk texts
        chunk_texts = [c["text"] for c in chunks]
        try:
            embeddings = await embed_batch(
                chunk_texts,
                api_key,
                base_url,
                model,
                embedding_timeout=embedding_timeout,
            )
            for i, emb in enumerate(embeddings):
                chunks[i]["embedding"] = emb
        except Exception as e:
            log.error("Embedding failed for %s: %s", rel_path, e, exc_info=True)
            summary["errors"].append(f"{rel_path}: embedding error: {e}")
            continue

        # Write chunks to DB
        stat = abs_path.stat()
        count = await update_chunks(
            pool,
            rel_path,
            SOURCE,
            chunks,
            model,
            file_hash,
            int(stat.st_mtime * 1000),
            stat.st_size,
        )
        summary["indexed"].append((rel_path, count))

        # Cache embeddings for runtime
        await cache_embeddings(pool, chunk_texts, embeddings, model)

    # 4. Remove stale files
    removed = await remove_stale_files(pool, scanned_paths)
    summary["removed"] = removed

    # 5. Facts still without an embedding by this model
    try:
        summary["facts_embedded"] = await embed_pending_facts(
            pool,
            api_key,
            base_url,
            model,
            embedding_timeout=embedding_timeout,
            everything=force,
        )
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
        log.error("Fact embedding failed: %s", e, exc_info=True)
        summary["errors"].append(f"facts: embedding error: {e}")

    # 6. Final counts (no FTS rebuild needed — tsvector is auto-maintained)
    total_chunks = await pool.fetchval("SELECT COUNT(*) FROM search.chunks")
    total_files = await pool.fetchval("SELECT COUNT(*) FROM search.files")
    summary["total_files"] = total_files or 0
    summary["total_chunks"] = total_chunks or 0

    return summary


async def get_index_status(
    pool: asyncpg.Pool,
    workspace: Path,
    model: str,
    include_patterns: list[str] | None = None,
    exclude_dirs: set[str] | None = None,
) -> dict[str, Any]:
    """Get current index status without modifying anything.

    Scans with the same patterns ``index_workspace`` was given, so pending and
    stale are measured against the file set the indexer actually covers.
    A file is pending when an index run embedding with ``model`` would embed
    it (``_embedded_current``): new, changed, or holding another model's chunks.
    """
    status: dict[str, Any] = {
        "db_exists": True,  # Always true with Postgres
        "indexed_files": 0,
        "total_chunks": 0,
        "pending_files": [],
        "stale_files": [],
    }

    indexed = await get_indexed_files(pool)
    chunk_models = await get_indexed_chunk_models(pool)
    status["indexed_files"] = len(indexed)

    total = await pool.fetchval("SELECT COUNT(*) FROM search.chunks")
    status["total_chunks"] = total or 0

    file_list = scan_workspace(
        workspace,
        include_patterns=include_patterns,
        exclude_dirs=exclude_dirs,
    )
    scanned_paths = {rel for rel, _ in file_list}

    for rel_path, abs_path in file_list:
        try:
            content = abs_path.read_text(encoding="utf-8")
        except OSError:
            continue
        file_hash = compute_file_hash(content)
        if not _embedded_current(rel_path, file_hash, indexed, chunk_models, model):
            status["pending_files"].append(rel_path)

    for db_path_str in indexed:
        if db_path_str not in scanned_paths:
            status["stale_files"].append(db_path_str)

    return status
