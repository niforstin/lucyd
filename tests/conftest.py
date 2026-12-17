"""Shared fixtures for Lucyd test suite.

All tests use temporary directories and mock objects.
Nothing touches ~/.lucyd/ or the running daemon.
"""

import asyncio
import json
import multiprocessing
import os
import re
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

# Add project root to path so imports work

# Tests import plugin files with importlib (test_elevenlabs, test_whisper, …);
# with bytecode writing on, each run would leave a __pycache__ beside the source.
sys.dont_write_bytecode = True
_root = Path(__file__).parent.parent
sys.path.insert(0, str(_root))

# Mutmut fallback: when running from mutants/, non-target modules (config,
# agentic, etc.) live in the real project root one level up.
_abs_root = Path(__file__).resolve().parent.parent
if _abs_root.name == "mutants" and str(_abs_root.parent) not in sys.path:
    sys.path.append(str(_abs_root.parent))

# Mutmut workaround: mutmut's trampoline imports mutmut.__main__ which calls
# multiprocessing.set_start_method('fork') at module level. This conflicts
# with pytest-asyncio's event loop. Patch to silently ignore duplicate calls.
_orig_set_start_method = multiprocessing.set_start_method


def _safe_set_start_method(*args, **kwargs):
    try:
        _orig_set_start_method(*args, **kwargs)
    except RuntimeError:
        pass


multiprocessing.set_start_method = _safe_set_start_method


@pytest.fixture
def tmp_workspace(tmp_path):
    """Temp workspace with standard context files."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "SOUL.md").write_text("# Soul\nI am TestAgent.")
    (ws / "AGENTS.md").write_text("# Agents\nBehavior rules.")
    (ws / "USER.md").write_text("# User\nTestUser.")
    (ws / "IDENTITY.md").write_text("# Identity\nTestAgent.")
    (ws / "TOOLS.md").write_text("# Tools\nAvailable tools.")
    (ws / "MEMORY.md").write_text("# Memory\nLong-term memories.")
    return ws


@pytest.fixture
def minimal_toml_data():
    """Minimal valid config data (as parsed dict, not raw TOML)."""
    return {
        "agent": {
            "name": "TestAgent",
            "workspace": "/tmp/test-workspace",
            "context": {
                "stable": ["SOUL.md", "AGENTS.md"],
                "semi_stable": ["MEMORY.md"],
            },
            "skills": {
                "dir": "skills",
                "always_on": ["compute-routing"],
            },
        },
        "user": {
            "name": "testuser",
        },
        "http": {
            "enabled": False,
            "host": "127.0.0.1",
            "port": 8100,
            "token_env": "",
            "download_dir": "/tmp/lucyd-http",
            "max_body_bytes": 10485760,
            "max_attachment_bytes": 52428800,
            "rate_limit": 30,
            "rate_window": 60,
            "status_rate_limit": 60,
            "rate_limit_cleanup_threshold": 1000,
        },
        "models": {
            "primary": {
                "provider": "anthropic",
                "model": "claude-opus-4-6",
                "max_tokens": 16384,
                "cost_per_mtok": [5.0, 25.0, 0.5, 6.25],
                "cache_control": True,
                "thinking_enabled": True,
            },
            "embeddings": {
                "provider": "openai",
                "model": "text-embedding-3-small",
                "base_url": "https://api.openai.com/v1",
                "cost_per_mtok": [0.02, 0.0, 0.0, 0.0],
                "currency": "USD",
            },
        },
        "memory": {
            "embedding_timeout": 15,
            "consolidation": {
                "enabled": False,
            },
            "recall": {
                "max_facts_in_context": 20,
                "max_dynamic_tokens": 1500,
                "max_episodes": 3,
                "archive_messages": 20,
                "personality": {
                    "priority_vector": 35,
                    "priority_episodes": 25,
                    "priority_facts": 15,
                    "fact_format": "natural",
                    "show_emotional_tone": True,
                    "episode_section_header": "Recent conversations",
                },
            },
            "indexer": {
                "include_patterns": ["memory/*.md", "MEMORY.md"],
                "exclude_dirs": [],
                "chunk_size_chars": 1600,
                "chunk_overlap_chars": 320,
                "embed_batch_limit": 100,
            },
        },
        "tools": {
            "enabled": ["read", "write", "edit", "exec"],
            "plugins_dir": "plugins.d",
            "output_truncation": 30000,
            "subagent_deny": [],
            "subagent_max_turns": 0,
            "subagent_timeout": 0,
            "exec_timeout": 120,
            "exec_max_timeout": 600,
            "filesystem": {
                "allowed_paths": ["/tmp/"],
                "default_read_limit": 2000,
            },
            "web_search": {"provider": "", "api_key_env": "", "timeout": 15},
            "web_fetch": {"timeout": 15},
        },
        "documents": {
            "enabled": True,
            "max_chars": 30000,
            "max_file_bytes": 10485760,
            "text_extensions": [
                ".txt",
                ".md",
                ".csv",
                ".json",
                ".xml",
                ".yaml",
                ".yml",
                ".html",
                ".htm",
                ".py",
                ".js",
                ".ts",
                ".sh",
                ".toml",
                ".ini",
                ".cfg",
                ".log",
                ".sql",
                ".css",
            ],
        },
        "logging": {"max_bytes": 10485760, "backup_count": 3, "suppress": []},
        "vision": {
            "max_image_bytes": 5242880,
            "max_dimension": 1568,
            "jpeg_quality_steps": [85, 60, 40],
        },
        "behavior": {
            "silent_tokens": ["NO_REPLY"],
            "typing_indicators": True,
            "error_message": "connection error",
            "api_retries": 2,
            "api_retry_base_delay": 2.0,
            "agent_timeout_seconds": 600,
            "max_turns_per_message": 50,
            "max_cost_per_message": 0.0,
            "compaction": {
                "threshold_tokens": 150000,
                "max_tokens": 2048,
                "prompt": "Summarize this conversation for {agent_name}. "
                "Keep it under {max_tokens} tokens.",
                "keep_recent_pct": 0.33,
                "keep_recent_pct_min": 0.05,
                "keep_recent_pct_max": 0.9,
                "diary_prompt": "Write a log for {date}.",
            },
        },
        "paths": {
            "state_dir": "/tmp/test-state",
            "log_file": "/tmp/test-lucyd.log",
        },
    }


@pytest.fixture
def tool_registry():
    """ToolRegistry with a sync + async dummy tool registered."""
    from tools import ToolRegistry, ToolSpec

    reg = ToolRegistry(truncation_limit=100)

    def sync_tool(text: str = "default") -> str:
        return f"sync:{text}"

    async def async_tool(text: str = "default") -> str:
        return f"async:{text}"

    reg.register(
        ToolSpec(
            name="sync_echo",
            description="A sync echo tool",
            input_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
            },
            function=sync_tool,
        ),
        source="test",
    )
    reg.register(
        ToolSpec(
            name="async_echo",
            description="An async echo tool",
            input_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
            },
            function=async_tool,
        ),
        source="test",
    )
    return reg


LoopStall = Callable[[Awaitable[Any]], Awaitable[tuple[Any, float, float]]]


@pytest.fixture
def loop_stall() -> LoopStall:
    """Await something while a 20-ms ticker runs on the same event loop
    → (its result, the seconds it took, the longest the ticker woke late).

    What blocks the loop (a sync tool's work) stalls the ticker for as long
    as it blocks, as it stalls the daemon's HTTP API, bridges and healthcheck.
    """

    async def measure(awaitable: Awaitable[Any]) -> tuple[Any, float, float]:
        late = [0.0]
        done = asyncio.Event()

        async def tick() -> None:
            last = time.monotonic()
            while not done.is_set():
                await asyncio.sleep(0.02)
                now = time.monotonic()
                late.append(now - last - 0.02)
                last = now

        ticker = asyncio.create_task(tick())
        await asyncio.sleep(0.05)
        start = time.monotonic()
        try:
            result = await awaitable
        finally:
            took = time.monotonic() - start
            done.set()
            await ticker
        return result, took, max(late)

    return measure


@pytest.fixture
def skill_workspace(tmp_path):
    """tmp_path/skills/ with 2 example SKILL.md files."""
    skills = tmp_path / "skills"
    skills.mkdir()

    # Skill with description
    s1 = skills / "compute-routing"
    s1.mkdir()
    (s1 / "SKILL.md").write_text(
        "---\n"
        "name: compute-routing\n"
        "description: Route compute tasks to appropriate models\n"
        "---\n"
        "# Compute Routing\n\nUse Haiku for routine, Opus for judgment.\n"
    )

    # Skill without description
    s2 = skills / "bare-skill"
    s2.mkdir()
    (s2 / "SKILL.md").write_text(
        "---\nname: bare-skill\n---\nBody of the bare skill.\n"
    )

    return tmp_path


@pytest.fixture
def fs_workspace(tmp_path):
    """tmp_path with test files + filesystem sandboxed to it."""
    from tools import filesystem

    (tmp_path / "hello.txt").write_text("line one\nline two\nline three\n")
    (tmp_path / "long.txt").write_text("x" * 3000 + "\n")
    sub = tmp_path / "subdir"
    sub.mkdir()
    (sub / "nested.txt").write_text("nested content\n")

    filesystem.configure([str(tmp_path)])
    yield tmp_path
    # Restore default after test
    filesystem.configure([])


@pytest.fixture
def agent_fs():
    """Wire the filesystem tools to a workspace and data dir as the daemon does.

    Yields ``wire(workspace, data_dir[, compaction])``, which makes the daemon's own
    ``filesystem.configure(config=…)`` call with a Config for those two
    paths, so the agent's ``write``/``edit`` land where the change detectors
    look; the context files are the reference deployment's. The allowlist is
    the workspace's parent, so a test can also write outside the workspace. Every module-level setting is put back afterwards.
    """
    from config import Config
    from tools import filesystem

    saved = dict(vars(filesystem))

    def wire(
        workspace: Path, data_dir: Path, compaction: dict[str, object] | None = None
    ) -> None:
        filesystem.configure(
            config=Config(
                {
                    "behavior": {"compaction": compaction or {}},
                    "agent": {
                        "name": "Lucy",
                        "workspace": str(workspace),
                        "context": {
                            "stable": ["SOUL.md", "AGENTS.md", "USER.md"],
                            "semi_stable": ["MEMORY.md", "CONTEXT.md"],
                        },
                    },
                    "user": {"name": "nicolas"},
                    "models": {
                        "primary": {
                            "provider": "anthropic",
                            "model": "m",
                            "cost_per_mtok": [1.0, 1.0, 1.0, 1.0],
                        }
                    },
                    "paths": {"data_dir": str(data_dir)},
                    "tools": {"filesystem": {"allowed_paths": [str(workspace.parent)]}},
                }
            )
        )

    yield wire
    vars(filesystem).update(saved)


@pytest.fixture(autouse=True)
def restore_tool_modules():
    """``_init_tools`` configures module-level state in every built-in tool
    module; hand the next test the originals (the ``agent_fs`` pattern).

    Autouse, because any test that builds a daemon's tools can leave that
    state behind, not only the ones that remember to ask: a daemon test with
    ``read`` enabled left the filesystem tools' output budget set to its
    config's ``output_truncation``, and every later test of the read tool's
    own limit failed.

    ``configure()`` also rewrites some modules' ``TOOLS`` in place (the
    scheduling descriptions, the ocr spec), so the list contents are saved
    and put back too.
    """
    import importlib

    from lucyd import LucydDaemon

    saved = []
    for path in LucydDaemon._TOOL_MODULES:
        module = importlib.import_module(path)
        saved.append((module, dict(vars(module)), list(module.TOOLS)))
    yield
    for module, attrs, tools in saved:
        vars(module).update(attrs)
        module.TOOLS[:] = tools


# ─── PostgreSQL pool fixture ────────────────────────────────────


@pytest.fixture
async def pool() -> Any:
    """asyncpg pool connected to test Postgres, tables cleaned after each test."""
    import asyncpg  # type: ignore[import-untyped]
    import db as lucyd_db

    dsn = os.environ.get(
        "TEST_DATABASE_URL",
        "postgres://lucyd:lucyd@localhost:5432/lucyd_test",
    )
    # Safety: this fixture TRUNCATEs every table in four schemas on teardown.
    # Refuse to run against a database whose name doesn't mark it as a test DB,
    # so a stray TEST_DATABASE_URL pointing at a live agent DB can't wipe it.
    db_name = dsn.rsplit("/", 1)[-1].split("?", 1)[0]
    if "test" not in db_name.lower():
        raise RuntimeError(
            f"Refusing to run DB tests against {db_name!r}: the name must contain "
            "'test' (this fixture truncates every table on teardown). "
            "Point TEST_DATABASE_URL at a dedicated test database."
        )
    p: Any = await asyncpg.create_pool(dsn, min_size=1, max_size=5)
    await lucyd_db.ensure_schema(p)
    try:
        yield p
    finally:
        async with p.acquire() as conn:
            for schema in ("sessions", "knowledge", "metering", "search"):
                tables = await conn.fetch(
                    "SELECT tablename FROM pg_tables WHERE schemaname = $1",
                    schema,
                )
                for t in tables:
                    await conn.execute(f"TRUNCATE {schema}.{t['tablename']} CASCADE")
        await p.close()


@pytest.fixture
async def cost_db(pool: Any) -> Any:
    """MeteringDB backed by the test PostgreSQL pool."""
    from metering import MeteringDB

    return MeteringDB(pool)


# ─── A host-side exit filter on a Unix socket ───────────────────


class FakeExitFilter:
    """An exit filter speaking ``exit_filter``'s protocol on a Unix socket.

    It knows one stored name, "Huber": ``exit`` rewrites it (an honorific
    before it too) to ``[a name]`` and answers a Details link with its label;
    ``scan`` answers whether the text holds it. Every request is recorded, and ``most_at_once``
    is the most connections it served at the same time.
    ``answer`` replaces that behaviour (a dict goes out as one JSON line,
    bytes as they are, ``None`` closes without a word); ``hold_s`` delays it.
    """

    URL = "http://192.0.2.10:8025/t/dt0123456789abcdef?t=" + "0" * 32
    LABEL = "Details (home network)"

    def __init__(self, path: str) -> None:
        self.path = path
        self.requests: list[dict[str, Any]] = []
        self.hold_s = 0.0
        self.most_at_once = 0
        self._open = 0
        # a word is a run of letters, as the reference filter splits them: "offer_Huber.pdf" holds it
        self._name = re.compile(r"(?i)(?<![a-z])(?:frau\s+)?huber(?![a-z])")
        self.answer = self.rewrite

    def rewrite(self, request: dict[str, Any]) -> dict[str, Any] | bytes | None:
        text = str(request["text"])
        hit = bool(self._name.search(text))
        if request["mode"] == "scan":
            return {"hit": hit}
        if not hit:
            return {"text": text, "url": None}
        return {
            "text": self._name.sub("[a name]", text),
            "url": self.URL,
            "label": self.LABEL,
        }

    async def serve(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._open += 1
        self.most_at_once = max(self.most_at_once, self._open)
        try:
            request = json.loads(await reader.readline())
            self.requests.append(request)
            if self.hold_s:
                await asyncio.sleep(self.hold_s)
            out = self.answer(request)
            if out is not None:
                writer.write(
                    out if isinstance(out, bytes) else json.dumps(out).encode() + b"\n"
                )
                await writer.drain()
            writer.close()
        finally:
            self._open -= 1


@pytest.fixture
async def exit_server() -> Any:
    """A ``FakeExitFilter`` listening; its socket in a short temporary directory
    (a Unix socket path holds at most 107 bytes, and pytest's tmp_path can be longer)."""
    with tempfile.TemporaryDirectory(prefix="lucyd-exit-") as d:
        fake = FakeExitFilter(os.path.join(d, "exit.sock"))
        server = await asyncio.start_unix_server(fake.serve, path=fake.path)
        try:
            yield fake
        finally:
            server.close()
            await server.wait_closed()
