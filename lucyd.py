#!/usr/bin/env python3
"""Lucyd — a daemon for persona-rich AI agents.

Entry point. Wires config → loop → tools → sessions.
Handles PID file, HTTP API, Unix signals, and the main event loop.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import importlib
import importlib.util
import inspect
import logging
import logging.handlers
import os
import re
import signal
import sys
import time
import uuid
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

sys.path.insert(0, str(Path(__file__).parent))

import asyncpg
import httpx

import db as lucyd_db
import maintain_state
import metrics
import operations as ops
from api import HTTPApi
from config import Config, ConfigError, EPHEMERAL_TALKERS, MODEL_ROLES, load_config
from context import ContextBuilder, _estimate_tokens
from conversion import CurrencyConverter
from hardening import set_non_dumpable
from log_utils import StructuredJSONFormatter, _log_safe, set_pii_safe
from memory import MemoryInterface
from metering import MeteringDB
from pipeline import MessagePipeline
from plugins import PreprocessorSpec, plugin_health, record_registrations
from providers import CostContext, LLMProvider, LLMResponse, create_provider
from providers.key_pool import KeyPool, KeyState
from session import Session, SessionManager, build_session_info, read_history_events
from skills import SkillLoader
from tool_rpc import CapabilityStore
from tools import ToolRegistry
from tools.reminder import resign_spooled_jobs

log = logging.getLogger("lucyd")


_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


def _is_uuid(s: str) -> bool:
    return bool(_UUID_RE.match(s))


def _workspace_bytes(workspace: Path) -> int:
    """Sum size of every file under workspace/. Best-effort; 0 on any error."""
    if not workspace.is_dir():
        return 0
    total = 0
    try:
        for f in workspace.rglob("*"):
            try:
                if f.is_file():
                    total += f.stat().st_size
            except OSError:
                continue
    except OSError:
        return 0
    return total


# ─── PID File ────────────────────────────────────────────────────

_pid_fd: int | None = None  # held for process lifetime


def _acquire_pid_file(path: Path) -> None:
    """Acquire exclusive lock on PID file. Exits if another instance holds it."""
    global _pid_fd
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        # Another process holds the lock
        try:
            existing = os.read(os.open(str(path), os.O_RDONLY), 64).decode().strip()
        except (OSError, UnicodeDecodeError):
            existing = "?"
        sys.stderr.write(f"Another instance is running (PID {existing}). Exiting.\n")
        os.close(fd)
        sys.exit(1)
    # Lock acquired — write our PID (truncate first)
    os.ftruncate(fd, 0)
    os.lseek(fd, 0, os.SEEK_SET)
    os.write(fd, str(os.getpid()).encode())
    _pid_fd = fd  # keep fd open → lock held


def _release_pid_file(path: Path) -> None:
    global _pid_fd
    if _pid_fd is not None:
        with contextlib.suppress(
            Exception
        ):  # daemon shutdown cleanup; failure is benign
            fcntl.flock(_pid_fd, fcntl.LOCK_UN)
            os.close(_pid_fd)
        _pid_fd = None
    with contextlib.suppress(Exception):  # daemon shutdown cleanup; failure is benign
        path.unlink(missing_ok=True)


# ─── Daemon ──────────────────────────────────────────────────────

_PRIORITY_USER = 0
_PRIORITY_SYSTEM = 1
_PRIORITY_SENTINEL = 2  # drains after all real work — exit cleanly

# The workspace-bytes gauge is refreshed on every /status and /metrics scrape;
# recompute the rglob at most this often so a scrape storm can't turn into a
# filesystem-walk storm.
_WORKSPACE_BYTES_TTL_S = 60.0

# What a stop gives the database for the session saves and the pool's close
# together. Both end within a second while Postgres answers. Where it has
# stopped beside the agent (a host shutdown) and nothing refuses the daemon's
# packets, every save waits out a connect of its own: without the deadline an
# idle stop lasts until the supervisor's SIGKILL.
_DATABASE_STOP_TIMEOUT = 10.0

# What a dequeued item is, as the message loop dispatches and its per-item
# guard reports it: a session reset, the nightly compact, a message whose HTTP
# caller waits on its future ("sync"), or a message nobody waits on ("queued").
_ItemKind = Literal["reset", "compact", "sync", "queued"]

# error_type of a failure the message loop's per-item guard caught, in
# lucyd_errors_total and in /api/v1/status error_counts.
_LOOP_ITEM_ERROR = "message_loop_item"


def _item_kind(item: dict[str, Any]) -> _ItemKind:
    item_type = item.get("type")
    if item_type == "reset":
        return "reset"
    if item_type == "compact":
        return "compact"
    if item.get("response_future") is not None:
        return "sync"
    return "queued"


class PriorityMessageQueue:
    """Two-tier priority queue: user messages before system tasks, FIFO within tier.

    None is a legal item — the shutdown sentinel. It goes in at the lowest
    priority, behind every user and system item whenever they were queued, so
    the message loop reaches it only after all accepted work has run: the
    stop signal's drain (``LucydDaemon._handle_stop_signal``) relies on that.
    """

    def __init__(self, maxsize: int = 1000) -> None:
        self._queue: asyncio.PriorityQueue[tuple[int, int, dict[str, Any] | None]] = (
            asyncio.PriorityQueue(maxsize=maxsize)
        )
        self._seq = 0

    def _prioritize(
        self, item: dict[str, Any] | None
    ) -> tuple[int, int, dict[str, Any] | None]:
        self._seq += 1
        if item is None:
            # Shutdown sentinel — drains after all queued work so real
            # messages in flight get processed before the loop exits.
            return (_PRIORITY_SENTINEL, self._seq, item)
        talker = item.get("talker", "user")
        priority = _PRIORITY_SYSTEM if talker in EPHEMERAL_TALKERS else _PRIORITY_USER
        item["_queued_at"] = time.time()
        item["_priority"] = priority
        return (priority, self._seq, item)

    async def put(self, item: dict[str, Any] | None) -> None:
        await self._queue.put(self._prioritize(item))

    def put_nowait(self, item: dict[str, Any] | None) -> None:
        self._queue.put_nowait(self._prioritize(item))

    async def get(self) -> dict[str, Any] | None:
        _, _, item = await self._queue.get()
        return item

    def qsize(self) -> int:
        return self._queue.qsize()

    def get_nowait(self) -> dict[str, Any] | None:
        _, _, item = self._queue.get_nowait()
        return item


class _LockFactoryHolder:
    """Indirection so tools can request session locks before the pipeline exists.

    ``_init_tools`` runs before ``self.pipeline`` is constructed, so any tool
    that needs a session lock at call time receives this holder. Once
    ``self.pipeline`` is built, ``set()`` is called and subsequent invocations
    delegate to ``pipeline.get_session_lock``.
    """

    def __init__(self) -> None:
        self._pipeline: MessagePipeline | None = None

    def set(self, pipeline: MessagePipeline) -> None:
        self._pipeline = pipeline

    def __call__(self, key: str) -> asyncio.Lock:
        if self._pipeline is None:
            raise RuntimeError("pipeline_lock_factory called before pipeline init")
        return self._pipeline.get_session_lock(key)


class LucydDaemon:
    def __init__(self, config: Config):
        self.config = config
        self.running = True
        self._stop_signalled = False
        # Set by a second stop signal: the drain stops waiting for the API's
        # operations (``_finish_api_operations``).
        self._stop_now = asyncio.Event()
        self.start_time = time.time()
        self.queue: PriorityMessageQueue = PriorityMessageQueue(maxsize=1000)
        self._control_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.provider: LLMProvider | None = (
            None  # Set by _init_provider; None only during __init__.
        )
        self._role_models: dict[
            str, str
        ] = {}  # role -> [models.<name>]; filled by _init_provider/get_provider
        self._single_shot: bool = False
        self.session_mgr: SessionManager = None  # type: ignore[assignment]  # set in _init_sessions
        self._preprocessors: list[PreprocessorSpec] = []
        self.context_builder: ContextBuilder = None  # type: ignore[assignment]  # set in _init_context
        self.skill_loader: SkillLoader | None = None
        self.tool_registry: ToolRegistry = None  # type: ignore[assignment]  # set in _init_tools
        self._capability_store: CapabilityStore = None  # type: ignore[assignment]  # set in _init_tools
        self._http_api: HTTPApi = None  # type: ignore[assignment]  # set in run()
        self.pool: asyncpg.Pool | None = None
        self.metering_db: MeteringDB = None  # type: ignore[assignment]  # set in _init_metering
        self.converter: CurrencyConverter | None = None
        self._memory_interface: MemoryInterface | None = (
            None  # set in _init_tools when memory tools are enabled
        )
        self.pipeline: MessagePipeline = None  # type: ignore[assignment]  # set in run()
        self._lock_factory_holder = _LockFactoryHolder()
        # httpx client every outbound path reaches the primary bridge with:
        # send_message (in-process, on both its paths: the pipeline's interim
        # sink and the proactive path), the /api/v1/outbound/send endpoint and
        # the inbound-reply fallback. Created eagerly so _init_tools can wire it.
        self._outbound_http_client: httpx.AsyncClient = httpx.AsyncClient(timeout=15.0)
        self._ws_bytes_cache: tuple[float, int] = (0.0, 0)  # (computed_at, bytes)
        self._db_up = True  # last status read's verdict; a change is logged once

    def _setup_logging(self) -> None:
        """Configure logging to file + stderr.

        Supports log_format: "text" (default) or "json" (one JSON object per line).
        Activates PII-safe mode if configured.
        """
        set_pii_safe(self.config.log_pii_safe)
        log_file = self.config.log_file
        log_file.parent.mkdir(parents=True, exist_ok=True)

        # JSON logging format for Docker (stdout → Docker log driver)
        if self.config.log_format == "json":
            fmt: logging.Formatter = StructuredJSONFormatter()
        else:
            fmt = logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )

        fh = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=10_485_760,
            backupCount=3,
            encoding="utf-8",
        )
        fh.setFormatter(fmt)
        fh.setLevel(logging.DEBUG)

        # Stderr handler (for journald)
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(fmt)
        sh.setLevel(logging.INFO)

        root = logging.getLogger()
        root.setLevel(logging.DEBUG)
        root.addHandler(fh)
        root.addHandler(sh)

        # Silence noisy third-party loggers (configurable via [logging] suppress)
        for name in self.config.logging_suppress:
            logging.getLogger(name).setLevel(logging.WARNING)

    def _init_provider(self) -> None:
        """Create the primary provider instance and determine dispatch mode."""
        # One provider per [models.<name>] section, built at its first use.
        self._providers: dict[str, LLMProvider] = {}
        # Which pooled keys are out of credit, shared by every pool.
        self._key_state = KeyState(self.config.data_dir / "key-pool.json")
        self.provider = self._create_provider_for("primary")
        self._providers["primary"] = self.provider
        # The section each role's last call ran on. Written by get_provider
        # and read by cost_context_for, so the rates a call is billed at can
        # only ever be the rates of the model that answered it.
        self._role_models["primary"] = "primary"
        # Determine dispatch mode based on config + model capabilities
        caps = self.provider.capabilities
        if self.config.agent_strategy == "single_shot" or not caps.supports_tools:
            self._single_shot = True
            log.info("Agent strategy: single shot")
        else:
            self._single_shot = False
            log.info("Agent strategy: agentic loop")

    def _create_provider_for(self, model_name: str) -> LLMProvider:
        """Create a provider instance for a named model config."""
        model_cfg = self.config.model_config(model_name)
        provider_type = model_cfg.get("provider", "")
        api_key_env = model_cfg.get("api_key_env", "")
        api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        if not api_key and api_key_env:
            log.debug("API key env var checked: %s", api_key_env)
            raise ValueError(
                f"Required API key for model '{model_name}' not configured"
            )
        effort = self.config.request_effort(model_name)
        pool_envs: list[str] = model_cfg.get("pool_key_envs", [])
        if pool_envs:
            members: list[tuple[str, LLMProvider]] = [
                (
                    api_key_env,
                    create_provider(model_cfg, api_key, api_key_env, effort),
                )
            ]
            self._key_state.load_signed(api_key_env, api_key)
            for env in pool_envs:
                value = os.environ.get(env, "")
                if not value:
                    raise ValueError(
                        f"Required API key {env} of model '{model_name}' (pool_key_envs) "
                        f"not configured"
                    )
                members.append((env, create_provider(model_cfg, value, env, effort)))
                self._key_state.load_signed(env, value)
            provider: LLMProvider = KeyPool(model_name, members, self._key_state)
        else:
            provider = create_provider(model_cfg, api_key, request_effort=effort)
        log.info(
            "Provider: %s / %s (role: %s)",
            provider_type,
            model_cfg.get("model", ""),
            model_name,
        )
        return provider

    def get_provider(self, role: str = "primary") -> LLMProvider:
        """The provider of *role*'s section (``Config.model_section``), built at its first use.

        Roles: "primary" and those of ``config.MODEL_ROLES``; roles naming one
        section share its provider. A routed section whose provider cannot be
        created falls back to primary with a warning, at each call until a
        restart, and the role bills at primary (``cost_context_for``). Only
        callable after ``_init_provider`` has run; the primary entry is
        guaranteed to exist at that point.
        """
        section = self.config.model_section(role)
        if section not in self._providers:
            try:
                self._providers[section] = self._create_provider_for(section)
            except (ValueError, ImportError, KeyError) as e:
                log.warning(
                    "Failed to create provider for role '%s' (model '%s'), falling back to primary: %s",
                    role,
                    section,
                    e,
                )
                section = "primary"
        self._role_models[role] = section
        return self._providers[section]

    def cost_context_for(
        self, role: str, session_id: str, call_type: str
    ) -> CostContext:
        """Cost tracking for a role's calls, at the rates of the model that runs them.

        Resolves the role through ``get_provider`` first, so the billing fields
        are read from whichever ``[models.<name>]`` section that call settled
        on: a role with no routing entry, or one whose provider could not be
        created, falls back to primary here exactly as its provider does. The
        caller owns the attribution — which session the row joins to and which
        ``call_type`` separates it.
        """
        self.get_provider(role)
        model_cfg = self.config.model_config(self._role_models.get(role, "primary"))
        return CostContext(
            metering=self.metering_db,
            session_id=session_id,
            model_name=model_cfg.get("model", ""),
            cost_rates=model_cfg.get("cost_per_mtok", []),
            provider_name=model_cfg.get("provider", ""),
            currency=model_cfg.get("currency", "EUR"),
            converter=self.converter,
            call_type=call_type,
        )

    def _init_sessions(self) -> None:
        self.session_mgr = SessionManager(
            pool=self.pool,
            agent_name=self.config.agent_name,
        )

    # The built-in tool modules. Each module's own TOOLS states the names it
    # provides — one list per module, and the one the registry reads.
    _TOOL_MODULES = [
        "tools.filesystem",
        "tools.shell",
        "tools.scripting",
        "tools.reminder",
        "tools.send_message",
        "tools.web",
        "tools.memory_read",
        "tools.memory_write",
        "tools.agents",
        "skills",
        "tools.status",
        "tools.issues",
        "tools.pdf",
        "tools.ocr",
    ]

    def _init_tools(self) -> None:
        """Register built-in tools and plugins.

        1. Process _TOOL_MODULES (built-in) via importlib.import_module.
        2. Scan plugins.d/*.py via importlib.util.spec_from_file_location.
        Both paths share the same configure + register logic. A tool or
        preprocessor name registers once and the first registration wins,
        so a plugin never replaces a built-in. A plugin that declared itself
        unconfigured registers none of its tools and none of its non-critical
        preprocessors; each critical one registers after every file has
        loaded, under a name no configured plugin took, so the input it
        exists for gets its fallback text instead of passing through
        unprocessed. What each plugin did register is written back to its
        health record, so ``GET /api/v1/plugins`` names it.

        Every enabled name that ends up registering nothing is named in one
        warning at the end, so a typo in [tools] enabled is visible at
        startup instead of at the model's first call.
        """
        self.tool_registry = ToolRegistry(
            truncation_limit=self.config.output_truncation,
            max_result_tokens=self.config.max_result_tokens,
            max_context_tokens=self.provider.capabilities.max_context_tokens
            if self.provider
            else 0,
        )
        # Capability store backing run_script's loopback RPC. Always
        # constructed, but inert unless run_script is enabled (no capability
        # is ever minted otherwise).
        self._capability_store = CapabilityStore()

        enabled = set(self.config.tools_enabled)

        # Shared resources — created once, passed to modules that need them
        memory = None
        if enabled & {
            "memory_search",
            "memory_get",
            "memory_write",
            "memory_forget",
            "record_episode",
        }:
            memory = MemoryInterface(
                pool=self.pool,
                embedding_api_key=self.config.embedding_api_key,
                embedding_model=self.config.embedding_model,
                embedding_base_url=self.config.embedding_base_url,
                embedding_provider=self.config.embedding_provider,
                embedding_timeout=self.config.embedding_timeout,
                embedding_cost_rates=self.config.embedding_cost_rates,
                embedding_currency=self.config.embedding_currency,
                fts_min_results=self.config.fts_min_results,
                embedding_max_tokens=self.config.embedding_max_tokens,
                workspace=self.config.workspace,
            )
            # Wire metering + conversion for embedding cost tracking
            if self.metering_db:
                memory.metering = self.metering_db
            if self.converter:
                memory.converter = self.converter

        # Stash for the pipeline (None when memory tools are disabled)
        self._memory_interface = memory

        # Dependency dict — configure() pulls what it needs by parameter name
        deps = {
            "config": self.config,
            "provider": self.provider,
            "session_manager": self.session_mgr,
            "session_mgr": self.session_mgr,
            "tool_registry": self.tool_registry,
            "capability_store": self._capability_store,
            "skill_loader": self.skill_loader,
            "on_skills_rescanned": self._skills_rescanned,
            "memory": memory,
            "pool": self.pool,
            "get_provider": self.get_provider,
            "cost_context_for": self.cost_context_for,
            "session_getter": lambda: (
                self.pipeline.current_session if self.pipeline else None
            ),
            "start_time": self.start_time,
            "metering": self.metering_db,
            "converter": self.converter,
            # send_message DI
            "bridges_primary": self.config.bridges_primary,
            "http_auth_token": self.config.http_auth_token,
            "user_session_key": f"user:{self.config.user_name}",
            "allowed_paths": self.config.filesystem_allowed_paths,
            "http_client": self._outbound_http_client,
            "pipeline_lock_factory": self._lock_factory_holder,
        }

        def _configure(module: ModuleType) -> None:
            """Call the module's configure() with inspect-based injection."""
            configure_fn = getattr(module, "configure", None)
            if callable(configure_fn):
                sig = inspect.signature(configure_fn)
                kwargs = {k: v for k, v in deps.items() if k in sig.parameters}
                configure_fn(**kwargs)

        def _register_tools(module: ModuleType, source: str) -> list[str]:
            """Register the module's enabled tools; return the names registered."""
            registered: list[str] = []
            for t in getattr(module, "TOOLS", []):
                if t.name in enabled and self.tool_registry.register(t, source=source):
                    registered.append(t.name)
            return registered

        # ── Built-in tools ───────────────────────────────────────────
        # Every module is imported so its own TOOLS can say which names it
        # provides; that costs a few milliseconds once, at startup.
        for module_path in self._TOOL_MODULES:
            module = importlib.import_module(module_path)
            wanted = enabled & {t.name for t in module.TOOLS}
            if not wanted:
                continue
            _configure(module)
            _register_tools(module, f"built-in {module_path}")

        # ── Plugin tools + preprocessors (plugins.d/*.py) ────────────
        # Preprocessor name → plugin file that registered it: one per name,
        # first wins, like tool names in ToolRegistry.register.
        preprocessor_sources: dict[str, str] = {}
        # Plugins that declared themselves unconfigured, in file order, with
        # their critical preprocessors — held back until every configured
        # plugin has claimed its names.
        unconfigured: list[tuple[Path, list[PreprocessorSpec]]] = []
        plugins_path: Path = self.config.plugins_dir
        if plugins_path.is_dir():
            for plugin_file in sorted(plugins_path.glob("*.py")):
                try:
                    spec = importlib.util.spec_from_file_location(
                        f"lucyd_plugin_{plugin_file.stem}",
                        plugin_file,
                    )
                    if spec is None or spec.loader is None:
                        log.warning(
                            "Plugin: cannot load %s (invalid spec)", plugin_file.name
                        )
                        continue

                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)

                    has_tools = isinstance(getattr(module, "TOOLS", None), list)
                    has_preprocessors = isinstance(
                        getattr(module, "PREPROCESSORS", None), list
                    )

                    if not has_tools and not has_preprocessors:
                        log.debug(
                            "Plugin: %s has no TOOLS or PREPROCESSORS, skipping",
                            plugin_file.name,
                        )
                        continue

                    _configure(module)

                    # The declared state decides what the plugin registers.
                    # None declared breaks the contract the health endpoint +
                    # dashboards rely on: warn, and register as usual.
                    # Declared unconfigured: register nothing now, so an
                    # inactive plugin never takes a name a configured one
                    # exports; its critical preprocessors wait for the pass
                    # after the loop.
                    health = plugin_health(plugin_file.stem)
                    if health is None:
                        log.warning(
                            "Plugin %s did not declare configured state. "
                            "Call mark_configured / mark_unconfigured from "
                            "configure() — see docs/plugins.md",
                            plugin_file.stem,
                        )
                    elif not health["configured"]:
                        unconfigured.append(
                            (
                                plugin_file,
                                [
                                    pp
                                    for pp in getattr(module, "PREPROCESSORS", [])
                                    if isinstance(pp, PreprocessorSpec) and pp.critical
                                ],
                            )
                        )
                        continue

                    registered_tools = _register_tools(module, plugin_file.name)
                    for name in registered_tools:
                        log.info(
                            "Plugin tool registered: %s (from %s)",
                            name,
                            plugin_file.name,
                        )

                    # Collect preprocessors
                    registered_preprocessors: list[str] = []
                    for pp in getattr(module, "PREPROCESSORS", []):
                        if not isinstance(pp, PreprocessorSpec):
                            log.warning(
                                "Plugin %s: PREPROCESSORS entries must be PreprocessorSpec, got %s — skipping",
                                plugin_file.name,
                                type(pp).__name__,
                            )
                            continue
                        owner = preprocessor_sources.get(pp.name)
                        if owner is not None:
                            log.warning(
                                "Preprocessor '%s' from %s not registered: the "
                                "name is already registered from %s. One "
                                "preprocessor per name, the first registration "
                                "wins; keep only one of the two.",
                                pp.name,
                                plugin_file.name,
                                owner,
                            )
                            continue
                        preprocessor_sources[pp.name] = plugin_file.name
                        self._preprocessors.append(pp)
                        registered_preprocessors.append(pp.name)
                        log.info(
                            "Plugin preprocessor registered: %s (from %s)",
                            pp.name,
                            plugin_file.name,
                        )

                    record_registrations(
                        plugin_file.stem,
                        registered_tools,
                        registered_preprocessors,
                    )

                except Exception:
                    log.exception("Plugin: failed to load %s", plugin_file.name)

        # A critical preprocessor exists so its input never reaches the agent
        # unprocessed and unannounced. Registered for an unconfigured plugin,
        # it raises PluginNotConfigured on that input and the dispatch appends
        # its fallback text — the path a configured plugin's failure takes.
        for plugin_file, critical in unconfigured:
            fallback_names: list[str] = []
            for pp in critical:
                if pp.name in preprocessor_sources:
                    continue
                preprocessor_sources[pp.name] = plugin_file.name
                self._preprocessors.append(pp)
                fallback_names.append(pp.name)
                log.warning(
                    "Plugin %s is not configured: its critical preprocessor "
                    "'%s' is registered only to answer every attachment it "
                    "handles with its fallback text %r. The plugin's own "
                    "startup log names what is missing; none of its tools "
                    "or other preprocessors are registered.",
                    plugin_file.stem,
                    pp.name,
                    pp.failure_text,
                )
            if fallback_names:
                record_registrations(plugin_file.stem, [], fallback_names)
            else:
                log.info(
                    "Plugin %s is not configured: none of its tools or "
                    "preprocessors are registered",
                    plugin_file.name,
                )
        # Dispatch runs in plugin-file order, as it would with every plugin
        # configured; the stable sort keeps a file's own declaration order.
        self._preprocessors.sort(key=lambda pp: preprocessor_sources[pp.name])

        unregistered = enabled - set(self.tool_registry.tool_names)
        if unregistered:
            log.warning(
                "Enabled tools that registered nothing: %s. No built-in module "
                "or plugin exports a tool of that name — check [tools] enabled "
                "for a typo, and %s for a missing or unconfigured plugin. A "
                "preprocessor name does not belong there: preprocessors are "
                "not gated by [tools] enabled.",
                ", ".join(sorted(unregistered)),
                self.config.plugins_dir,
            )

        log.info("Registered tools: %s", ", ".join(self.tool_registry.tool_names))
        if self._preprocessors:
            log.info(
                "Registered preprocessors: %s",
                ", ".join(pp.name for pp in self._preprocessors),
            )

        # Pre-initialize tool metrics so all tools appear in dashboards from startup.
        if metrics.ENABLED:
            for name in self.tool_registry.tool_names:
                metrics.TOOL_CALLS_TOTAL.labels(tool_name=name, status="success")
                metrics.TOOL_CALLS_TOTAL.labels(tool_name=name, status="error")

    def _init_context(self) -> None:
        self.context_builder = ContextBuilder(
            workspace=self.config.workspace,
            stable_files=self.config.context_stable,
            semi_stable_files=self.config.context_semi_stable,
            self_writes=maintain_state.self_writes_path(self.config.data_dir),
            max_system_tokens=self.config.max_system_tokens,
            consolidation_enabled=self.config.consolidation_enabled,
            maintain_enabled=self.config.maintain_enabled,
            diary_index_load_days=self.config.diary_index_load_days,
        )

    def _validate_persona_budget(self) -> None:
        """Warn/error at startup if the persona crowds the model context window.

        A persona that fills most of the window starves
        conversation history and recall. Surface it once at startup
        instead of silently trimming on every turn.
        """
        if not self.provider:
            return
        max_ctx = self.provider.capabilities.max_context_tokens
        if max_ctx <= 0:
            return
        persona_tokens = sum(
            _estimate_tokens(b["text"]) for b in self.context_builder.build_stable()
        )
        pct = persona_tokens / max_ctx
        if pct > 0.8:
            log.error(
                "Persona is %d cl100k tokens — %.0f%% of the %d-token context window. "
                "Over 80%%: history and recall are starved. Reduce stable "
                "workspace files or use a larger-context model.",
                persona_tokens,
                pct * 100,
                max_ctx,
            )
        elif pct > 0.5:
            log.warning(
                "Persona is %d cl100k tokens — %.0f%% of the %d-token context window. "
                "Over 50%%: limited room for conversation history and recall.",
                persona_tokens,
                pct * 100,
                max_ctx,
            )
        else:
            log.info(
                "Persona budget: %d cl100k tokens (%.0f%% of %d-token window)",
                persona_tokens,
                pct * 100,
                max_ctx,
            )

    def _init_skills(self) -> None:
        self.skill_loader = SkillLoader(
            workspace=self.config.workspace,
            skills_dir=self.config.skills_dir,
        )
        self.skill_loader.scan()
        known = set(self.skill_loader.list_skill_names())
        unknown = [name for name in self.config.always_on_skills if name not in known]
        if unknown:
            log.warning(
                "[agent.skills] always_on lists %s, which match no skill in %s, so "
                "nothing is injected for them. A skill's name is the 'name' in its "
                "SKILL.md frontmatter, or its directory name when that is unset.",
                ", ".join(repr(name) for name in unknown),
                self.config.workspace / self.config.skills_dir,
            )

    def _write_tools_md(self) -> None:
        """Generate TOOLS.md from registered tools and the skills index.

        Called after _init_tools() and after every skills rescan
        (``_skills_rescanned``), so the file always reflects the actual tool
        set and skill snapshot. Eliminates manual TOOLS.md maintenance. The
        `# Skills` part is the index the system prompt carries: the skills
        ``load_skill`` offers, and only when it is registered.

        Only writes when the catalog actually changed: the maintenance
        heartbeat decides whether a fire has anything to work on from
        workspace mtimes (maintain_state.changed_workspace_files), so an
        identical rewrite at every startup made the next pass read a
        restart as new material and spend a full reasoning pass on it.
        """
        lines = ["# Tools", ""]
        for name, description in self.tool_registry.get_brief_descriptions():
            lines.append(f"- **{name}**: {description}")

        if self.skill_loader and "load_skill" in self.tool_registry:
            index = self.skill_loader.build_index(self.config.always_on_skills)
            if index:
                lines.append("")
                lines.append("# Skills")
                lines.append("")
                lines.append(
                    'Load with `load_skill(name="...")` when you need specialized instructions.'
                )
                lines.append("")
                lines.append(index)

        tools_md = self.config.workspace / "TOOLS.md"
        content = "\n".join(lines) + "\n"
        n_tools = len(self.tool_registry.tool_names)
        n_skills = len(self.skill_loader.list_skill_names()) if self.skill_loader else 0
        try:
            unchanged = tools_md.read_text() == content
        except OSError:
            unchanged = False
        if unchanged:
            log.info("TOOLS.md unchanged (%d tools, %d skills)", n_tools, n_skills)
            return
        tools_md.write_text(content)
        log.info("Generated TOOLS.md (%d tools, %d skills)", n_tools, n_skills)

    def _skills_rescanned(self) -> None:
        """Regenerate TOOLS.md after a skills rescan (SIGUSR1, a ``load_skill`` miss).

        A failed write is logged, not raised: the rescan itself worked, and a
        ``load_skill`` call must not fail over the catalog file. At startup
        ``run`` calls ``_write_tools_md`` directly, and a failure there stops
        the daemon.
        """
        try:
            self._write_tools_md()
        except OSError as e:
            log.warning(
                "Skills rescanned, but TOOLS.md was not regenerated: %s. It lists the "
                "skills of its last write until the next rescan or restart; check "
                "that %s is writable.",
                e,
                self.config.workspace,
            )

    def _init_metering(self) -> None:
        self.metering_db = MeteringDB(pool=self.pool)

    def _init_conversion(self) -> None:
        api_url = self.config.conversion_api_url
        static_rate = self.config.conversion_static_rate
        if api_url or static_rate != 1.0:
            cache_ttl = self.config.conversion_cache_ttl_seconds
            self.converter = CurrencyConverter(
                api_url=api_url,
                static_rate=static_rate,
                cache_ttl_seconds=cache_ttl,
            )
            log.info(
                "Currency conversion: api=%s static=%.4f cache_ttl=%ds",
                api_url or "(disabled)",
                static_rate,
                cache_ttl,
            )
            return

        self.converter = None
        models: dict[str, Any] = self.config.raw("models", default={})
        foreign = sorted(
            {
                f"{name} ({cfg['currency']})"
                for name, cfg in models.items()
                if isinstance(cfg, dict) and str(cfg.get("currency", "EUR")) != "EUR"
            }
        )
        if foreign:
            log.warning(
                "No [conversion] configured, so these models' costs are recorded "
                "in their own currency, not EUR: %s",
                ", ".join(foreign),
            )

    # ── Pipeline delegation ─────────────────────────────────────────

    def _ensure_pipeline(self) -> None:
        """Create pipeline from current daemon state if not yet created.

        Called lazily by _process_message — allows test fixtures to wire
        daemon attributes before the pipeline is built.
        """
        if self.pipeline is not None:
            return
        if self.provider is None:
            raise RuntimeError(
                "Cannot build pipeline before _init_provider() has set self.provider"
            )
        self.pipeline = MessagePipeline(
            config=self.config,
            get_provider=self.get_provider,
            cost_context_for=self.cost_context_for,
            session_mgr=self.session_mgr,
            context_builder=self.context_builder,
            tool_registry=self.tool_registry,
            skill_loader=self.skill_loader,
            pool=self.pool,
            memory_interface=self._memory_interface,
            preprocessors=self._preprocessors,
            queue=self.queue,
            outbound_http_client=self._outbound_http_client,
        )
        self._lock_factory_holder.set(self.pipeline)

    async def _process_message(self, **kwargs: Any) -> bool:
        """Delegate to pipeline.process_message.

        Thin forwarder that keeps daemon as the entry point for
        tests and internal callers.
        """
        self._ensure_pipeline()
        return await self.pipeline.process_message(**kwargs)

    # ── Session-close hooks ────────────────────────────────────────

    async def _consolidate_on_close(self, session: Session) -> None:
        self._ensure_pipeline()
        await ops.harvest_conversation(
            session,
            self.config,
            self.pool,
            self._process_message,
            self.pipeline.get_session_lock,
            mid_conversation=False,  # the session is closing: the conversation is over
        )

    async def _reset_session(self, target: str, by_id: bool = False) -> dict[str, Any]:
        """Reset session by target: 'all', session ID, or contact name.

        When by_id=True, target is treated as a session ID directly.
        Otherwise, UUIDs are auto-detected and routed to close_session_by_id.
        Returns result dict with reset status.
        """
        if not self.session_mgr:
            return {"reset": False, "reason": "no session manager"}

        if target == "all":
            contacts = await self.session_mgr.list_contacts()
            for contact in contacts:
                await self.session_mgr.close_session(contact)
            if metrics.ENABLED:
                for _ in contacts:
                    metrics.SESSION_CLOSE_TOTAL.labels(reason="manual").inc()
            return {"reset": True, "target": "all", "count": len(contacts)}

        if by_id or _is_uuid(target):
            if await self.session_mgr.close_session_by_id(target):
                if metrics.ENABLED:
                    metrics.SESSION_CLOSE_TOTAL.labels(reason="manual").inc()
                return {"reset": True, "target": target, "type": "session_id"}
            return {"reset": False, "reason": f"no session found for ID: {target}"}

        # "user" shortcut: the single user session
        if target == "user":
            target = f"user:{self.config.user_name}"

        if await self.session_mgr.close_session(target):
            if metrics.ENABLED:
                metrics.SESSION_CLOSE_TOTAL.labels(reason="manual").inc()
            return {"reset": True, "target": target, "type": "contact"}
        return {"reset": False, "reason": f"no session found for: {target}"}

    async def _process_reset_item(self, item: dict[str, Any]) -> None:
        """Parse a reset queue item, execute reset, resolve future."""
        if item.get("all"):
            target, by_id = "all", False
        elif item.get("session_id"):
            target, by_id = item["session_id"], True
        else:
            target, by_id = item.get("sender", ""), False
        result = await self._reset_session(target, by_id=by_id)
        log.info("Reset: %s", result)
        reset_future = item.get("response_future")
        if reset_future is not None and not reset_future.done():
            reset_future.set_result(result)

    async def _drain_control_queue(self) -> None:
        """Process all pending control items (resets).

        Called between message processings so resets don't wait behind
        long-running agentic loops in the main message queue.
        """
        while True:
            try:
                item = self._control_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item.get("type") == "reset":
                try:
                    await self._process_reset_item(item)
                except Exception as e:  # the per-item boundary, as in _message_loop
                    await self._fail_item("reset", item, e)

    async def _fail_item(
        self,
        kind: _ItemKind,
        item: dict[str, Any],
        error: Exception,
        trace_id: str = "",
    ) -> None:
        """Report one dequeued item whose processing raised, so the loop can take the next.

        Logs the failure with its traceback and counts it as
        ``message_loop_item`` (``lucyd_errors_total`` and ``/status``
        ``error_counts``). Whoever waits on the item gets the failure in its
        endpoint's failure shape: ``/compact`` gets ``status: failed``,
        ``/sessions/reset`` ``reset: false``, a message ``error`` — a ``user``
        message also ``[behavior] error_message`` as ``reply``, because a
        bridge delivers only ``reply`` — and a ``/chat/stream`` caller gets the
        error event and the end of its stream instead of waiting
        ``agent_timeout`` for a timeout. A queued message has no caller: the
        log line and the counter are its only trace.
        """
        reason = (
            f"{type(error).__name__}: {error}" if str(error) else type(error).__name__
        )
        talker = str(item.get("talker", ""))
        origin = f" from {talker}:{_log_safe(item.get('sender'))}" if talker else ""
        log.error(
            "[%s] Message loop: %s item%s failed, taking the next item: %s",
            trace_id[:8] or "-",
            kind,
            origin,
            reason,
            exc_info=error,
        )
        # /status reads error_counts off the pipeline, which counts the rest.
        counts = self.pipeline.error_counts
        counts[_LOOP_ITEM_ERROR] = counts.get(_LOOP_ITEM_ERROR, 0) + 1
        if metrics.ENABLED:
            metrics.ERRORS_TOTAL.labels(error_type=_LOOP_ITEM_ERROR).inc()

        result: dict[str, Any]
        if kind == "compact":
            result = {"status": "failed", "error": reason}
        elif kind == "reset":
            result = {"reset": False, "error": reason}
        else:
            result = {"error": reason}
            if talker == "user":
                result["reply"] = self.config.error_message
        future = item.get("response_future")
        if future is not None and not future.done():
            future.set_result(result)
        stream_queue = item.get("stream_queue")
        if stream_queue is not None:
            await stream_queue.put({"error": reason, "done": True})
            await stream_queue.put(None)  # sentinel: ends the SSE response

    async def _build_sessions(self) -> list[dict[str, Any]]:
        if not self.session_mgr:
            return []

        max_ctx = self.provider.capabilities.max_context_tokens if self.provider else 0

        result = []
        for contact, entry in (await self.session_mgr.get_index()).items():
            session_id = str(entry.get("session_id", ""))
            live = self.session_mgr.get_loaded(contact)
            info = await build_session_info(
                pool=self.pool,
                session_id=session_id,
                session=live,
                metering=self.metering_db,
                max_context_tokens=max_ctx,
            )
            info["contact"] = contact
            info["created_at"] = entry.get("created_at")
            result.append(info)
        return result

    def _sweep_expired_media(self) -> None:
        ttl = 24 * 3600  # 24 hours
        download_dir = Path(self.config.http_download_dir)
        if not download_dir.exists():
            return
        cutoff = time.time() - ttl
        swept = 0
        for f in download_dir.iterdir():
            try:
                if f.is_file() and f.stat().st_mtime < cutoff:
                    f.unlink()
                    swept += 1
            except OSError as e:
                log.debug("Media sweep: failed to remove %s: %s", f, e)
        if swept:
            log.info("Media sweep: deleted %d files older than 24h", swept)

    def _cached_workspace_bytes(self) -> int:
        """Workspace size for the metrics gauge, recomputed at most once per TTL.

        Refreshed on every /status and /metrics scrape; without the cache a
        scrape storm would rglob the whole workspace on every hit.
        """
        now = time.time()
        ts, value = self._ws_bytes_cache
        if now - ts >= _WORKSPACE_BYTES_TTL_S:
            value = _workspace_bytes(self.config.workspace)
            self._ws_bytes_cache = (now, value)
        return value

    def _build_monitor(self) -> dict[str, Any]:
        return dict(self.pipeline.monitor_state) if self.pipeline else {"state": "idle"}

    async def _build_history(self, target: str, full: bool = False) -> dict[str, Any]:
        """Build session history for HTTP /sessions/{target}/history.

        Target can be a session UUID or a contact name (case-insensitive).
        """
        if not self.session_mgr:
            return {"session_id": target, "events": []}

        # Resolve contact name to session ID
        session_id = target
        index = await self.session_mgr.get_index()
        if target in index:
            session_id = str(index[target].get("session_id", target))
        else:
            # Case-insensitive lookup
            for key, entry in index.items():
                if key.lower() == target.lower():
                    session_id = str(entry.get("session_id", target))
                    break

        events = await read_history_events(self.pool, session_id, full=full)
        return {"session_id": session_id, "events": events}

    async def _build_status(self) -> dict[str, Any]:
        """Build the ``/api/v1/status`` body and refresh the gauges ``/metrics`` serves.

        ``today_cost`` and ``active_sessions`` are read from Postgres. When it does
        not answer, both are ``None``, ``status`` is ``degraded`` and ``db`` is
        ``down``; the rest still reports and both endpoints still answer 200 —
        the daemon is alive, and a healthcheck failure would only restart a
        container, which cannot bring Postgres back. Only a change of ``db`` is
        logged, since the healthcheck and the scrapers poll every few seconds.
        """
        today_cost: float | None
        active_sessions: int | None
        try:
            today_cost = round(await self.metering_db.today_cost(), 4)
            active_sessions = (
                await self.session_mgr.session_count() if self.session_mgr else 0
            )
        except (
            asyncpg.PostgresError,
            asyncpg.InterfaceError,
            OSError,
            TimeoutError,
        ) as exc:
            today_cost = active_sessions = None
            if self._db_up:
                log.warning(
                    "Database not answering (%s: %s) — /api/v1/status reports "
                    "degraded, today_cost and active_sessions null, until it does; "
                    "check that Postgres is running and reachable at the URL in "
                    "[database] url_env",
                    type(exc).__name__,
                    exc,
                )
            self._db_up = False
        else:
            if not self._db_up:
                log.info("Database answering again — /api/v1/status reports ok")
            self._db_up = True

        # Update Prometheus gauges; a failed count leaves ACTIVE_SESSIONS at the
        # last value the database gave, and lucyd_db_up says why it is not moving.
        if metrics.ENABLED:
            metrics.UPTIME.set(time.time() - self.start_time)
            if active_sessions is not None:
                metrics.ACTIVE_SESSIONS.set(active_sessions)
            metrics.QUEUE_DEPTH.set(self.queue.qsize())
            metrics.WORKSPACE_BYTES.set(self._cached_workspace_bytes())
            metrics.DB_UP.set(1 if self._db_up else 0)

        return {
            "status": "ok" if self._db_up else "degraded",
            "db": "up" if self._db_up else "down",
            "pid": os.getpid(),
            "uptime_seconds": round(time.time() - self.start_time),
            "model": self.config.model_config("primary").get("model", ""),
            "active_sessions": active_sessions,
            "today_cost": today_cost,
            "queue_depth": self.queue.qsize(),
            "operations_in_flight": self._http_api.operations_in_flight
            if self._http_api
            else 0,
            "error_counts": dict(self.pipeline.error_counts) if self.pipeline else {},
        }

    async def _handle_compact(self) -> dict[str, Any]:
        self._ensure_pipeline()
        return await ops.handle_compact(
            self.config,
            self.session_mgr,
            self._process_message,
            self.pipeline.get_session_lock,
            self.pipeline.compact_only,
        )

    async def _handle_index(self, full: bool = False) -> dict[str, Any]:
        return await ops.handle_index(
            self.config,
            pool=self.pool,
            full=full,
            metering=self.metering_db,
            converter=self.converter,
        )

    async def _handle_index_status(self) -> dict[str, Any]:
        return await ops.handle_index_status(self.config, pool=self.pool)

    async def _probe_key_pools(self, *, every: bool = False) -> list[dict[str, Any]]:
        """Ask each key pool's out keys that are due (*every*: every key) whether they pay, and meter the answers.

        Runs from the maintenance cron for the out keys of every pool built so
        far and from ``POST /api/v1/keys/probe`` for every key of the pool of
        every section a role runs on, built first when it is not yet (the
        deploy's smoke: a section on the persona's model whose level differs
        sends the per-message effort only its probe carries), never on a call
        of a turn: an out key comes back only through its own small call
        (``KeyPool.probe``). One entry per probed key: its section, model and
        key, and whether it answered (``error`` names what ended its call).
        """
        if every:
            for role in ("primary", *MODEL_ROLES):
                self.get_provider(role)
        probed: list[dict[str, Any]] = []
        for section, provider in list(self._providers.items()):
            if not isinstance(provider, KeyPool):
                continue
            model_cfg = self.config.model_config(section)
            for env, outcome in await provider.probe(every=every):
                if isinstance(outcome, LLMResponse):
                    await self.metering_db.record(
                        session_id="key-pool",
                        model=outcome.model,
                        provider=provider.provider_name,
                        usage=outcome.usage,
                        cost_rates=model_cfg.get("cost_per_mtok", []),
                        call_type="key_probe",
                        currency=model_cfg.get("currency", "EUR"),
                        converter=self.converter,
                        key_env=outcome.key_env,
                    )
                probed.append(
                    {
                        "section": section,
                        "model": provider.model,
                        "key_env": env,
                        "ok": isinstance(outcome, LLMResponse),
                        "error": "" if isinstance(outcome, LLMResponse) else outcome,
                    }
                )
        return probed

    async def _handle_key_probe(self) -> dict[str, Any]:
        """``POST /api/v1/keys/probe``: one small call on every key of every key pool, metered."""
        keys = await self._probe_key_pools(every=True)
        return {"ok": all(k["ok"] for k in keys), "keys": keys}

    async def _handle_maintain(self) -> dict[str, Any]:
        self._ensure_pipeline()
        await self._probe_key_pools()
        return await ops.handle_maintain(
            self.config,
            self.pool,
            self.metering_db,
            self.session_mgr,
            self._process_message,
            self.pipeline.get_session_lock,
        )

    async def _handle_session_reset(self) -> dict[str, Any]:
        self._ensure_pipeline()
        return await ops.handle_session_reset(
            self.config,
            self.session_mgr,
            self.pool,
            self.pipeline.get_session_lock,
        )

    async def _message_loop(self) -> None:
        """Main message processing loop — sequential."""
        self._ensure_pipeline()

        async def process_http_immediate(item: dict[str, Any], tid: str) -> None:
            """Process a sync HTTP message — its Future or stream queue answers the caller."""
            talker = item["talker"]
            sender = item["sender"]
            channel = item.get("channel", "")
            reply_to = item.get("reply_to", "")
            session_key = f"{talker}:{sender}"
            log.info(
                "[%s] Processing sync %s message from %s",
                tid[:8],
                talker,
                _log_safe(sender),
            )
            async with self.pipeline.get_session_lock(session_key):
                await self._process_message(
                    text=item.get("text", ""),
                    sender=sender,
                    talker=talker,
                    attachments=item.get("attachments"),
                    response_future=item.get("response_future"),
                    trace_id=tid,
                    stream_queue=item.get("stream_queue"),
                    channel=channel,
                    reply_to=reply_to,
                )

        while self.running:
            # Drain control queue first (resets bypass message queue)
            await self._drain_control_queue()

            try:
                item = await asyncio.wait_for(self.queue.get(), timeout=1.0)
            except TimeoutError:
                continue
            except asyncio.CancelledError:
                break

            # Record queue wait time
            if metrics.ENABLED and item is not None:
                queued_at = item.pop("_queued_at", None)
                priority_label = "user" if item.pop("_priority", 0) == 0 else "system"
                if queued_at is not None:
                    metrics.QUEUE_WAIT_SECONDS.labels(priority=priority_label).observe(
                        time.time() - queued_at
                    )

            # Shutdown sentinel (_handle_stop_signal) — every accepted item ran;
            # the operations the API runs outside the queue finish too, then exit
            if item is None:
                self.running = False
                await self._finish_api_operations()
                break

            kind = _item_kind(item)
            # A message's trace id is minted here, where the guard below can log it.
            tid = str(uuid.uuid4()) if kind in ("sync", "queued") else ""
            try:
                # Handle session reset (safety net — normally via control queue)
                if kind == "reset":
                    await self._process_reset_item(item)
                    continue

                # Forced compact — diary + compaction on user session
                if kind == "compact":
                    result = await self._handle_compact()
                    log.info("Compact: %s", result)
                    compact_future = item.get("response_future")
                    if compact_future is not None and not compact_future.done():
                        compact_future.set_result(result)
                    continue

                # Sync HTTP (chat/stream, inbound bridge) — process immediately
                if kind == "sync":
                    await process_http_immediate(item, tid)
                    continue

                # Async queued message (system/event, agent/action, etc.)
                talker = item.get("talker")
                sender = item.get("sender")
                if not talker or not sender:
                    log.warning("Queue item missing talker/sender, dropping: %s", item)
                    continue

                text = item.get("text", "")
                attachments = item.get("attachments")
                if not text and not attachments:
                    continue

                channel = item.get("channel", "")
                log.info(
                    "[%s] Processing %s message from %s (channel=%s)",
                    tid[:8],
                    talker,
                    _log_safe(sender),
                    channel or "-",
                )
                async with self.pipeline.get_session_lock(f"{talker}:{sender}"):
                    await self._process_message(
                        text=text,
                        sender=sender,
                        talker=talker,
                        attachments=attachments or None,
                        trace_id=tid,
                        channel=channel,
                        reply_to=item.get("reply_to", ""),
                        # A reminder or self-task the agent set fires as
                        # agent:self (tools.reminder); every other queued
                        # turn is the agent's own, on primary.
                        role="scheduled"
                        if (talker, sender) == ("agent", "self")
                        else "primary",
                    )

                await self._drain_control_queue()
            except Exception as e:
                # The per-item boundary, the role an HTTP handler plays for a
                # request: whatever one item raises (a Postgres blip in session
                # setup, a context-building or preprocessor error, a failed
                # compact) fails that item alone. Re-raised, it would end the
                # loop, and run() would take the daemon down with every queued
                # item and leave the waiting callers unanswered.
                # CancelledError, SystemExit and KeyboardInterrupt are not
                # Exceptions and still end the loop.
                await self._fail_item(kind, item, e, tid)

    def _setup_signals(self, loop: asyncio.AbstractEventLoop) -> None:
        """Register Unix signal handlers."""

        def handle_sigusr1() -> None:
            log.info("SIGUSR1: rescanning skills")
            if self.skill_loader:
                self.skill_loader.scan()
                self._skills_rescanned()

        try:
            loop.add_signal_handler(signal.SIGUSR1, handle_sigusr1)
            loop.add_signal_handler(signal.SIGTERM, self._handle_stop_signal, "SIGTERM")
            loop.add_signal_handler(signal.SIGINT, self._handle_stop_signal, "SIGINT")
        except NotImplementedError:
            # Windows doesn't support add_signal_handler
            pass

    async def _finish_api_operations(self) -> None:
        """Wait for the operations the HTTP API runs outside the queue; a second signal stops the wait.

        ``POST /api/v1/maintain``, ``/sessions/auto-reset`` and ``/index``
        run in their handler, so the sentinel does not sort behind them: a
        pass cut here has written facts and files but not advanced its
        watermark, and the next fire harvests the same span again. No timer,
        as for the queue: the supervisor's grace period bounds the drain.
        """
        api = self._http_api
        if api is None or not api.operations_in_flight:
            return
        log.info(
            "Drain: waiting for %d operation(s) the API runs outside the queue",
            api.operations_in_flight,
        )
        finished = asyncio.ensure_future(api.operations_finished())
        stop_now = asyncio.ensure_future(self._stop_now.wait())
        await asyncio.wait({finished, stop_now}, return_when=asyncio.FIRST_COMPLETED)
        finished.cancel()
        stop_now.cancel()

    async def _save_sessions_and_close_pool(self) -> None:
        """Save every loaded session's state and close the pool, inside one deadline.

        The sessions are saved, not closed: closing runs the consolidation
        harvest, and a session resumes from Postgres at the next start. Past
        ``_DATABASE_STOP_TIMEOUT`` the database is not answering: the pool is
        dropped without the server's goodbye and the stop goes on, with each
        session as its last save left it.
        """
        try:
            async with asyncio.timeout(_DATABASE_STOP_TIMEOUT):
                if self.session_mgr:
                    for session in self.session_mgr.list_sessions():
                        with contextlib.suppress(
                            Exception
                        ):  # session state persist on shutdown; failure is benign
                            await self.session_mgr.save_state(session)
                if self.pool is not None:
                    with contextlib.suppress(
                        Exception
                    ):  # pool close on shutdown; failure is benign
                        await lucyd_db.close_pool(self.pool)
        except TimeoutError:
            log.warning(
                "Stop: the database did not answer within %.0fs — session state "
                "stays as last saved and the pool is dropped unclosed; if "
                "Postgres was not being stopped too, check that it is reachable",
                _DATABASE_STOP_TIMEOUT,
            )
            if self.pool is not None:
                self.pool.terminate()

    def _handle_stop_signal(self, signame: str) -> None:
        """First SIGTERM/SIGINT: drain accepted work; a second: stop after the current item.

        The first switches the HTTP API to 503 for new work, then queues the
        shutdown sentinel, which sorts behind every accepted item, so the
        message loop runs them all before it returns. No timer bounds the
        drain: the supervisor's grace period does (``docker stop``'s
        ``stop_grace_period``, systemd's ``TimeoutStopSec``), and its SIGKILL
        ends whatever is still running.
        """
        if self._stop_signalled:
            # running is still True only while the sentinel waits in the
            # queue: taking it, or a full queue on the first signal, clears it.
            dropped = self.queue.qsize() - (1 if self.running else 0)
            log.warning(
                "%s again: stopping after the current item; %d queued item(s) dropped",
                signame,
                dropped,
            )
            self.running = False
            self._stop_now.set()
            return
        self._stop_signalled = True
        self._http_api.begin_shutdown()
        try:
            self.queue.put_nowait(None)
        except asyncio.QueueFull:
            log.warning(
                "%s: message queue full, no room for the drain sentinel — "
                "stopping after the current item; %d queued item(s) dropped",
                signame,
                self.queue.qsize(),
            )
            self.running = False
            return
        log.info(
            "%s: shutting down gracefully — new work refused (503), %d queued "
            "item(s) run first; signal again to stop after the current item",
            signame,
            self.queue.qsize() - 1,
        )

    async def run(self) -> None:
        """Main entry point — starts all components and runs forever."""
        cfg = self.config
        pid_path = cfg.state_dir / "lucyd.pid"

        self._setup_logging()
        log.info("Starting Lucyd daemon for '%s'", cfg.agent_name)

        # Deny same-uid secret theft: the exec/run_script tools run children at
        # this process's own uid, so /proc/<pid>/environ and same-uid ptrace
        # would otherwise hand them the LUCYD_* keys. Do this before anything can
        # spawn a child. Children reset to dumpable on execve, so they're
        # unaffected (see hardening.set_non_dumpable).
        set_non_dumpable()

        # Every module below depends on the pool, so an unusable database URL is
        # fatal here rather than on the first message — checked before the data
        # dir is created and before the pid file is taken.
        database_url = cfg.require_database_url()

        # Validate data_dir — all persistent state lives here
        data_dir = cfg.data_dir
        log.info("Data directory: %s", data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        if not os.access(data_dir, os.W_OK):
            raise RuntimeError(f"Data directory not writable: {data_dir}")

        _acquire_pid_file(pid_path)

        try:
            # Database pool — must be first, all modules depend on it
            self.pool = await lucyd_db.create_pool(
                database_url,
                min_size=cfg.database_pool_min,
                max_size=cfg.database_pool_max,
            )
            await lucyd_db.ensure_schema(self.pool)
            log.info(
                "Database pool created (%d-%d connections)",
                cfg.database_pool_min,
                cfg.database_pool_max,
            )

            self._init_provider()
            self._init_sessions()
            self._init_skills()
            self._init_context()
            self._init_metering()
            self._init_conversion()
            self._init_tools()
            # Once the token is known (_init_tools configured tools.reminder):
            # a job spooled under an earlier one would be refused when it fires.
            try:
                await resign_spooled_jobs()
            except (OSError, TimeoutError) as e:
                log.error(
                    "at-job re-sign failed: %s; jobs spooled under an earlier "
                    "LUCYD_HTTP_TOKEN will be refused when they fire",
                    e,
                )
            self._write_tools_md()
            # After the write: TOOLS.md may be listed in the stable tier.
            self._validate_persona_budget()

            # Create message pipeline — the core runtime path.
            self._ensure_pipeline()
            # The keep-warm the last daemon's shutdown stopped goes on.
            await self.pipeline.resume_keep_warm()

            # Sweep expired media downloads
            self._sweep_expired_media()

            # Register consolidation on session close
            if self.config.consolidation_enabled:
                self.session_mgr.on_close(self._consolidate_on_close)

            # HTTP API (always on)
            self._http_api = HTTPApi(
                queue=self.queue,
                control_queue=self._control_queue,
                host=cfg.http_host,
                port=cfg.http_port,
                auth_token=cfg.http_auth_token,
                agent_timeout=cfg.agent_timeout,
                user_name=cfg.user_name,
                get_status=self._build_status,
                get_sessions=self._build_sessions,
                get_monitor=self._build_monitor,
                get_history=self._build_history,
                handle_index=self._handle_index,
                handle_index_status=self._handle_index_status,
                handle_maintain=self._handle_maintain,
                handle_session_reset=self._handle_session_reset,
                handle_key_probe=self._handle_key_probe,
                download_dir=cfg.http_download_dir,
                max_body_bytes=cfg.http_max_body_bytes,
                max_attachment_bytes=cfg.http_max_attachment_bytes,
                rate_limit=cfg.http_rate_limit,
                rate_window=cfg.http_rate_window,
                status_rate_limit=cfg.http_status_rate_limit,
                rate_cleanup_threshold=1000,
                agent_name=cfg.agent_name,
                metering_db=self.metering_db,
                trust_localhost=cfg.http_trust_localhost,
                bridges_primary=cfg.bridges_primary,
                outbound_http_client=self._outbound_http_client,
                session_mgr=self.session_mgr,
                pipeline_lock_factory=self._lock_factory_holder,
                tool_registry=self.tool_registry,
                capability_store=self._capability_store,
            )
            # After the API exists: the stop handler switches it to draining.
            self._setup_signals(asyncio.get_event_loop())
            await self._http_api.start()

            log.info("Lucyd daemon running (PID %d)", os.getpid())

            # Main message processing loop
            await self._message_loop()

            # Cleanup
            try:
                await asyncio.wait_for(self._http_api.stop(), timeout=5.0)
            except TimeoutError:
                log.warning("HTTP API shutdown timed out after 5s")
        except Exception as e:
            log.error("Fatal error: %s", e, exc_info=True)
            raise
        finally:
            if self.pipeline is not None:  # None when run() failed before building it
                await self.pipeline.stop_keep_warm()
            await self._save_sessions_and_close_pool()
            # Close outbound httpx client
            if self._outbound_http_client is not None:
                with contextlib.suppress(
                    Exception
                ):  # outbound client close on shutdown; failure is benign
                    await self._outbound_http_client.aclose()
            # Close the FX converter's httpx client
            if self.converter is not None:
                with contextlib.suppress(
                    Exception
                ):  # FX client close on shutdown; failure is benign
                    await self.converter.aclose()
            _release_pid_file(pid_path)
            log.info("Lucyd daemon stopped")


# ─── CLI Entry Point ─────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lucyd — a daemon for persona-rich AI agents",
    )
    parser.add_argument(
        "-c",
        "--config",
        default=os.environ.get("LUCYD_CONFIG", "./lucyd.toml"),
        help="Path to config file (default: $LUCYD_CONFIG or ./lucyd.toml)",
    )
    args = parser.parse_args()

    # Build overrides from CLI args
    overrides: dict[str, Any] = {}

    try:
        config = load_config(args.config, overrides=overrides)
        daemon = LucydDaemon(config)
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(daemon.run())
    except ConfigError as e:
        sys.stderr.write(str(e) + "\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
