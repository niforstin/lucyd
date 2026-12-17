"""Configuration loader for Lucyd daemon.

Loads lucyd.toml, applies environment variable overrides for secrets,
loads provider files from providers.d/, validates required fields,
and provides typed access to all settings.
Immutable after load — no runtime config reloading.

Schema-driven: _SCHEMA maps property names to (key_path, type, default).
Attribute access via __getattr__. Custom @property methods with special
logic (env vars, path lists, fallbacks, clamping) take precedence.
"""

import datetime as _dt
import logging
import os
import time
from pathlib import Path, PurePosixPath
from typing import (
    Any,
    Literal,
    NamedTuple,
    get_args,
)  # Any justified: TOML config values are polymorphic (str|int|float|bool|list|Path)
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import tomllib

from conversion import CURRENCY_PLACEHOLDER

log = logging.getLogger(__name__)


# ─── Talker Model ────────────────────────────────────────────────
# Every inbound message declares a talker (determined by entry point,
# never spoofable from request body).  Behaviors (auto-close, memory
# feed, reply path) derive from talker alone.

Talker = Literal["user", "operator", "system", "agent"]

# The same four names as a runtime set, for the checks that happen where the
# type checker cannot reach: ToolRegistry.register validates the talkers a
# plugin's ToolSpec declares, and plugin files are never type-checked.
TALKERS: frozenset[Talker] = frozenset(get_args(Talker))

# Sender enumerations per talker class.  "user" is validated against
# config.user.name at API boundary, not listed here.
OPERATOR_SENDERS: frozenset[str] = frozenset(("agentctl",))
SYSTEM_SENDERS: frozenset[str] = frozenset(("maintenance", "automation", "error"))
AGENT_SENDERS: frozenset[str] = frozenset(("self", "other"))

# Ephemeral talkers: their turns get no user-facing delivery and the session
# closes after the reply (user/operator are conversational and persist).
EPHEMERAL_TALKERS: frozenset[Talker] = frozenset(("system", "agent"))

# Talkers whose turn may leave something the agent keeps: a fact or an episode
# (memory_write, memory_forget, record_episode) or a job that runs later as its
# own turn (remind_user, schedule_self_task). Not the operator's: an
# administrator talks about the agent, not with its user, and nothing of that
# may become the agent's; on an operator turn its workspace stays as it is too
# (tools.filesystem).
KEEPING_TALKERS: frozenset[Talker] = frozenset(("user", "system", "agent"))


def today_start_ts() -> int:
    """Unix timestamp for midnight today (local time)."""
    return int(time.mktime(time.strptime(time.strftime("%Y-%m-%d"), "%Y-%m-%d")))


class ConfigError(Exception):
    pass


# Default [tools] subagent_deny. A sub-agent is a persona-less helper: it reads,
# searches and works, and the agent that answers to the user stays the only
# writer of what reaches the user or outlives the task. A configured list
# replaces this one; [] opts out entirely.
SUBAGENT_DENY_DEFAULT: tuple[str, ...] = (
    "sessions_spawn",  # no recursion
    "send_message",  # one voice to the user
    "send_file",  # delivers via a reply path a sub-agent lacks
    "remind_user",
    "schedule_self_task",
    "cancel_scheduled",  # no scheduled side effects
    "memory_write",
    "memory_forget",
    "record_episode",  # one author of durable memory
    "report_issue",  # one reporter to the operator
)


# [user] sleep_window when unset: the night, local time. A fired scheduled
# turn inside it is steered not to message the user (pipeline._time_of_day_steer).
_SLEEP_WINDOW_DEFAULT = "22:00-08:00"
_SLEEP_WINDOW_CLOCK = "%H:%M"

# The wall clock every framework-rendered time the model reads is written in —
# the [timestamp] on a user turn, the identity-change and quiet-night cues, the
# sub-agent preamble's "Current date/time", the scheduling tools' confirmations
# and job list, and the maintenance brief's "Now:". One format so the agent and
# the sub-agents it spawns read one clock; it renders in Config.user_tz, never
# the container's, which is UTC by deployment decision.
USER_CLOCK_FMT = "%a, %d. %b %Y - %H:%M %Z"


class Pronouns(NamedTuple):
    """``[user] pronouns``: the words the framework's own text uses for the user."""

    subject: str  # "they sent this"
    object: str  # "a message from them"
    possessive: str  # "their last message"


# [user] pronouns when unset: assumes nothing the deployment did not say.
DEFAULT_PRONOUNS = Pronouns("they", "them", "their")


# ─── Helpers ─────────────────────────────────────────────────────


def _deep_get(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(key, default)
    return d


def _parse_sleep_window(raw: object) -> tuple[_dt.time, _dt.time] | None:
    """``"HH:MM-HH:MM"`` → (start, end) on the user's clock; ``""`` → no window.

    The window may wrap past midnight (start after end). Equal ends are
    refused: they could mean an empty window or the whole day.
    """
    if raw == "":
        return None
    if not isinstance(raw, str):
        raise ValueError(f'must be a string "HH:MM-HH:MM" or "", got {raw!r}')
    parts = raw.split("-")
    if len(parts) != 2:
        raise ValueError(f'must be "HH:MM-HH:MM" or "", got {raw!r}')
    try:
        start, end = (
            _dt.datetime.strptime(p.strip(), _SLEEP_WINDOW_CLOCK).time() for p in parts
        )
    except ValueError:
        raise ValueError(
            f'must be "HH:MM-HH:MM" (24-hour clock) or "", got {raw!r}'
        ) from None
    if start == end:
        raise ValueError(
            f'starts and ends at the same time ({raw!r}); use "" for no window'
        )
    return start, end


def _parse_pronouns(raw: object) -> Pronouns:
    """``"subject/object/possessive"``, e.g. ``"he/him/his"`` → :class:`Pronouns`."""
    parts = raw.split("/") if isinstance(raw, str) else []
    if len(parts) != len(Pronouns._fields) or not all(p.strip() for p in parts):
        raise ValueError(
            f'must be "subject/object/possessive", e.g. "she/her/her", got {raw!r}'
        )
    return Pronouns(*(p.strip() for p in parts))


def _check_name(raw: object) -> str:
    """A name the framework's text uses as written: a non-empty string."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"must be a non-empty string, got {raw!r}")
    return raw


def _normalize_diary_dir(raw: object) -> str:
    """A workspace-relative directory, as the change detector names paths."""
    if not isinstance(raw, str):
        raise ValueError(f"must be a workspace-relative directory, got {raw!r}")
    path = PurePosixPath(raw)
    if path.is_absolute() or ".." in path.parts or path == PurePosixPath("."):
        raise ValueError(
            f"must be a non-empty directory inside the workspace, got {raw!r}"
        )
    return path.as_posix()


# The one table under [models] that is not a model section: it maps a role
# name to the name of a section (see [models.routing] in docs/configuration.md).
_MODELS_RESERVED = frozenset({"routing"})

# The two sides a model role runs on. The persona side is [models.primary]: the
# model that speaks to the user and writes in the agent's own voice. The mind
# side is the section [models.routing] mind names (primary when unset): the
# model that thinks behind the agent and never speaks to the user.
ModelSide = Literal["persona", "mind"]
MIND_ROUTE = "mind"

# Every process that calls a chat model, by the role a [models.routing] key
# routes, with the side it runs on while its key is unset. The agent's own
# turns (user, operator, a system event, another agent's message) are primary.
MODEL_ROLES: dict[str, ModelSide] = {
    "compaction": "persona",  # older turns as one summary in the agent's voice
    "diary": "persona",  # the nightly diary turn: the agent on itself and the user
    "scheduled": "persona",  # reminders and self-tasks (agent:self): they speak to the user
    "maintain": "mind",  # the maintenance pass and the harvest: what memory keeps
    "subagent": "mind",  # sessions_spawn helpers
    "subagent_deep": "mind",  # sessions_spawn helpers asked to think a question through
}


def _check_model_routes(models: dict[str, Any]) -> list[str]:
    """What is wrong with ``[models.routing]``, one message each; [] when nothing is.

    Every key a role of ``MODEL_ROLES`` or ``mind``, every value the name of
    a chat model section. A typo would otherwise route nothing, and a route
    to no section would run on primary with a warning at every call.
    """
    routing = models.get("routing", {})
    if not isinstance(routing, dict):
        return ['[models.routing] must be a table: role = "<model section>"']
    errors: list[str] = []
    for role, section in routing.items():
        if role != MIND_ROUTE and role not in MODEL_ROLES:
            errors.append(
                f"[models.routing] {role} is no model role; the roles are "
                f"{', '.join(sorted([MIND_ROUTE, *MODEL_ROLES]))}"
            )
        elif (
            not isinstance(section, str)
            or section in _MODELS_RESERVED
            or section == "embeddings"
            or not isinstance(models.get(section), dict)
        ):
            errors.append(
                f"[models.routing] {role} = {section!r} names no chat model "
                f"section [models.<name>]"
            )
    return errors


def _check_model_sections(models: dict[str, Any]) -> list[str]:
    """Every structural error across all [models.*] sections, section by section.

    Only primary is built at startup, so a missing key in a routed or
    embedding section would otherwise surface hours later as one WARNING line
    from create_provider while the call quietly ran on primary, at primary's
    rates. Enumerated values are not checked here — each is a provider's own
    vocabulary and belongs where that provider reads it.
    """
    errors: list[str] = []
    for name, section in models.items():
        if name in _MODELS_RESERVED or not isinstance(section, dict):
            continue
        if not section.get("provider"):
            errors.append(f"[models.{name}] provider is required")
        if not section.get("model"):
            errors.append(f"[models.{name}] model is required")
        if name == "embeddings" and not section.get("base_url"):
            # A chat section's empty base_url means "the SDK's default"; the
            # OpenAI-compatible /embeddings endpoint has no default, so an
            # empty one means there is nowhere to POST. Omitting the section
            # is the deliberate FTS-only deployment and stays legal.
            errors.append(f"[models.{name}] base_url is required")
        if "max_context_tokens" in section:
            tokens = section["max_context_tokens"]
            if isinstance(tokens, (int, float)) and tokens <= 0:
                errors.append(f"[models.{name}] max_context_tokens must be > 0")
        if "pool_key_envs" in section:
            pool = section["pool_key_envs"]
            first = section.get("api_key_env", "")
            if (
                not first
                or not isinstance(pool, list)
                or not all(isinstance(e, str) and e for e in pool)
                or len(set(pool)) != len(pool)
                or first in pool
            ):
                errors.append(
                    f"[models.{name}] pool_key_envs must list the env vars of the "
                    f"keys after api_key_env, each once, beside a non-empty api_key_env"
                )
    return errors


def _check_skill_talkers(raw: object, always_on: list[str]) -> list[str]:
    """What is wrong with ``[agent.skills.talkers]``, one message each; [] when nothing is.

    A table of skill name = list of talkers; every name an ``always_on``
    skill, every list non-empty and drawn from ``TALKERS``.
    """
    if not isinstance(raw, dict):
        return ["[agent.skills.talkers] must be a table: skill name = [talkers]"]
    errors = []
    for name, gate in raw.items():
        if name not in always_on:
            errors.append(
                f"[agent.skills.talkers] {name} is not in [agent.skills] always_on"
            )
        if (
            not isinstance(gate, list)
            or not gate
            or not all(isinstance(t, str) and t in TALKERS for t in gate)
        ):
            errors.append(
                f"[agent.skills.talkers] {name} must list talkers from {sorted(TALKERS)}"
            )
    return errors


def _check_workspace_paths(raw: object) -> None:
    """Workspace-relative files and ``dir/`` prefixes."""
    if not isinstance(raw, list) or not all(isinstance(p, str) and p for p in raw):
        raise ValueError(
            "must be a list of workspace-relative paths (a file, or a directory "
            f'ending in "/"), got {raw!r}'
        )


# ─── Schema ──────────────────────────────────────────────────────
#
# Declarative schema for all config properties.
# Each entry: property_name → (key_path, type, default)
#
# Types:
#   str, int, float, bool, list  — standard Python types
#   Path                         — str in TOML, auto-resolved to absolute Path
#
# float entries auto-cast int → float (TOML integers become Python int).
# Path entries auto-resolve via Config._resolve_path: ~ expanded, a relative
# value joined to the directory of lucyd.toml.
#
# Missing keys silently use the default. Feature gating is implicit:
# if a TOML section (vision, documents) is absent, all its
# properties get defaults — no crash, no validation error.

# Adding a new config property:
#   1. Add an entry here: "prop_name": (("section", "key"), type, default)
#   2. Type can be str, int, float, bool, list, or Path (auto-resolved)
#   3. Attribute access is handled by Config.__getattr__ — no boilerplate needed
#   4. If the property needs custom logic (env vars, clamping, fallbacks),
#      add an explicit @property method in Config — it takes precedence
#   5. Feature-gated sections (vision, documents, etc.) don't need special handling:
#      missing sections silently use defaults

_SCHEMA: dict[str, tuple[tuple[str, ...], type, Any]] = {
    # ── Agent ────────────────────────────────────────────────────
    "context_stable": (("agent", "context", "stable"), list, []),
    "context_semi_stable": (("agent", "context", "semi_stable"), list, []),
    "max_system_tokens": (("agent", "context", "max_system_tokens"), int, 0),
    # Workspace files (exact path) and directories (trailing "/") another
    # process rebuilds and the agent reads whole — a notes keeper's builds. One
    # it saw this session that changed since is named in the turn trailer
    # (pipeline._changed_since_seen_note).
    "context_watched_paths": (("agent", "context", "watched_paths"), list, []),
    "diary_index_load_days": (("agent", "context", "diary_index_load_days"), int, 0),
    "skills_dir": (("agent", "skills", "dir"), str, "skills"),
    "always_on_skills": (("agent", "skills", "always_on"), list, []),
    "skill_talkers": (("agent", "skills", "talkers"), dict, {}),
    # User's wall-clock timezone. Scheduling tools interpret an absolute
    # `when` in this zone so the model never does UTC/offset math; default
    # UTC keeps it correct on any deploy that doesn't set it.
    "user_timezone": (("user", "timezone"), str, "UTC"),
    # ── HTTP API (always on) ─────────────────────────────────────
    "http_host": (("http", "host"), str, "0.0.0.0"),  # noqa: S104 — intentional: operator overrides via config
    "http_port": (("http", "port"), int, 8100),
    "http_download_dir": (("http", "download_dir"), str, ""),
    # Whole-request body cap (aiohttp client_max_size). Must exceed one max
    # attachment after base64 inflation (×4/3): max_attachment_bytes 50 MiB →
    # ~66.7 MiB on the wire, so 72 MiB holds a single max-size attachment (and a
    # ~10-image ~5 MiB Telegram photo group) with envelope headroom, and still
    # 28% under a 100 MiB cap, which would widen the DoS surface.
    # Oversized → 413 → the bridge sends a LUCYD [Info] notice, not a silent crash.
    "http_max_body_bytes": (("http", "max_body_bytes"), int, 75497472),
    "http_max_attachment_bytes": (("http", "max_attachment_bytes"), int, 52428800),
    "http_rate_limit": (("http", "rate_limit"), int, 30),
    "http_rate_window": (("http", "rate_window"), int, 60),
    "http_status_rate_limit": (("http", "status_rate_limit"), int, 60),
    "http_trust_localhost": (("http", "trust_localhost"), bool, False),
    # ── Database ─────────────────────────────────────────────────
    "database_pool_min": (("database", "pool_min"), int, 2),
    "database_pool_max": (("database", "pool_max"), int, 10),
    # ── Memory: Consolidation ────────────────────────────────────
    "consolidation_enabled": (("memory", "consolidation", "enabled"), bool, False),
    # ── Memory: Recall ───────────────────────────────────────────
    "recall_max_facts": (("memory", "recall", "max_facts_in_context"), int, 20),
    "recall_max_dynamic_tokens": (
        ("memory", "recall", "max_dynamic_tokens"),
        int,
        1500,
    ),
    "recall_max_episodes": (("memory", "recall", "max_episodes"), int, 3),
    "recall_snippet_chars": (("memory", "recall", "snippet_chars"), int, 800),
    # ── Maintain (self-maintenance heartbeat) ───────────────────
    # The /maintain cron fires on a fixed schedule (your deployment's cron). The
    # LLM pass (harvest, tend) runs only once the user has been idle >=
    # idle_minutes, so it never harvests a conversation still in motion;
    # mechanical maintenance runs on every fire regardless.
    # quiet_hours gates the *substance* of a fire, orthogonally to idle_minutes:
    # when a fire finds nothing new to work on (no unharvested conversation, no
    # new facts, no fact conflicts, no near-twin groups from the fact walk, no
    # workspace edits the agent didn't make itself), the LLM pass runs at most
    # once per quiet_hours instead of on every fire. It is purely a cost gate on
    # empty passes: what the agent does with a fire that has no new input is its
    # MAINTAIN.md's business, and the window only bounds how long a quiet
    # stretch waits for one. 0 disables the gate (every fire runs the LLM pass).
    "maintain_enabled": (("maintain", "enabled"), bool, False),
    "maintain_idle_minutes": (("maintain", "idle_minutes"), int, 30),
    "maintain_quiet_hours": (("maintain", "quiet_hours"), int, 24),
    # Workspace files (exact path) and directories (trailing "/") another
    # process derives from material the agent already has — a notes keeper's
    # filed notes and builds. A change there alone is not new material for the
    # substance gate (maintain_state.substantive_changes); the brief still names it.
    "maintain_derived_paths": (("maintain", "derived_paths"), list, []),
    # ── Session (weekly auto-reset) ──────────────────────────────
    # A Monday-morning cron fires /sessions/auto-reset; the handler closes the
    # user session and opens the next one on its last rows, without its summary
    # (SessionManager.roll_over), only once the daily diary has run, the session
    # predates this week, and the user has been idle.
    "session_auto_reset_enabled": (("session", "auto_reset", "enabled"), bool, False),
    "session_auto_reset_idle_minutes": (
        ("session", "auto_reset", "idle_minutes"),
        int,
        60,
    ),
    # ── Memory: Indexer ──────────────────────────────────────────
    "indexer_include_patterns": (("memory", "indexer", "include_patterns"), list, []),
    "indexer_exclude_dirs": (("memory", "indexer", "exclude_dirs"), list, []),
    "indexer_chunk_size": (("memory", "indexer", "chunk_size_chars"), int, 1600),
    "indexer_chunk_overlap": (("memory", "indexer", "chunk_overlap_chars"), int, 320),
    "indexer_embed_batch_limit": (("memory", "indexer", "embed_batch_limit"), int, 100),
    # ── Memory: Search ──────────────────────────────────────────
    "fts_min_results": (("memory", "fts_min_results"), int, 3),
    # ── Embedding ────────────────────────────────────────────────
    "embedding_timeout": (("memory", "embedding_timeout"), int, 15),
    # ── Tools ────────────────────────────────────────────────────
    "tools_enabled": (("tools", "enabled"), list, []),
    "plugins_dir": (("tools", "plugins_dir"), Path, "plugins.d"),
    "output_truncation": (("tools", "output_truncation"), int, 30000),
    "max_result_tokens": (("tools", "max_result_tokens"), int, 50000),
    "exec_timeout": (("tools", "exec_timeout"), int, 120),
    "exec_max_timeout": (("tools", "exec_max_timeout"), int, 600),
    "subagent_deny": (("tools", "subagent_deny"), list, list(SUBAGENT_DENY_DEFAULT)),
    "scripting_timeout": (("tools", "scripting", "timeout"), int, 120),
    "scripting_allowed_tools": (("tools", "scripting", "allowed_tools"), list, []),
    "filesystem_default_read_limit": (
        ("tools", "filesystem", "default_read_limit"),
        int,
        2000,
    ),
    # ── Tools: Web ───────────────────────────────────────────────
    "web_search_provider": (("tools", "web_search", "provider"), str, "brave"),
    "web_search_api_url": (("tools", "web_search", "api_url"), str, ""),
    "web_search_timeout": (("tools", "web_search", "timeout"), int, 15),
    # Price per 1,000 billed search requests; 0 records no cost.
    "web_search_cost_per_1k_requests": (
        ("tools", "web_search", "cost", "per_1k_requests"),
        float,
        0.0,
    ),
    "web_search_cost_currency": (
        ("tools", "web_search", "cost", "currency"),
        str,
        "USD",
    ),
    "web_fetch_timeout": (("tools", "web_fetch", "timeout"), int, 15),
    # Tesseract language code(s), "+"-joined, for an ocr call that names none;
    # "eng" is the one every tesseract install carries.
    "ocr_lang": (("tools", "ocr", "lang"), str, "eng"),
    # ── Documents ────────────────────────────────────────────────
    "documents_enabled": (("documents", "enabled"), bool, False),
    "documents_max_chars": (("documents", "max_chars"), int, 30000),
    "documents_max_file_bytes": (("documents", "max_file_bytes"), int, 10485760),
    "documents_text_extensions": (("documents", "text_extensions"), list, []),
    # ── Vision ───────────────────────────────────────────────────
    "vision_max_image_bytes": (("vision", "max_image_bytes"), int, 5242880),
    "vision_max_dimension": (("vision", "max_dimension"), int, 1568),
    "vision_jpeg_quality_steps": (("vision", "jpeg_quality_steps"), list, [85, 60, 40]),
    # ── Logging ──────────────────────────────────────────────────
    "logging_suppress": (("logging", "suppress"), list, []),
    "log_format": (("logging", "format"), str, "text"),
    "log_pii_safe": (("logging", "pii_safe"), bool, True),
    # ── Strategy ────────────────────────────────────────────────
    "agent_strategy": (("agent", "strategy"), str, "tool_use"),
    # ── Behavior ─────────────────────────────────────────────────
    "silent_tokens": (("behavior", "silent_tokens"), list, ["NO_REPLY"]),
    # Last-resort/unknown branch of pipeline._classify_agentic_error — shown to the
    # user when a failure carries no recognizable status code. LUCYD-prefixed, neutral.
    "error_message": (
        ("behavior", "error_message"),
        str,
        "LUCYD [Error] - something went wrong on my end — give me a sec.",
    ),
    "api_retries": (("behavior", "api_retries"), int, 2),
    "api_retry_base_delay": (("behavior", "api_retry_base_delay"), float, 2.0),
    "agent_timeout": (("behavior", "agent_timeout_seconds"), float, 600.0),
    "max_turns": (("behavior", "max_turns_per_message"), int, 50),
    "max_cost_per_message": (("behavior", "max_cost_per_message"), float, 0.0),
    "cache_keep_warm_hours": (("behavior", "cache_keep_warm_hours"), float, 0.0),
    "loop_guard_repeat_limit": (("behavior", "loop_guard", "repeat_limit"), int, 3),
    # ── Behavior: Compaction ─────────────────────────────────────
    "compaction_threshold": (
        ("behavior", "compaction", "threshold_tokens"),
        int,
        150000,
    ),
    "compaction_max_tokens": (("behavior", "compaction", "max_tokens"), int, 2048),
    "compaction_prompt": (
        ("behavior", "compaction", "prompt"),
        str,
        "Summarize this conversation for {agent_name}. Keep it under {max_tokens} tokens.",
    ),
    "diary_prompt": (("behavior", "compaction", "diary_prompt"), str, ""),
    # Workspace directory the diary_prompt writes <date>.md into. The weekly
    # reset reads today's file there as proof the diary ran; the maintenance
    # pass and the quiet-night measure count its files as the agent's own.
    "diary_dir": (("behavior", "compaction", "diary_dir"), str, "memory"),
    # Days a diary index entry stays in the workspace's MEMORY.md (the section
    # under "## Rolling Diary Index"): the nightly pass deletes older ones
    # before the diary turn (diary_index.prune). 0 = no pruning.
    "diary_index_days": (("behavior", "compaction", "diary_index_days"), int, 0),
    # Most characters a diary index entry line may hold when write or edit
    # changes or adds it (diary_index.refuse_long_entry); lines the file
    # already holds stay. 0 = no cap.
    "diary_index_entry_chars": (
        ("behavior", "compaction", "diary_index_entry_chars"),
        int,
        0,
    ),
    # ── Agent Identity ─────────────────────────────────────────
    "agent_id": (("agent", "id"), str, ""),
    # ── Paths ────────────────────────────────────────────────────
    # Empty string = derive from data_dir at resolution time.
    "state_dir": (("paths", "state_dir"), Path, ""),
    "log_file": (("paths", "log_file"), Path, ""),
    # ── Metering ───────────────────────────────────────────────
    "metering_retention_months": (
        ("metering", "retention_months"),
        int,
        84,
    ),  # 7 years, a common statutory retention period for tax records
    # ── Conversion ──────────────────────────────────────────────
    "conversion_api_url": (("conversion", "api_url"), str, ""),
    "conversion_static_rate": (("conversion", "static_rate"), float, 1.0),
    "conversion_cache_ttl_seconds": (
        ("conversion", "cache_ttl_seconds"),
        int,
        3600,
    ),  # FX rates are daily data
    # ── Bridges (outbound) ─────────────────────────────────────
    "bridges_primary": (("bridges", "primary"), str, ""),
    "bridges_exit_socket": (("bridges", "exit_socket"), str, ""),
}


# ─── Config Class ────────────────────────────────────────────────


class Config:
    """Immutable configuration loaded from lucyd.toml.

    Schema-driven: _SCHEMA entries are accessed via __getattr__.
    Custom @property methods handle the properties that need special
    logic (env var resolution, path list expansion, value clamping,
    cross-field fallbacks) and take precedence over __getattr__.
    """

    def __init__(self, data: dict[str, Any], config_dir: Path | None = None):
        self._data = data
        self._config_dir = config_dir or Path.cwd()
        self._load_providers()
        self._values: dict[str, Any] = {}
        self._validate()

    def __getattr__(self, name: str) -> Any:
        """Schema-driven attribute access for _SCHEMA entries."""
        try:
            return self._values[name]
        except KeyError:
            raise AttributeError(name) from None

    # ── Schema Resolution ────────────────────────────────────────

    def _validate(self) -> None:
        """Validate core requirements, resolve schema, check ranges.

        All errors are collected and reported at once — no one-at-a-time
        crashes hours after startup.
        """
        errors: list[str] = []

        # Core field presence (must be non-empty)
        if not _deep_get(self._data, "agent", "name"):
            errors.append("[agent] name is required")
        if not _deep_get(self._data, "agent", "workspace"):
            errors.append("[agent] workspace is required")
        if not _deep_get(self._data, "user", "name"):
            errors.append("[user] name is required")
        if not _deep_get(self._data, "models", "primary"):
            errors.append("[models.primary] section is required")
        models = _deep_get(self._data, "models", default={})
        errors.extend(_check_model_sections(models))
        errors.extend(_check_model_routes(models))

        # Resolve all schema entries into _values
        for name, (key_path, typ, default) in _SCHEMA.items():
            val = _deep_get(self._data, *key_path)
            if val is None:
                # Key absent — use default
                if typ is Path and isinstance(default, str):
                    self._values[name] = (
                        self._resolve_path(default) if default else Path()
                    )
                else:
                    self._values[name] = default
            else:
                # Key present — type coercion
                if (
                    typ is float
                    and isinstance(val, (int, float))
                    and not isinstance(val, bool)
                ):
                    val = float(val)
                elif typ is Path and isinstance(val, str):
                    val = self._resolve_path(val)
                self._values[name] = val

        # Derive unset paths from data_dir (env: LUCYD_DATA_DIR, default: /data)
        self._resolve_data_dir_paths()

        # Deployment layout: parsed and checked here so a malformed value fails
        # startup, not the gate that reads it hours later.
        self._sleep_window: tuple[_dt.time, _dt.time] | None = None
        try:
            self._sleep_window = _parse_sleep_window(
                _deep_get(
                    self._data, "user", "sleep_window", default=_SLEEP_WINDOW_DEFAULT
                )
            )
        except ValueError as e:
            errors.append(f"[user] sleep_window {e}")
        # Resolved once: the zone name is immutable, and a bad one is a config
        # fact the operator should read at startup, not once per rendered stamp.
        try:
            self._user_tz: _dt.tzinfo = ZoneInfo(str(self.user_timezone))
        except (ZoneInfoNotFoundError, ValueError):
            log.warning(
                "[user] timezone %r is not a known zone — using UTC",
                self.user_timezone,
            )
            self._user_tz = _dt.timezone.utc
        # How the framework's own text names the user; see user_display_name.
        self._pronouns = DEFAULT_PRONOUNS
        pronouns = _deep_get(self._data, "user", "pronouns")
        if pronouns is not None:
            try:
                self._pronouns = _parse_pronouns(pronouns)
            except ValueError as e:
                errors.append(f"[user] pronouns {e}")
        self._display_name = str(_deep_get(self._data, "user", "name", default=""))
        display_name = _deep_get(self._data, "user", "display_name")
        if display_name is not None:
            try:
                self._display_name = _check_name(display_name)
            except ValueError as e:
                errors.append(f"[user] display_name {e}")
        self._organization = ""
        organization = _deep_get(self._data, "user", "organization")
        if organization is not None:
            try:
                self._organization = _check_name(organization)
            except ValueError as e:
                errors.append(f"[user] organization {e}")
        try:
            self._values["diary_dir"] = _normalize_diary_dir(self._values["diary_dir"])
        except ValueError as e:
            errors.append(f"[behavior.compaction] diary_dir {e}")
        try:
            _check_workspace_paths(self._values["maintain_derived_paths"])
        except ValueError as e:
            errors.append(f"[maintain] derived_paths {e}")
        try:
            _check_workspace_paths(self._values["context_watched_paths"])
        except ValueError as e:
            errors.append(f"[agent.context] watched_paths {e}")

        # Numeric range validation
        for key in (
            "agent_timeout_seconds",
            "api_retry_base_delay",
            "api_retries",
            "cache_keep_warm_hours",
        ):
            val = _deep_get(self._data, "behavior", key)
            if val is not None and (not isinstance(val, (int, float)) or val < 0):
                errors.append(f"[behavior] {key} must be >= 0")
        errors.extend(
            _check_skill_talkers(
                self._values["skill_talkers"], self._values["always_on_skills"]
            )
        )
        for section, key in (
            ("behavior.compaction", "diary_index_days"),
            ("behavior.compaction", "diary_index_entry_chars"),
            ("agent.context", "diary_index_load_days"),
        ):
            value = self._values[key]
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                errors.append(f"[{section}] {key} must be an integer >= 0")
        result_tokens = self._values["max_result_tokens"]
        if (
            not isinstance(result_tokens, int)
            or isinstance(result_tokens, bool)
            or result_tokens < 0
        ):
            errors.append("[tools] max_result_tokens must be an integer >= 0")
        threshold = _deep_get(self._data, "behavior", "compaction", "threshold_tokens")
        if threshold is not None and (
            not isinstance(threshold, (int, float)) or threshold < 1
        ):
            errors.append("[behavior.compaction] threshold_tokens must be >= 1")
        # Vision quality steps — must be descending
        steps = _deep_get(self._data, "vision", "jpeg_quality_steps")
        if (
            steps is not None
            and isinstance(steps, list)
            and steps != sorted(steps, reverse=True)
        ):
            errors.append(
                f"vision.jpeg_quality_steps must be in descending order, got {steps}"
            )
        # FX endpoint — one rate per currency, so the URL is a template
        fx_url = str(self._values["conversion_api_url"])
        if fx_url and CURRENCY_PLACEHOLDER not in fx_url:
            errors.append(
                f"[conversion] api_url must contain {CURRENCY_PLACEHOLDER}, the source "
                f"currency's placeholder (e.g. http://host:8080/v2/rate/EUR/"
                f"{CURRENCY_PLACEHOLDER}) — a fixed URL bills every currency at one "
                f"currency's rate; got {fx_url!r}"
            )

        if errors:
            raise ConfigError(
                "Configuration errors:\n" + "\n".join(f"  - {e}" for e in errors)
            )

    def _resolve_data_dir_paths(self) -> None:
        """Resolve data_dir, and the unset paths that default under it.

        data_dir source priority: LUCYD_DATA_DIR env var > [paths] data_dir in TOML > /data
        state_dir, log_file and http_download_dir derive from data_dir when
        absent or empty: an empty path value is the unset one, never the
        directory of lucyd.toml that resolving "" would give.
        """
        env_data_dir = os.environ.get("LUCYD_DATA_DIR", "")
        toml_data_dir = _deep_get(self._data, "paths", "data_dir", default="")
        # The variable is not a lucyd.toml value: the container's entrypoint creates
        # the directory from it verbatim, so a relative one is the working directory's.
        self._data_dir = (
            Path(env_data_dir).expanduser().resolve()
            if env_data_dir
            else self._resolve_path(toml_data_dir or "/data")
        )

        path_defaults = {
            "state_dir": self._data_dir,
            "log_file": self._data_dir / "logs" / "lucyd.log",
        }
        for name, default_path in path_defaults.items():
            if not _deep_get(self._data, *_SCHEMA[name][0]):
                self._values[name] = default_path

        download_dir = self._values["http_download_dir"]
        self._values["http_download_dir"] = str(
            self._resolve_path(download_dir)
            if download_dir
            else self._data_dir / "downloads"
        )

    @property
    def data_dir(self) -> Path:
        """Single configurable root for all persistent state."""
        return self._data_dir

    def _resolve_path(self, raw: str) -> Path:
        """A lucyd.toml path value as an absolute path: ``~`` expanded, then a
        relative value joined to the directory of lucyd.toml, so it names one
        file whatever directory the daemon starts in."""
        return (self._config_dir / Path(raw).expanduser()).resolve()

    # ── Provider Loading ──────────────────────────────────────────

    def _load_providers(self) -> None:
        """Load provider files from providers.d/ directory.

        Each provider file defines connection details (type, api_key_env,
        base_url) and model sections. Models inherit provider-level settings.
        Files are loaded in the order specified by [providers] load list.
        """
        providers_cfg = self._data.get("providers", {})
        load_list = providers_cfg.get("load", [])
        if not load_list:
            return

        providers_dir = self._resolve_path(providers_cfg.get("dir", "providers.d"))
        if "models" not in self._data:
            self._data["models"] = {}

        for name in load_list:
            provider_file = providers_dir / f"{name}.toml"
            if not provider_file.exists():
                log.warning("Provider file not found: %s", provider_file)
                continue

            with provider_file.open("rb") as f:
                pdata = tomllib.load(f)

            # Provider-level settings (inherited by all models in this file)
            provider_type = pdata.get("type", "")
            api_key_env = pdata.get("api_key_env", "")
            base_url = pdata.get("base_url", "")
            # Collect extra provider-level flags for model inheritance
            _reserved = {"type", "api_key_env", "base_url", "models"}
            extra_flags = {
                k: v
                for k, v in pdata.items()
                if k not in _reserved and not isinstance(v, dict)
            }

            # Merge each model section into self._data["models"]
            for model_name, model_cfg in pdata.get("models", {}).items():
                if not isinstance(model_cfg, dict):
                    continue
                # Inject provider-level settings (model-level overrides win)
                model_cfg.setdefault("provider", provider_type)
                model_cfg.setdefault("api_key_env", api_key_env)
                if base_url:
                    model_cfg.setdefault("base_url", base_url)
                for k, v in extra_flags.items():
                    model_cfg.setdefault(k, v)
                # Validate: every model must have a non-empty provider for
                # accurate Prometheus labels.  Empty provider labels create
                # orphaned metrics that pollute dashboards.
                if not model_cfg.get("provider"):
                    raise ConfigError(
                        f"Model '{model_name}' in provider '{name}' has no "
                        f"provider type — check 'type' in {provider_file}"
                    )
                self._data["models"][model_name] = model_cfg

            log.info(
                "Loaded provider '%s': %s (%d models)",
                name,
                provider_type,
                len(pdata.get("models", {})),
            )

    # ── Core Properties (validated in _validate) ─────────────────

    @property
    def agent_name(self) -> str:
        return str(self._data["agent"]["name"])

    @property
    def user_name(self) -> str:
        """The single user entity this agent serves.

        All whitelisted channels/addresses route to this identity.
        Used as the sender for talker='user' messages; session key
        is always f"user:{user_name}".
        """
        return str(self._data["user"]["name"])

    @property
    def workspace(self) -> Path:
        return self._resolve_path(self._data["agent"]["workspace"])

    @property
    def user_sleep_window(self) -> tuple[_dt.time, _dt.time] | None:
        """``[user] sleep_window`` as (start, end) on the user's clock; ``None`` = no window."""
        return self._sleep_window

    @property
    def user_tz(self) -> _dt.tzinfo:
        """``[user] timezone`` resolved — the zone every user-facing time renders in,
        and whose calendar day is the user's day (the diary turn's ``{date}``, the
        weekly reset's day and week).

        A name the running system has no zone data for falls back to UTC, which
        the schema default already is: a stamp the reader sees labelled ``UTC``
        beats one silently rendered in some other zone.
        """
        return self._user_tz

    @property
    def user_display_name(self) -> str:
        """How the framework's own text (cues, briefs, tool texts) names the user.

        ``[user] display_name``, else ``[user] name`` — the session key's
        identity, which a deployment may keep lowercase.
        """
        return self._display_name

    @property
    def user_organization(self) -> str:
        """``[user] organization``: the user's company, which the harvest brief
        names as an entity apart from the agent; ``""`` when unset."""
        return self._organization

    @property
    def user_pronouns(self) -> Pronouns:
        """``[user] pronouns``, the words for the user in the framework's own text."""
        return self._pronouns

    @property
    def silent_token(self) -> str:
        """The token framework text tells the agent to reply with to stay silent.

        The first of ``[behavior] silent_tokens``; ``""`` when the list is empty,
        and a sentence that would name one then leaves it out.
        """
        tokens: list[str] = self._values["silent_tokens"]
        return tokens[0] if tokens else ""

    @property
    def config_dir(self) -> Path:
        """Directory containing lucyd.toml (for resolving relative paths)."""
        return self._config_dir

    # ── Custom Properties (complex logic) ────────────────────────

    @property
    def http_auth_token(self) -> str:
        env = _deep_get(self._data, "http", "token_env", default="")
        return os.environ.get(env, "") if env else ""

    @property
    def web_search_api_key(self) -> str:
        """Resolve web search API key from [tools.web_search] api_key_env."""
        key_env = _deep_get(
            self._data, "tools", "web_search", "api_key_env", default=""
        )
        return os.environ.get(key_env, "") if key_env else ""

    # ── Embedding ([models.embeddings]; empty when that section is absent) ─

    @property
    def embedding_model(self) -> str:
        """Read from [models.embeddings] (provider file). Empty = not configured."""
        if "embeddings" in self._data.get("models", {}):
            return str(self.model_config("embeddings").get("model", ""))
        return ""

    @property
    def embedding_base_url(self) -> str:
        if "embeddings" in self._data.get("models", {}):
            return str(self.model_config("embeddings").get("base_url", ""))
        return ""

    @property
    def embedding_provider(self) -> str:
        if "embeddings" in self._data.get("models", {}):
            return str(self.model_config("embeddings").get("provider", ""))
        return ""

    @property
    def embedding_api_key(self) -> str:
        """Resolve API key for the embeddings provider."""
        if "embeddings" in self._data.get("models", {}):
            key_env = self.model_config("embeddings").get("api_key_env", "")
            if key_env:
                return os.environ.get(key_env, "")
        return ""

    @property
    def embedding_cost_rates(self) -> list[float]:
        """Cost rates for the embeddings model from provider config."""
        if "embeddings" in self._data.get("models", {}):
            return list(self.model_config("embeddings").get("cost_per_mtok", []))
        return []

    @property
    def embedding_currency(self) -> str:
        """Billing currency for the embeddings provider."""
        if "embeddings" in self._data.get("models", {}):
            return str(self.model_config("embeddings").get("currency", "EUR"))
        return "EUR"

    @property
    def embedding_max_tokens(self) -> int:
        """The most tokens one embedding input holds: [models.embeddings]
        max_context_tokens; 0 = no limit (a longer text is sent whole)."""
        if "embeddings" in self._data.get("models", {}):
            return int(self.model_config("embeddings").get("max_context_tokens", 0))
        return 0

    # ── Filesystem (path list resolution) ────────────────────────

    @property
    def filesystem_allowed_paths(self) -> list[str]:
        paths = _deep_get(
            self._data, "tools", "filesystem", "allowed_paths", default=[]
        )
        return [str(self._resolve_path(p)) for p in paths]

    # ── Compaction (clamping + cross-field) ──────────────────────

    def always_on_skills_for(self, talker: Talker) -> list[str]:
        """The ``[agent.skills] always_on`` skills a turn of *talker* carries.

        A skill with an ``[agent.skills.talkers]`` entry rides only the turns
        of the talkers it lists; one without rides every turn.
        """
        gates: dict[str, list[str]] = self.skill_talkers
        return [
            name for name in self.always_on_skills if talker in gates.get(name, TALKERS)
        ]

    @property
    def compaction_keep_pct(self) -> float:
        """Fraction of recent messages to keep verbatim during compaction (0.0–1.0).

        Adaptive: for small contexts (primary ``max_context_tokens`` <= 32768),
        defaults to 0.5 instead of 0.3 — shorter compaction inputs produce
        faster compaction calls on CPU.
        """
        raw = _deep_get(
            self._data, "behavior", "compaction", "keep_recent_pct", default=None
        )
        if raw is not None:
            val = float(raw)
        else:
            # Adaptive default based on context size
            max_ctx = _deep_get(
                self._data, "models", "primary", "max_context_tokens", default=0
            )
            val = 0.5 if max_ctx and max_ctx <= 32768 else 0.3
        keep_min = _deep_get(
            self._data, "behavior", "compaction", "keep_recent_pct_min", default=0.05
        )
        keep_max = _deep_get(
            self._data, "behavior", "compaction", "keep_recent_pct_max", default=0.9
        )
        return float(max(keep_min, min(keep_max, val)))

    # ── Sub-agents (cross-field fallback) ────────────────────────

    @property
    def resolved_agent_id(self) -> str:
        """Agent identity — falls back to agent_name when agent_id is unset."""
        return self.agent_id or self.agent_name

    @property
    def subagent_max_turns(self) -> int:
        """Max turns for sub-agents. 0 = use max_turns_per_message."""
        val = int(_deep_get(self._data, "tools", "subagent_max_turns", default=0))
        return val if val > 0 else int(self.max_turns)

    @property
    def subagent_timeout(self) -> float:
        """Timeout per API call for sub-agents. 0 = use agent_timeout_seconds."""
        val = float(_deep_get(self._data, "tools", "subagent_timeout", default=0))
        return val if val > 0 else self.agent_timeout

    # ── Methods ──────────────────────────────────────────────────

    def require_database_url(self) -> str:
        """Resolve the DSN from the env var named by [database] url_env.

        There is no database-less mode: sessions, memory and metering all read
        and write PostgreSQL. The two ways the DSN can be missing are mistakes
        in two different files, so they raise two different messages — a
        deployment whose variable never reached the process must not be told
        that nothing was configured.
        """
        env = str(_deep_get(self._data, "database", "url_env", default=""))
        if not env:
            raise ConfigError(
                "[database] url_env is not set in lucyd.toml, and there is no "
                "database-less mode: sessions, memory and metering all live in "
                "PostgreSQL. Set it to the name of the environment variable "
                'holding the DSN, e.g. url_env = "LUCYD_DATABASE_URL".'
            )
        url = os.environ.get(env, "")
        if not url:
            raise ConfigError(
                f"[database] url_env names {env}, but {env} is empty or unset "
                f"in this process's environment — lucyd.toml is fine, the "
                f"variable never arrived. Set {env} to the DSN "
                f"(postgres://user:pass@host:5432/dbname) in the agent's .env, "
                f"the file compose passes in as env_file."
            )
        return url

    def model_config(self, name: str) -> dict[str, Any]:
        cfg = _deep_get(self._data, "models", name, default={})
        if not cfg:
            raise ValueError(f"No model config for '{name}'")
        return dict(cfg)

    def model_section(self, role: str) -> str:
        """The ``[models.<name>]`` section *role* runs on: its route, else its side's.

        ``primary`` is the persona side itself; an unset ``mind`` is primary.
        """
        if role == "primary":
            return "primary"
        routes: dict[str, str] = _deep_get(self._data, "models", "routing", default={})
        if role in routes:
            return routes[role]
        if MODEL_ROLES[role] == "mind":
            return routes.get(MIND_ROUTE, "primary")
        return "primary"

    def request_effort(self, section: str) -> str:
        """The effort level every request of *section* carries at top level: the persona's on the persona's model.

        A new top-level effort starts the prompt cache over on Claude Fable
        5.2 (Anthropic's migration guide), so a section that runs
        ``[models.primary]``'s provider and model sends primary's
        ``thinking_effort`` there and its own level per message (the
        anthropic provider's ``format_messages``): its requests read the
        cache the user's turns wrote. "" for a section on another model, whose
        requests share no cache with the user's.
        """
        own = self.model_config(section)
        persona = self.model_config("primary")
        if any(own.get(key) != persona.get(key) for key in ("provider", "model")):
            return ""
        return str(persona.get("thinking_effort", ""))

    def raw(self, *keys: str, default: Any = None) -> Any:
        return _deep_get(self._data, *keys, default=default)


# ─── File Loading ────────────────────────────────────────────────


def _parse_dotenv_line(line: str) -> tuple[str, str] | None:
    """Split one `.env` line into (key, value), or None if it assigns nothing.

    Reads the subset of shell syntax a `.env` uses the way `sh` reads it: an
    optional `export` prefix, one wrapping pair of quotes, and an unquoted
    trailing `#` comment. It performs none of the shell's expansions — `$VAR`,
    backticks and backslash escapes stay literal, because a secrets file is
    data. The full rule list, with the cases that part from `sh`, is in
    docs/configuration.md#environment-variables.
    """
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    prefix = "export"
    if line.startswith(prefix) and line[len(prefix) : len(prefix) + 1].isspace():
        line = line[len(prefix) :].lstrip()
    key, sep, raw = line.partition("=")
    if not sep:
        return None

    # Walk the value once to find the comment: a `#` counts only outside quotes
    # and at the start of a word, so `a#b` and `"a # b"` keep theirs.
    end, quote = len(raw), ""
    for i, ch in enumerate(raw):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and i > 0 and raw[i - 1].isspace():
            end = i
            break

    val = raw[:end].strip()
    if len(val) > 1 and val[0] == val[-1] and val[0] in "\"'":
        val = val[1:-1]
    return key.strip(), val


def _load_dotenv(toml_path: Path) -> None:
    """Load .env file from same directory as lucyd.toml if it exists."""
    env_file = toml_path.parent / ".env"
    if not env_file.exists():
        return
    try:
        with env_file.open(encoding="utf-8") as f:
            for line in f:
                parsed = _parse_dotenv_line(line)
                if parsed is None:
                    continue
                key, val = parsed
                # Only set if not already in environment (env takes precedence)
                if key not in os.environ:
                    os.environ[key] = val
    except PermissionError:
        # .env may be intentionally locked to root (0600) so the unprivileged
        # daemon — and the exec tool sharing its uid — can't read secrets from
        # the file. The container's entrypoint sources it as root and exports the
        # vars before dropping privileges, so they're already in the environment;
        # reading it here is then unnecessary. Missing vars surface at use with a clear error.
        log.warning(
            ".env not readable (%s) — relying on already-exported env vars", env_file
        )
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"Failed to read .env file ({env_file}): {e}") from e


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> Config:
    """Load and validate config from a TOML file.

    Args:
        path: Path to lucyd.toml config file.
        overrides: Dict of overrides to apply to raw TOML data before
                   constructing Config (e.g. CLI args).
    """
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise ConfigError(f"Config file not found: {p}")
    _load_dotenv(p)
    with p.open("rb") as f:
        data = tomllib.load(f)
    # Apply overrides before validation
    if overrides:
        for key_path, value in overrides.items():
            keys = key_path.split(".")
            d = data
            for k in keys[:-1]:
                d = d.setdefault(k, {})
            d[keys[-1]] = value
    return Config(data, config_dir=p.parent)
