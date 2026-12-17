"""Prometheus metrics for Lucyd daemon.

All metric objects are module-level singletons. Import and use directly.
``ENABLED`` is the emission switch every use is guarded with: True here —
prometheus_client is a required dependency — and turned off by a test that
imports a plugin module a second time, which would re-register its metric.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram
from prometheus_client import (
    generate_latest as generate_latest,
)  # re-exported: api.py serves /metrics through this module

# ── Per-message ──────────────────────────────────────────────────

# Per-message label set: drill from aggregate down to individual conversation
_MSG_LABELS = ["talker", "session_id", "sender"]

MESSAGES_TOTAL = Counter(
    "lucyd_messages_total",
    "Total messages processed",
    _MSG_LABELS,
)

MESSAGE_DURATION = Histogram(
    "lucyd_message_duration_seconds",
    "End-to-end message processing duration (received → response returned)",
    _MSG_LABELS,
    buckets=(1, 2, 5, 10, 20, 30, 60, 120, 300, 600),
)

MESSAGE_COST = Histogram(
    "lucyd_message_cost_eur",
    "Total cost per message in EUR",
    _MSG_LABELS,
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 5),
)

AGENTIC_TURNS = Histogram(
    "lucyd_agentic_turns",
    "Number of agentic loop turns per message",
    _MSG_LABELS,
    buckets=(1, 2, 3, 5, 8, 10, 15, 20, 30, 50),
)

CONTEXT_UTILIZATION = Histogram(
    "lucyd_context_utilization_ratio",
    "Context window utilization (tokens used / max tokens)",
    _MSG_LABELS,
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
)

# ── Per-provider/model ───────────────────────────────────────────

API_CALLS_TOTAL = Counter(
    "lucyd_api_calls_total",
    "External API calls: LLM, embeddings, plugin backends",
    ["model", "provider", "status"],
)

API_LATENCY = Histogram(
    "lucyd_api_latency_seconds",
    "Latency of a successful external API call: LLM, embeddings, plugin backends",
    ["model", "provider"],
    buckets=(0.5, 1, 2, 3, 5, 8, 10, 15, 20, 30, 60),
)

TOKENS_TOTAL = Counter(
    "lucyd_tokens_total",
    "Tokens consumed",
    ["direction", "model", "provider"],
)

API_COST = Counter(
    "lucyd_api_cost_eur_total",
    "Cumulative LLM API cost in EUR",
    ["model", "provider"],
)

# ── Per-tool ─────────────────────────────────────────────────────

TOOL_CALLS_TOTAL = Counter(
    "lucyd_tool_calls_total",
    "Tool invocations",
    ["tool_name", "status"],
)

TOOL_ARGUMENT_REPAIRS_TOTAL = Counter(
    "lucyd_tool_argument_repairs_total",
    "Typed tool arguments a model sent as a string and the registry parsed",
    ["tool_name"],
)

TOOL_DURATION = Histogram(
    "lucyd_tool_duration_seconds",
    "Tool execution duration",
    ["tool_name"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
)

# ── Per-preprocessor ─────────────────────────────────────────────

PREPROCESSOR_TOTAL = Counter(
    "lucyd_preprocessor_total",
    "Preprocessor invocations",
    ["name", "status"],
)

PREPROCESSOR_DURATION = Histogram(
    "lucyd_preprocessor_duration_seconds",
    "Preprocessor execution duration",
    ["name"],
    buckets=(0.1, 0.5, 1, 2, 5, 10, 30),
)

# ── Per-plugin ───────────────────────────────────────────────────

# Plugin-level observability is distinct from tool/preprocessor
# metrics: the tool registry counts "the agent called tool X and
# got status Y"; these count "whisper.transcribe was attempted and
# got status Y, code Z". When a plugin-backed tool fails, both
# layers increment — giving the operator drill-down from user
# experience (tool) to provider behavior (plugin).

PLUGIN_CALLS_TOTAL = Counter(
    "lucyd_plugin_calls_total",
    "Plugin operation invocations",
    ["plugin", "operation", "status", "code"],
)

PLUGIN_DURATION = Histogram(
    "lucyd_plugin_duration_seconds",
    "Plugin operation wall-clock duration",
    ["plugin", "operation"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
)

PLUGIN_CONFIGURED = Gauge(
    "lucyd_plugin_configured",
    "Plugin configured (1) or inactive (0)",
    ["plugin", "backend"],
)

PLUGIN_RETRIES_TOTAL = Counter(
    "lucyd_plugin_retries_total",
    "Plugin retry attempts (after initial failure)",
    ["plugin", "operation", "code"],
)

# ── Memory operations ──────────────────────────────────────────

MEMORY_OPS_TOTAL = Counter(
    "lucyd_memory_ops_total",
    "Memory operations",
    ["operation"],
)

# ── Per-session ──────────────────────────────────────────────────

ACTIVE_SESSIONS = Gauge(
    "lucyd_active_sessions",
    "Currently active sessions",
)

COMPACTION_TOTAL = Counter(
    "lucyd_compaction_total",
    "Session compactions that rewrote the history",
)

SESSION_CLOSE_TOTAL = Counter(
    "lucyd_session_close_total",
    "Session close events",
    ["reason"],
)

# ── System ───────────────────────────────────────────────────────

QUEUE_DEPTH = Gauge(
    "lucyd_queue_depth",
    "Message queue depth",
)

QUEUE_WAIT_SECONDS = Histogram(
    "lucyd_queue_wait_seconds",
    "Time between queue entry and processing start",
    ["priority"],
    buckets=(0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 30, 60),
)

UPTIME = Gauge(
    "lucyd_uptime_seconds",
    "Daemon uptime in seconds",
)

WORKSPACE_BYTES = Gauge(
    "lucyd_workspace_bytes",
    "Total size of the agent's workspace directory in bytes",
)

DB_UP = Gauge(
    "lucyd_db_up",
    "Whether Postgres answered the last status read (1) or not (0)",
)

ERRORS_TOTAL = Counter(
    "lucyd_errors_total",
    "Processing errors",
    ["error_type"],
)

# ── Observability blindspot metrics ──────────────────────────────

API_RETRIES_TOTAL = Counter(
    "lucyd_api_retries_total",
    "LLM API retry attempts",
    ["model", "provider"],
)

SESSION_OPEN_TOTAL = Counter(
    "lucyd_session_open_total",
    "Sessions created",
)

MEMORY_SEARCH_DURATION = Histogram(
    "lucyd_memory_search_duration_seconds",
    "Memory search latency",
    ["search_type"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)

MESSAGE_OUTCOME_TOTAL = Counter(
    "lucyd_message_outcome_total",
    "Message processing outcomes",
    ["outcome"],
)

TIME_TO_FIRST_MESSAGE = Histogram(
    "lucyd_time_to_first_message_seconds",
    "Seconds from the user's message row to the first thing the user received: "
    "an in-turn send_message delivery, else the final reply (live turns on "
    "the chat bridge only)",
    ["work"],
    buckets=(1, 2, 5, 10, 20, 30, 60, 120, 300, 600),
)

# ── Currency conversion ──────────────────────────────────────────

FX_FETCH_ERRORS_TOTAL = Counter(
    "lucyd_fx_fetch_errors_total",
    "FX rate API fetch failures",
)

ENABLED = True


def record_api_call(
    model: str,
    provider: str,
    usage: object,
    latency_ms: int | None = None,
) -> None:
    """Emit call-level Prometheus metrics for an API call.

    Called from _call_provider_with_retry (LLM completions) and from
    embedding paths (memory.py, indexer.py) so that all API calls —
    regardless of call type — appear in token/call/latency dashboards.
    """
    if not provider:
        # Cost still goes to DB via metering.record(); only Prometheus
        # is skipped here to avoid orphaned label series on dashboards.
        import logging as _log

        _log.getLogger("lucyd.metrics").error(
            "Skipping call metrics — empty provider (model=%s)", model
        )
        return
    API_CALLS_TOTAL.labels(model=model, provider=provider, status="success").inc()
    in_tok = getattr(usage, "input_tokens", 0)
    out_tok = getattr(usage, "output_tokens", 0)
    cache_r = getattr(usage, "cache_read_tokens", 0)
    cache_w = getattr(usage, "cache_write_tokens", 0)
    TOKENS_TOTAL.labels(direction="input", model=model, provider=provider).inc(in_tok)
    TOKENS_TOTAL.labels(direction="output", model=model, provider=provider).inc(out_tok)
    if cache_r:
        TOKENS_TOTAL.labels(direction="cache_read", model=model, provider=provider).inc(
            cache_r
        )
    if cache_w:
        TOKENS_TOTAL.labels(
            direction="cache_write", model=model, provider=provider
        ).inc(cache_w)
    if latency_ms is not None:
        API_LATENCY.labels(model=model, provider=provider).observe(latency_ms / 1000)
