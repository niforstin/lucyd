"""Cost metering with billing period support.

Records API call costs (in EUR) to PostgreSQL with billing period
segmentation.  Agent and client identity are set once at init.  Consumers
(CLI, Grafana, psql) handle aggregation — the daemon only emits raw records.
"""

from __future__ import annotations

import datetime
import decimal
import logging
import time
from typing import TYPE_CHECKING, Any

import asyncpg

import metrics
from config import today_start_ts

if TYPE_CHECKING:
    from conversion import CurrencyConverter
    from providers import Usage

log = logging.getLogger(__name__)


def _current_billing_period() -> str:
    return time.strftime("%Y-%m")


def usage_cost(usage: Usage, cost_rates: list[float]) -> float:
    """The cost of one call's *usage* at *cost_rates* (per MTok, the provider's currency).

    *cost_rates* is a model's ``cost_per_mtok``: input, output, cache read,
    cache write (5m), cache write (1h). 1h cache writes bill at 2x base (5m:
    1.25x); a list without the fifth element bills them at the 5m rate — the
    under-report that element exists to end, so set it wherever cache_ttl is.
    """
    input_rate = cost_rates[0] if len(cost_rates) > 0 else 0.0
    output_rate = cost_rates[1] if len(cost_rates) > 1 else 0.0
    cache_read_rate = cost_rates[2] if len(cost_rates) > 2 else 0.0
    cache_write_rate = cost_rates[3] if len(cost_rates) > 3 else 0.0
    cache_write_1h_rate = cost_rates[4] if len(cost_rates) > 4 else cache_write_rate
    cache_write_5m_tokens = usage.cache_write_tokens - usage.cache_write_1h_tokens
    return (
        usage.input_tokens * input_rate / 1_000_000
        + usage.output_tokens * output_rate / 1_000_000
        + usage.cache_read_tokens * cache_read_rate / 1_000_000
        + cache_write_5m_tokens * cache_write_rate / 1_000_000
        + usage.cache_write_1h_tokens * cache_write_1h_rate / 1_000_000
    )


def _serialize(v: object) -> str | float | object:
    if isinstance(v, (datetime.datetime, datetime.date, datetime.time)):
        return v.isoformat()
    if isinstance(v, decimal.Decimal):
        return float(v)
    return v


class MeteringDB:
    """Cost tracking backed by PostgreSQL.

    Records API call costs with billing periods and provider attribution.
    One database per agent (``lucyd_{client}_{agent}``) — client/agent
    identity is implicit in the connection, not carried as columns.
    Requires an asyncpg connection pool.
    """

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool
        self._unconverted_warned: set[str] = set()

    # ── Recording ─────────────────────────────────────────────────

    async def record(
        self,
        session_id: str,
        model: str,
        provider: str,
        usage: Usage,
        cost_rates: list[float],
        call_type: str = "agentic",
        trace_id: str = "",
        latency_ms: int | None = None,
        success: bool = True,
        error_type: str | None = None,
        currency: str = "EUR",
        converter: CurrencyConverter | None = None,
        cost_override: float | None = None,
        key_env: str = "",
        cache_miss_reason: str = "",
        input_transformations: int = 0,
        refusal_category: str = "",
    ) -> float:
        """Record an API call and return its cost.

        *key_env* names the pooled key that answered (``providers.key_pool``),
        stored as ``api_key_env``; "" outside a pool stores NULL. What the
        provider's diagnostics said (``LLMResponse.cache_miss_reason``,
        ``input_transformations``) and a declined call's ``refusal_category``
        are stored as given; "" and 0 store NULL.

        The cost is EUR when *currency* is EUR, or when a *converter* converts
        it and stores the rate used as ``fx_rate``.  With a non-EUR *currency*
        and no converter the native amount is stored as-is with ``fx_rate``
        NULL, and the first such call for that currency logs a warning.

        When *cost_override* is set the token-rate math is skipped and the
        caller-provided cost is used directly (e.g. TTS per-character billing).
        """
        if cost_override is not None:
            cost_val = cost_override
        elif not cost_rates:
            return 0.0
        else:
            cost_val = usage_cost(usage, cost_rates)

        # Convert to EUR if the provider bills in a different currency.
        fx_rate: float | None = None
        if currency != "EUR":
            if converter is not None:
                cost_val, fx_rate = await converter.convert(cost_val, currency)
            else:
                self._warn_unconverted(currency)

        now = int(time.time())
        billing_period = _current_billing_period()

        try:
            await self._pool.execute(
                """INSERT INTO metering.costs (
                    timestamp,
                    session_id, model, provider,
                    input_tokens, output_tokens,
                    cache_read_tokens, cache_write_tokens, cache_write_1h_tokens,
                    cost_eur, fx_rate, call_type, trace_id,
                    billing_period, latency_ms, success, error_type, api_key_env,
                    cache_miss_reason, input_transformations, refusal_category
                ) VALUES (
                    to_timestamp($1),
                    $2, $3, $4,
                    $5, $6, $7, $8, $9,
                    $10, $11, $12, $13,
                    $14, $15, $16, $17, $18,
                    $19, $20, $21
                )""",
                now,
                session_id,
                model,
                provider,
                usage.input_tokens,
                usage.output_tokens,
                usage.cache_read_tokens,
                usage.cache_write_tokens,
                usage.cache_write_1h_tokens,
                cost_val,
                fx_rate,
                call_type,
                trace_id,
                billing_period,
                latency_ms,
                success,
                error_type,
                key_env or None,
                cache_miss_reason or None,
                input_transformations or None,
                refusal_category or None,
            )
        except Exception as e:
            log.warning("Failed to record cost: %s", e, exc_info=True)

        # Emit cost to Prometheus — single point for all cost recording.
        # Call-level metrics (tokens, calls, latency) are emitted at the
        # actual call site via metrics.record_api_call().
        # Note: cost is ALWAYS persisted to the database above, regardless
        # of whether the Prometheus metric is emitted.  The guard below only
        # prevents dashboard pollution from empty labels — it never drops cost.
        if metrics.ENABLED and provider:
            metrics.API_COST.labels(model=model, provider=provider).inc(cost_val)
        elif metrics.ENABLED:
            log.error(
                "Cost recorded to DB but Prometheus metric skipped — "
                "empty provider label (model=%s, cost=%.6f EUR). "
                "Fix the provider config.",
                model,
                cost_val,
            )

        return float(cost_val)

    def _warn_unconverted(self, currency: str) -> None:
        """Warn the first time a currency is recorded without a converter."""
        if currency in self._unconverted_warned:
            return
        self._unconverted_warned.add(currency)
        log.warning(
            "No currency converter configured: %s costs are stored unconverted in "
            "metering.costs.cost_eur with fx_rate NULL, so cost reporting mixes "
            "currencies. Set [conversion] api_url (or static_rate) in lucyd.toml.",
            currency,
        )

    # ── Queries ───────────────────────────────────────────────────

    async def query(self, sql: str, *args: object) -> list[asyncpg.Record]:
        """Read-only query. ``args`` are SQL bind params (any type asyncpg accepts)."""
        rows: list[asyncpg.Record] = await self._pool.fetch(sql, *args)
        return rows

    async def today_cost(self) -> float:
        """Total cost (EUR) recorded since local midnight today."""
        rows = await self.query(
            "SELECT SUM(cost_eur) AS total FROM metering.costs "
            "WHERE timestamp >= to_timestamp($1)",
            today_start_ts(),
        )
        return float(rows[0]["total"]) if rows and rows[0]["total"] else 0.0

    async def session_cost(self, session_id: str) -> float:
        """Total cost (EUR) recorded for one session."""
        rows = await self.query(
            "SELECT SUM(cost_eur) AS total FROM metering.costs WHERE session_id = $1",
            session_id,
        )
        return float(rows[0]["total"]) if rows and rows[0]["total"] else 0.0

    # ── Records ─────────────────────────────────────────────────────

    async def get_records(
        self, billing_period: str = ""
    ) -> dict[str, Any]:  # Any justified: JSON-serializable dict for HTTP response
        """Return raw cost records for a billing period.

        No aggregation — consumers (psql, Grafana, scripts) do that.
        Default period: current month.
        """
        if not billing_period:
            billing_period = _current_billing_period()
        rows = await self.query(
            """SELECT timestamp, model, provider, call_type,
                      input_tokens, output_tokens,
                      cache_read_tokens, cache_write_tokens, cache_write_1h_tokens,
                      cost_eur, fx_rate, session_id, trace_id,
                      latency_ms, success, error_type
               FROM metering.costs
               WHERE billing_period = $1
               ORDER BY timestamp""",
            billing_period,
        )
        return {
            "billing_period": billing_period,
            "currency": "EUR",
            "records": [{k: _serialize(v) for k, v in dict(r).items()} for r in rows],
        }

    # ── Maintenance ───────────────────────────────────────────────

    async def enforce_retention(self, max_months: int = 84) -> int:
        """Delete records older than max_months.  Returns count deleted."""
        today = datetime.date.today()
        month = today.month - max_months
        year = today.year
        while month <= 0:
            month += 12
            year -= 1
        cutoff_ts = int(time.mktime(datetime.date(year, month, 1).timetuple()))

        result: str = await self._pool.execute(
            "DELETE FROM metering.costs WHERE timestamp < to_timestamp($1)",
            cutoff_ts,
        )
        # asyncpg returns "DELETE N" where N is the count.
        deleted = int(result.split()[-1]) if result else 0
        if deleted > 0:
            log.info(
                "Metering retention: deleted %d records older than %d months",
                deleted,
                max_months,
            )
        return deleted
