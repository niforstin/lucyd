"""Currency conversion for cost metering.

Converts provider-native costs (USD, GBP, etc.) to EUR using a rate API
addressed per source currency: ``api_url`` is a template carrying the
``{currency}`` placeholder, so each currency is fetched from its own URL.
Rates are daily data, so each one is cached for a configurable TTL; a static
rate from config covers an unreachable API and an unconfigured one.  Any JSON
API that returns ``{"rate": float}`` is compatible.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any  # Any justified: JSON-deserialized FX API response

import httpx

import metrics

log = logging.getLogger(__name__)

# Timeout for FX API calls — kept short since the API is typically local.
_FX_TIMEOUT = 5.0

# The source currency's placeholder in an ``api_url`` template.
CURRENCY_PLACEHOLDER = "{currency}"


class CurrencyConverter:
    """FX converter backed by a per-currency rate API.

    Parameters
    ----------
    api_url:
        FX rate endpoint template containing :data:`CURRENCY_PLACEHOLDER`,
        which is replaced with the source currency code
        (e.g. ``http://host:8080/v2/rate/EUR/{currency}``).  Empty string
        disables API fetching (static-only mode).
    static_rate:
        Fallback rate used when the API is unreachable or *api_url* is
        empty.  Expressed as target-currency-per-EUR (e.g. 1.15 means
        1 EUR = 1.15 USD).  One value covers every currency, so it is a
        floor under an FX outage, not a rate table.  ``1.0`` means no
        conversion.
    cache_ttl_seconds:
        How long a fetched rate is reused before the API is asked again.
        ``0`` fetches on every metered call.
    """

    def __init__(
        self,
        *,
        api_url: str,
        static_rate: float,
        cache_ttl_seconds: int,
    ) -> None:
        self._api_url = api_url
        self._static_rate = static_rate
        self._cache_ttl = cache_ttl_seconds
        self._cache: dict[
            str, tuple[float, float]
        ] = {}  # currency -> (rate, fetched_at)
        self._locks: dict[str, asyncio.Lock] = {}
        self._client: httpx.AsyncClient | None = None

    async def convert(self, amount: float, source_currency: str) -> tuple[float, float]:
        """Convert *amount* from *source_currency* to EUR.

        Returns ``(converted_amount, rate_used)`` where *rate_used* is the
        source-currency-per-EUR divisor (e.g. 1.15 means 1 EUR = 1.15 USD).

        Returns the amount unchanged with rate ``1.0`` when *source_currency*
        is already EUR.
        """
        if source_currency == "EUR":
            return amount, 1.0

        rate = await self._cached_rate(source_currency) if self._api_url else None
        if rate is None:
            rate = self._static_rate if self._static_rate > 0 else 1.0
        return amount / rate, rate

    async def aclose(self) -> None:
        """Close the shared httpx client.  Called on daemon shutdown."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # ── Internal ────────────────────────────────────────────────────

    async def _cached_rate(self, currency: str) -> float | None:
        """Return this currency's rate, fetching it when the cache is cold.

        Returns ``None`` when the fetch fails, so the caller falls back to
        the static rate.  A failure is never cached: the next call retries.
        """
        cached = self._fresh(currency)
        if cached is not None:
            return cached
        # One in-flight fetch per currency — concurrent metered calls that
        # miss the cache queue on the lock instead of stampeding the API.
        lock = self._locks.get(currency)
        if lock is None:
            lock = self._locks[currency] = asyncio.Lock()
        async with lock:
            cached = self._fresh(currency)
            if cached is not None:
                return cached
            rate = await self._fetch_rate(currency)
            if rate is not None:
                self._cache[currency] = (rate, time.monotonic())
            return rate

    def _fresh(self, currency: str) -> float | None:
        entry = self._cache.get(currency)
        if entry is None or time.monotonic() - entry[1] >= self._cache_ttl:
            return None
        return entry[0]

    async def _fetch_rate(self, currency: str) -> float | None:
        """Fetch *currency*'s rate from its templated URL.

        Returns ``None`` on any failure so the caller can fall back to
        the static rate.
        """
        url = self._api_url.replace(CURRENCY_PLACEHOLDER, currency)
        try:
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=_FX_TIMEOUT)
            resp = await self._client.get(url)
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            rate = float(data["rate"])
            if rate <= 0:
                log.warning("FX API returned non-positive %s rate: %s", currency, rate)
                return None
            return rate
        except Exception as exc:
            # Broad by design: this is the boundary to a third-party API, and
            # no FX failure may break the metered call that asked for the rate.
            log.warning("FX rate fetch failed (%s): %s", url, exc)
            if metrics.ENABLED:
                metrics.FX_FETCH_ERRORS_TOTAL.inc()
            return None
