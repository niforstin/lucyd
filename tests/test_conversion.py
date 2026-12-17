"""Tests for conversion.py — per-currency FX rates, caching, and fallback."""

from __future__ import annotations

import asyncio
import contextlib
import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import conversion
from config import Config, ConfigError
from conversion import CURRENCY_PLACEHOLDER, CurrencyConverter

# A port nothing listens on — a fetch against it is refused immediately.
_REFUSED_URL = f"http://127.0.0.1:1/v2/rate/EUR/{CURRENCY_PLACEHOLDER}"


class FakeFxApi:
    """Minimal HTTP server answering the rate template, recording every path.

    Mocks the FX API at the socket boundary so the converter's real httpx
    client, URL templating and timeout handling are exercised.
    """

    def __init__(self, rates: dict[str, float], *, hang: bool = False) -> None:
        self.rates = rates
        self.paths: list[str] = []
        self._hang = hang
        self._server: asyncio.Server | None = None
        self._port = 0
        self._release: asyncio.Event | None = None

    async def __aenter__(self) -> FakeFxApi:
        self._release = asyncio.Event()
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self._port = int(self._server.sockets[0].getsockname()[1])
        return self

    async def __aexit__(self, *_exc: object) -> None:
        assert self._release is not None and self._server is not None
        self._release.set()
        self._server.close()
        await self._server.wait_closed()
        await asyncio.sleep(0)  # let a released handler unwind

    @property
    def url_template(self) -> str:
        return f"http://127.0.0.1:{self._port}/v2/rate/EUR/{CURRENCY_PLACEHOLDER}"

    async def _handle(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        request_line = await reader.readline()
        while (await reader.readline()).strip():
            pass
        path = request_line.decode().split(" ")[1]
        self.paths.append(path)
        if self._hang:
            assert self._release is not None
            await self._release.wait()
            writer.close()
            return
        rate = self.rates.get(path.rsplit("/", 1)[-1])
        if rate is None:
            status, body = "404 Not Found", b"{}"
        else:
            status = "200 OK"
            body = json.dumps({"base": "EUR", "rate": rate}).encode()
        writer.write(
            f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
            + body
        )
        await writer.drain()
        writer.close()


class FrozenClock:
    """Stand-in for the ``time`` module the converter reads its clock from."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def monotonic(self) -> float:
        return self.now


def _config_data(conversion_section: dict[str, Any]) -> dict[str, Any]:
    return {
        "agent": {"name": "Test", "workspace": "/tmp"},
        "user": {"name": "testuser"},
        "models": {"primary": {"provider": "anthropic", "model": "m"}},
        "conversion": conversion_section,
    }


class TestPassthrough:
    """EUR-to-EUR conversion returns amount unchanged."""

    async def test_same_currency_returns_unchanged(self) -> None:
        converter = CurrencyConverter(
            api_url="",
            static_rate=1.15,
            cache_ttl_seconds=3600,
        )
        amount, rate = await converter.convert(10.0, "EUR")
        assert amount == 10.0
        assert rate == 1.0

    async def test_same_currency_skips_api_call(self) -> None:
        async with FakeFxApi({"USD": 1.15}) as api:
            converter = CurrencyConverter(
                api_url=api.url_template,
                static_rate=1.0,
                cache_ttl_seconds=3600,
            )
            amount, rate = await converter.convert(5.0, "EUR")
            await converter.aclose()
        assert (amount, rate) == (5.0, 1.0)
        assert api.paths == []


class TestStaticRate:
    """Static-only mode (empty api_url)."""

    async def test_converts_with_static_rate(self) -> None:
        converter = CurrencyConverter(
            api_url="",
            static_rate=1.15,
            cache_ttl_seconds=3600,
        )
        amount, rate = await converter.convert(10.0, "USD")
        assert round(amount, 4) == round(10.0 / 1.15, 4)
        assert rate == 1.15

    async def test_static_rate_applies_to_every_currency(self) -> None:
        converter = CurrencyConverter(
            api_url="",
            static_rate=1.15,
            cache_ttl_seconds=3600,
        )
        assert (await converter.convert(10.0, "USD"))[1] == 1.15
        assert (await converter.convert(10.0, "JPY"))[1] == 1.15

    async def test_static_rate_zero_falls_back_to_one(self) -> None:
        converter = CurrencyConverter(
            api_url="",
            static_rate=0.0,
            cache_ttl_seconds=3600,
        )
        amount, rate = await converter.convert(10.0, "USD")
        assert amount == 10.0
        assert rate == 1.0


class TestPerCurrencyRate:
    """Each source currency is fetched from its own templated URL."""

    async def test_each_currency_gets_its_own_rate(self) -> None:
        async with FakeFxApi({"USD": 1.1499, "GBP": 0.85955}) as api:
            converter = CurrencyConverter(
                api_url=api.url_template,
                static_rate=1.0,
                cache_ttl_seconds=3600,
            )
            usd_amount, usd_rate = await converter.convert(10.0, "USD")
            gbp_amount, gbp_rate = await converter.convert(10.0, "GBP")
            await converter.aclose()
        assert usd_rate == 1.1499
        assert gbp_rate == 0.85955
        assert round(usd_amount, 6) == round(10.0 / 1.1499, 6)
        assert round(gbp_amount, 6) == round(10.0 / 0.85955, 6)
        assert api.paths == ["/v2/rate/EUR/USD", "/v2/rate/EUR/GBP"]


class TestCache:
    """Rates are cached per currency for cache_ttl_seconds."""

    async def test_second_call_within_ttl_reuses_the_cached_rate(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        clock = FrozenClock()
        monkeypatch.setattr(conversion, "time", clock)
        async with FakeFxApi({"USD": 1.15}) as api:
            converter = CurrencyConverter(
                api_url=api.url_template,
                static_rate=1.0,
                cache_ttl_seconds=3600,
            )
            first = await converter.convert(10.0, "USD")
            clock.now += 3599
            second = await converter.convert(20.0, "USD")
            await converter.aclose()
        assert first[1] == second[1] == 1.15
        assert api.paths == ["/v2/rate/EUR/USD"]

    async def test_call_after_ttl_refetches(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        clock = FrozenClock()
        monkeypatch.setattr(conversion, "time", clock)
        async with FakeFxApi({"USD": 1.15}) as api:
            converter = CurrencyConverter(
                api_url=api.url_template,
                static_rate=1.0,
                cache_ttl_seconds=3600,
            )
            await converter.convert(10.0, "USD")
            clock.now += 3601
            api.rates["USD"] = 1.20
            _, rate = await converter.convert(10.0, "USD")
            await converter.aclose()
        assert rate == 1.20
        assert api.paths == ["/v2/rate/EUR/USD", "/v2/rate/EUR/USD"]

    async def test_concurrent_calls_for_one_currency_fetch_once(self) -> None:
        async with FakeFxApi({"USD": 1.15}) as api:
            converter = CurrencyConverter(
                api_url=api.url_template,
                static_rate=1.0,
                cache_ttl_seconds=3600,
            )
            results = await asyncio.gather(
                *(converter.convert(10.0, "USD") for _ in range(5))
            )
            await converter.aclose()
        assert [r[1] for r in results] == [1.15] * 5
        assert api.paths == ["/v2/rate/EUR/USD"]


class TestFetchFailure:
    """A failed fetch falls back to the static rate and is not cached."""

    async def test_failed_fetch_falls_back_to_static_and_next_call_retries(
        self,
    ) -> None:
        async with FakeFxApi({}) as api:
            converter = CurrencyConverter(
                api_url=api.url_template,
                static_rate=1.15,
                cache_ttl_seconds=3600,
            )
            _, fallback_rate = await converter.convert(10.0, "USD")
            api.rates["USD"] = 1.30
            _, live_rate = await converter.convert(10.0, "USD")
            await converter.aclose()
        assert fallback_rate == 1.15
        assert live_rate == 1.30
        assert api.paths == ["/v2/rate/EUR/USD", "/v2/rate/EUR/USD"]

    async def test_non_positive_rate_falls_back_to_static(self) -> None:
        async with FakeFxApi({"USD": 0.0}) as api:
            converter = CurrencyConverter(
                api_url=api.url_template,
                static_rate=1.15,
                cache_ttl_seconds=3600,
            )
            amount, rate = await converter.convert(10.0, "USD")
            await converter.aclose()
        assert round(amount, 4) == round(10.0 / 1.15, 4)
        assert rate == 1.15


class TestEventLoop:
    """The fetch never blocks the event loop."""

    async def test_hanging_endpoint_does_not_block_the_event_loop(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(conversion, "_FX_TIMEOUT", 0.5)
        ticks = 0

        async def ticker() -> None:
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        async with FakeFxApi({"USD": 1.15}, hang=True) as api:
            converter = CurrencyConverter(
                api_url=api.url_template,
                static_rate=1.15,
                cache_ttl_seconds=3600,
            )
            task = asyncio.create_task(ticker())
            await asyncio.sleep(0.02)
            before = ticks
            _, rate = await converter.convert(10.0, "USD")
            advanced = ticks - before
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            await converter.aclose()
        # The timeout is 0.5 s of ~0.01 s ticks: a free loop advances tens of
        # times, a blocked one not at all.
        assert advanced >= 10
        assert rate == 1.15  # timed out, so the static fallback billed the call


class TestPrometheusIntegration:
    """FX fetch failures increment the Prometheus counter."""

    async def test_failure_increments_counter(self) -> None:
        converter = CurrencyConverter(
            api_url=_REFUSED_URL,
            static_rate=1.15,
            cache_ttl_seconds=3600,
        )
        mock_counter = MagicMock()
        with patch(
            "conversion.metrics",
            MagicMock(ENABLED=True, FX_FETCH_ERRORS_TOTAL=mock_counter),
        ):
            _, rate = await converter.convert(10.0, "USD")
        await converter.aclose()
        mock_counter.inc.assert_called_once()
        assert rate == 1.15  # fell back to static


class TestConfigValidation:
    """api_url must be a per-currency template."""

    def test_api_url_without_currency_placeholder_is_a_config_error(self) -> None:
        data = _config_data({"api_url": "http://fx:8080/v2/rate/EUR/USD"})
        with pytest.raises(ConfigError, match=r"\{currency\}"):
            Config(data)

    def test_api_url_with_currency_placeholder_loads(self) -> None:
        data = _config_data(
            {"api_url": f"http://fx:8080/v2/rate/EUR/{CURRENCY_PLACEHOLDER}"}
        )
        cfg = Config(data)
        assert cfg.conversion_api_url.endswith(CURRENCY_PLACEHOLDER)

    def test_empty_api_url_loads(self) -> None:
        cfg = Config(_config_data({"api_url": "", "static_rate": 1.15}))
        assert cfg.conversion_api_url == ""

    def test_cache_ttl_defaults_to_one_hour(self) -> None:
        cfg = Config(_config_data({}))
        assert cfg.conversion_cache_ttl_seconds == 3600
