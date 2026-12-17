"""web_search meters every request the search provider bills.

The search API bills per request, so a successful search records one
``metering.costs`` row priced from ``[tools.web_search.cost]``, billed to the
session whose agentic loop called the tool. A failed request, or no price,
records nothing; a metering write that fails never fails the search.

The search provider comes from ``[tools.web_search] provider`` alone: an
unset key searches with the ``Config`` default, and the primary LLMProvider
the daemon injects under the name ``provider`` never reaches ``configure()``.

HTTP is mocked at the urllib opener; metering writes to the real test
Postgres through ``MeteringDB``.
"""

from __future__ import annotations

import http.client
import inspect
import json
import logging
import urllib.error
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from config import Config
from conversion import CurrencyConverter
from metering import MeteringDB
from providers import LLMProvider
from tools import set_dispatching_session, web

_BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"

_SEARCH_BODY = json.dumps(
    {
        "web": {
            "results": [
                {
                    "title": "Result title",
                    "url": "https://e.test/page",
                    "description": "Snippet",
                },
            ]
        }
    }
).encode()

# 1 EUR = 1.25 USD, so a 0.005 USD request is stored as 0.004 EUR.
_USD_PER_EUR = 1.25


class _FakeResponse:
    """The slice of http.client.HTTPResponse that tool_web_search reads."""

    def __init__(self, body: bytes) -> None:
        self._body = body
        self.headers: dict[str, str] = {}

    def read(self) -> bytes:
        return self._body


def _config(
    minimal_toml_data: dict[str, Any], cost: dict[str, object] | None
) -> Config:
    web_search: dict[str, object] = {
        "provider": "brave",
        "api_key_env": "LUCYD_TEST_BRAVE_KEY",
    }
    if cost is not None:
        web_search["cost"] = cost
    minimal_toml_data["tools"]["web_search"] = web_search
    return Config(minimal_toml_data)


def _configure_web(config: Config, metering: MeteringDB | None) -> None:
    web.configure(
        config=config,
        metering=metering,
        converter=CurrencyConverter(
            api_url="",
            static_rate=_USD_PER_EUR,
            cache_ttl_seconds=3600,
        ),
    )


def _opener_returning(body: bytes) -> MagicMock:
    opener = MagicMock()
    opener.open.return_value = _FakeResponse(body)
    return opener


def _opener_raising(error: Exception) -> MagicMock:
    opener = MagicMock()
    opener.open.side_effect = error
    return opener


async def _cost_rows(pool: Any) -> list[Any]:
    rows: list[Any] = await pool.fetch(
        "SELECT session_id, model, provider, call_type, cost_eur, fx_rate, latency_ms "
        "FROM metering.costs",
    )
    return rows


@pytest.fixture(autouse=True)
def _restore_web_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """configure() rebinds module globals; put them back after each test."""
    for name in (
        "_search_api_key",
        "_search_provider",
        "_search_api_url",
        "_search_timeout",
        "_fetch_timeout",
        "_search_cost_per_1k_requests",
        "_search_cost_currency",
        "_metering",
        "_converter",
    ):
        monkeypatch.setattr(web, name, getattr(web, name))
    monkeypatch.setenv("LUCYD_TEST_BRAVE_KEY", "test-brave-key")


class TestWebSearchMetering:
    async def test_successful_search_records_one_web_search_row_billed_to_dispatching_session(
        self,
        minimal_toml_data: dict[str, Any],
        pool: Any,
    ) -> None:
        _configure_web(
            _config(minimal_toml_data, {"per_1k_requests": 5.0, "currency": "USD"}),
            MeteringDB(pool),
        )

        set_dispatching_session("sess-web")
        try:
            with patch("tools.web._safe_opener", _opener_returning(_SEARCH_BODY)):
                out = await web.tool_web_search("lucyd")
        finally:
            set_dispatching_session("")

        assert "Result title" in out
        rows = await _cost_rows(pool)
        assert len(rows) == 1
        row = rows[0]
        assert row["call_type"] == "web_search"
        assert row["model"] == "web_search"
        assert row["provider"] == "brave"
        assert row["session_id"] == "sess-web"
        assert float(row["cost_eur"]) == pytest.approx(5.0 / 1000 / _USD_PER_EUR)
        assert float(row["fx_rate"]) == pytest.approx(_USD_PER_EUR)
        assert row["latency_ms"] is not None

    async def test_search_with_no_results_is_still_billed(
        self,
        minimal_toml_data: dict[str, Any],
        pool: Any,
    ) -> None:
        _configure_web(
            _config(minimal_toml_data, {"per_1k_requests": 5.0, "currency": "USD"}),
            MeteringDB(pool),
        )
        empty = json.dumps({"web": {"results": []}}).encode()

        with patch("tools.web._safe_opener", _opener_returning(empty)):
            out = await web.tool_web_search("nothing matches this")

        assert out == "No results found."
        assert len(await _cost_rows(pool)) == 1

    @pytest.mark.parametrize(
        "cost", [None, {"per_1k_requests": 0}], ids=["no-cost-table", "zero-price"]
    )
    async def test_search_without_a_price_records_no_row(
        self,
        minimal_toml_data: dict[str, Any],
        pool: Any,
        cost: dict[str, object] | None,
    ) -> None:
        _configure_web(_config(minimal_toml_data, cost), MeteringDB(pool))

        with patch("tools.web._safe_opener", _opener_returning(_SEARCH_BODY)):
            out = await web.tool_web_search("lucyd")

        assert "Result title" in out
        assert await _cost_rows(pool) == []

    @pytest.mark.parametrize(
        "error",
        [
            urllib.error.HTTPError(
                "https://api.search.brave.com/",
                429,
                "Too Many Requests",
                http.client.HTTPMessage(),
                None,
            ),
            urllib.error.HTTPError(
                "https://api.search.brave.com/",
                500,
                "Internal Server Error",
                http.client.HTTPMessage(),
                None,
            ),
            urllib.error.URLError("connection refused"),
        ],
        ids=["http-429", "http-500", "url-error"],
    )
    async def test_failed_search_request_records_no_row(
        self,
        minimal_toml_data: dict[str, Any],
        pool: Any,
        error: Exception,
    ) -> None:
        _configure_web(
            _config(minimal_toml_data, {"per_1k_requests": 5.0, "currency": "USD"}),
            MeteringDB(pool),
        )

        with patch("tools.web._safe_opener", _opener_raising(error)):
            out = await web.tool_web_search("lucyd")

        assert out.startswith("Error: Search failed")
        assert await _cost_rows(pool) == []

    async def test_metering_write_failure_logs_warning_and_still_returns_results(
        self,
        minimal_toml_data: dict[str, Any],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        dead_pool = MagicMock()
        dead_pool.execute = AsyncMock(side_effect=OSError("connection refused"))
        _configure_web(
            _config(minimal_toml_data, {"per_1k_requests": 5.0, "currency": "USD"}),
            MeteringDB(dead_pool),
        )

        with (
            caplog.at_level(logging.WARNING),
            patch("tools.web._safe_opener", _opener_returning(_SEARCH_BODY)),
        ):
            out = await web.tool_web_search("lucyd")

        assert "Result title" in out
        dead_pool.execute.assert_awaited_once()
        assert any(
            r.levelno == logging.WARNING and "Failed to record cost" in r.getMessage()
            for r in caplog.records
        )

    async def test_search_without_metering_returns_results(
        self,
        minimal_toml_data: dict[str, Any],
    ) -> None:
        _configure_web(
            _config(minimal_toml_data, {"per_1k_requests": 5.0, "currency": "USD"}),
            None,
        )

        with patch("tools.web._safe_opener", _opener_returning(_SEARCH_BODY)):
            out = await web.tool_web_search("lucyd")

        assert "Result title" in out


def _searched_request(opener: MagicMock) -> Any:
    """The urllib Request tool_web_search handed the opener."""
    return opener.open.call_args.args[0]


class TestWebSearchProvider:
    async def test_unset_provider_searches_brave(
        self,
        minimal_toml_data: dict[str, Any],
    ) -> None:
        minimal_toml_data["tools"]["web_search"] = {
            "api_key_env": "LUCYD_TEST_BRAVE_KEY"
        }
        web.configure(config=Config(minimal_toml_data))
        opener = _opener_returning(_SEARCH_BODY)

        with patch("tools.web._safe_opener", opener):
            out = await web.tool_web_search("lucyd")

        assert "Result title" in out
        request = _searched_request(opener)
        assert request.full_url.startswith(f"{_BRAVE_SEARCH_URL}?")
        assert request.get_header("X-subscription-token") == "test-brave-key"

    async def test_llm_provider_injected_as_provider_never_becomes_the_search_provider(
        self,
        minimal_toml_data: dict[str, Any],
    ) -> None:
        # The daemon passes configure() every dependency whose name is a
        # declared parameter, and its "provider" is the primary LLMProvider.
        assert "provider" not in inspect.signature(web.configure).parameters

        web.configure(
            config=_config(minimal_toml_data, None),
            provider=MagicMock(spec=LLMProvider),
        )
        opener = _opener_returning(_SEARCH_BODY)
        with patch("tools.web._safe_opener", opener):
            out = await web.tool_web_search("lucyd")

        assert "Result title" in out
        assert _searched_request(opener).full_url.startswith(f"{_BRAVE_SEARCH_URL}?")

    def test_configure_without_config_is_refused(self) -> None:
        with pytest.raises(TypeError, match="config"):
            web.configure()  # type: ignore[call-arg]  # the missing argument is the point


class TestWebSearchApiUrlCleartext:
    """The search key rides every request (Brave's subscription header, any other
    provider's bearer token): over http:// to a host that is not loopback it
    crosses the network unencrypted (as for the voice plugins)."""

    @staticmethod
    def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
        return [
            r.getMessage()
            for r in caplog.records
            if r.name == web.log.name and r.levelname == "WARNING"
        ]

    @pytest.mark.parametrize("provider", ["brave", "searxng"])
    def test_a_cleartext_api_url_to_a_remote_host_is_warned_about(
        self,
        provider: str,
        minimal_toml_data: dict[str, Any],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        minimal_toml_data["tools"]["web_search"] = {
            "provider": provider,
            "api_key_env": "LUCYD_TEST_BRAVE_KEY",
            "api_url": "http://search.example/api",
        }
        with caplog.at_level("WARNING"):
            web.configure(config=Config(minimal_toml_data))

        warnings = self._warnings(caplog)
        assert len(warnings) == 1, warnings
        assert "to search.example," in warnings[0]
        assert "API key" in warnings[0]
        assert "https://" in warnings[0]

    @pytest.mark.parametrize(
        "api_url",
        [
            "",
            "http://localhost:8888/search",
            "http://127.0.0.1:8888/search",
            "http://[::1]:8888/search",
            "https://search.example/api",
        ],
    )
    def test_a_loopback_https_or_default_api_url_logs_no_warning(
        self,
        api_url: str,
        minimal_toml_data: dict[str, Any],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        minimal_toml_data["tools"]["web_search"] = {
            "provider": "brave",
            "api_key_env": "LUCYD_TEST_BRAVE_KEY",
            "api_url": api_url,
        }
        with caplog.at_level("WARNING"):
            web.configure(config=Config(minimal_toml_data))

        assert self._warnings(caplog) == []

    def test_no_key_no_warning(
        self,
        minimal_toml_data: dict[str, Any],
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("LUCYD_TEST_BRAVE_KEY")
        minimal_toml_data["tools"]["web_search"] = {
            "provider": "searxng",
            "api_key_env": "LUCYD_TEST_BRAVE_KEY",
            "api_url": "http://search.example/api",
        }
        with caplog.at_level("WARNING"):
            web.configure(config=Config(minimal_toml_data))

        assert self._warnings(caplog) == []
