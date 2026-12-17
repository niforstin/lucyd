"""A render is metered in the credits ElevenLabs charged for it.

ElevenLabs bills credits, not characters: Eleven v3 can charge well under one
credit a character, so metering every character as a credit at a price per
1,000 characters overstates the cost. Each response names its cost in the ``character-cost`` header; the plugin
meters that number, and only without it (or with no number in it) the script's
length at the configured credits a character, marked as an estimate. The row
holds the credits in ``input_tokens``, so one query sums them, and its cost is
the credits at the plan's price per 1,000 credits. Each render logs its
characters and the header's number, so the header's unit can be read off
real renders.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import time
import types
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from elevenlabs.client import AsyncElevenLabs

from plugins import plugin_health

_root = Path(__file__).parent.parent


def _plugin() -> types.ModuleType:
    """The plugin file as a module, shared with its own test file."""
    if "elevenlabs_plugin" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "elevenlabs_plugin", _root / "plugins.d" / "elevenlabs.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["elevenlabs_plugin"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["elevenlabs_plugin"]


el = _plugin()

# What configure() sets; each is put back after a test.
_CONFIGURED = (
    "_client",
    "_api_url",
    "_default_voice_id",
    "_default_model_id",
    "_timeout",
    "_max_words",
    "_voice_speed",
    "_voice_stability",
    "_voice_similarity_boost",
    "_output_dir",
    "_cost_per_1k_credits",
    "_credits_per_char",
    "_cost_currency",
    "_silent_token",
    "_metering",
    "_converter",
    "_in_flight",
    "_max_request_chars",
    "_max_reading_chars",
)

# A sample plan price per 1,000 credits.
_PER_1K_CREDITS = 0.16794
_CONFIG = """\
api_key_env = "TEST_ELEVENLABS_KEY"
default_voice_id = "voice-1"
default_model_id = "eleven_v3"

[cost]
per_1k_credits = 0.16794
currency = "EUR"

[cost.credits_per_char]
eleven_v3 = 0.44
"""

# A script of 104 characters, no brackets, no tl;dr.
_SCRIPT = (
    "Okay, so the lake was quiet today. " * 2 + "We walked to the far end and back."
)
assert len(_SCRIPT) == 104

# The credits a query sums for a period, and how many of its rows are estimates.
CREDITS_SQL = (
    "SELECT coalesce(sum(input_tokens), 0) AS credits, "
    "count(*) FILTER (WHERE error_type = 'credits_estimated') AS estimated "
    "FROM metering.costs WHERE provider = 'elevenlabs' AND call_type = 'tts' "
    "AND timestamp > to_timestamp($1)"
)


@pytest.fixture
def plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cost_db: Any
) -> types.ModuleType:
    """The plugin configured from ``_CONFIG``, metering into the test database."""
    for name in _CONFIGURED:
        monkeypatch.setattr(el, name, getattr(el, name, None), raising=False)
    monkeypatch.setattr("plugins.asyncio.sleep", AsyncMock())
    monkeypatch.setenv("TEST_ELEVENLABS_KEY", "sk-test-123")
    (tmp_path / "elevenlabs.toml").write_text(_CONFIG)
    config = MagicMock()
    config.http_download_dir = str(tmp_path / "out")
    config.silent_token = "NO_REPLY"
    with patch.object(el, "__file__", str(tmp_path / "elevenlabs.py")):
        el.configure(config=config, metering=cost_db)
    return el


def _answering(monkeypatch: pytest.MonkeyPatch, *costs: str | None) -> None:
    """The real SDK client, over a transport that answers each request with
    audio and the next of *costs* as its ``character-cost`` header (None: no
    header)."""
    answers = iter(costs)

    def _answer(request: httpx.Request) -> httpx.Response:
        cost = next(answers)
        headers = {"content-type": "audio/mpeg"}
        if cost is not None:
            headers["character-cost"] = cost
        return httpx.Response(200, content=b"mp3-audio", headers=headers)

    monkeypatch.setattr(
        el,
        "_client",
        AsyncElevenLabs(
            api_key="sk-test-123",
            httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(_answer)),
        ),
    )


async def _credits(cost_db: Any, since: float) -> tuple[int, int]:
    rows = await cost_db.query(CREDITS_SQL, since)
    return int(rows[0]["credits"]), int(rows[0]["estimated"])


async def _rows(cost_db: Any) -> list[tuple[int, str | None, float]]:
    rows = await cost_db.query(
        "SELECT input_tokens, error_type, cost_eur FROM metering.costs "
        "WHERE provider = 'elevenlabs' ORDER BY id"
    )
    return [(r["input_tokens"], r["error_type"], float(r["cost_eur"])) for r in rows]


def _rendered_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("ElevenLabs: rendered ")
    ]


@pytest.mark.asyncio
async def test_a_render_is_metered_in_the_credits_its_response_names(
    plugin: types.ModuleType,
    cost_db: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    since = time.time() - 1
    _answering(monkeypatch, "46")

    with caplog.at_level(logging.INFO):
        await plugin.tool_tts(text=_SCRIPT)

    assert await _rows(cost_db) == [
        (46, None, pytest.approx(46 / 1000 * _PER_1K_CREDITS, abs=1e-6))
    ]
    assert await _credits(cost_db, since) == (46, 0)
    assert _rendered_lines(caplog) == [
        "ElevenLabs: rendered 104 characters on eleven_v3, character-cost 46"
    ]


@pytest.mark.asyncio
async def test_without_the_header_the_render_is_estimated_and_marked(
    plugin: types.ModuleType,
    cost_db: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    since = time.time() - 1
    _answering(monkeypatch, None)

    with caplog.at_level(logging.INFO):
        await plugin.tool_tts(text=_SCRIPT)

    # 104 characters at 0.44 a character = 45.76 → 46 credits.
    assert await _rows(cost_db) == [
        (46, "credits_estimated", pytest.approx(46 / 1000 * _PER_1K_CREDITS, abs=1e-6))
    ]
    assert await _credits(cost_db, since) == (46, 1)
    assert _rendered_lines(caplog) == [
        "ElevenLabs: rendered 104 characters on eleven_v3, no character-cost "
        "header: 46 credits estimated at 0.44 a character"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["n/a", "", "-5", "nan", "inf"])
async def test_a_header_that_is_no_cost_is_estimated_and_never_logged(
    plugin: types.ModuleType,
    cost_db: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    header: str,
) -> None:
    _answering(monkeypatch, header)

    with caplog.at_level(logging.INFO):
        await plugin.tool_tts(text=_SCRIPT)

    assert [(c, e) for c, e, _ in await _rows(cost_db)] == [(46, "credits_estimated")]
    assert _rendered_lines(caplog) == [
        "ElevenLabs: rendered 104 characters on eleven_v3, character-cost header "
        "not a number: 46 credits estimated at 0.44 a character"
    ]


@pytest.mark.asyncio
async def test_a_model_without_a_configured_rate_is_estimated_at_one_credit_a_character(
    plugin: types.ModuleType,
    cost_db: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _answering(monkeypatch, None)

    await plugin.tool_tts(text=_SCRIPT, model_id="eleven_multilingual_v2")

    assert [(c, e) for c, e, _ in await _rows(cost_db)] == [(104, "credits_estimated")]


@pytest.mark.asyncio
async def test_each_part_of_a_reading_is_metered_by_its_own_response(
    plugin: types.ModuleType,
    cost_db: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    since = time.time() - 1
    monkeypatch.setattr(el, "_max_request_chars", 75)
    _answering(monkeypatch, "15", "31")

    with caplog.at_level(logging.INFO):
        result = await plugin.tool_tts(text=_SCRIPT, reading=True)

    assert len(result["attachments"]) == 2
    assert [c for c, _, _ in await _rows(cost_db)] == [15, 31]
    assert await _credits(cost_db, since) == (46, 0)
    assert len(_rendered_lines(caplog)) == 2


@pytest.mark.asyncio
async def test_a_refused_render_is_not_metered(
    plugin: types.ModuleType,
    cost_db: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            402,
            json={"detail": {"status": "payment_required", "message": "No credits"}},
            headers={"character-cost": "46"},
        )

    monkeypatch.setattr(
        el,
        "_client",
        AsyncElevenLabs(
            api_key="sk-test-123",
            httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(_refuse)),
        ),
    )

    with pytest.raises(el.PluginQuota):
        await plugin.tool_tts(text=_SCRIPT)

    assert await _rows(cost_db) == []


async def test_the_plan_price_and_the_rates_are_read_from_the_config(
    plugin: types.ModuleType,
) -> None:
    assert plugin._cost_per_1k_credits == _PER_1K_CREDITS
    assert plugin._credits_per_char == {"eleven_v3": 0.44}
    assert plugin._cost_currency == "EUR"


def test_a_rate_that_is_not_a_number_leaves_the_plugin_inactive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    for name in _CONFIGURED:
        monkeypatch.setattr(el, name, getattr(el, name, None), raising=False)
    monkeypatch.setattr(el, "_client", None)
    monkeypatch.setenv("TEST_ELEVENLABS_KEY", "sk-test-123")
    (tmp_path / "elevenlabs.toml").write_text(
        _CONFIG.replace("eleven_v3 = 0.44", 'eleven_v3 = "0.44"')
    )
    config = MagicMock()
    config.http_download_dir = str(tmp_path / "out")
    config.silent_token = "NO_REPLY"

    with (
        patch.object(el, "__file__", str(tmp_path / "elevenlabs.py")),
        caplog.at_level(logging.WARNING),
    ):
        el.configure(config=config)

    assert el._client is None
    assert plugin_health("elevenlabs")["configured"] is False
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "cost.credits_per_char.eleven_v3 = '0.44' is str" in warnings[0]
    assert "expected a number" in warnings[0]
