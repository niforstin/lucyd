"""The nightly compact reports a compaction that did not happen.

``POST /api/v1/compact`` answers 200 ``{"status": "completed"}`` only for a
night whose owed work was done: the diary turn and the compaction. A
summarizer that raises leaves the history uncompacted (``session.py``
``compact_session`` logs and returns), and the night is not completed.
"""

from __future__ import annotations

import functools
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import metrics

from session import SessionManager
import tests.test_orchestrator as _orch
from tests.test_orchestrator import _make_daemon, _make_response, _provider_error


def _night(tmp_path, prior, summarizer):
    """A daemon whose nightly compact runs the real compaction over *prior* with *summarizer*."""
    daemon, provider, session = _make_daemon(tmp_path)
    session.messages = list(prior)
    session.compaction_count = 0
    session.needs_compaction = MagicMock(return_value=False)

    def fake_add_user(
        text, sender="", source="", synthetic=False, system_cue="", turn_changes=""
    ):
        session.messages.append(
            {"role": "user", "content": text, "synthetic": synthetic}
        )

    session.add_user_message = AsyncMock(side_effect=fake_add_user)
    session.replace_all_messages = AsyncMock()
    session.save_prompt = AsyncMock()
    session.record_turn = AsyncMock()
    session.append_event = AsyncMock()

    # The real compaction, its summarizer call answering as *summarizer* says.
    daemon.session_mgr.compact_session = functools.partial(
        SessionManager.compact_session, MagicMock()
    )
    provider.complete = summarizer
    # A cache that holds nothing: the summary makes its transcript request, the
    # one these nights grade (the continued diary request: its own test file).
    provider.cache_lifetime = MagicMock(return_value=0.0)
    daemon.session_mgr.has_session = AsyncMock(return_value=True)
    daemon.config.diary_prompt = "write the diary for {date}"
    daemon.config.consolidation_enabled = False
    daemon.config.compaction_keep_pct = 0.3
    daemon.pool = MagicMock()  # the diary turn asks when the last one ran: never
    daemon.pool.fetchval = AsyncMock(return_value=None)
    return daemon, session


async def _run(daemon, session):
    async def fake_loop(**kwargs):
        session.messages.extend(_orch.TestForcedCompact._diary_turn_rows())
        return _make_response(text="diary written")

    with patch("pipeline.run_agentic_loop", side_effect=fake_loop):
        return await daemon._handle_compact()


def _conversation(turns):
    rows = []
    for i in range(turns):
        rows.append({"role": "user", "content": f"message {i}"})
        rows.append(
            {
                "role": "agent",
                "text": f"reply {i}",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        )
    return rows


def _compactions_counted():
    if not metrics.ENABLED:
        return 0.0
    return sum(
        s.value
        for f in metrics.COMPACTION_TOTAL.collect()
        for s in f.samples
        if s.name.endswith("_total")
    )


@pytest.mark.asyncio
async def test_a_night_whose_compaction_summarizer_failed_is_not_reported_completed(
    tmp_path,
):
    daemon, session = _night(
        tmp_path, _conversation(6), AsyncMock(side_effect=_provider_error())
    )
    counted = _compactions_counted()

    result = await _run(daemon, session)

    assert session.compaction_count == 0  # nothing was compacted
    assert result["status"] == "compaction_failed", result
    assert _compactions_counted() == counted  # the counter counts rewrites only


@pytest.mark.asyncio
async def test_a_night_whose_compaction_ran_is_completed_and_counted(tmp_path):
    daemon, session = _night(
        tmp_path,
        _conversation(6),
        AsyncMock(return_value=_make_response(text="the day, summarized")),
    )
    counted = _compactions_counted()

    result = await _run(daemon, session)

    assert session.compaction_count == 1
    assert result["status"] == "completed", result
    if metrics.ENABLED:
        assert _compactions_counted() == counted + 1


@pytest.mark.asyncio
async def test_a_night_too_short_to_compact_owes_none_and_is_completed(tmp_path):
    summarizer = AsyncMock(side_effect=_provider_error())
    daemon, session = _night(tmp_path, _conversation(1), summarizer)

    result = await _run(daemon, session)

    assert session.compaction_count == 0
    assert result["status"] == "completed", result


@pytest.mark.asyncio
async def test_a_night_whose_harvest_blocked_the_compaction_is_not_completed(tmp_path):
    daemon, session = _night(
        tmp_path,
        _conversation(6),
        AsyncMock(return_value=_make_response(text="the day, summarized")),
    )
    daemon.config.consolidation_enabled = True
    blocked = AsyncMock(return_value={"ok_to_compact": False, "harvested": False})

    with patch("operations.harvest_conversation", blocked):
        result = await _run(daemon, session)

    assert blocked.await_count == 1
    assert session.compaction_count == 0
    assert result["status"] == "compaction_failed", result
