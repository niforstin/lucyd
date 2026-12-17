"""Which figure ``MessagePipeline._ensure_context_budget`` weighs against the window.

The guard runs before the agentic loop and compacts a session whose prompt
would overflow the model's context window. Two figures describe that prompt.
``_history_tokens`` is a tokenizer estimate over the live message list: it
counts message bodies only — no system prompt, no tool schemas, no role
framing — and so reads far under the request the provider actually receives.
``Session.last_input_tokens`` is the size the provider itself measured on the
last agent turn (``Usage.context_tokens``), the same figure the compaction
threshold trusts.

The measured figure is a floor, and only until this call compacts. It
describes the previous turn's prompt, this turn has appended rows since, and
once a compaction has run — or has declined to run, leaving the figure
unchanged — it describes a request that no longer exists. So the guard weighs
the larger of the two before it compacts, and the estimate alone after.

The guard holds a schedule of two compactions — the configured
``keep_recent_pct``, then an emergency 15% — and weighs the result of each
one before it runs the next or refuses the turn. A compaction whose own
result is never read is a turn dropped for a history that now fits. Each
pass also rewrites the message list under the in-flight user row, so the
index this turn's transient image blocks hang on is re-taken with it.

Everything below the provider is real: ``SessionManager`` on the test
database, ``ContextBuilder`` on a temporary workspace, and the compaction the
guard runs.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

import pytest
from prometheus_client import REGISTRY

import maintain_state
import metrics
from attachments import Attachment
from config import Config
from context import ContextBuilder, _estimate_tokens
from lucyd import PriorityMessageQueue
from pipeline import MessagePipeline, _MessageState, _history_tokens
from providers import CostContext, ModelCapabilities
from providers.smoke_local import SmokeLocalProvider
from session import Session, SessionManager
from tools import ToolRegistry


def _unmetered_cost(_role: str, _session_id: str, _call_type: str) -> CostContext:
    """The daemon's ``cost_context_for`` stand-in: this harness meters nothing."""
    return CostContext.none()


_ROOMY_CONTEXT = 200_000
# Over the guard's 80% line of the roomy window (160,000) and under the
# 150,000 compaction threshold is impossible, so the measured figure below
# sits above both: only the guard acts on it before the loop, and the
# threshold path finds a fresh, small figure after it.
_MEASURED_OVER_BUDGET = 170_000
_GUARD_RATIO = 0.80
_PIPELINE_LOG = "pipeline"


class _Harness:
    def __init__(
        self, pipeline: MessagePipeline, session_mgr: SessionManager, user_key: str
    ) -> None:
        self.pipeline = pipeline
        self.session_mgr = session_mgr
        self.user_key = user_key


@pytest.fixture
def make_harness(pool, tmp_path, tmp_workspace, minimal_toml_data, monkeypatch):
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)

    def _make(
        *,
        max_context_tokens: int,
        keep_recent_pct: float | None = None,
        supports_vision: bool = False,
    ) -> _Harness:
        data = minimal_toml_data
        if keep_recent_pct is not None:
            data["behavior"]["compaction"]["keep_recent_pct"] = keep_recent_pct
        data["agent"]["workspace"] = str(tmp_workspace)
        data["paths"] = {
            "data_dir": str(tmp_path / "data"),
            "state_dir": str(tmp_path / "state"),
            "log_file": str(tmp_path / "lucyd.log"),
        }
        config = Config(data)
        caps = ModelCapabilities(
            supports_tools=False,
            supports_vision=supports_vision,
            max_context_tokens=max_context_tokens,
        )
        provider = SmokeLocalProvider(
            model="test-model", reply_text="done", capabilities=caps
        )
        session_mgr = SessionManager(pool)
        pipeline = MessagePipeline(
            config=config,
            get_provider=lambda _role: provider,
            cost_context_for=_unmetered_cost,
            session_mgr=session_mgr,
            context_builder=ContextBuilder(
                workspace=tmp_workspace,
                stable_files=config.context_stable,
                semi_stable_files=config.context_semi_stable,
                self_writes=maintain_state.self_writes_path(config.data_dir),
            ),
            tool_registry=ToolRegistry(),
            skill_loader=None,
            pool=pool,
            memory_interface=None,
            preprocessors=[],
            queue=PriorityMessageQueue(),
        )
        return _Harness(pipeline, session_mgr, f"user:{config.user_name}")

    return _make


def _cold_agent_row(text: str, prompt_tokens: int) -> dict[str, Any]:
    """An agent row as a cold Anthropic turn writes it.

    The whole prompt is written to the cache, so ``input_tokens`` is a
    handful and ``context_tokens`` is the sum of the three segments.
    """
    return {
        "role": "agent",
        "text": text,
        "usage": {
            "input_tokens": 2,
            "output_tokens": 20,
            "cache_read_tokens": 0,
            "cache_write_tokens": prompt_tokens - 2,
            "context_tokens": prompt_tokens,
        },
    }


async def _seed(harness: _Harness, turns: list[tuple[str, dict[str, Any]]]) -> Session:
    """A cached session holding completed user/agent turns."""
    session = await harness.session_mgr.get_or_create(
        harness.user_key, model="test-model"
    )
    for question, answer in turns:
        await session.add_user_message(question, sender="testuser")
        session.messages.append(answer)
        await session.save_state()
    return session


async def _send(
    harness: _Harness, text: str, attachments: list[Attachment] | None = None
) -> tuple[bool, dict[str, Any]]:
    future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    completed = await harness.pipeline.process_message(
        text=text,
        sender="testuser",
        talker="user",
        response_future=future,
        attachments=attachments,
    )
    assert future.done(), "every turn must resolve the caller's future"
    return completed, future.result()


async def test_the_measured_prompt_trips_the_guard_the_estimate_alone_would_miss(
    make_harness,
    caplog,
):
    """The provider's own figure fires the guard; the estimate never would."""
    harness = make_harness(max_context_tokens=_ROOMY_CONTEXT)
    session = await _seed(
        harness,
        [
            (f"question {i}", _cold_agent_row(f"answer {i}", _MEASURED_OVER_BUDGET))
            for i in range(4)
        ],
    )
    assert session.last_input_tokens == _MEASURED_OVER_BUDGET
    assert _history_tokens(session.messages) < _ROOMY_CONTEXT * _GUARD_RATIO

    with caplog.at_level(logging.WARNING, logger=_PIPELINE_LOG):
        completed, result = await _send(harness, "the next message")

    assert completed is True
    assert result["reply"] == "done"
    # One compaction, the pre-loop one: the guard saw the real prompt size.
    assert session.compaction_count == 1
    assert session.messages[0].get("compaction") is True
    assert "running pre-loop compaction" in caplog.text
    assert "emergency" not in caplog.text


async def test_a_measured_prompt_compaction_cannot_lower_is_not_weighed_twice(
    make_harness,
    caplog,
):
    """A floor the compaction leaves standing must not refuse the turn.

    ``compact_session`` declines a session shorter than ``min_messages``, so
    the measured figure is exactly what it was before the guard acted. Read
    again on the second attempt it escalates to an emergency compaction that
    can do nothing either, and the turn is refused although the live history
    is tiny.
    """
    harness = make_harness(max_context_tokens=_ROOMY_CONTEXT)
    session = await _seed(
        harness,
        [
            (
                "the only question",
                _cold_agent_row("the only answer", _MEASURED_OVER_BUDGET),
            ),
        ],
    )
    assert session.last_input_tokens == _MEASURED_OVER_BUDGET

    with caplog.at_level(logging.WARNING, logger=_PIPELINE_LOG):
        completed, result = await _send(harness, "the next message")

    assert completed is True
    assert result["reply"] == "done"
    # Too short to summarize: the compaction the guard ran changed nothing.
    assert session.compaction_count == 0
    assert "running pre-loop compaction" in caplog.text
    assert "running emergency compaction" not in caplog.text
    assert "still over budget" not in caplog.text


async def test_the_estimate_trips_the_guard_when_the_measured_prompt_is_small(
    make_harness,
):
    """A small measured figure must not talk the guard out of the estimate.

    The measurement is a floor on the previous turn's prompt; rows appended
    since — a large tool result, a long message — are only in the estimate.
    """
    big = "the quick brown fox jumps over the lazy dog. " * 200
    window = 2_000
    assert _estimate_tokens(big) > window * _GUARD_RATIO

    harness = make_harness(max_context_tokens=window)
    session = await _seed(
        harness,
        [
            (big, {"role": "agent", "text": "answer 0"}),
            ("question 1", {"role": "agent", "text": "answer 1"}),
            ("question 2", _cold_agent_row("answer 2", 10)),
        ],
    )
    assert session.last_input_tokens == 10

    completed, result = await _send(harness, "the next message")

    assert completed is True
    assert result["reply"] == "done"
    # The estimate trips the guard, and one compaction clears the big message.
    assert session.compaction_count == 1
    assert all(big not in m.get("content", "") for m in session.messages)


async def test_a_session_with_no_measured_prompt_is_guarded_by_the_estimate(
    make_harness,
    caplog,
):
    """No agent row means no measurement — the estimate is the whole guard."""
    big = "the quick brown fox jumps over the lazy dog. " * 200
    window = 1_000
    assert _estimate_tokens(big) > window * _GUARD_RATIO

    harness = make_harness(max_context_tokens=window)
    session = await harness.session_mgr.get_or_create(
        harness.user_key, model="test-model"
    )
    assert session.last_input_tokens == 0

    with caplog.at_level(logging.WARNING, logger=_PIPELINE_LOG):
        completed, _result = await _send(harness, big)

    # Nothing to compact and nothing measured: the estimate alone refuses it.
    assert completed is False
    assert "running pre-loop compaction" in caplog.text
    assert "still over budget" in caplog.text


# ─── The two-pass schedule ───────────────────────────────────────

# Ten turns of _BIG estimate ~8,000 tokens. The pre-loop pass at
# keep_recent_pct=0.9 leaves ~7,300 of them — still over 80% of _SNUG_CONTEXT
# — and only the emergency pass at 15% brings the history under it (~850).
_BIG = "the quick brown fox jumps over the lazy dog. " * 40
_SNUG_CONTEXT = 4_000
_KEEP_A_THIRD = 0.33
_KEEP_ALMOST_EVERYTHING = 0.9
# One token: every history estimate is over 80% of it, so no compaction the
# schedule holds can ever satisfy the guard.
_NO_ROOM = 1
_BUDGET_EXCEEDED = "context_budget_exceeded"
_REFUSAL = "context budget exceeded after emergency compaction"
_STILL_OVER = "Context still over budget"


def _errors_total(error_type: str) -> float:
    """``lucyd_errors_total`` for one error type — 0.0 before its first hit."""
    return (
        REGISTRY.get_sample_value("lucyd_errors_total", {"error_type": error_type})
        or 0.0
    )


def _compactions(caplog: pytest.LogCaptureFixture) -> list[tuple[str, str]]:
    """(pass, keep_recent) of every compaction the guard announced, in order."""
    return re.findall(r"running (\S+) compaction \(keep_recent=(\d+%)\)", caplog.text)


async def _crowded(harness: _Harness) -> Session:
    """A session whose history alone is far over any snug context window."""
    return await _seed(
        harness,
        [(f"{_BIG} {i}", {"role": "agent", "text": f"{_BIG} {i}"}) for i in range(10)],
    )


async def test_a_history_the_emergency_pass_brings_under_budget_is_not_refused(
    make_harness,
    caplog,
):
    """The last compaction's own result decides the turn, not the attempt count.

    The guard used to compact at 15% and refuse without weighing what that
    pass achieved: a turn it had just made room for was refused anyway,
    ``process_message`` rolled the user's message back, and
    ``context_budget_exceeded`` counted an overflow that no longer existed.
    """
    harness = make_harness(
        max_context_tokens=_SNUG_CONTEXT, keep_recent_pct=_KEEP_ALMOST_EVERYTHING
    )
    session = await _crowded(harness)
    assert _history_tokens(session.messages) > _SNUG_CONTEXT * _GUARD_RATIO
    refusals = _errors_total(_BUDGET_EXCEEDED)

    with caplog.at_level(logging.WARNING, logger=_PIPELINE_LOG):
        completed, result = await _send(harness, "the next message")

    assert completed is True
    assert result["reply"] == "done"
    # Both passes ran, and the second one is what made the room.
    assert _compactions(caplog) == [("pre-loop", "90%"), ("emergency", "15%")]
    assert session.compaction_count == 2
    assert _history_tokens(session.messages) <= _SNUG_CONTEXT * _GUARD_RATIO
    assert _STILL_OVER not in caplog.text
    if metrics.ENABLED:
        assert _errors_total(_BUDGET_EXCEEDED) == refusals


async def test_a_history_no_compaction_can_fit_is_refused_and_counted_once(
    make_harness,
    caplog,
):
    """A history still over budget after the last pass still ends the turn."""
    harness = make_harness(
        max_context_tokens=_NO_ROOM, keep_recent_pct=_KEEP_ALMOST_EVERYTHING
    )
    await _crowded(harness)
    refusals = _errors_total(_BUDGET_EXCEEDED)

    with caplog.at_level(logging.WARNING, logger=_PIPELINE_LOG):
        completed, result = await _send(harness, "the next message")

    assert completed is False
    assert result["error"] == _REFUSAL
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert errors[0].endswith("Context still over budget after emergency compaction")
    if metrics.ENABLED:
        assert _errors_total(_BUDGET_EXCEEDED) == refusals + 1


async def test_the_schedule_is_two_compactions_and_stops_there(make_harness, caplog):
    """Configured keep_recent_pct, then 15%, then the refusal — never a third pass."""
    harness = make_harness(
        max_context_tokens=_NO_ROOM, keep_recent_pct=_KEEP_ALMOST_EVERYTHING
    )
    session = await _crowded(harness)
    emergencies = _errors_total("context_emergency_compaction")

    with caplog.at_level(logging.WARNING, logger=_PIPELINE_LOG):
        completed, _result = await _send(harness, "the next message")

    assert completed is False
    assert _compactions(caplog) == [("pre-loop", "90%"), ("emergency", "15%")]
    assert session.compaction_count == 2
    if metrics.ENABLED:
        assert _errors_total("context_emergency_compaction") == emergencies + 2


# ─── The in-flight user row's index ──────────────────────────────


@pytest.mark.parametrize(
    "keep_recent_pct, passes",
    [
        (_KEEP_A_THIRD, 1),  # the pre-loop pass alone makes the room
        (_KEEP_ALMOST_EVERYTHING, 2),  # it does not, and the emergency pass runs too
    ],
)
async def test_the_in_flight_user_row_keeps_its_index_through_the_compactions(
    make_harness,
    keep_recent_pct,
    passes,
):
    """``ctx.user_msg_idx`` names this turn's user row, compacted or not.

    The index is taken when ``_setup_session`` appends the row; every pass of
    the guard replaces the list it indexes into with ``[summary, marker,
    tail]``. Left stale it names an earlier turn's row — or, once the list is
    shorter than the index, nothing at all.
    """
    harness = make_harness(
        max_context_tokens=_SNUG_CONTEXT, keep_recent_pct=keep_recent_pct
    )
    session = await _crowded(harness)
    await session.add_user_message("the in-flight message", sender="testuser")
    in_flight = session.messages[-1]
    ctx = _MessageState(
        text="the in-flight message",
        sender="testuser",
        talker="user",
        trace_id="budget-index",
        session_key=harness.user_key,
        session=session,
        user_msg_idx=len(session.messages) - 1,
        msg_count_before=len(session.messages),
    )

    await harness.pipeline._ensure_context_budget(ctx)

    assert session.compaction_count == passes
    assert ctx.user_msg_idx < len(session.messages), (
        "the index is past the compacted list"
    )
    assert session.messages[ctx.user_msg_idx] is in_flight


async def test_an_image_turn_the_guard_compacted_carries_no_blocks_into_the_next_turn(
    make_harness,
    tmp_path,
):
    """The transient image blocks are stripped from the row the index names.

    ``_setup_session`` hangs ``_image_blocks`` on the in-flight user row and
    ``_persist_response`` pops them off it again before the session is saved.
    Read through a stale index it pops nothing, and the key survives on a
    cached row that no later turn touches: every subsequent request built
    from that session re-sends the image, because ``format_messages`` reads
    the key off any user row it finds it on.
    """
    pytest.importorskip("PIL")
    from PIL import Image as PILImage

    harness = make_harness(
        max_context_tokens=_SNUG_CONTEXT,
        keep_recent_pct=_KEEP_A_THIRD,
        supports_vision=True,
    )
    session = await _crowded(harness)
    img_path = tmp_path / "photo.jpg"
    PILImage.new("RGB", (8, 8), color="red").save(str(img_path), format="JPEG")
    attachment = Attachment(
        content_type="image/jpeg",
        local_path=str(img_path),
        filename="photo.jpg",
        size=img_path.stat().st_size,
    )

    completed, _result = await _send(harness, "what is this?", [attachment])

    assert completed is True
    assert session.compaction_count == 1
    assert [m for m in session.messages if "_image_blocks" in m] == []
