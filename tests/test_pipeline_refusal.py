"""Turns ``MessagePipeline.process_message`` refuses before the agentic loop runs.

Two branches refuse a turn before the loop: a ``ConsecutiveRoleError`` from
``_setup_session``, and a history still over the context budget after
``_ensure_context_budget``'s two compactions. Each must report back like a
failed loop does: a ``user`` turn gets the configured ``[behavior]
error_message`` as its ``reply`` (a bridge delivers only ``reply``), a
``/chat/stream`` caller gets an error event and the end of the stream (else
it waits ``agent_timeout`` for a timeout), and the budget
refusal — the one branch whose turn already persisted its user row — rolls
that row back. Left in place, the row sits last in the cached session and the
next ``add_user_message`` raises ``ConsecutiveRoleError``, refusing every
later message until a restart.

A third shape fails inside the loop: the model declines the request
(``stop_reason: "refusal"``, an Opus 5.5 safety classifier). It takes the
loop's failure path — counted under ``ModelRefusal``, the turn rolled back,
a ``user`` turn told in one line that the model declined.

A fourth shape ends the loop with nothing recorded after the turn's own row:
the loop appends neither an empty response nor a cost-capped one, so when
that is the first call the user row is still last. An empty answer is a
failed turn (``EmptyReply``: rolled back, a ``user`` turn gets
``[behavior] error_message``); a cost-capped one still delivers what it
delivers, and its user row goes. Either way the next message to the session
runs. The forced diary turn is exempt: ``_discard_diary_turn`` drops its
prompt row, and its compaction must still run.

Everything below the provider is real: ``SessionManager`` on the test
database, ``ContextBuilder`` on a temporary workspace, and the compaction the
budget branch runs.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

import maintain_state
from config import Config
from context import ContextBuilder
from lucyd import PriorityMessageQueue
from metering import MeteringDB
from pipeline import MessagePipeline
from providers import CostContext, LLMResponse, ModelCapabilities, Usage
from providers.smoke_local import SmokeLocalProvider
from session import Session, SessionManager
from tools import ToolRegistry


def _unmetered_cost(_role: str, _session_id: str, _call_type: str) -> CostContext:
    """The daemon's ``cost_context_for`` stand-in: this harness meters nothing."""
    return CostContext.none()


_ERROR_MESSAGE = "LUCYD [Error] - test notice"
_ROOMY_CONTEXT = 200_000
# Any history estimates above 80% of one token, so both compactions of
# _ensure_context_budget run and the budget still fails.
_TINY_CONTEXT = 1

_CONSECUTIVE = "consecutive"
_BUDGET = "budget"
_REASONS = {
    _CONSECUTIVE: "consecutive user messages — upstream bug",
    _BUDGET: "context budget exceeded after emergency compaction",
}


class _Harness:
    def __init__(
        self,
        pipeline: MessagePipeline,
        session_mgr: SessionManager,
        caps: ModelCapabilities,
        user_name: str,
        provider: SmokeLocalProvider,
    ) -> None:
        self.pipeline = pipeline
        self.session_mgr = session_mgr
        self.caps = caps
        self.provider = provider
        self.user_key = f"user:{user_name}"


@pytest.fixture
def make_harness(pool, tmp_path, tmp_workspace, minimal_toml_data, monkeypatch):
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)

    def _make(
        *,
        max_context_tokens: int = _ROOMY_CONTEXT,
        provider_cls: type[SmokeLocalProvider] = SmokeLocalProvider,
        max_cost_per_message: float = 0.0,
        agentic: bool = False,
    ) -> _Harness:
        data = minimal_toml_data
        data["agent"]["workspace"] = str(tmp_workspace)
        data["behavior"]["error_message"] = _ERROR_MESSAGE
        data["behavior"]["max_cost_per_message"] = max_cost_per_message
        data["paths"] = {
            "data_dir": str(tmp_path / "data"),
            "state_dir": str(tmp_path / "state"),
            "log_file": str(tmp_path / "lucyd.log"),
        }
        config = Config(data)
        # Without tools the pipeline runs single-shot, which records every
        # response; ``agentic`` runs the agentic loop, as every tool-using
        # agent does.
        caps = ModelCapabilities(
            supports_tools=agentic, max_context_tokens=max_context_tokens
        )
        provider = provider_cls(
            model="test-model",
            reply_text="done",
            capabilities=caps,
            provider_name="smoke-local",
        )
        session_mgr = SessionManager(pool)

        def _cost_context_for(
            _role: str, session_id: str, call_type: str
        ) -> CostContext:
            if not max_cost_per_message:
                return _unmetered_cost(_role, session_id, call_type)
            return CostContext(
                metering=MeteringDB(pool),
                session_id=session_id,
                model_name="test-model",
                cost_rates=[5.0, 25.0, 0.5],
                provider_name="smoke-local",
                call_type=call_type,
            )

        pipeline = MessagePipeline(
            config=config,
            get_provider=lambda _role: provider,
            cost_context_for=_cost_context_for,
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
        return _Harness(pipeline, session_mgr, caps, config.user_name, provider)

    return _make


async def _cached_session_ending_on_user_row(
    harness: _Harness,
    key: str,
    text: str,
) -> Session:
    """A live (cached) session whose last row is a user message nobody answered."""
    session = await harness.session_mgr.get_or_create(key, model="test-model")
    await session.add_user_message(text, sender="test")
    return session


async def _harness_for(branch: str, make_harness: Any, key: str) -> _Harness:
    if branch == _BUDGET:
        return make_harness(max_context_tokens=_TINY_CONTEXT)
    harness = make_harness()
    await _cached_session_ending_on_user_row(harness, key, "the unanswered message")
    return harness


async def _send(
    harness: _Harness,
    text: str,
    talker: str,
    sender: str,
    stream_queue: asyncio.Queue[dict[str, Any] | None] | None = None,
) -> tuple[bool, dict[str, Any]]:
    future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    completed = await harness.pipeline.process_message(
        text=text,
        sender=sender,
        talker=talker,  # type: ignore[arg-type]
        response_future=future,
        stream_queue=stream_queue,
    )
    assert future.done(), "a refused turn must still resolve the caller's future"
    return completed, future.result()


async def _db_rows(pool, session_id: str) -> list[tuple[int, str, str]]:
    rows = await pool.fetch(
        "SELECT ordinal, role, content->>'content' AS content FROM sessions.messages "
        "WHERE session_id = $1 ORDER BY ordinal",
        session_id,
    )
    return [(r["ordinal"], r["role"], r["content"]) for r in rows]


def _drain(queue: asyncio.Queue[dict[str, Any] | None]) -> list[dict[str, Any] | None]:
    items: list[dict[str, Any] | None] = []
    while not queue.empty():
        items.append(queue.get_nowait())
    return items


@pytest.mark.parametrize("branch", [_CONSECUTIVE, _BUDGET])
async def test_refusal_before_the_loop_gives_the_user_the_configured_error_message(
    make_harness,
    branch,
):
    harness = await _harness_for(branch, make_harness, "user:testuser")

    completed, result = await _send(harness, "hello", "user", "testuser")

    assert completed is False
    assert result["error"] == _REASONS[branch]
    assert result["reply"] == _ERROR_MESSAGE


@pytest.mark.parametrize("branch", [_CONSECUTIVE, _BUDGET])
async def test_refusal_before_the_loop_ends_the_stream_with_an_error_event(
    make_harness,
    branch,
):
    harness = await _harness_for(branch, make_harness, "operator:agentctl")
    stream_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    completed, result = await _send(
        harness, "hello", "operator", "agentctl", stream_queue
    )

    assert completed is False
    assert _drain(stream_queue) == [{"error": _REASONS[branch], "done": True}, None]
    # The operator reads the raw error; only a user turn gets a notice to deliver.
    assert "reply" not in result


async def test_session_refusals_name_the_session(make_harness):
    harness = make_harness(max_context_tokens=_TINY_CONTEXT)

    _completed, result = await _send(harness, "hello", "user", "testuser")

    session = harness.session_mgr.get_loaded("user:testuser")
    assert session is not None
    assert result["session_id"] == session.id


async def test_budget_refusal_after_compaction_rolls_back_the_turn_and_the_next_message_runs(
    make_harness,
    pool,
):
    harness = make_harness(max_context_tokens=_TINY_CONTEXT)
    session = await harness.session_mgr.get_or_create(
        harness.user_key, model="test-model"
    )
    for i in range(2):
        await session.add_user_message(f"earlier question {i}", sender="testuser")
        session.messages.append({"role": "agent", "text": f"earlier answer {i}"})
        await session.save_state()

    completed, _result = await _send(harness, "the refused message", "user", "testuser")

    assert completed is False
    # The budget pass really compacted: summary + marker lead the session.
    assert session.compaction_count >= 1
    assert session.messages[0].get("compaction") is True
    # The refused turn's user row is gone — in memory and in Postgres — and
    # the session ends on the compaction marker, a legal resting shape.
    assert all(
        "the refused message" not in m.get("content", "") for m in session.messages
    )
    assert session.messages[-1].get("compaction") is True
    rows = await _db_rows(pool, session.id)
    assert [r[0] for r in rows] == list(range(len(session.messages)))
    assert all("the refused message" not in (r[2] or "") for r in rows)
    assert session._persisted_count == len(session.messages)

    # Room again: the next message on the same cached session is processed.
    harness.caps.max_context_tokens = _ROOMY_CONTEXT
    completed, result = await _send(harness, "the next message", "user", "testuser")

    assert completed is True
    assert result["reply"] == "done"
    rows = await _db_rows(pool, session.id)
    assert [r[1] for r in rows[-2:]] == ["user", "agent"]
    assert "the next message" in rows[-2][2]


async def test_consecutive_role_refusal_leaves_the_unanswered_user_row_in_place(
    make_harness,
    pool,
):
    harness = make_harness()
    session = await _cached_session_ending_on_user_row(
        harness,
        harness.user_key,
        "the unanswered message",
    )

    completed, result = await _send(harness, "a second message", "user", "testuser")

    assert completed is False
    assert result["reply"] == _ERROR_MESSAGE
    assert result["session_id"] == session.id
    assert session.messages[-1] == {
        "role": "user",
        "content": "the unanswered message",
        "_created_at": session.messages[-1]["_created_at"],
    }
    assert [r[1:] for r in await _db_rows(pool, session.id)] == [
        ("user", "the unanswered message"),
    ]


async def test_budget_refusal_closes_the_ephemeral_session_it_created(
    make_harness, pool
):
    harness = make_harness(max_context_tokens=_TINY_CONTEXT)

    completed, result = await _send(harness, "a system event", "system", "automation")

    assert completed is False
    assert "reply" not in result
    assert await harness.session_mgr.has_session("system:automation") is False
    closed_at = await pool.fetchval(
        "SELECT closed_at FROM sessions.sessions WHERE id = $1",
        result["session_id"],
    )
    assert closed_at is not None
    assert await _db_rows(pool, result["session_id"]) == []


class _DecliningProvider(SmokeLocalProvider):
    """Every call ends the way a classifier decline does: partial text, refusal."""

    async def complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
        response = await super().complete(*args, **kwargs)
        response.text = "Here is how you"
        response.stop_reason = "refusal"
        return response


async def test_model_refusal_tells_the_user_it_declined_and_rolls_back_the_turn(
    make_harness,
    pool,
):
    harness = make_harness(provider_cls=_DecliningProvider)

    completed, result = await _send(harness, "the declined message", "user", "testuser")

    assert completed is False
    assert result["reply"].startswith("LUCYD [Info] - ")
    assert "declined" in result["reply"]
    assert "Here is how you" not in result["reply"]
    assert harness.pipeline.error_counts == {"ModelRefusal": 1}
    assert await _db_rows(pool, result["session_id"]) == []


class _EmptyFirstProvider(SmokeLocalProvider):
    """The first call ends with nothing in it — no text, no tool call, as an
    adaptive-thinking call that closed on its thinking does; every later call
    answers as the smoke provider does."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.calls = 0

    async def complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
        response = await super().complete(*args, **kwargs)
        self.calls += 1
        if self.calls == 1:
            response.text = ""
        return response


class _AlwaysEmptyProvider(SmokeLocalProvider):
    async def complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
        response = await super().complete(*args, **kwargs)
        response.text = ""
        return response


async def test_an_empty_first_response_fails_the_turn_and_the_next_message_runs(
    make_harness,
    pool,
):
    harness = make_harness(provider_cls=_EmptyFirstProvider, agentic=True)

    completed, result = await _send(
        harness, "the unanswered message", "user", "testuser"
    )

    assert completed is False
    assert result["reply"] == _ERROR_MESSAGE
    assert "answered with nothing" in result["error"]
    assert harness.pipeline.error_counts == {"EmptyReply": 1}
    session = harness.session_mgr.get_loaded(harness.user_key)
    assert session is not None
    assert session.messages == []
    assert await _db_rows(pool, session.id) == []

    completed, result = await _send(harness, "the next message", "user", "testuser")

    assert completed is True
    assert result["reply"] == "done"
    rows = await _db_rows(pool, session.id)
    assert [r[1] for r in rows] == ["user", "agent"]
    assert rows[0][2].endswith("the next message")


async def test_an_empty_first_response_ends_the_stream_with_an_error_event(
    make_harness,
):
    harness = make_harness(provider_cls=_EmptyFirstProvider, agentic=True)
    stream_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    completed, result = await _send(
        harness, "hello", "operator", "agentctl", stream_queue
    )

    assert completed is False
    assert "reply" not in result
    events = _drain(stream_queue)
    assert events[-1] is None
    assert events[-2] is not None and events[-2]["done"] is True
    assert "answered with nothing" in events[-2]["error"]


class _OverTheCapProvider(SmokeLocalProvider):
    """While ``over_the_cap``, each call costs far more than any cap a test
    sets (10M input tokens)."""

    over_the_cap = True

    async def complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
        response = await super().complete(*args, **kwargs)
        if self.over_the_cap:
            response.usage = Usage(input_tokens=10_000_000, output_tokens=1)
        return response


@pytest.mark.parametrize(
    ("capped_text", "delivered"),
    [
        ("", "[cost limit reached"),
        ("done", "done"),
    ],
)
async def test_a_cost_capped_first_call_delivers_and_the_next_message_runs(
    make_harness,
    pool,
    capped_text,
    delivered,
):
    harness = make_harness(
        provider_cls=_OverTheCapProvider, max_cost_per_message=0.01, agentic=True
    )
    harness.provider.reply_text = capped_text

    completed, result = await _send(harness, "the capped message", "user", "testuser")

    assert completed is True
    assert result["reply"].startswith(delivered)
    session = harness.session_mgr.get_loaded(harness.user_key)
    assert session is not None
    assert session.messages == []
    assert await _db_rows(pool, session.id) == []

    provider = harness.provider
    assert isinstance(provider, _OverTheCapProvider)
    provider.over_the_cap = False
    provider.reply_text = "done"
    completed, result = await _send(harness, "the next message", "user", "testuser")

    assert completed is True
    assert result["reply"] == "done"
    rows = await _db_rows(pool, session.id)
    assert [r[1] for r in rows] == ["user", "agent"]
    assert rows[0][2].endswith("the next message")


async def test_the_diary_turn_with_an_empty_response_still_drops_its_prompt_and_completes(
    make_harness,
    pool,
):
    harness = make_harness(provider_cls=_AlwaysEmptyProvider, agentic=True)
    session = await harness.session_mgr.get_or_create(
        harness.user_key, model="test-model"
    )
    await session.add_user_message("an earlier question", sender="testuser")
    session.messages.append({"role": "agent", "text": "an earlier answer"})
    await session.save_state()
    future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()

    completed = await harness.pipeline.process_message(
        text="write today's diary",
        sender="testuser",
        talker="user",
        response_future=future,
        force_compact=True,
        reply_to="silent",
        session_key=harness.user_key,
    )

    assert completed is True
    assert "error" not in future.result()
    assert harness.pipeline.error_counts == {}
    assert all(
        "write today's diary" not in str(m.get("content", "")) for m in session.messages
    )
