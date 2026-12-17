"""Interim messages: the agent speaks mid-turn through ``send_message``.

On a live user turn over the chat bridge the pipeline binds an
``_InterimSink`` to the turn. ``send_message`` delivers through it as the
call is made, ahead of the final reply, and the loop, the delivery layer
and the rollback account for what already went out.

Everything below the provider and the bridge is real: ``SessionManager`` on
the test database, ``ContextBuilder`` on a temporary workspace, the real
``send_message`` tool. The provider is scripted; ``bridge_client.send_to_user``
is the one boundary replaced, by a recorder.
"""

from __future__ import annotations

import asyncio
import logging
import time
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

import bridge_client
import maintain_state
import metrics
import pipeline as pipeline_module
from agentic import LoopConfig, run_agentic_loop
from bridge_client import BridgeDeliveryError, BridgeDeliveryTimeout
from config import Config, Pronouns
from context import ContextBuilder
from lucyd import PriorityMessageQueue
from pipeline import _ROLLED_BACK_ANCHOR, MessagePipeline, _InterimSink, _MessageState
from providers import CostContext, LLMResponse, ModelCapabilities, ToolCall, Usage
from session import Session, SessionManager
from tests.conftest import FakeExitFilter
from tools import (
    INTERIM_CAP,
    VOICE_NOTE_REPLACES,
    ToolRegistry,
    ToolSpec,
    interim_sink,
    set_dispatching_talker,
    set_interim_sink,
)
from tools.send_message import TOOLS as SEND_MESSAGE_TOOLS
from tools.send_message import configure as configure_send_message

# What the "work" tool takes: long enough to put clear water between an
# interim, which goes out as the tool batch starts, and the final reply.
_WORK_DELAY_S = 0.2
_USER = "testuser"
_USER_KEY = f"user:{_USER}"
_VOICE_INBOUND = "[voice message, saved: /tmp/lucyd-http/in.oga]: hey"


# ─── Scripted provider, recording bridge, tools ─────────────────


def _end_turn(text: str | None) -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=[],
        stop_reason="end_turn",
        usage=Usage(input_tokens=10, output_tokens=5),
    )


def _tool_use(
    *calls: tuple[str, str, dict[str, Any]],
    text: str | None = None,
    stop_reason: str = "tool_use",
) -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=[
            ToolCall(id=cid, name=name, arguments=args) for cid, name, args in calls
        ],
        stop_reason=stop_reason,
        usage=Usage(input_tokens=10, output_tokens=5),
    )


class _ScriptedProvider:
    """Scripted responses; records the tools each request offered and its messages."""

    provider_name = "test"
    model = "test-model"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.offered: list[list[str]] = []
        self.requests: list[list[dict[str, Any]]] = []

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(supports_tools=True, max_context_tokens=200_000)

    def format_tools(
        self, tools: list[dict[str, Any]], withheld: frozenset[str] = frozenset()
    ) -> list[dict[str, Any]]:
        # A wire that cannot remove a tool after a row: the offered ones only.
        return [t for t in tools if t["name"] not in withheld]

    def format_system(
        self, blocks: list[dict[str, str]], **_: object
    ) -> list[dict[str, str]]:
        return blocks

    def format_messages(self, messages: list[Any], **_: object) -> list[Any]:
        return messages

    async def complete(
        self,
        system: object,
        messages: list[Any],
        tools: list[dict[str, Any]],
        **_: object,
    ) -> LLMResponse:
        self.offered.append([t["name"] for t in tools])
        self.requests.append([dict(m) for m in messages])
        idx = min(len(self.requests) - 1, len(self._responses) - 1)
        return self._responses[idx]


class _Bridge:
    """``bridge_client.send_to_user`` as these tests see it: every call recorded,
    with an optional per-call delay, failure, or observer run at call time."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.delay_for: Callable[[int], float] | None = None
        self.failure: BaseException | None = None
        self.observe: Callable[[], None] | None = None

    async def __call__(
        self,
        text: str,
        attachments: list[dict[str, str]],
        primary: str,
        token: str,
        http_client: object,
    ) -> None:
        n = len(self.calls)
        self.calls.append(
            {
                "text": text,
                "attachments": attachments,
                "primary": primary,
                "at": time.time(),
            }
        )
        if self.observe is not None:
            self.observe()
        if self.delay_for is not None:
            await asyncio.sleep(self.delay_for(n))
        if self.failure is not None:
            raise self.failure

    def texts(self) -> list[str]:
        return [c["text"] for c in self.calls]


@pytest.fixture
def bridge(monkeypatch: pytest.MonkeyPatch) -> _Bridge:
    recorder = _Bridge()
    monkeypatch.setattr(bridge_client, "send_to_user", recorder)
    return recorder


class _Tools:
    """The real ``send_message`` beside a slow ``work`` tool, a ``tts`` that
    writes an mp3 and remembers its script, and a ``file`` that writes a PDF."""

    def __init__(self, tmp_path: Path) -> None:
        self.registry = ToolRegistry()
        self.spoken: list[str] = []
        self.worked: list[str] = []
        for spec in SEND_MESSAGE_TOOLS:
            self.registry.register(spec, source="test")

        async def work(text: str = "") -> str:
            await asyncio.sleep(_WORK_DELAY_S)
            self.worked.append(text)
            return f"worked: {text}"

        def tts(text: str = "", reading: bool = False) -> dict[str, object]:
            path = tmp_path / f"lucyd-tts-{len(self.spoken)}.mp3"
            path.write_bytes(b"id3")
            self.spoken.append(text)
            return {"text": "Voice file written", "attachments": [str(path)]}

        def file(name: str = "") -> dict[str, object]:
            path = tmp_path / name
            path.write_bytes(b"%PDF")
            return {"text": f"written {path}", "attachments": [str(path)]}

        schema = {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "name": {"type": "string"},
                "reading": {"type": "boolean"},
            },
        }
        for name, fn in (("work", work), ("tts", tts), ("file", file)):
            self.registry.register(
                ToolSpec(name=name, description=name, input_schema=schema, function=fn),
                source="test",
            )


# ─── A pipeline on the test database ─────────────────────────────


class _Harness:
    def __init__(
        self,
        pipeline: MessagePipeline,
        session_mgr: SessionManager,
        provider: _ScriptedProvider,
        tools: _Tools,
    ) -> None:
        self.pipeline = pipeline
        self.session_mgr = session_mgr
        self.provider = provider
        self.tools = tools

    async def turn(
        self,
        text: str,
        *,
        talker: str = "user",
        sender: str = _USER,
        channel: str = "telegram",
        reply_to: str = "",
    ) -> tuple[bool, dict[str, Any], asyncio.Future[dict[str, Any]]]:
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        completed = await self.pipeline.process_message(
            text=text,
            sender=sender,
            talker=talker,  # type: ignore[arg-type]
            response_future=future,
            channel=channel,
            reply_to=reply_to,
        )
        return completed, future.result() if future.done() else {}, future

    def tool_results(self, request: int) -> dict[str, str]:
        """``tool_name → content`` of the results the *request*-th provider call carried."""
        return {
            r["tool_name"]: r["content"]
            for m in self.provider.requests[request]
            if m.get("role") == "tool_result"
            for r in m["results"]
        }


@pytest.fixture
def make_harness(
    pool: Any,
    tmp_path: Path,
    tmp_workspace: Path,
    minimal_toml_data: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., _Harness]:
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)

    def _make(
        responses: list[LLMResponse],
        *,
        outbound_client: bool = True,
        exit_socket: str = "",
    ) -> _Harness:
        data = minimal_toml_data
        data["agent"]["workspace"] = str(tmp_workspace)
        data["bridges"] = {"primary": "telegram", "exit_socket": exit_socket}
        data["tools"]["filesystem"]["allowed_paths"] = [str(tmp_path)]
        data["paths"] = {
            "data_dir": str(tmp_path / "data"),
            "state_dir": str(tmp_path / "state"),
            "log_file": str(tmp_path / "lucyd.log"),
        }
        config = Config(data)
        provider = _ScriptedProvider(responses)
        session_mgr = SessionManager(pool)
        tools = _Tools(tmp_path)
        client = MagicMock(spec=httpx.AsyncClient)
        pipeline = MessagePipeline(
            config=config,
            get_provider=lambda _role: provider,  # type: ignore[arg-type,return-value]
            cost_context_for=lambda _r, _s, _c: CostContext.none(),
            session_mgr=session_mgr,
            context_builder=ContextBuilder(
                workspace=tmp_workspace,
                stable_files=config.context_stable,
                semi_stable_files=config.context_semi_stable,
                self_writes=maintain_state.self_writes_path(config.data_dir),
            ),
            tool_registry=tools.registry,
            skill_loader=None,
            pool=pool,
            memory_interface=None,
            preprocessors=[],
            queue=PriorityMessageQueue(),
            outbound_http_client=client if outbound_client else None,
        )
        configure_send_message(
            bridges_primary="telegram",
            http_auth_token="t",
            user_session_key=_USER_KEY,
            allowed_paths=[str(tmp_path)],
            http_client=client,
            session_mgr=session_mgr,
            pipeline_lock_factory=pipeline.get_session_lock,
        )
        return _Harness(pipeline, session_mgr, provider, tools)

    return _make


# ─── A sink on a stub pipeline ───────────────────────────────────


def _no_cost(_role: str, _session_id: str, _call_type: str) -> CostContext:
    """The stub's cost resolver: these turns are not metered."""
    return CostContext.none()


def _sink_stub(
    tools: _Tools,
    *,
    inbound_voice: bool = False,
    session_mgr: SessionManager | None = None,
) -> tuple[MessagePipeline, _MessageState]:
    """A ``MessagePipeline`` carrying only what ``_InterimSink`` and the
    rollback read, and a live user turn's state for it."""
    pipeline = object.__new__(MessagePipeline)
    pipeline._config = types.SimpleNamespace(  # type: ignore[assignment]
        bridges_primary="telegram",
        http_auth_token="t",
        user_display_name="Nicolas",
        error_message="fallback",
        silent_tokens=["NO_REPLY"],
        silent_token="NO_REPLY",
        user_pronouns=Pronouns("he", "him", "his"),
        bridges_exit_socket="",
    )
    pipeline._outbound_http_client = MagicMock(spec=httpx.AsyncClient)
    pipeline._tool_registry = tools.registry
    pipeline._error_counts = {}
    pipeline._session_locks = {}
    if session_mgr is not None:
        pipeline._session_mgr = session_mgr
    ctx = _MessageState(
        text="hey",
        sender=_USER,
        talker="user",
        trace_id="interim-test",
        channel="telegram",
        session_key=_USER_KEY,
        inbound_voice=inbound_voice,
    )
    ctx.user_row_at = time.time()
    return pipeline, ctx


def _observations(work: str) -> tuple[int, float]:
    count, total = 0, 0.0
    for family in metrics.TIME_TO_FIRST_MESSAGE.collect():
        for sample in family.samples:
            if sample.labels.get("work") != work:
                continue
            if sample.name.endswith("_count"):
                count = int(sample.value)
            elif sample.name.endswith("_sum"):
                total = float(sample.value)
    return count, total


# ─── Delivery ahead of the final reply ───────────────────────────


async def test_an_interim_reaches_the_bridge_before_the_final_reply_resolves(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The bridge call happens while the loop runs; the future is resolved after it."""
    harness = make_harness(
        [
            _tool_use(
                ("tc-1", "send_message", {"text": "on it"}),
                ("tc-2", "work", {"text": "dig"}),
            ),
            _end_turn("done: here is what I found"),
        ]
    )
    future_done_at_delivery: list[bool] = []
    future_holder: list[asyncio.Future[dict[str, Any]]] = []
    bridge.observe = lambda: future_done_at_delivery.append(future_holder[0].done())

    async def _turn() -> tuple[bool, dict[str, Any]]:
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        future_holder.append(future)
        completed = await harness.pipeline.process_message(
            text="hey",
            sender=_USER,
            talker="user",
            response_future=future,
            channel="telegram",
        )
        return completed, future.result()

    with caplog.at_level(logging.INFO, logger="lucyd"):
        completed, result = await _turn()

    assert completed is True
    assert bridge.texts() == ["on it"]
    assert future_done_at_delivery == [False]
    assert result["reply"] == "done: here is what I found"
    assert "send_message" in harness.provider.offered[0]
    assert harness.tool_results(1)["send_message"] == (
        "Delivered to testuser (text 5 chars). "
        "Your turn continues. If this message carried your whole answer, end the turn by "
        "replying with the single token NO_REPLY and nothing else. Any other final text "
        "reaches them as a second message, so write one only for what this message did not "
        "say."
    )
    assert "Interim 1/3 delivered +" in caplog.text
    # The tool call is a row of the turn; no separate outbound row is mirrored.
    session = harness.session_mgr.get_loaded(_USER_KEY)
    assert session is not None
    assert [m["role"] for m in session.messages] == [
        "user",
        "agent",
        "tool_result",
        "agent",
    ]
    assert not any("source_metadata" in m for m in session.messages)


async def test_parallel_interims_go_out_in_call_order_and_the_fourth_is_refused(
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """The slot is taken before the first await, so the cap cannot be raced;
    the send lock hands out FIFO, so a slow first call still goes out first."""
    pipeline, ctx = _sink_stub(_Tools(tmp_path))
    sink = _InterimSink(pipeline, ctx)
    bridge.delay_for = lambda n: (
        0.03 * (INTERIM_CAP - n)
    )  # the earlier the call, the slower

    results = await asyncio.gather(
        *(sink.deliver(str(i), []) for i in range(1, INTERIM_CAP + 2))
    )

    assert bridge.texts() == [str(i) for i in range(1, INTERIM_CAP + 1)]
    assert all(r.startswith("Delivered to Nicolas") for r in results[:INTERIM_CAP])
    assert results[INTERIM_CAP] == (
        f"Error: not sent — {INTERIM_CAP} send_message calls is the most a turn gets, "
        "and this turn's are used. Put the rest in your final reply."
    )
    assert len(bridge.calls) == INTERIM_CAP


async def test_failed_deliveries_spend_their_slots_and_the_refusal_claims_no_delivery(
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """The cap bounds what a turn may attempt, not what arrived, so a bridge
    that keeps failing cannot be retried into a loop — and the refusal that
    ends the turn's calls says they are used, never that messages went out."""
    pipeline, ctx = _sink_stub(_Tools(tmp_path))
    sink = _InterimSink(pipeline, ctx)
    bridge.failure = BridgeDeliveryError("telegram refused it")

    failed = [await sink.deliver(str(i), []) for i in range(1, INTERIM_CAP + 1)]
    refused = await sink.deliver("one more", [])

    assert failed == ["Error: not delivered: telegram refused it"] * INTERIM_CAP
    assert len(bridge.calls) == INTERIM_CAP
    assert sink.delivered == []
    assert refused == (
        f"Error: not sent — {INTERIM_CAP} send_message calls is the most a turn gets, "
        "and this turn's are used. Put the rest in your final reply."
    )


# ─── Who gets a sink ─────────────────────────────────────────────


@pytest.mark.parametrize(
    ("label", "talker", "sender", "channel", "reply_to"),
    [
        ("diary", "user", _USER, "telegram", "silent"),
        ("maintenance", "system", "maintenance", "", "silent"),
        ("operator", "operator", "agentctl", "", ""),
        ("email", "user", _USER, "email", ""),
    ],
)
async def test_turns_nobody_is_reading_live_get_no_sink_and_no_send_message(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    label: str,
    talker: str,
    sender: str,
    channel: str,
    reply_to: str,
) -> None:
    """The diary (a silent user turn), the maintenance pass, an operator turn
    and an email turn: the tool is not offered, and a call anyway is refused
    by the loop and reaches no bridge."""
    harness = make_harness(
        [
            _tool_use(("tc-1", "send_message", {"text": "ping"})),
            _end_turn("done"),
        ]
    )

    completed, _result, _ = await harness.turn(
        "hey", talker=talker, sender=sender, channel=channel, reply_to=reply_to
    )

    assert completed is True, label
    assert "send_message" not in harness.provider.offered[0], label
    assert (
        harness.tool_results(1)["send_message"]
        == "Error: send_message is not available here"
    )
    assert bridge.calls == [], label


async def test_a_turn_without_an_outbound_client_gets_no_sink(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
) -> None:
    harness = make_harness([_end_turn("done")], outbound_client=False)

    await harness.turn("hey")

    assert "send_message" not in harness.provider.offered[0]


async def test_the_sub_agent_sees_no_sink_and_its_send_message_is_refused(
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """``sessions_spawn`` resets the sink for its nested loop, in its own task's
    context, so the parent turn's sink is untouched; ``send_message`` in the
    sub-agent then refuses even when the deny list does not name it."""
    import tools.agents as mod

    seen: list[object] = []
    tools = _Tools(tmp_path)
    tools.registry.register(
        ToolSpec(
            name="probe",
            description="records the sink",
            input_schema={"type": "object"},
            function=lambda: (seen.append(interim_sink()), "probed")[1],
        ),
        source="test",
    )
    configure_send_message(
        bridges_primary="telegram",
        http_auth_token="t",
        user_session_key=_USER_KEY,
        allowed_paths=[str(tmp_path)],
        http_client=MagicMock(spec=httpx.AsyncClient),
        session_mgr=MagicMock(),
        pipeline_lock_factory=lambda key: MagicMock(),
    )
    provider = _ScriptedProvider(
        [
            _tool_use(
                ("tc-1", "probe", {}),
                ("tc-2", "send_message", {"text": "hello from the helper"}),
            ),
            _end_turn("helper done"),
        ]
    )
    parent_sink = _ParentSink()
    original = (
        mod._config,
        mod._provider,
        mod._get_provider,
        mod._tool_registry,
        mod._cost_context_for,
        mod._subagent_deny,
        mod._default_max_turns,
        mod._default_timeout,
    )
    mod._config = _SpawnConfig()  # type: ignore[assignment]
    mod._provider = provider  # type: ignore[assignment]
    mod._get_provider = None
    mod._tool_registry = tools.registry
    mod._cost_context_for = None
    mod._subagent_deny = set()
    mod._default_max_turns = 10
    mod._default_timeout = 600.0
    set_dispatching_talker("user")
    set_interim_sink(parent_sink)
    try:
        # A tool call runs as its own task, with its own context copy.
        result = await asyncio.create_task(
            mod.tool_sessions_spawn(
                prompt="look something up", tools=["probe", "send_message"]
            )
        )
    finally:
        set_interim_sink(None)
        set_dispatching_talker("")
        (
            mod._config,
            mod._provider,
            mod._get_provider,
            mod._tool_registry,
            mod._cost_context_for,
            mod._subagent_deny,
            mod._default_max_turns,
            mod._default_timeout,
        ) = original

    assert result == "helper done"
    assert seen == [None]
    results = {
        r["tool_name"]: r["content"]
        for m in provider.requests[1]
        if m.get("role") == "tool_result"
        for r in m["results"]
    }
    assert results["probe"] == "probed"
    assert results["send_message"].startswith("Error:")
    assert parent_sink.deliveries == []
    assert bridge.calls == []


class _ParentSink:
    """The parent turn's sink as the sub-agent test needs it: a recorder."""

    def __init__(self) -> None:
        self.deliveries: list[tuple[str, list[str]]] = []

    async def deliver(self, text: str, paths: list[str]) -> str:
        self.deliveries.append((text, paths))
        return "Delivered"


class _SpawnConfig:
    """Minimal config surface tools.agents reads at spawn time."""

    subagent_max_turns = 50
    subagent_timeout = 600.0
    api_retries = 2
    api_retry_base_delay = 2.0
    loop_guard_repeat_limit = 3
    user_tz = None


async def test_the_parent_turn_keeps_its_sink_after_a_sub_agent_ran() -> None:
    """The reset happens in the sub-agent's own context copy."""
    parent_sink = _ParentSink()
    set_interim_sink(parent_sink)
    try:
        await asyncio.create_task(_reset_in_a_task())
        assert interim_sink() is parent_sink
    finally:
        set_interim_sink(None)


async def _reset_in_a_task() -> None:
    set_interim_sink(None)
    assert interim_sink() is None


# ─── The loop ────────────────────────────────────────────────────


def _loop_tools(delivered: list[str], audio: Path) -> ToolRegistry:
    reg = ToolRegistry()

    def tts(text: str = "") -> dict[str, object]:
        return {"text": "Voice file written", "attachments": [str(audio)]}

    def send_message(text: str = "", attachments: list[str] | None = None) -> str:
        delivered.extend(attachments or [])
        return "Delivered"

    def echo(text: str = "") -> str:
        return f"echo:{text}"

    schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}, "attachments": {"type": "array"}},
    }
    for name, fn in (("tts", tts), ("send_message", send_message), ("echo", echo)):
        reg.register(
            ToolSpec(name=name, description=name, input_schema=schema, function=fn),
            source="test",
        )
    return reg


async def test_a_delivered_path_is_gone_before_final_nudge_reads_the_reply(
    tmp_path: Path,
) -> None:
    """A final re-ask never sees a voice note that already went out."""
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"id3")
    delivered: list[str] = []
    reg = _loop_tools(delivered, audio)
    provider = _ScriptedProvider(
        [
            _tool_use(("tc-1", "tts", {"text": "on it"})),
            _tool_use(
                ("tc-2", "send_message", {"text": "", "attachments": [str(audio)]})
            ),
            _end_turn("done"),
        ]
    )
    nudge_saw: list[list[str]] = []

    def final_nudge(response: LLMResponse) -> str | None:
        nudge_saw.append(list(response.attachments))
        return None

    resp = await run_agentic_loop(
        provider=provider,
        system=[],
        messages=[{"role": "user", "content": "hey"}],  # type: ignore[arg-type]
        tools=reg.get_schemas(),
        tool_executor=reg,
        config=LoopConfig(max_turns=5),
        delivered_paths=lambda: list(delivered),
        final_nudge=final_nudge,
    )

    assert delivered == [str(audio)]
    assert nudge_saw == [[]]
    assert resp.attachments == []


async def test_text_beside_a_send_message_call_is_kept_out_of_fallback_text(
    tmp_path: Path,
) -> None:
    """ "on it" written beside send_message("on it") must not go out a second
    time when the final turn has no text."""
    reg = _loop_tools([], tmp_path / "a.mp3")
    provider = _ScriptedProvider(
        [
            _tool_use(("tc-1", "send_message", {"text": "on it"}), text="on it"),
            _end_turn(None),
        ]
    )

    resp = await run_agentic_loop(
        provider=provider,
        system=[],
        messages=[{"role": "user", "content": "hey"}],  # type: ignore[arg-type]
        tools=reg.get_schemas(),
        tool_executor=reg,
        config=LoopConfig(max_turns=5),
    )

    assert resp.text is None
    assert resp.fallback_text is None


async def test_the_bare_silent_rescue_still_keeps_text_beside_another_tool(
    tmp_path: Path,
) -> None:
    """A real result written beside a later tool call and closed with NO_REPLY
    stays on ``fallback_text`` for ``_deliver_reply``, so the result is not lost."""
    reg = _loop_tools([], tmp_path / "a.mp3")
    provider = _ScriptedProvider(
        [
            _tool_use(("tc-1", "echo", {"text": "x"}), text="the real answer"),
            _end_turn("NO_REPLY"),
        ]
    )

    resp = await run_agentic_loop(
        provider=provider,
        system=[],
        messages=[{"role": "user", "content": "hey"}],  # type: ignore[arg-type]
        tools=reg.get_schemas(),
        tool_executor=reg,
        config=LoopConfig(max_turns=5),
    )

    assert resp.text == "NO_REPLY"
    assert resp.fallback_text == "the real answer"


async def test_an_earlier_reply_survives_a_turn_whose_text_sat_beside_send_message(
    tmp_path: Path,
) -> None:
    """The excluded text beside a send_message call must not cost the earlier
    entry; that call runs although its response is labelled end_turn."""
    reg = _loop_tools([], tmp_path / "a.mp3")
    provider = _ScriptedProvider(
        [
            _tool_use(("tc-1", "echo", {"text": "x"}), text="earlier reply"),
            _tool_use(
                ("tc-2", "send_message", {"text": "on it"}),
                text="on it",
                stop_reason="end_turn",
            ),
            _end_turn("done"),
        ]
    )

    resp = await run_agentic_loop(
        provider=provider,
        system=[],
        messages=[{"role": "user", "content": "hey"}],  # type: ignore[arg-type]
        tools=reg.get_schemas(),
        tool_executor=reg,
        config=LoopConfig(max_turns=5),
    )

    assert resp.text == "done"
    assert resp.fallback_text == "earlier reply"


# ─── The final reply ─────────────────────────────────────────────


async def test_an_exact_repeat_of_an_interim_goes_out_silent_with_its_attachments(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
) -> None:
    harness = make_harness(
        [
            _tool_use(
                ("tc-1", "send_message", {"text": "On it, give me a sec"}),
                ("tc-2", "file", {"name": "report.pdf"}),
            ),
            _end_turn("on it,   give me a SEC"),
        ]
    )

    _completed, result, _ = await harness.turn("hey")

    assert bridge.texts() == ["On it, give me a sec"]
    assert result["silent"] is True
    assert result["reply"] == ""
    assert [Path(a).name for a in result["attachments"]] == ["report.pdf"]


async def test_a_repeat_is_dropped_before_the_backstop_would_speak_it(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
) -> None:
    harness = make_harness(
        [
            _tool_use(
                ("tc-1", "send_message", {"text": "on it"}),
                ("tc-2", "work", {"text": "dig"}),
            ),
            _end_turn("On it"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == ["on it"]  # the interim, once; the repeat never
    assert result["silent"] is True
    assert result["attachments"] == []


async def test_a_voice_turns_interim_is_spoken(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
) -> None:
    """Voice in → voice out per message: the tts registry call happens and the
    audio joins the interim's attachments; the final reply no longer carries it."""
    harness = make_harness(
        [
            _tool_use(
                ("tc-1", "send_message", {"text": "on it"}),
                ("tc-2", "work", {"text": "dig"}),
            ),
            _end_turn("all done, the answer is 42"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken[0] == "on it"
    assert bridge.calls[0]["text"] == ""
    assert [a["filename"] for a in bridge.calls[0]["attachments"]] == [
        "lucyd-tts-0.mp3"
    ]
    assert harness.tool_results(1)["send_message"].startswith(
        "Delivered to testuser (text 0 chars, 1 voice note)."
    )
    assert result["reply"] == ""  # the final reply is spoken by the backstop, as always
    assert [Path(a).name for a in result["attachments"]] == ["lucyd-tts-1.mp3"]


async def test_a_voice_note_handed_mid_turn_closes_the_turn_like_a_final_reply_attachment(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """``tts`` → ``send_message`` with the note → a bare ``NO_REPLY``: the note
    the model handed out mid-turn is the reply, the same as a note on the final
    reply, so the text written beside the ``tts`` call is not rescued and the
    backstop speaks nothing more."""
    note = tmp_path / "lucyd-tts-0.mp3"
    harness = make_harness(
        [
            _tool_use(
                ("tc-1", "tts", {"text": "the answer is 42"}), text="let me voice this"
            ),
            _tool_use(
                ("tc-2", "send_message", {"text": "", "attachments": [str(note)]})
            ),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert [a["filename"] for a in bridge.calls[0]["attachments"]] == [note.name]
    assert harness.tools.spoken == ["the answer is 42"]
    assert result["silent"] is True
    assert result["reply"] == ""
    assert result["attachments"] == []


async def test_a_spoken_text_interim_does_not_count_as_the_models_attachment(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
) -> None:
    """A result written beside a later tool call and closed with a bare
    ``NO_REPLY`` is still rescued after a text interim the backstop spoke: that
    audio was never the model's, so it does not stand in for the reply and the
    result is not lost."""
    harness = make_harness(
        [
            _tool_use(("tc-1", "send_message", {"text": "on it"})),
            _tool_use(("tc-2", "work", {"text": "dig"}), text="the answer is 42"),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == ["on it", "the answer is 42"]
    assert "silent" not in result
    assert [Path(a).name for a in result["attachments"]] == ["lucyd-tts-1.mp3"]


# ─── Text beside the agent's own voice note stays text ───────────


async def test_a_text_interim_after_the_agents_held_voice_note_goes_out_as_text_behind_the_note(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """A voice turn, the agent's answer voiced in one batch, then a
    ``send_message`` with text to read (a path to double-check). The agent's note
    already answers voice with voice, so the text goes out as text, after the
    note it belongs under, and nothing more is spoken."""
    note = tmp_path / "lucyd-tts-0.mp3"
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": "found it, the path is below"})),
            _tool_use(("tc-2", "send_message", {"text": "/var/data/report-2026.pdf"})),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == ["found it, the path is below"]
    assert [
        (c["text"], [a["filename"] for a in c["attachments"]]) for c in bridge.calls
    ] == [("", [note.name]), ("/var/data/report-2026.pdf", [])]
    assert harness.tool_results(2)["send_message"].startswith(
        "Delivered to testuser (text 25 chars). The 1 file your earlier tool calls made "
        "went out just before it."
    )
    assert result["silent"] is True
    assert result["attachments"] == []


async def test_a_text_interim_beside_a_voice_call_of_the_same_batch_stays_text(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """``tts`` and ``send_message`` in one batch, the note saying the specifics
    follow in text. The text is not spoken; the agent's note goes out with the
    reply."""
    note = tmp_path / "lucyd-tts-0.mp3"
    harness = make_harness(
        [
            _tool_use(
                (
                    "tc-1",
                    "tts",
                    {"text": "short version: yes. the specifics are in text"},
                ),
                ("tc-2", "send_message", {"text": "1,042 words, 3 sections"}),
            ),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == ["short version: yes. the specifics are in text"]
    assert [(c["text"], c["attachments"]) for c in bridge.calls] == [
        ("1,042 words, 3 sections", [])
    ]
    assert [Path(a).name for a in result["attachments"]] == [note.name]


async def test_a_text_interim_after_a_voice_note_already_delivered_is_still_spoken(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """A note an earlier message already took out is not on its way: the
    answer after a voiced acknowledgment is spoken, voice in, voice out."""
    ack = tmp_path / "lucyd-tts-0.mp3"
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": "gimme a sec"})),
            _tool_use(
                ("tc-2", "send_message", {"text": "", "attachments": [str(ack)]})
            ),
            _tool_use(("tc-3", "send_message", {"text": "the answer is 42"})),
            _end_turn("NO_REPLY"),
        ]
    )

    await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == ["gimme a sec", "the answer is 42"]
    assert [a["filename"] for a in bridge.calls[1]["attachments"]] == [
        "lucyd-tts-1.mp3"
    ]


# ─── Production order of the turn's attachments ──────────────────


async def test_an_earlier_tts_is_delivered_before_a_later_send_message(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """An acknowledgment voiced beside a sub-agent, the
    answer voiced later and handed to ``send_message``, then ``NO_REPLY``. The
    acknowledgment was waiting for the final reply, so the answer overtook it.
    It goes out on its own, uncaptioned, ahead of the message that would have
    overtaken it, and the final reply does not carry it again."""
    ack, answer = tmp_path / "lucyd-tts-0.mp3", tmp_path / "lucyd-tts-1.mp3"
    harness = make_harness(
        [
            _tool_use(
                ("tc-1", "tts", {"text": "gimme a sec"}),
                ("tc-2", "work", {"text": "check"}),
            ),
            _tool_use(("tc-3", "tts", {"text": "the number holds"})),
            _tool_use(
                (
                    "tc-4",
                    "send_message",
                    {"text": "the figures", "attachments": [str(answer)]},
                )
            ),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn("hey")

    assert [
        (c["text"], [a["filename"] for a in c["attachments"]]) for c in bridge.calls
    ] == [("", [ack.name]), ("the figures", [answer.name])]
    assert result["silent"] is True
    assert result["attachments"] == []
    assert harness.tool_results(3)["send_message"] == (
        "Delivered to testuser (text 11 chars, 1 voice note). The 1 file your earlier tool "
        "calls made went out just before it. "
        "Your turn continues. If this message carried your whole answer, end the turn by "
        "replying with the single token NO_REPLY and nothing else. Any other final text "
        "reaches them as a second message, so write one only for what this message did not "
        "say."
    )


async def test_a_held_note_made_after_every_file_a_message_attaches_stays_for_the_final_reply(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """A read-aloud: the first parts handed to one message, the last part,
    made after all of them, left for the final reply. Sent ahead of the
    message, the last part would arrive first. A message stands where its
    newest attachment was made, so a held file made after every one of its
    attachments stays for the final reply."""
    first, second, third = (tmp_path / f"lucyd-tts-{n}.mp3" for n in range(3))
    harness = make_harness(
        [
            _tool_use(
                ("tc-1", "tts", {"text": "part one"}),
                ("tc-2", "tts", {"text": "part two"}),
                ("tc-3", "tts", {"text": "part three"}),
            ),
            _tool_use(
                (
                    "tc-4",
                    "send_message",
                    {"text": "", "attachments": [str(first), str(second)]},
                )
            ),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn("read it to me")

    assert [[a["filename"] for a in c["attachments"]] for c in bridge.calls] == [
        [first.name, second.name]
    ]
    assert [Path(a).name for a in result["attachments"]] == [third.name]


async def test_held_notes_made_before_a_messages_newest_attachment_go_ahead_of_it(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    first, second, third = (tmp_path / f"lucyd-tts-{n}.mp3" for n in range(3))
    harness = make_harness(
        [
            _tool_use(
                ("tc-1", "tts", {"text": "part one"}),
                ("tc-2", "tts", {"text": "part two"}),
                ("tc-3", "tts", {"text": "part three"}),
            ),
            _tool_use(
                ("tc-4", "send_message", {"text": "", "attachments": [str(third)]})
            ),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn("read it to me")

    assert [[a["filename"] for a in c["attachments"]] for c in bridge.calls] == [
        [first.name, second.name],
        [third.name],
    ]
    assert result["attachments"] == []


async def test_an_earlier_attachment_the_bridge_refused_stays_on_the_final_reply(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """Sending the earlier file ahead fails: the message still goes out, the
    file is not counted as handed out, and the final reply carries it — late,
    but never lost."""
    ack = tmp_path / "lucyd-tts-0.mp3"
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": "gimme a sec"})),
            _tool_use(("tc-2", "send_message", {"text": "the figures"})),
            _end_turn("done"),
        ]
    )
    bridge.failure = BridgeDeliveryError("telegram 502")

    def _only_the_first_call_fails() -> None:
        if len(bridge.calls) > 1:
            bridge.failure = None

    bridge.observe = _only_the_first_call_fails

    _completed, result, _ = await harness.turn("hey")

    assert bridge.texts() == ["", "the figures"]
    assert harness.tool_results(2)["send_message"].startswith(
        "Delivered to testuser (text 11 chars). Your turn"
    )
    assert [Path(a).name for a in result["attachments"]] == [ack.name]


# ─── The same words voiced once per turn ─────────────────────────

_VERDICT = (
    "honestly? that's basically fine, don't stress about it. four seventy seven "
    "against a five hundred floor is like a four percent gap, that's noise."
)


async def test_words_voiced_again_in_a_later_batch_render_once_and_go_out_once(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """The verdict voiced, then the same script voiced again beside a memory
    write, then handed to ``send_message`` with the scrollback list — two
    identical notes would go out a second apart. The repeat renders nothing and names the file that is already
    on the reply, so one note goes out, under the list."""
    note = tmp_path / "lucyd-tts-0.mp3"
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": _VERDICT})),
            _tool_use(
                ("tc-2", "work", {"text": "remember 477"}),
                ("tc-3", "tts", {"text": _VERDICT}),
            ),
            _tool_use(
                (
                    "tc-4",
                    "send_message",
                    {"text": "quick math", "attachments": [str(note)]},
                )
            ),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == [_VERDICT]
    assert [
        (c["text"], [a["filename"] for a in c["attachments"]]) for c in bridge.calls
    ] == [("quick math", [note.name])]
    assert harness.tool_results(2)["tts"] == (
        f"Not rendered again: this turn already rendered these exact words to {note}, "
        "and that voice note goes out with your final reply."
    )
    assert result["silent"] is True
    assert result["attachments"] == []


async def test_words_voiced_again_after_send_message_sent_them_say_the_note_already_went_out(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """``tts`` → ``send_message`` with the note → the same ``tts`` again: the
    note is not rendered or sent a second time, and the result says it already
    went out — the final reply carries nothing."""
    note = tmp_path / "lucyd-tts-0.mp3"
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": _VERDICT})),
            _tool_use(
                ("tc-2", "send_message", {"text": "", "attachments": [str(note)]})
            ),
            _tool_use(("tc-3", "tts", {"text": _VERDICT})),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == [_VERDICT]
    assert [[a["filename"] for a in c["attachments"]] for c in bridge.calls] == [
        [note.name]
    ]
    assert harness.tool_results(3)["tts"] == (
        f"Not rendered again: this turn already rendered these exact words to {note}, "
        "and your send_message already sent that voice note."
    )
    assert result["attachments"] == []


async def test_a_repeat_differing_only_in_tags_case_and_spacing_is_the_same_words(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """Audio tags are direction, not words; case and spacing are not words
    either. Different words still render."""
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": "[sighs] Okay…  that one stung."})),
            _tool_use(("tc-2", "tts", {"text": "okay… that one\nstung."})),
            _tool_use(("tc-3", "tts", {"text": "okay, next one."})),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == ["[sighs] Okay…  that one stung.", "okay, next one."]
    assert harness.tool_results(2)["tts"].startswith("Not rendered again:")
    assert [Path(a).name for a in result["attachments"]] == [
        "lucyd-tts-0.mp3",
        "lucyd-tts-1.mp3",
    ]


_FIRST_TAKE = (
    "okay so the plan for tomorrow: we start at nine, you take the first call, "
    "and back when you ran the shop alone you did it the same way, remember?"
)
_SECOND_TAKE = (
    "okay so the plan for tomorrow: we start at nine, you take the first call, "
    "and I keep the notes while you talk, same as last week."
)
_OTHER_NOTE = "and one more thing, the parcel came, it's on the shelf by the door."


async def test_a_note_rerecorded_in_a_later_batch_replaces_the_one_the_turn_holds(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """The agent renders a note, catches a line in it as wrong and renders it again
    with the line replaced: the turn still holds the first file, unsent. The
    later note is the only one on the reply, the first file is gone, and the
    result says it replaced the earlier one."""
    first = tmp_path / "lucyd-tts-0.mp3"
    second = tmp_path / "lucyd-tts-1.mp3"
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": _FIRST_TAKE})),
            _tool_use(("tc-2", "tts", {"text": _SECOND_TAKE})),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == [_FIRST_TAKE, _SECOND_TAKE]
    assert result["attachments"] == [str(second)]
    assert not first.exists()
    assert harness.tool_results(2)["tts"] == (
        f"Voice file written {VOICE_NOTE_REPLACES} {first} of this turn: that "
        "file is removed and only this one goes out."
    )
    assert bridge.calls == []


async def test_two_different_notes_of_one_turn_both_go_out_in_order(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": _FIRST_TAKE})),
            _tool_use(("tc-2", "tts", {"text": _OTHER_NOTE})),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert [Path(a).name for a in result["attachments"]] == [
        "lucyd-tts-0.mp3",
        "lucyd-tts-1.mp3",
    ]
    assert harness.tool_results(2)["tts"] == "Voice file written"


async def test_a_near_copy_in_the_same_batch_replaces_the_earlier_one(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """The rule reads the notes of the turn in render order, a batch's own
    earlier note included: of two near-copies in one response both render and
    only the later rides on the reply."""
    first = tmp_path / "lucyd-tts-0.mp3"
    second = tmp_path / "lucyd-tts-1.mp3"
    harness = make_harness(
        [
            _tool_use(
                ("tc-1", "tts", {"text": _FIRST_TAKE}),
                ("tc-2", "tts", {"text": _SECOND_TAKE}),
            ),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == [_FIRST_TAKE, _SECOND_TAKE]
    assert result["attachments"] == [str(second)]
    assert not first.exists()
    assert harness.tool_results(1)["tts"] == (
        f"Voice file written {VOICE_NOTE_REPLACES} {first} of this turn: that "
        "file is removed and only this one goes out."
    )


async def test_words_rendered_twice_in_one_batch_are_not_rendered_a_third_time(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """Two identical calls in one batch both render and the later replaces the
    earlier; the same words in a later batch are answered with the file the
    reply holds, not rendered and billed a third time."""
    second = tmp_path / "lucyd-tts-1.mp3"
    harness = make_harness(
        [
            _tool_use(
                ("tc-1", "tts", {"text": _VERDICT}),
                ("tc-2", "tts", {"text": _VERDICT}),
            ),
            _tool_use(("tc-3", "tts", {"text": _VERDICT})),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == [_VERDICT, _VERDICT]
    assert harness.tool_results(2)["tts"] == (
        f"Not rendered again: this turn already rendered these exact words to {second}, "
        "and that voice note goes out with your final reply."
    )
    assert result["attachments"] == [str(second)]


async def test_a_rerecord_after_send_message_sent_the_first_goes_out_and_names_it_sent(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """A note a send_message already delivered is out and stays out: the
    re-record goes out with the final reply and its result says so."""
    first = tmp_path / "lucyd-tts-0.mp3"
    second = tmp_path / "lucyd-tts-1.mp3"
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": _FIRST_TAKE})),
            _tool_use(
                ("tc-2", "send_message", {"text": "", "attachments": [str(first)]})
            ),
            _tool_use(("tc-3", "tts", {"text": _SECOND_TAKE})),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert [[a["filename"] for a in c["attachments"]] for c in bridge.calls] == [
        [first.name]
    ]
    assert result["attachments"] == [str(second)]
    assert first.exists()
    assert harness.tool_results(3)["tts"] == (
        f"Voice file written The earlier voice note {first} of this turn, which "
        "these words mostly repeat, already went out through your send_message: "
        "both reach the user."
    )


async def test_a_reading_is_never_replaced_and_never_replaces(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": _FIRST_TAKE, "reading": True})),
            _tool_use(("tc-2", "tts", {"text": _SECOND_TAKE})),
            _tool_use(
                (
                    "tc-3",
                    "tts",
                    {"text": _SECOND_TAKE.replace("last", "this"), "reading": True},
                )
            ),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert [Path(a).name for a in result["attachments"]] == [
        "lucyd-tts-0.mp3",
        "lucyd-tts-1.mp3",
        "lucyd-tts-2.mp3",
    ]
    assert harness.tool_results(2)["tts"] == "Voice file written"
    assert harness.tool_results(3)["tts"] == "Voice file written"


async def test_a_loop_not_told_what_went_out_renders_every_voice_call(
    tmp_path: Path,
) -> None:
    """Without ``delivered_paths`` (an agent turn, a sub-agent) the loop cannot
    say whether an earlier note already went out, so a repeated script renders."""
    tools = _Tools(tmp_path)
    provider = _ScriptedProvider(
        [
            _tool_use(("tc-1", "tts", {"text": _VERDICT})),
            _tool_use(("tc-2", "tts", {"text": _VERDICT})),
            _end_turn("done"),
        ]
    )

    resp = await run_agentic_loop(
        provider=provider,
        system=[],
        messages=[{"role": "user", "content": "hey"}],  # type: ignore[arg-type]
        tools=tools.registry.get_schemas(),
        tool_executor=tools.registry,
        config=LoopConfig(max_turns=5),
    )

    assert tools.spoken == [_VERDICT, _VERDICT]
    assert [Path(a).name for a in resp.attachments] == [
        "lucyd-tts-0.mp3",
        "lucyd-tts-1.mp3",
    ]


# ─── The rollback ────────────────────────────────────────────────


async def test_rollback_mirrors_delivered_interims_onto_the_rolled_back_session(
    pool: Any,
    tmp_path: Path,
    bridge: _Bridge,
) -> None:
    """After ``_roll_back_turn`` each delivered interim is appended to the
    session the turn ran in — the cached object — without re-acquiring the
    session lock the message loop already holds."""
    session_mgr = SessionManager(pool)
    session = await session_mgr.get_or_create(_USER_KEY, model="test-model")
    await session.add_user_message("first", sender=_USER)
    session.messages.append({"role": "agent", "text": "hi"})
    await session.save_state()
    await session.add_user_message("do the thing", sender=_USER)
    msg_count_before = len(session.messages)
    session.messages.append({"role": "agent", "text": "partial"})
    session.messages.append({"role": "tool_result", "results": []})

    tools = _Tools(tmp_path)
    pipeline, ctx = _sink_stub(tools, session_mgr=session_mgr)
    ctx.session = session
    ctx.user_msg_idx = msg_count_before - 1
    ctx.session_preexisted = True
    ctx.msg_count_before = msg_count_before
    ctx.sink = _InterimSink(pipeline, ctx)
    voice = (await tools.registry.execute("tts", {"text": "here is the summary"}))[
        "attachments"
    ][0]
    configure_send_message(allowed_paths=[str(tmp_path)])
    assert (await ctx.sink.deliver("on it", [])).startswith("Delivered")
    assert (await ctx.sink.deliver("", [voice])).startswith("Delivered")
    resolved: dict[str, Any] = {}

    async with pipeline.get_session_lock(_USER_KEY):
        await asyncio.wait_for(
            pipeline._handle_agentic_error(ctx, RuntimeError("boom"), resolved.update),
            timeout=2.0,
        )

    assert resolved["reply"] == "fallback"
    assert session_mgr.get_loaded(_USER_KEY) is session
    assert [m["role"] for m in session.messages] == ["user", "agent", "agent", "agent"]
    mirrored = session.messages[2:]
    assert [m["text"] for m in mirrored] == ["on it", "[voice]: here is the summary"]
    assert [m["source_metadata"]["from"] for m in mirrored] == [
        "interim_send_message"
    ] * 2
    assert mirrored[1]["attachments"][0]["path"] == voice
    rows = await pool.fetch(
        "SELECT ordinal, role, content->>'text' AS text FROM sessions.messages "
        "WHERE session_id = $1 ORDER BY ordinal",
        session.id,
    )
    assert [(r["ordinal"], r["role"], r["text"]) for r in rows] == [
        (0, "user", None),
        (1, "agent", "hi"),
        (2, "agent", "on it"),
        (3, "agent", "[voice]: here is the summary"),
    ]


async def test_rollback_on_a_first_message_anchors_the_mirror_without_claiming_a_scheduled_task(
    pool: Any,
    tmp_path: Path,
    bridge: _Bridge,
) -> None:
    """The rollback of a session's first turn leaves it empty; the mirror's
    anchor row then says what happened — a failed turn, a message sent
    mid-turn — not the proactive path's scheduled task. The next user
    message lands behind it."""
    session_mgr = SessionManager(pool)
    session = await session_mgr.get_or_create(_USER_KEY, model="test-model")
    await session.add_user_message("the very first message", sender=_USER)
    msg_count_before = len(session.messages)
    session.messages.append({"role": "agent", "text": "partial"})

    tools = _Tools(tmp_path)
    pipeline, ctx = _sink_stub(tools, session_mgr=session_mgr)
    ctx.session = session
    ctx.user_msg_idx = msg_count_before - 1
    ctx.msg_count_before = msg_count_before
    ctx.sink = _InterimSink(pipeline, ctx)
    assert (await ctx.sink.deliver("on it", [])).startswith("Delivered")

    await pipeline._handle_agentic_error(ctx, RuntimeError("boom"), lambda _r: None)

    anchor, mirrored = session.messages
    assert anchor["role"] == "user" and anchor.get("synthetic") is True
    assert anchor["content"] == _ROLLED_BACK_ANCHOR
    assert "scheduled task" not in anchor["content"]
    assert mirrored["role"] == "agent" and mirrored["text"] == "on it"
    await session.add_user_message("the next message", sender=_USER)
    rows = await pool.fetch(
        "SELECT ordinal, role, COALESCE(content->>'content', content->>'text') AS text "
        "FROM sessions.messages WHERE session_id = $1 ORDER BY ordinal",
        session.id,
    )
    assert [(r["ordinal"], r["role"], r["text"]) for r in rows] == [
        (0, "user", _ROLLED_BACK_ANCHOR),
        (1, "agent", "on it"),
        (2, "user", "the next message"),
    ]


async def test_a_repeat_wearing_audio_tags_is_still_a_repeat(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
) -> None:
    """Tags are voice direction, not words: a final "[sighs] on it" after an
    interim "on it" is the same message, and is not spoken a second time."""
    harness = make_harness(
        [
            _tool_use(
                ("tc-1", "send_message", {"text": "on it"}),
                ("tc-2", "work", {"text": "dig"}),
            ),
            _end_turn("[sighs] On it"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == ["on it"]
    assert result["silent"] is True


async def test_is_repeat_strips_audio_tags_on_both_sides(
    bridge: _Bridge, tmp_path: Path
) -> None:
    pipeline, ctx = _sink_stub(_Tools(tmp_path))
    sink = _InterimSink(pipeline, ctx)
    await sink.deliver("[laughs softly] on it", [])

    assert sink.is_repeat("on it")
    assert sink.is_repeat("[sighs]  ON IT")
    assert not sink.is_repeat("on it, one sec")


# ─── The bridge's answer ─────────────────────────────────────────


async def test_a_bridge_timeout_reads_unconfirmed_and_a_failure_reads_not_delivered(
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    pipeline, ctx = _sink_stub(_Tools(tmp_path))
    sink = _InterimSink(pipeline, ctx)

    bridge.failure = BridgeDeliveryTimeout("telegram delivery unconfirmed: ReadTimeout")
    unconfirmed = await sink.deliver("on it", [])
    bridge.failure = BridgeDeliveryError("telegram delivery failed: 503")
    failed = await sink.deliver("on it", [])

    assert unconfirmed == "Unconfirmed: it may still arrive. Don't resend it."
    assert failed == "Error: not delivered: telegram delivery failed: 503"
    assert sink.delivered == []
    assert sink.first_delivered_at == 0.0


async def test_the_result_counts_the_files_and_names_the_silent_close(
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """A text turn that handed the user the file mid-turn must not close on a
    second, empty message ("Already sent, anything else you need from it?"),
    which a result saying a final reply goes out after it invites. It says what
    was sent and that the turn may end silent."""
    pipeline, ctx = _sink_stub(_Tools(tmp_path))
    sink = _InterimSink(pipeline, ctx)
    deck = tmp_path / "report.pdf"
    deck.write_bytes(b"%PDF")
    configure_send_message(allowed_paths=[str(tmp_path)])

    result = await sink.deliver("the pdf's done", [str(deck)])

    assert result == (
        "Delivered to Nicolas (text 14 chars, 1 file). Your turn continues. If this message "
        "carried your whole answer, end the turn by replying with the single token NO_REPLY "
        "and nothing else. Any other final text reaches him as a second message, so write "
        "one only for what this message did not say."
    )


async def test_a_timed_out_attachment_is_not_sent_again_with_the_final_reply(
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """The bridge answers only after its channel accepted the upload, so a
    timeout means "still uploading", not "lost": the path leaves the final
    reply's attachments (the loop's ``delivered_paths``), and the result tells
    the agent not to resend it either."""
    pipeline, ctx = _sink_stub(_Tools(tmp_path))
    sink = _InterimSink(pipeline, ctx)
    voice = tmp_path / "lucyd-tts-slow.mp3"
    voice.write_bytes(b"id3")
    configure_send_message(allowed_paths=[str(tmp_path)])
    bridge.failure = BridgeDeliveryTimeout("telegram delivery unconfirmed: ReadTimeout")

    await sink.deliver("", [str(voice)])

    assert sink.delivered_paths() == [str(voice)]


async def test_a_spoken_interims_backstop_audio_is_not_a_delivered_path(
    bridge: _Bridge,
    tmp_path: Path,
) -> None:
    """The audio the backstop renders for a text interim on a voice turn goes
    out (``_Interim.refs``) but is the framework's rendering of the text, never
    an attachment the model produced, so it can never be in the final reply's
    attachments: ``delivered_paths`` lists only what the model passed — here
    nothing."""
    pipeline, ctx = _sink_stub(_Tools(tmp_path), inbound_voice=True)
    sink = _InterimSink(pipeline, ctx)

    await sink.deliver("on it", [])

    assert [r["filename"] for r in sink.delivered[0].refs] == ["lucyd-tts-0.mp3"]
    assert sink.delivered_paths() == []


# ─── The ContextVar ──────────────────────────────────────────────


@pytest.mark.parametrize("raises", [False, True])
async def test_the_sink_contextvar_is_cleared_after_the_turn_even_when_the_loop_raised(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    raises: bool,
) -> None:
    pipeline, ctx = _sink_stub(_Tools(tmp_path))
    pipeline._config = types.SimpleNamespace(  # type: ignore[assignment]
        max_turns=5,
        agent_timeout=60.0,
        api_retries=0,
        api_retry_base_delay=0.0,
        max_cost_per_message=0.0,
        loop_guard_repeat_limit=0,
        bridges_exit_socket="",
        agent_strategy="agentic",
    )
    pipeline._cost_context_for = _no_cost
    ctx.session = Session("s1", MagicMock(), model="m", contact=_USER_KEY)
    ctx.fmt_system = "system"
    ctx.sink = _InterimSink(pipeline, ctx)
    seen: list[object] = []
    kwargs_seen: list[dict[str, Any]] = []

    async def fake_loop(**kwargs: Any) -> LLMResponse:
        seen.append(interim_sink())
        kwargs_seen.append(kwargs)
        if raises:
            raise RuntimeError("boom")
        return _end_turn("done")

    monkeypatch.setattr(pipeline_module, "run_agentic_loop", fake_loop)

    if raises:
        with pytest.raises(RuntimeError):
            await pipeline._run_agentic(
                ctx, MagicMock(), lambda _r: None, lambda _r: None
            )
    else:
        await pipeline._run_agentic(ctx, MagicMock(), lambda _r: None, lambda _r: None)

    assert seen == [ctx.sink]
    assert kwargs_seen[0]["delivered_paths"] == ctx.sink.delivered_paths
    assert interim_sink() is None


# ─── The metric ──────────────────────────────────────────────────


@pytest.mark.skipif(not metrics.ENABLED, reason="prometheus_client not installed")
async def test_time_to_first_message_is_observed_with_the_work_label(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
) -> None:
    """Start is the user row; end is the first delivery on a turn that sent
    one, else the final reply's resolve; ``work`` follows the tools called."""
    yes_before, yes_sum_before = _observations("yes")
    no_before, no_sum_before = _observations("no")

    worked = make_harness(
        [
            _tool_use(
                ("tc-1", "send_message", {"text": "on it"}),
                ("tc-2", "work", {"text": "dig"}),
            ),
            _end_turn("done"),
        ]
    )
    started = time.time()
    await worked.turn("hey")
    yes_count, yes_sum = _observations("yes")
    assert yes_count == yes_before + 1
    interim_elapsed = yes_sum - yes_sum_before
    assert (
        0.0 <= interim_elapsed <= bridge.calls[0]["at"] - started
    )  # the interim ended the clock

    quiet = make_harness([_end_turn("just a reply")])
    started = time.time()
    await quiet.turn("hey")
    finished = time.time()
    no_count, no_sum = _observations("no")
    assert no_count == no_before + 1
    assert 0.0 <= no_sum - no_sum_before <= finished - started

    # A voice turn that only called tts and send_message did no work.
    voiced = make_harness(
        [
            _tool_use(("tc-1", "send_message", {"text": "on it"})),
            _end_turn("all done"),
        ]
    )
    await voiced.turn(_VOICE_INBOUND)
    assert _observations("no")[0] == no_before + 2
    assert _observations("yes")[0] == yes_before + 1


# ─── A voice script the exit filter keeps off the channel ────────
# ``[bridges] exit_socket`` names a host-side filter every text passes in the
# bridge (tests/test_telegram_exit.py); a voice note is opaque to it, so the
# pipeline asks it before a script is rendered (``_guard_voice`` for the
# model's tts calls, ``_voice_backstop`` for the text it speaks itself).

_NAMING = "[warmly] Frau Huber wrote back, she is in"
_NAMING_WORDS = "Frau Huber wrote back, she is in"


def _asked(fake: FakeExitFilter) -> list[tuple[str, str]]:
    return [(r["via"], r["mode"]) for r in fake.requests]


async def test_a_voice_script_naming_a_third_party_goes_out_as_text_and_is_never_rendered(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    exit_server: FakeExitFilter,
) -> None:
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": _NAMING})),
            _end_turn("NO_REPLY"),
        ],
        exit_socket=exit_server.path,
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == []  # never rendered, never billed
    assert bridge.texts() == [_NAMING_WORDS]  # as text, through the bridge's own exit
    assert bridge.calls[0]["attachments"] == []
    said = harness.tool_results(1)["tts"]
    assert said.startswith("Not spoken: this script carries third-party data")
    assert "It went to testuser as text instead" in said
    assert f"Delivered to testuser (text {len(_NAMING_WORDS)} chars)." in said
    # the guard asked; the text it hands the sink stays text beside the batch's
    # voice call, so no backstop renders it and nothing asks a second time
    assert _asked(exit_server) == [("voice", "scan")]
    assert result["reply"] == ""
    assert result["attachments"] == []


async def test_a_voice_script_without_third_party_data_is_rendered_as_before(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    exit_server: FakeExitFilter,
) -> None:
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": "see you at seven"})),
            _end_turn("NO_REPLY"),
        ],
        exit_socket=exit_server.path,
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == ["see you at seven"]
    assert [Path(a).name for a in result["attachments"]] == ["lucyd-tts-0.mp3"]
    assert _asked(exit_server) == [("voice", "scan")]
    assert bridge.calls == []


async def test_without_an_exit_socket_no_filter_is_asked_and_the_voice_renders(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    exit_server: FakeExitFilter,
) -> None:
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": _NAMING})),
            _end_turn("NO_REPLY"),
        ]
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == [_NAMING]
    assert [Path(a).name for a in result["attachments"]] == ["lucyd-tts-0.mp3"]
    assert exit_server.requests == []


async def test_a_dead_exit_renders_no_voice_and_the_backstop_leaves_the_text_to_the_bridge(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    exit_server: FakeExitFilter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": _NAMING})),
            _end_turn(_NAMING_WORDS),
        ],
        exit_socket=exit_server.path + ".gone",
    )

    with caplog.at_level(logging.ERROR, logger="lucyd"):
        _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == []
    assert bridge.calls == []
    assert harness.tool_results(1)["tts"].startswith(
        "Error: Not rendered: the privacy filter that checks every message before it leaves "
        "did not answer"
    )
    # the final text is not spoken either: it goes to the bridge, whose exit holds it back
    assert result["reply"] == _NAMING_WORDS
    assert result["attachments"] == []
    assert (
        sum("exit filter did not answer" in r.getMessage() for r in caplog.records) == 2
    )


async def test_the_backstop_sends_a_text_naming_a_third_party_unspoken(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    exit_server: FakeExitFilter,
) -> None:
    harness = make_harness(
        [_end_turn("Frau Huber called, all fine")], exit_socket=exit_server.path
    )

    _completed, result, _ = await harness.turn(_VOICE_INBOUND)

    assert harness.tools.spoken == []
    assert result["reply"] == "Frau Huber called, all fine"
    assert result["attachments"] == []
    assert _asked(exit_server) == [("voice", "scan")]


async def test_on_an_agent_turn_a_script_naming_a_third_party_is_refused_with_the_next_step(
    make_harness: Callable[..., _Harness],
    bridge: _Bridge,
    exit_server: FakeExitFilter,
) -> None:
    harness = make_harness(
        [
            _tool_use(("tc-1", "tts", {"text": _NAMING})),
            _end_turn(""),
        ],
        exit_socket=exit_server.path,
    )

    await harness.turn(
        "[Scheduled task] tell the user the news", talker="agent", sender="self"
    )

    assert harness.tools.spoken == []
    assert bridge.calls == []
    assert harness.tool_results(1)["tts"].startswith(
        "Error: Not rendered: this script carries third-party data"
    )
    assert "Say it as text instead" in harness.tool_results(1)["tts"]
