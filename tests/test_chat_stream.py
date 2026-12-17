"""``POST /api/v1/chat/stream`` sends a turn's status lines, then its reply, and ends exactly once.

No provider streams its output (a provider can refuse streaming at start, and
a streamed response would be stored without its thinking blocks). The operator's chat page (agentctl) reads this
endpoint's ``status`` and ``text`` events: a ``status`` line before each
step's tools run, the delivered reply as one ``text`` event after the loop,
and one terminal ``done`` event carrying the last call's stop reason. A
failure inside the loop ends it with the error event instead, and that event
is the only terminal one.

The API runs on its production route table (``HTTPApi.start()``) and a driver
stands in for the daemon's message loop; everything below the HTTP boundary is
real — ``SessionManager`` on the test database, ``ContextBuilder`` on a
temporary workspace, the tool registry and the agentic loop. Only the provider
is a stub, because the shape under test is the provider's delta sequence.

That real stack is also what proves what a turn publishes about itself: the
last tests drive ``process_message`` directly and assert that a dispatched tool
sees the talker of its turn, and that a preprocessor — which runs before the
agentic loop — already sees the turn's session id.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from aiohttp import ClientSession

import maintain_state
from api import HTTPApi
from config import Config
from context import ContextBuilder
from lucyd import PriorityMessageQueue
from messages import Message
from pipeline import MessagePipeline
from plugins import PreprocessorSpec
from providers import (
    CacheScope,
    CostContext,
    LLMResponse,
    ModelCapabilities,
    SystemPrompt,
    ToolCall,
    Usage,
)
from session import SessionManager
from tests.test_shutdown_drain import _WAIT_S, _api, _serving
from tools import ToolRegistry, ToolSpec, dispatching_session, dispatching_talker


def _unmetered_cost(_role: str, _session_id: str, _call_type: str) -> CostContext:
    """The daemon's ``cost_context_for`` stand-in: this harness meters nothing."""
    return CostContext.none()


_TOKEN = "drain-test-token"  # the token tests.test_shutdown_drain._api installs
_AUTH = {"Authorization": f"Bearer {_TOKEN}"}
_PREAMBLE = "Let me look that up."
_FINAL = "FINAL ANSWER"
_TOOL = "echo"
_BOOM = "provider exploded"


class _TwoTurnProvider:
    """Answers in two calls: a tool call with a preamble, then the final text."""

    def __init__(
        self,
        *,
        fail_on_turn: int = 0,
        final_text: str = _FINAL,
    ) -> None:
        self.model = "two-turn"
        self._final_text = final_text
        self.provider_name = "test"
        self.turns = 0
        self._fail_on_turn = fail_on_turn
        self._capabilities = ModelCapabilities(
            supports_tools=True,
            max_context_tokens=200_000,
        )

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def format_tools(
        self, tools: list[dict[str, Any]], withheld: frozenset[str] = frozenset()
    ) -> list[dict[str, Any]]:
        return tools

    def format_system(
        self, blocks: list[dict[str, str]], *, cache_scope: CacheScope = "loop"
    ) -> SystemPrompt:
        return "\n\n".join(b.get("text", "") for b in blocks)

    def format_messages(
        self,
        messages: list[Message],
        *,
        cache_scope: CacheScope = "loop",
        trailer: str = "",
    ) -> list[dict[str, Any]]:
        return cast(list[dict[str, Any]], messages)

    def _next_turn(self) -> LLMResponse:
        self.turns += 1
        if self.turns == self._fail_on_turn:
            raise RuntimeError(_BOOM)
        if self.turns == 1:
            return LLMResponse(
                text=_PREAMBLE,
                tool_calls=[
                    ToolCall(id="call-1", name=_TOOL, arguments={"text": "ping"})
                ],
                stop_reason="tool_use",
                usage=Usage(input_tokens=11, output_tokens=5),
            )
        return LLMResponse(
            text=self._final_text,
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(input_tokens=22, output_tokens=7),
        )

    async def complete(
        self,
        system: SystemPrompt,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        return self._next_turn()


class _OffersAStream(_TwoTurnProvider):
    """A provider that still declares streaming and has a ``stream()``: nothing may call it."""

    def __init__(self) -> None:
        super().__init__()
        self._capabilities = cast(
            ModelCapabilities,
            SimpleNamespace(
                supports_tools=True,
                supports_vision=False,
                supports_streaming=True,
                max_context_tokens=200_000,
            ),
        )

    async def stream(self, *_args: Any, **_kwargs: Any) -> AsyncIterator[Any]:
        raise AssertionError("the loop asked the provider to stream")
        yield  # an async generator, as a provider's stream() was


def _echo_tools() -> ToolRegistry:
    async def _echo(text: str) -> str:
        return f"echo: {text}"

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name=_TOOL,
            description="Echo the input back.",
            input_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            function=_echo,
        ),
        source="test",
    )
    return registry


@pytest.fixture
def make_pipeline(pool, tmp_path, tmp_workspace, minimal_toml_data, monkeypatch):
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)

    def _make(
        provider: _TwoTurnProvider, preprocessors: list[PreprocessorSpec] | None = None
    ) -> MessagePipeline:
        data = minimal_toml_data
        data["agent"]["workspace"] = str(tmp_workspace)
        data["paths"] = {
            "data_dir": str(tmp_path / "data"),
            "state_dir": str(tmp_path / "state"),
            "log_file": str(tmp_path / "lucyd.log"),
        }
        config = Config(data)
        return MessagePipeline(
            config=config,
            get_provider=lambda _role: provider,  # type: ignore[arg-type,return-value]
            cost_context_for=_unmetered_cost,
            session_mgr=SessionManager(pool),
            context_builder=ContextBuilder(
                workspace=tmp_workspace,
                stable_files=config.context_stable,
                semi_stable_files=config.context_semi_stable,
                self_writes=maintain_state.self_writes_path(config.data_dir),
            ),
            tool_registry=_echo_tools(),
            skill_loader=None,
            pool=pool,
            memory_interface=None,
            preprocessors=preprocessors or [],
            queue=PriorityMessageQueue(),
        )

    return _make


@contextlib.asynccontextmanager
async def _driving(api: HTTPApi, pipeline: MessagePipeline) -> AsyncIterator[None]:
    """Stand in for the daemon's message loop: dequeue, run the real pipeline."""

    async def _drive() -> None:
        while True:
            item = await api.queue.get()
            await pipeline.process_message(
                text=item.get("text", ""),
                sender=item["sender"],
                talker=item["talker"],
                response_future=item.get("response_future"),
                stream_queue=item.get("stream_queue"),
            )

    task = asyncio.create_task(_drive())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


def _parse_frame(frame: str) -> tuple[str, dict[str, Any]]:
    """One SSE frame → (event name, payload), as agentctl's UI parses it."""
    name = "message"
    data_lines: list[str] = []
    for line in frame.split("\n"):
        if line.startswith("event:"):
            name = line[len("event:") :].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:") :].lstrip())
    return name, json.loads("\n".join(data_lines))


async def _stream_chat(url: str, message: str) -> list[tuple[str, dict[str, Any]]]:
    """POST /chat/stream and read the SSE response to its end."""
    events: list[tuple[str, dict[str, Any]]] = []
    async with ClientSession() as http:
        async with http.post(
            f"{url}/api/v1/chat/stream", headers=_AUTH, json={"message": message}
        ) as resp:
            assert resp.status == 200
            buffer = ""
            async for chunk in resp.content.iter_any():
                buffer += chunk.decode()
                while "\n\n" in buffer:
                    frame, buffer = buffer.split("\n\n", 1)
                    events.append(_parse_frame(frame))
    return events


async def _run(
    api: HTTPApi, pipeline: MessagePipeline, message: str
) -> list[tuple[str, dict[str, Any]]]:
    async with _serving(api) as url, _driving(api, pipeline):
        return await asyncio.wait_for(_stream_chat(url, message), timeout=_WAIT_S)


def _texts(events: list[tuple[str, dict[str, Any]]]) -> list[str]:
    return [data["text"] for _name, data in events if data.get("text")]


def _terminal(
    events: list[tuple[str, dict[str, Any]]],
) -> list[tuple[str, dict[str, Any]]]:
    return [(name, data) for name, data in events if data.get("done")]


async def test_the_stream_carries_the_status_line_then_the_reply_once(
    make_pipeline,
    tmp_path: Path,
) -> None:
    provider = _TwoTurnProvider()
    pipeline = make_pipeline(provider)
    api = _api(PriorityMessageQueue(), tmp_path)

    events = await _run(api, pipeline, "what is it?")

    assert provider.turns == 2, "the loop must run both calls"
    # The status line before the tool runs, the reply once after the loop
    # (the preamble beside the tool call is no reply), and one terminal event
    # carrying the last call's stop reason.
    assert events == [
        ("message", {"status": f"Running tools: {_TOOL}..."}),
        ("message", {"text": _FINAL}),
        ("message", {"done": True, "stop_reason": "end_turn", "reply": _FINAL}),
    ]


async def test_a_provider_offering_a_stream_is_called_whole(
    make_pipeline,
    tmp_path: Path,
) -> None:
    """A model section or provider that still declares streaming changes nothing."""
    provider = _OffersAStream()
    pipeline = make_pipeline(provider)
    api = _api(PriorityMessageQueue(), tmp_path)

    events = await _run(api, pipeline, "what is it?")

    assert provider.turns == 2
    assert events == [
        ("message", {"status": f"Running tools: {_TOOL}..."}),
        ("message", {"text": _FINAL}),
        ("message", {"done": True, "stop_reason": "end_turn", "reply": _FINAL}),
    ]


async def test_the_reply_event_is_the_text_as_delivered(
    make_pipeline,
    tmp_path: Path,
) -> None:
    """A post-loop rewrite — here the audio-tag strip — is in the one text event and in ``done``."""
    provider = _TwoTurnProvider(final_text=f"[laughs] {_FINAL}")
    pipeline = make_pipeline(provider)
    api = _api(PriorityMessageQueue(), tmp_path)

    events = await _run(api, pipeline, "what is it?")

    assert _texts(events) == [_FINAL]
    assert _terminal(events) == [
        ("message", {"done": True, "stop_reason": "end_turn", "reply": _FINAL}),
    ]


async def test_a_failure_in_a_later_turn_ends_the_stream_with_one_error_event(
    make_pipeline,
    tmp_path: Path,
) -> None:
    provider = _TwoTurnProvider(fail_on_turn=2)
    pipeline = make_pipeline(provider)
    api = _api(PriorityMessageQueue(), tmp_path)

    events = await _run(api, pipeline, "what is it?")

    assert _texts(events) == []
    # The error event is the only terminal one, and carries both keys the
    # handler routes on: ``error`` (SSE error channel) and ``done``.
    assert _terminal(events) == [("error", {"error": _BOOM, "done": True})]
    assert events[-1][0] == "error"


class _TalkerProbe:
    """Records the turn envelope a tool dispatched by a real turn observes."""

    def __init__(self) -> None:
        self.talkers: list[str] = []

    def registry(self) -> ToolRegistry:
        """``_echo_tools`` with the echo replaced by the observation."""

        async def _observe(text: str) -> str:
            self.talkers.append(dispatching_talker())
            return f"echo: {text}"

        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                name=_TOOL,
                description="Echo the input back.",
                input_schema={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
                function=_observe,
            ),
            source="test",
        )
        return registry


@pytest.mark.parametrize(
    ("talker", "sender"),
    [
        ("user", "testuser"),
        ("system", "maintenance"),
        ("agent", "self"),
    ],
)
async def test_the_turns_talker_reaches_the_tools_it_dispatches(
    make_pipeline,
    talker: str,
    sender: str,
) -> None:
    """A tool reads the talker of the turn running it, published by the pipeline.

    The tts plugins branch their result on it: a user turn's reply carries the
    audio out, every other talker's reply is silent and only ``send_message``
    delivers it. Asserted through a real turn because a plugin test that sets
    the ContextVar itself passes whatever the pipeline actually publishes.
    """
    probe = _TalkerProbe()
    pipeline = make_pipeline(_TwoTurnProvider())
    pipeline._tool_registry = probe.registry()

    future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    await pipeline.process_message(
        text="what is it?",
        sender=sender,
        talker=talker,  # type: ignore[arg-type]
        response_future=future,
    )

    assert probe.talkers == [talker]


class _SessionProbe:
    """Records the session a preprocessor dispatched by a real turn observes."""

    def __init__(self) -> None:
        self.sessions: list[str] = []

    def spec(self) -> PreprocessorSpec:
        """A preprocessor that claims every attachment and notes its session."""

        async def _observe(
            text: str,
            attachments: list[Any],
            _config: Any,
        ) -> tuple[str, list[Any]]:
            self.sessions.append(dispatching_session())
            return f"{text}\n[voice message, saved: /tmp/a.oga]: hello", []

        return PreprocessorSpec(
            name="probe",
            fn=_observe,
            critical=True,
            fallback_text="[probe unavailable]",
        )


def _voice_attachment() -> SimpleNamespace:
    """The shape a channel bridge hands the pipeline for a voice note."""
    return SimpleNamespace(
        content_type="audio/ogg",
        local_path="/tmp/a.oga",
        filename="a.oga",
        is_voice=True,
    )


async def _voice_turn(
    pipeline: MessagePipeline,
    text: str,
    *,
    sender: str = "testuser",
    talker: str = "user",
) -> None:
    future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    await pipeline.process_message(
        text=text,
        sender=sender,
        talker=talker,  # type: ignore[arg-type]
        attachments=[_voice_attachment()],
        response_future=future,
    )


async def test_a_preprocessor_reads_the_session_of_the_turn_it_runs_in(
    make_pipeline,
) -> None:
    """A preprocessor bills its own API call, so it must know whose turn it is.

    Transcription is a paid request made before the agentic loop exists, and
    its ``metering.costs`` row is the user's voice-note spend. Both turns are
    asserted — the one that opens the session and the one that resumes it —
    because the id has to be the turn's own either way.
    """
    probe = _SessionProbe()
    pipeline = make_pipeline(_TwoTurnProvider(), preprocessors=[probe.spec()])

    await _voice_turn(pipeline, "what is it?")
    opened = pipeline.current_session
    assert opened is not None
    await _voice_turn(pipeline, "and now?")

    assert probe.sessions == [opened.id, opened.id]
    assert opened.id != ""


async def test_a_turn_does_not_inherit_the_previous_turns_session(
    make_pipeline,
) -> None:
    """Every turn publishes its own session before anything can read one.

    The daemon awaits each turn in the message loop's own context, so a value
    left by the turn before is still there — the guarantee is that each turn
    overwrites it before its preprocessors run, not that the context is clean.
    """
    probe = _SessionProbe()
    pipeline = make_pipeline(_TwoTurnProvider(), preprocessors=[probe.spec()])

    await _voice_turn(pipeline, "what is it?")
    first = pipeline.current_session
    assert first is not None
    await _voice_turn(
        pipeline, "a word from the operator", sender="agentctl", talker="operator"
    )
    second = pipeline.current_session
    assert second is not None

    assert second.id != first.id
    assert probe.sessions == [first.id, second.id]


async def test_the_turns_session_does_not_escape_the_turn(make_pipeline) -> None:
    """What the turn publishes stays in the turn's context.

    ``/api/v1/tool/invoke`` dispatches a tool from an HTTP handler, a task
    whose context copy never saw the turn's set — so a tool invoked there
    bills to the session its capability names, never to whatever ran last. A task around the
    turn is that boundary.
    """
    probe = _SessionProbe()
    pipeline = make_pipeline(_TwoTurnProvider(), preprocessors=[probe.spec()])

    await asyncio.create_task(_voice_turn(pipeline, "what is it?"))

    assert probe.sessions and probe.sessions[0] != ""
    assert dispatching_session() == ""
