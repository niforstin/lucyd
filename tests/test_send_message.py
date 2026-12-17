"""tools/send_message.py — one tool, two delivery paths.

A live user turn's sink (``tools.interim_sink``) takes the message as the
call is made; an agent turn with no sink takes the proactive path (bridge
``/send``, then the user-session mirror under the lock); any other turn is
refused. The proactive-path tests run under an agent talker, as the pipeline
publishes it before the loop.
"""

from __future__ import annotations

from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock

import pytest

from tools import set_dispatching_talker, set_interim_sink


@pytest.fixture(autouse=True)
def agent_turn() -> Iterator[None]:
    """A call dispatched by an agent turn — the proactive path's talker."""
    set_dispatching_talker("agent")
    yield
    set_dispatching_talker("")
    set_interim_sink(None)


@pytest.mark.asyncio
async def test_send_message_validates_text_or_attachments_required():
    from tools.send_message import tool_send_message, configure

    configure(
        bridges_primary="telegram",
        http_auth_token="t",
        user_session_key="user:n",
        allowed_paths=[],
        http_client=AsyncMock(),
        session_mgr=AsyncMock(),
        pipeline_lock_factory=lambda key: AsyncMock(),
    )
    result = await tool_send_message(text="", attachments=[])
    assert "Error" in result["text"]
    assert "text or attachments" in result["text"].lower()


@pytest.mark.asyncio
async def test_send_message_rejects_attachment_outside_allowed_paths(tmp_path):
    """Path validation reuses the filesystem allowed_paths convention."""
    from tools.send_message import tool_send_message, configure

    configure(
        bridges_primary="telegram",
        http_auth_token="t",
        user_session_key="user:n",
        allowed_paths=[str(tmp_path)],
        http_client=AsyncMock(),
        session_mgr=AsyncMock(),
        pipeline_lock_factory=lambda key: AsyncMock(),
    )
    result = await tool_send_message(text="x", attachments=["/etc/passwd"])
    assert "Error" in result["text"]
    assert "permission" in result["text"].lower() or "allowed" in result["text"].lower()


@pytest.mark.asyncio
async def test_send_message_rejects_oversize_attachment(tmp_path):
    """Files larger than BRIDGE_LIMITS[primary]['max_attachment_bytes'] fail with actionable error."""
    from tools.send_message import tool_send_message, configure

    big = tmp_path / "big.bin"
    big.write_bytes(b"\0" * (60 * 1024 * 1024))  # 60 MB > 50 MB telegram cap

    configure(
        bridges_primary="telegram",
        http_auth_token="t",
        user_session_key="user:n",
        allowed_paths=[str(tmp_path)],
        http_client=AsyncMock(),
        session_mgr=AsyncMock(),
        pipeline_lock_factory=lambda key: AsyncMock(),
    )
    result = await tool_send_message(text="x", attachments=[str(big)])
    assert "50 MB" in result["text"] or "52428800" in result["text"]
    assert "Move the file to a shared location in allowed_paths" in result["text"]


@pytest.mark.asyncio
async def test_send_message_happy_path_calls_bridge_client_and_appends_to_user_session(
    tmp_path, monkeypatch
):
    import bridge_client
    from tools.send_message import tool_send_message, configure

    f = tmp_path / "small.pdf"
    f.write_bytes(b"PDF data")

    bridge_calls: list[dict] = []

    async def fake_bridge_send(text, attachments, primary, token, http_client):
        bridge_calls.append(
            {"text": text, "attachments": attachments, "primary": primary}
        )

    monkeypatch.setattr(bridge_client, "send_to_user", fake_bridge_send)

    session_appends: list[dict] = []
    session_mgr = MagicMock()

    async def fake_append(target_key, text, attachment_refs, source_metadata):
        session_appends.append(
            {
                "target": target_key,
                "text": text,
                "refs": attachment_refs,
                "meta": source_metadata,
            }
        )

    session_mgr.append_outbound_to_user = fake_append

    lock_acquired: list[str] = []

    class FakeLock:
        async def __aenter__(self):
            lock_acquired.append("acquired")
            return self

        async def __aexit__(self, *a):
            return False

    configure(
        bridges_primary="telegram",
        http_auth_token="t",
        user_session_key="user:n",
        allowed_paths=[str(tmp_path)],
        http_client=AsyncMock(),
        session_mgr=session_mgr,
        pipeline_lock_factory=lambda key: FakeLock(),
    )

    result = await tool_send_message(text="here you go", attachments=[str(f)])
    assert "sent" in result["text"].lower()
    assert len(bridge_calls) == 1
    assert bridge_calls[0]["text"] == "here you go"
    assert bridge_calls[0]["primary"] == "telegram"
    assert len(bridge_calls[0]["attachments"]) == 1
    assert bridge_calls[0]["attachments"][0]["filename"] == "small.pdf"
    assert lock_acquired == ["acquired"]
    assert len(session_appends) == 1
    assert session_appends[0]["target"] == "user:n"
    assert session_appends[0]["text"] == "here you go"
    assert session_appends[0]["meta"]["from"] == "agent_self_send_message"


@pytest.mark.asyncio
async def test_send_message_mirrors_voice_script_into_user_session(
    tmp_path, monkeypatch
):
    """A voice send mirrors the tts script, not just the literal text param.

    Regression: agent:self voices a message with text="🖤"; a mirror of only
    the sigil into the user session leaves the agent disclaiming knowledge of
    its own voice message on the user's follow-up.
    """
    import bridge_client
    from tools import ToolRegistry, ToolSpec
    from tools.send_message import tool_send_message, configure

    voice = tmp_path / "lucyd-tts-test.mp3"
    voice.write_bytes(b"id3 data")

    # The producing tool call, brokered by the framework registry, records
    # script → generated-file mapping (this is how tts runs in production).
    def fake_tts(text: str) -> dict[str, object]:
        return {"text": "Voice message sent", "attachments": [str(voice)]}

    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="tts",
            description="x",
            input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
            function=fake_tts,
        ),
        source="test",
    )
    await reg.execute("tts", {"text": "the duplicate IDs are 4631 and 4632"})

    bridge_calls: list[dict] = []

    async def fake_bridge_send(text, attachments, primary, token, http_client):
        bridge_calls.append({"text": text})

    monkeypatch.setattr(bridge_client, "send_to_user", fake_bridge_send)

    session_appends: list[dict] = []
    session_mgr = MagicMock()

    async def fake_append(target_key, text, attachment_refs, source_metadata):
        session_appends.append({"text": text, "refs": attachment_refs})

    session_mgr.append_outbound_to_user = fake_append

    class FakeLock:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    configure(
        bridges_primary="telegram",
        http_auth_token="t",
        user_session_key="user:n",
        allowed_paths=[str(tmp_path)],
        http_client=AsyncMock(),
        session_mgr=session_mgr,
        pipeline_lock_factory=lambda key: FakeLock(),
    )

    result = await tool_send_message(text="🖤", attachments=[str(voice)])
    assert "sent" in result["text"].lower()
    # Bridge delivery keeps the literal text — the user hears the audio.
    assert bridge_calls[0]["text"] == "🖤"
    # The mirrored session row carries the spoken script.
    assert len(session_appends) == 1
    assert "🖤" in session_appends[0]["text"]
    assert "[voice]: the duplicate IDs are 4631 and 4632" in session_appends[0]["text"]


@pytest.mark.asyncio
async def test_send_message_unregistered_audio_mirrors_text_unchanged(
    tmp_path, monkeypatch
):
    """An audio attachment with no recorded script leaves the mirror text as-is."""
    import bridge_client
    from tools.send_message import tool_send_message, configure

    voice = tmp_path / "unregistered.mp3"
    voice.write_bytes(b"id3 data")

    async def fake_bridge_send(text, attachments, primary, token, http_client):
        return None

    monkeypatch.setattr(bridge_client, "send_to_user", fake_bridge_send)

    session_appends: list[dict] = []
    session_mgr = MagicMock()

    async def fake_append(target_key, text, attachment_refs, source_metadata):
        session_appends.append({"text": text})

    session_mgr.append_outbound_to_user = fake_append

    class FakeLock:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    configure(
        bridges_primary="telegram",
        http_auth_token="t",
        user_session_key="user:n",
        allowed_paths=[str(tmp_path)],
        http_client=AsyncMock(),
        session_mgr=session_mgr,
        pipeline_lock_factory=lambda key: FakeLock(),
    )

    result = await tool_send_message(text="just this", attachments=[str(voice)])
    assert "sent" in result["text"].lower()
    assert session_appends[0]["text"] == "just this"


@pytest.mark.asyncio
async def test_send_message_bridge_failure_returns_partial_error_to_agent(
    tmp_path, monkeypatch
):
    """If bridge delivery fails, tool returns a structured error so the agent can fall back."""
    import bridge_client
    from tools.send_message import tool_send_message, configure
    from bridge_client import BridgeDeliveryError

    async def fake_bridge_fail(*args, **kwargs):
        raise BridgeDeliveryError("connection refused")

    monkeypatch.setattr(bridge_client, "send_to_user", fake_bridge_fail)

    configure(
        bridges_primary="telegram",
        http_auth_token="t",
        user_session_key="user:n",
        allowed_paths=[str(tmp_path)],
        http_client=AsyncMock(),
        session_mgr=AsyncMock(),
        pipeline_lock_factory=lambda key: AsyncMock(),
    )
    result = await tool_send_message(text="x", attachments=[])
    assert "Error" in result["text"]
    assert "connection refused" in result["text"]


@pytest.mark.asyncio
async def test_send_message_attachments_as_an_object_are_refused_before_anything_is_sent(
    tmp_path, monkeypatch
):
    """An object for the attachments array is refused by the registry, not iterated for its keys.

    ``list({path: 1})`` is ``[path]``: without the registry's type check an
    object whose keys are allowed paths would be delivered as attachments.
    """
    import bridge_client
    from tools import ToolRegistry
    from tools.send_message import TOOLS, configure

    f = tmp_path / "small.pdf"
    f.write_bytes(b"PDF data")

    bridge_calls: list[str] = []

    async def fake_bridge_send(text, attachments, primary, token, http_client):
        bridge_calls.append(text)

    monkeypatch.setattr(bridge_client, "send_to_user", fake_bridge_send)

    class FakeLock:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    configure(
        bridges_primary="telegram",
        http_auth_token="t",
        user_session_key="user:n",
        allowed_paths=[str(tmp_path)],
        http_client=AsyncMock(),
        session_mgr=MagicMock(append_outbound_to_user=AsyncMock()),
        pipeline_lock_factory=lambda key: FakeLock(),
    )
    reg = ToolRegistry()
    reg.register(TOOLS[0], source="test")

    result = await reg.execute(
        "send_message", {"text": "x", "attachments": {str(f): 1}}
    )

    assert result["text"].startswith(
        "Error: Invalid arguments for 'send_message': attachments must be a JSON array"
    )
    assert bridge_calls == []


# ─── The in-turn path ────────────────────────────────────────────


class _RecordingSink:
    """A turn's sink as the tool sees it: what it was handed, what it answers."""

    def __init__(
        self, answer: str = "Delivered to Nicolas (text 5 chars). Your turn continues."
    ) -> None:
        self.handed: list[tuple[str, list[str]]] = []
        self.answer = answer

    async def deliver(self, text: str, paths: list[str]) -> str:
        self.handed.append((text, paths))
        return self.answer


def _configured(tmp_path, session_mgr=None, bridge_calls=None):
    from tools.send_message import configure

    configure(
        bridges_primary="telegram",
        http_auth_token="t",
        user_session_key="user:n",
        allowed_paths=[str(tmp_path)],
        http_client=AsyncMock(),
        session_mgr=session_mgr or MagicMock(append_outbound_to_user=AsyncMock()),
        pipeline_lock_factory=lambda key: AsyncMock(),
    )


@pytest.mark.asyncio
async def test_send_message_hands_a_live_turn_to_its_sink_and_mirrors_nothing(
    tmp_path, monkeypatch
):
    """With a sink set the message goes through it: no bridge call of the
    tool's own, no session mirror (the tool call is a row of the running turn)."""
    import bridge_client
    from tools.send_message import tool_send_message

    f = tmp_path / "small.pdf"
    f.write_bytes(b"PDF data")
    bridge_calls: list[str] = []

    async def fake_bridge_send(text, attachments, primary, token, http_client):
        bridge_calls.append(text)

    monkeypatch.setattr(bridge_client, "send_to_user", fake_bridge_send)
    session_mgr = MagicMock(append_outbound_to_user=AsyncMock())
    _configured(tmp_path, session_mgr)
    sink = _RecordingSink()
    set_dispatching_talker("user")
    set_interim_sink(sink)

    result = await tool_send_message(text="  on it ", attachments=[str(f)])

    assert result == {"text": sink.answer, "attachments": []}
    assert sink.handed == [("on it", [str(f)])]
    assert bridge_calls == []
    session_mgr.append_outbound_to_user.assert_not_called()


@pytest.mark.asyncio
async def test_send_message_validates_paths_before_handing_to_the_sink(tmp_path):
    from tools.send_message import tool_send_message

    _configured(tmp_path)
    sink = _RecordingSink()
    set_dispatching_talker("user")
    set_interim_sink(sink)

    result = await tool_send_message(text="x", attachments=["/etc/passwd"])

    assert result["text"].startswith("Error: Permission denied")
    assert sink.handed == []


@pytest.mark.asyncio
@pytest.mark.parametrize("talker", ["user", "system", "operator", ""])
async def test_send_message_refuses_a_turn_with_neither_sink_nor_agent_talker(
    tmp_path,
    monkeypatch,
    talker,
):
    """The in-tool guard: a user turn without a sink (a sub-agent, a silent
    turn) would deadlock on the session lock the turn holds; nothing is sent."""
    import bridge_client
    from tools.send_message import tool_send_message

    bridge_calls: list[str] = []

    async def fake_bridge_send(text, attachments, primary, token, http_client):
        bridge_calls.append(text)

    monkeypatch.setattr(bridge_client, "send_to_user", fake_bridge_send)
    session_mgr = MagicMock(append_outbound_to_user=AsyncMock())
    _configured(tmp_path, session_mgr)
    set_dispatching_talker(talker)

    result = await tool_send_message(text="ping", attachments=[])

    assert result["text"].startswith("Error:")
    assert "send_message" in result["text"]
    assert bridge_calls == []
    session_mgr.append_outbound_to_user.assert_not_called()


def test_send_message_is_offered_to_agent_and_user_turns():
    from tools.send_message import TOOLS

    spec = next(t for t in TOOLS if t.name == "send_message")
    assert spec.talkers == frozenset({"agent", "user"})


def test_send_message_description_states_the_turn_cap():
    from tools import INTERIM_CAP
    from tools.send_message import TOOLS

    spec = next(t for t in TOOLS if t.name == "send_message")
    assert f"At most {INTERIM_CAP} per turn." in spec.description
    assert spec.description.startswith(
        "Send a message to the user right now, before your turn ends."
    )
    assert spec.input_schema["required"] == ["text"]


@pytest.mark.parametrize(
    ("pronouns", "address"),
    [
        (
            "he/him/his",
            "Write it to him directly, the way you speak to him in a reply — never about him in the third person.",
        ),
        (
            "they/them/their",
            "Write it to them directly, the way you speak to them in a reply — never about them in the third person.",
        ),
    ],
)
def test_send_message_description_addresses_the_user_directly_for_the_configured_pronouns(
    tmp_path,
    pronouns,
    address,
):
    """An interim written about the user in the third person is a narration
    leak; the tool's description is the lever against it."""
    from config import Config
    from tools.send_message import TOOLS, configure

    configure(
        config=Config(
            {
                "agent": {"name": "Lucy", "workspace": str(tmp_path)},
                "user": {"name": "n", "pronouns": pronouns},
                "models": {
                    "primary": {
                        "provider": "anthropic",
                        "model": "m",
                        "cost_per_mtok": [1.0, 1.0, 1.0, 1.0],
                    }
                },
                "paths": {"data_dir": str(tmp_path / "data")},
            }
        )
    )

    spec = next(t for t in TOOLS if t.name == "send_message")
    assert f"It goes out as you call it. {address} On a voice turn" in spec.description


def test_a_message_carrying_a_readings_parts_mirrors_its_script_once(tmp_path):
    """The parts of one reading are the files of one tts call, each recorded
    with the call's whole text: a message carrying them all keeps it once."""
    from tools import _record_attachment_source
    from tools.send_message import mirror_text

    parts = [tmp_path / f"lucyd-tts-{n}.mp3" for n in range(3)]
    for part in parts:
        _record_attachment_source(str(part), "the whole text, read in full")
    refs = [
        {"filename": p.name, "size": 5, "content_type": "audio/mpeg", "path": str(p)}
        for p in parts
    ]

    assert mirror_text("", refs) == "[voice]: the whole text, read in full"
