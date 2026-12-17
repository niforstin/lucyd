"""Telegram bridge /send endpoint tests."""

from __future__ import annotations

import base64

import pytest

aiohttp = pytest.importorskip("aiohttp")
from aiohttp import web  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

# Both sends in the order they happened: ("text", text) / ("attachment", caption).
SENDS = web.AppKey("sends", list[tuple[str, str]])


@pytest.fixture
def auth_token() -> str:
    return "test-token-123"


@pytest.fixture
def app_factory(auth_token):
    """Build the aiohttp app via the shared bridge_outbound_server helper.

    Wires fake send_text / send_attachment functions so we can assert
    they were called rather than touching real Telegram.
    """
    from channels.bridge_outbound_server import build_outbound_app

    sent_texts: list[tuple[int, str]] = []
    sent_attachments: list[tuple[int, str, str]] = []
    sends: list[tuple[str, str]] = []

    async def fake_send_text(chat_id: int, text: str) -> None:
        sent_texts.append((chat_id, text))
        sends.append(("text", text))

    async def fake_send_attachment(
        chat_id: int, path: str, *, caption: str = ""
    ) -> None:
        sent_attachments.append((chat_id, path, caption))
        sends.append(("attachment", caption))

    def build(max_attachment_bytes: int = 52_428_800, caption_limit: int | None = None):
        app = build_outbound_app(
            token=auth_token,
            recipient=12345,
            send_text=fake_send_text,
            send_attachment=fake_send_attachment,
            max_attachment_bytes=max_attachment_bytes,
            caption_limit=caption_limit,
        )
        app["sent_texts"] = sent_texts
        app["sent_attachments"] = sent_attachments
        app[SENDS] = sends
        return app

    return build


@pytest.mark.asyncio
async def test_send_endpoint_rejects_missing_auth(app_factory):
    app = app_factory()
    async with TestClient(TestServer(app)) as client:
        resp = await client.post("/send", json={"text": "hi"})
        assert resp.status == 401


@pytest.mark.asyncio
async def test_send_endpoint_rejects_wrong_auth(app_factory, auth_token):
    app = app_factory()
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json={"text": "hi"},
            headers={"Authorization": "Bearer wrong"},
        )
        assert resp.status == 401


@pytest.mark.asyncio
async def test_send_endpoint_text_only(app_factory, auth_token):
    app = app_factory()
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json={"text": "hello"},
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status == 200
        assert app["sent_texts"] == [(12345, "hello")]
        assert app["sent_attachments"] == []


@pytest.mark.asyncio
async def test_send_endpoint_with_attachment(app_factory, auth_token):
    payload = b"PDF DATA"
    app = app_factory()
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json={
                "text": "see attached",
                "attachments": [
                    {
                        "filename": "x.pdf",
                        "content_type": "application/pdf",
                        "data_b64": base64.b64encode(payload).decode("ascii"),
                    }
                ],
            },
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status == 200
        assert len(app["sent_attachments"]) == 1
        chat_id, path, caption = app["sent_attachments"][0]
        assert chat_id == 12345
        assert caption == "see attached"
        # Bridge wrote the payload to a tempfile and passed the path —
        # tempfile is unlinked after dispatch, so we cannot read it back.
        # Verify the path was inside the tempdir prefix instead.
        assert "lucyd-outbound-" in path


def _voice_note_body(text: str, n_attachments: int = 1) -> dict[str, object]:
    return {
        "text": text,
        "attachments": [
            {
                "filename": f"voice{i}.ogg",
                "content_type": "audio/ogg",
                "data_b64": base64.b64encode(b"OggS").decode("ascii"),
            }
            for i in range(n_attachments)
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("n_attachments", [1, 2])
async def test_text_over_caption_limit_is_sent_before_uncaptioned_attachments(
    app_factory,
    auth_token,
    n_attachments,
):
    """A caption over the channel's limit is refused by the channel (Telegram:
    sendVoice with a 3000-char caption), losing both text and file. The text
    goes out on its own first and every attachment carries no caption."""
    text = "x" * 3000
    app = app_factory(caption_limit=1024)
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json=_voice_note_body(text, n_attachments),
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status == 200
    assert app[SENDS] == [("text", text)] + [("attachment", "")] * n_attachments


@pytest.mark.asyncio
async def test_text_at_caption_limit_captions_the_first_attachment(
    app_factory, auth_token
):
    text = "x" * 1024
    app = app_factory(caption_limit=1024)
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json=_voice_note_body(text, 2),
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status == 200
    assert app[SENDS] == [("attachment", text), ("attachment", "")]


@pytest.mark.asyncio
async def test_without_caption_limit_a_long_text_captions_the_attachment(
    app_factory,
    auth_token,
):
    """A channel with no caption limit (email: the caption is the mail body)
    keeps text and file in one delivery however long the text."""
    text = "x" * 3000
    app = app_factory()
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json=_voice_note_body(text),
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status == 200
    assert app[SENDS] == [("attachment", text)]


@pytest.mark.asyncio
async def test_send_endpoint_requires_text_or_attachments(app_factory, auth_token):
    app = app_factory()
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json={},
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status == 400


@pytest.mark.asyncio
async def test_send_endpoint_accepts_attachment_under_advertised_limit(
    app_factory,
    auth_token,
):
    """The aiohttp client_max_size must scale with max_attachment_bytes —
    otherwise aiohttp's 1 MB default 413s requests well under the bridge's
    advertised cap: a 916 KB voice file (~1.22 MB after b64) gets a 413
    when the app is built without client_max_size."""
    # 2 MB raw payload — fits the default Telegram bridge cap (50 MB),
    # exceeds aiohttp's default 1 MB client_max_size.
    payload = b"\x00" * (2 * 1024 * 1024)
    app = app_factory()  # uses default 50 MB cap
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json={
                "text": "voice message",
                "attachments": [
                    {
                        "filename": "voice.mp3",
                        "content_type": "audio/mpeg",
                        "data_b64": base64.b64encode(payload).decode("ascii"),
                    }
                ],
            },
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status == 200, f"got {resp.status}, expected 200"
        assert len(app["sent_attachments"]) == 1


@pytest.mark.asyncio
async def test_send_endpoint_413s_attachment_over_configured_limit(
    app_factory,
    auth_token,
):
    """The cap is real — bodies above (max × 4/3 + 64KB) still get 413.
    Wires the fixture with a 100 KB cap and posts ~200 KB of base64."""
    payload = b"\x00" * (200 * 1024)  # 200 KB raw → ~267 KB base64 + envelope
    app = app_factory(max_attachment_bytes=100 * 1024)  # 100 KB cap
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json={
                "text": "too big",
                "attachments": [
                    {
                        "filename": "x.bin",
                        "content_type": "application/octet-stream",
                        "data_b64": base64.b64encode(payload).decode("ascii"),
                    }
                ],
            },
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status == 413


# ─── Body validation ─────────────────────────────────────
#
# The listener answers `{"delivered": true}`, which the daemon takes at
# face value: `/api/v1/outbound/send` records the message — attachments
# included — in the user's session on a 200. So a 200 has to mean every
# item in the body went out.


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [b"[]", b'"hi"', b"3", b"null"])
async def test_send_endpoint_rejects_non_object_body(app_factory, auth_token, raw):
    app = app_factory()
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            data=raw,
            headers={
                "Authorization": f"Bearer {auth_token}",
                "Content-Type": "application/json",
            },
        )
        assert resp.status == 400
        assert "object" in (await resp.json())["error"]
        assert app[SENDS] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [42, ["hi"], {"t": "hi"}, None])
async def test_send_endpoint_rejects_non_string_text(app_factory, auth_token, text):
    app = app_factory()
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json={"text": text, "attachments": []},
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status == 400
        assert "text" in (await resp.json())["error"]
        assert app[SENDS] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("attachments", ["x", {"filename": "a"}, 3])
async def test_send_endpoint_rejects_non_list_attachments(
    app_factory,
    auth_token,
    attachments,
):
    app = app_factory()
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json={"text": "hi", "attachments": attachments},
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status == 400
        assert "attachments" in (await resp.json())["error"]
        assert app[SENDS] == []


@pytest.mark.asyncio
async def test_send_endpoint_rejects_attachment_without_data_b64(
    app_factory,
    auth_token,
):
    """An item with no bytes used to be skipped, and the empty body 200'd."""
    app = app_factory()
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json={
                "text": "",
                "attachments": [
                    {"filename": "note.pdf", "content_type": "application/pdf"},
                ],
            },
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status == 400
        assert "data_b64" in (await resp.json())["error"]
        assert app[SENDS] == []


@pytest.mark.asyncio
async def test_send_endpoint_rejects_the_inbound_data_key(app_factory, auth_token):
    """`data` is the inbound endpoints' key; `/send` carries bytes in `data_b64`.

    The item used to be dropped while the text went out and the caller got
    `delivered: true`.
    """
    app = app_factory()
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json={
                "text": "here it is",
                "attachments": [
                    {
                        "filename": "note.pdf",
                        "content_type": "application/pdf",
                        "data": base64.b64encode(b"%PDF-1.4").decode("ascii"),
                    }
                ],
            },
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status == 400
        error = (await resp.json())["error"]
        assert "data_b64" in error
        assert "note.pdf" in error
        assert app[SENDS] == []  # the text did not go out either


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "item",
    [
        "not-an-object",
        ["a"],
        {"filename": "a.bin", "data_b64": ""},
        {"filename": "a.bin", "data_b64": 5},
        {"filename": 5, "data_b64": "aGk="},
    ],
)
async def test_send_endpoint_rejects_malformed_attachment_items(
    app_factory,
    auth_token,
    item,
):
    app = app_factory()
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json={"text": "hi", "attachments": [item]},
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status == 400
        assert app[SENDS] == []


@pytest.mark.asyncio
async def test_send_endpoint_names_the_offending_item(app_factory, auth_token):
    """With several attachments the error says which one is wrong."""
    good = base64.b64encode(b"ok").decode("ascii")
    app = app_factory()
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/send",
            json={
                "text": "hi",
                "attachments": [
                    {"filename": "first.bin", "content_type": "x", "data_b64": good},
                    {"filename": "second.bin", "content_type": "x"},
                ],
            },
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert resp.status == 400
        error = (await resp.json())["error"]
        assert "second.bin" in error
        assert app[SENDS] == []  # nothing partially delivered
