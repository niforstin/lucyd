"""A message the bridge took off Telegram but could not hand to the daemon is not lost in silence.

The poll loop advances the update offset before ``process_message`` runs, so
Telegram never offers the update again. A daemon that answers non-200 gets the
user a notice (``_notify_inbound_rejected``); a POST that never reached it
(connection refused, the daemon restarting) gets one too. A POST that reached
it and then timed out does not: the daemon still runs that turn, and its reply
arrives through the inbound-reply fallback.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

import channels.telegram as tg
from tests.test_telegram import _msg


async def _process_with_post_error(
    error: Exception, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncMock:
    monkeypatch.setattr(tg, "ALLOWED_SENDERS", {1001})
    monkeypatch.setattr(tg, "ERROR_CHAT_ID", 0)
    monkeypatch.setattr(tg, "DAEMON_URL", "http://daemon:8100")
    client = AsyncMock(spec=httpx.AsyncClient)
    client.post.side_effect = error
    with (
        patch.object(tg, "_get_client", return_value=client),
        patch.object(tg, "tg_api", new_callable=AsyncMock),
        patch.object(tg, "_deliver_text", new_callable=AsyncMock) as send,
        patch.object(
            tg, "extract_attachments", new_callable=AsyncMock, return_value=[]
        ),
    ):
        await tg.process_message(_msg(), tmp_path)
    return send


@pytest.mark.asyncio
async def test_a_message_the_daemon_never_received_gets_the_user_a_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    send = await _process_with_post_error(
        httpx.ConnectError("connection refused"), tmp_path, monkeypatch
    )
    send.assert_called_once()
    assert send.call_args.args[0] == 9999  # the user's chat
    assert "didn't get through" in send.call_args.args[1]


@pytest.mark.asyncio
async def test_a_post_that_reached_the_daemon_and_timed_out_sends_no_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    send = await _process_with_post_error(
        httpx.ReadTimeout("timed out"), tmp_path, monkeypatch
    )
    send.assert_not_called()
