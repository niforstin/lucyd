"""web_fetch answers the failures of a fetch, and only those.

A fetch fails in ways the tool names to the agent as ``Error fetching <url>:``:
an HTTP error status, a refused or reset connection, a timeout, a URL urllib
cannot send, a charset Python does not know. Anything else is a defect of the
tool and reaches ToolRegistry.execute, which logs it with its traceback; it
used to be answered as one more failed fetch.
"""

from __future__ import annotations

import http.client
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from tests.test_web_security import _public_addrinfo
from tools.web import tool_web_fetch


async def _fetch(
    *,
    raises: BaseException | None = None,
    content_type: str = "text/html",
    body: bytes = b"<p>hello</p>",
) -> str:
    with (
        patch("tools.web.socket.getaddrinfo", return_value=_public_addrinfo(443)),
        patch("tools.web._safe_opener") as opener,
    ):
        if raises is not None:
            opener.open.side_effect = raises
        else:
            resp = MagicMock()
            resp.read.side_effect = lambda n=-1: body
            resp.headers = {"Content-Type": content_type}
            opener.open.return_value = resp
        return await tool_web_fetch("https://example.com/page")


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.HTTPError(
            "https://example.com/page",
            403,
            "Forbidden",
            http.client.HTTPMessage(),
            None,
        ),
        urllib.error.URLError("[Errno -2] Name or service not known"),
        TimeoutError("timed out"),
        http.client.RemoteDisconnected("Remote end closed connection without response"),
        UnicodeEncodeError(
            "ascii", "/wiki/Gmünden", 9, 10, "ordinal not in range(128)"
        ),
    ],
)
async def test_a_failed_fetch_is_answered_as_one(failure: BaseException) -> None:
    result = await _fetch(raises=failure)

    assert result.startswith("Error fetching https://example.com/page: "), result


async def test_a_charset_python_does_not_know_is_answered_as_a_failed_fetch() -> None:
    result = await _fetch(content_type="text/html; charset=x-no-such-codec")

    assert result.startswith(
        "Error fetching https://example.com/page: unknown encoding"
    ), result


async def test_a_defect_in_the_tool_is_not_answered_as_a_failed_fetch() -> None:
    with (
        patch("tools.web._HTMLToText.feed", side_effect=RuntimeError("parser bug")),
        pytest.raises(RuntimeError, match="parser bug"),
    ):
        await _fetch()
