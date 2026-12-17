"""web_search answers the failures of a search request, and only those.

A search fails in ways the tool names to the agent as ``Error: Search
failed:``: an HTTP error status (Brave answers 422 for a key it does not
know, 429 over the plan's rate), a refused or reset connection, a timeout, a
body that is no gzip or no JSON. Anything else is a defect of the tool and
reaches ToolRegistry.execute, which logs it with its traceback, as web_fetch's
do (tests/test_web_fetch_failures.py).
"""

from __future__ import annotations

import http.client
import io
import urllib.error

import pytest
from unittest.mock import MagicMock, patch

from tools import web


class _Response:
    """The slice of http.client.HTTPResponse that tool_web_search reads."""

    def __init__(self, body: bytes, headers: dict[str, str]) -> None:
        self._body = body
        self.headers = headers

    def read(self) -> bytes:
        return self._body


@pytest.fixture(autouse=True)
def _brave_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web, "_search_api_key", "test-brave-key")
    monkeypatch.setattr(web, "_search_provider", "brave")
    monkeypatch.setattr(web, "_search_api_url", "")
    monkeypatch.setattr(web, "_metering", None)


async def _search(
    *,
    raises: BaseException | None = None,
    body: bytes = b"{}",
    headers: dict[str, str] | None = None,
) -> str:
    opener = MagicMock()
    if raises is not None:
        opener.open.side_effect = raises
    else:
        opener.open.return_value = _Response(body, headers or {})
    with patch("tools.web._safe_opener", opener):
        return await web.tool_web_search("lucyd")


_URL = "https://api.search.brave.com/res/v1/web/search?q=lucyd&count=10"


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.HTTPError(
            _URL,
            422,
            "Unprocessable Entity",
            http.client.HTTPMessage(),
            io.BytesIO(b""),
        ),
        urllib.error.HTTPError(
            _URL, 429, "Too Many Requests", http.client.HTTPMessage(), io.BytesIO(b"")
        ),
        urllib.error.URLError("[Errno -2] Name or service not known"),
        TimeoutError("timed out"),
        ConnectionResetError("[Errno 104] Connection reset by peer"),
        http.client.RemoteDisconnected("Remote end closed connection without response"),
    ],
    ids=[
        "http-422",
        "http-429",
        "url-error",
        "timeout",
        "reset",
        "remote-disconnected",
    ],
)
async def test_a_failed_request_is_answered_as_a_failed_search(
    failure: BaseException,
) -> None:
    result = await _search(raises=failure)

    assert result.startswith("Error: Search failed: "), result


@pytest.mark.parametrize(
    ("body", "headers"),
    [
        (b"<html>maintenance</html>", {}),
        (b"\xff\xfe not utf-8", {}),
        (b"not gzip at all", {"Content-Encoding": "gzip"}),
    ],
    ids=["not-json", "not-utf-8", "not-gzip"],
)
async def test_a_broken_response_is_answered_as_a_failed_search(
    body: bytes, headers: dict[str, str]
) -> None:
    result = await _search(body=body, headers=headers)

    assert result.startswith("Error: Search failed: "), result


async def test_a_defect_in_the_tool_is_not_answered_as_a_failed_search() -> None:
    with pytest.raises(RuntimeError, match="opener bug"):
        await _search(raises=RuntimeError("opener bug"))
