"""web_fetch sends a URL with non-ASCII characters as a browser does.

An HTTP request line and its Host header are ASCII. A URL as people write it is
not: an umlaut in a path or a query, a host name in its own script. The tool
used to hand such a URL to urllib as it came and answered
``Error fetching <url>: 'ascii' codec can't encode …`` (a non-ASCII query, for
example). Now the host goes out in its IDNA form (IDNA
2008 with the UTS 46 mapping, as browsers send it: ``ß`` stays its own letter), the path and query
percent-encoded as UTF-8, and the address the tool checks and pins is the one of
the host it sends.

These tests run the real opener over a fake socket: what the tool would write
on the wire is what they read.
"""

from __future__ import annotations

import http.client
import io
import socket
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest

from tools.web import tool_web_fetch

_RESPONSE = (
    b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
    b"Content-Length: 12\r\nConnection: close\r\n\r\n<p>hello</p>"
)


class _Wire:
    """What the opener wrote, and the host names it resolved."""

    def __init__(self) -> None:
        self.sent = b""
        self.resolved: list[str] = []

    def request_line(self) -> bytes:
        return self.sent.split(b"\r\n", 1)[0]

    def header(self, name: bytes) -> bytes:
        for line in self.sent.split(b"\r\n\r\n", 1)[0].split(b"\r\n")[1:]:
            key, _, value = line.partition(b":")
            if key.strip().lower() == name.lower():
                return value.strip()
        raise AssertionError(f"no {name!r} header in {self.sent!r}")


@pytest.fixture
def wire() -> Iterator[_Wire]:
    seen = _Wire()

    def connect(conn: http.client.HTTPConnection) -> None:
        sock = MagicMock()
        sock.sendall.side_effect = lambda data: setattr(
            seen, "sent", seen.sent + bytes(data)
        )
        sock.makefile.return_value = io.BytesIO(_RESPONSE)
        conn.sock = sock

    def getaddrinfo(
        host: str, port: int, *args: object, **kwargs: object
    ) -> list[tuple[object, ...]]:
        seen.resolved.append(host)
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("93.184.216.34", port),
            )
        ]

    with (
        patch.object(http.client.HTTPConnection, "connect", connect),
        patch("tools.web.socket.getaddrinfo", side_effect=getaddrinfo),
    ):
        yield seen


async def test_a_non_ascii_query_is_sent_percent_encoded_as_utf8(wire: _Wire) -> None:
    result = await tool_web_fetch("http://example.com/suche?q=Zürich&lang=de")

    assert "hello" in result and not result.startswith("Error"), result
    assert wire.request_line() == b"GET /suche?q=Z%C3%BCrich&lang=de HTTP/1.1"


async def test_a_non_ascii_path_is_sent_percent_encoded_as_utf8(wire: _Wire) -> None:
    result = await tool_web_fetch("http://example.com/wiki/Zürich_(Stadt)")

    assert "hello" in result and not result.startswith("Error"), result
    assert wire.request_line() == b"GET /wiki/Z%C3%BCrich_(Stadt) HTTP/1.1"


async def test_a_space_in_the_url_is_sent_as_percent_20(wire: _Wire) -> None:
    result = await tool_web_fetch("http://example.com/a file.html?q=two words")

    assert "hello" in result and not result.startswith("Error"), result
    assert wire.request_line() == b"GET /a%20file.html?q=two%20words HTTP/1.1"


async def test_an_encoded_url_goes_out_byte_for_byte(wire: _Wire) -> None:
    url = "http://example.com/wiki/Gm%C3%BCnden?q=a%2Fb&r=%25+x#top"

    result = await tool_web_fetch(url)

    assert "hello" in result and not result.startswith("Error"), result
    assert wire.request_line() == b"GET /wiki/Gm%C3%BCnden?q=a%2Fb&r=%25+x HTTP/1.1"


async def test_a_non_ascii_host_is_resolved_and_sent_in_its_idna_form(
    wire: _Wire,
) -> None:
    result = await tool_web_fetch("http://München.example:8080/")

    assert "hello" in result and not result.startswith("Error"), result
    assert wire.resolved == ["xn--mnchen-3ya.example"]
    assert wire.header(b"Host") == b"xn--mnchen-3ya.example:8080"


async def test_a_sharp_s_host_keeps_its_letter_as_browsers_do(wire: _Wire) -> None:
    # IDNA 2003 (Python's "idna" codec) maps ß to ss: another domain.
    await tool_web_fetch("http://fußball.example/")

    assert wire.resolved == ["xn--fuball-cta.example"]
    assert wire.header(b"Host") == b"xn--fuball-cta.example"


async def test_a_host_no_idna_form_exists_for_is_answered_as_an_invalid_url(
    wire: _Wire,
) -> None:
    result = await tool_web_fetch("http://exa‍mple .com/")

    assert result.startswith("Error: Invalid URL: http://exa"), result
    assert wire.resolved == [] and wire.sent == b""
