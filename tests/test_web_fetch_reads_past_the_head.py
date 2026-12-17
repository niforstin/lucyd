"""web_fetch reads a page up to a fixed byte ceiling, whatever max_chars says.

The read limit was 4 x max_chars bytes, sized for plain text. A modern page
carries hundreds of kilobytes of head, styles and scripts before its body, and
helpers pass max_chars 5,000-15,000: such a fetch stops before the page's body
and returns no text. The
bytes read are bounded by one constant; max_chars bounds only the text returned.
"""

from unittest.mock import MagicMock, patch

import pytest

import tools.web as web
from tests.test_web_security import _public_addrinfo
from tools.web import tool_web_fetch

_PROSE = "Die Konzertreihe beginnt im Oktober in Seestadt. "


def _page(head_bytes: int, prose_repeats: int = 30) -> bytes:
    """A page whose <head> holds *head_bytes* of style before a body of prose."""
    head = (
        b"<html><head><title>Konzertreihe</title><script src='/a.js'></script><style>"
    )
    style = b"a{color:red}" * (head_bytes // 12)
    body = (
        "</style></head><body><p>" + _PROSE * prose_repeats + "</p></body></html>"
    ).encode()
    return head + style + body


async def _fetch(body: bytes, max_chars: int) -> tuple[str, MagicMock]:
    with (
        patch("tools.web.socket.getaddrinfo", return_value=_public_addrinfo(443)),
        patch("tools.web._safe_opener") as mock_opener,
    ):
        resp = MagicMock()
        resp.read.side_effect = lambda n=-1: body if n is None or n < 0 else body[:n]
        resp.headers = {"Content-Type": "text/html; charset=utf-8"}
        mock_opener.open.return_value = resp
        result = await tool_web_fetch("https://example.com/page", max_chars=max_chars)
        return result, resp


class TestWebFetchReadsPastTheHead:
    @pytest.mark.asyncio
    async def test_body_after_a_head_larger_than_four_times_max_chars_comes_back(self):
        """A helper's max_chars 8,000 read 32,000 bytes: a 300 KB head ended the read."""
        result, _ = await _fetch(_page(300_000), max_chars=8000)

        assert result.startswith("<untrusted_external_content")
        assert "stopped reading" not in result
        assert "Die Konzertreihe beginnt im Oktober in Seestadt." in result

    @pytest.mark.asyncio
    async def test_the_bytes_read_do_not_follow_max_chars(self):
        _, small = await _fetch(_page(1000), max_chars=100)
        _, large = await _fetch(_page(1000), max_chars=50000)

        assert small.read.call_args.args == (web._READ_LIMIT_BYTES,)
        assert large.read.call_args.args == (web._READ_LIMIT_BYTES,)

    @pytest.mark.asyncio
    async def test_a_head_past_the_ceiling_still_says_the_read_stopped(self):
        result, _ = await _fetch(_page(web._READ_LIMIT_BYTES + 1000), max_chars=8000)

        note = result.split("<untrusted_external_content", 1)[0]
        assert "stopped reading this page" in note
        assert f"{web._READ_LIMIT_BYTES:,} bytes" in note
        assert "NOT in this result" in note

    @pytest.mark.asyncio
    async def test_max_chars_still_bounds_the_text_returned(self):
        result, _ = await _fetch(_page(300_000, prose_repeats=2000), max_chars=1000)

        assert "[truncated at 1000 chars]" in result
        fenced = result.split(">", 1)[1]
        assert len(fenced) < 1000 + 200
