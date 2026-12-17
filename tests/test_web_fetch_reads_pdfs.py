"""web_fetch hands back a PDF's text, never its bytes.

A PDF URL used to come back as its bytes decoded as text: `%PDF-1.7` and
binary noise. The bytes go through the reader pdf_read runs, the child
process that is the only place an outside PDF is parsed, and its report is
fenced like any fetched text.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import tools.pdf as pdf
import tools.web as web
from tests.test_pdf import _write_text_pdf
from tests.test_web_security import _public_addrinfo
from tools.web import tool_web_fetch

_URL = "https://example.com/rules.pdf"


def _pdf_bytes(tmp_path: Path, page_texts: list[str]) -> bytes:
    p = tmp_path / "doc.pdf"
    _write_text_pdf(p, page_texts)
    return p.read_bytes()


async def _fetch(body: bytes, content_type: str, max_chars: int = 50000) -> str:
    with (
        patch("tools.web.socket.getaddrinfo", return_value=_public_addrinfo(443)),
        patch("tools.web._safe_opener") as mock_opener,
    ):
        resp = MagicMock()
        resp.read.side_effect = lambda n=-1: body if n is None or n < 0 else body[:n]
        resp.headers = {"Content-Type": content_type}
        mock_opener.open.return_value = resp
        return await tool_web_fetch(_URL, max_chars=max_chars)


async def test_a_pdf_comes_back_as_its_text_fenced(tmp_path: Path) -> None:
    body = _pdf_bytes(tmp_path, ["Spielregeln Seite eins", "Spielregeln Seite zwei"])

    result = await _fetch(body, "application/pdf")

    assert result.startswith(f'<untrusted_external_content source="{_URL}">'), result[
        :200
    ]
    assert "%PDF-" not in result
    assert "PDF: 2 page(s) total" in result
    assert "Spielregeln Seite eins" in result
    assert "Spielregeln Seite zwei" in result


async def test_a_pdf_served_under_another_type_is_known_by_its_header(
    tmp_path: Path,
) -> None:
    body = _pdf_bytes(tmp_path, ["Informationsblatt"])

    result = await _fetch(body, "application/octet-stream")

    assert "%PDF-" not in result
    assert "Informationsblatt" in result


async def test_a_pdf_without_extractable_text_says_so_plainly(tmp_path: Path) -> None:
    body = _pdf_bytes(tmp_path, [""])

    result = await _fetch(body, "application/pdf")

    assert "%PDF-" not in result
    assert "no extractable text" in result


async def test_a_pdf_the_reader_refuses_answers_an_error_not_bytes() -> None:
    result = await _fetch(
        b"%PDF-1.7\n\x00\x01\x02 not a pdf body \xff\xfe", "application/pdf"
    )

    assert "Cannot read PDF" in result, result[:300]
    assert "%PDF-" not in result
    assert "�" not in result


async def test_a_nul_in_the_pdf_text_is_dropped(tmp_path: Path) -> None:
    """pypdf passes a NUL through; Postgres cannot store U+0000 in the session's rows."""
    body = _pdf_bytes(tmp_path, [r"Regel\000eins"])

    result = await _fetch(body, "application/pdf")

    assert "Regeleins" in result
    assert "\x00" not in result


async def test_max_chars_bounds_the_pdf_text(tmp_path: Path) -> None:
    body = _pdf_bytes(tmp_path, ["Abschnitt " * 40] * 5)

    result = await _fetch(body, "application/pdf", max_chars=300)

    assert "[truncated at 300 chars]" in result
    assert "%PDF-" not in result


async def test_the_pdf_is_parsed_in_the_reader_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bytes reach pdf_read's child on its stdin; the daemon parses nothing."""
    stub = tmp_path / "reader.py"
    stub.write_text(
        "import os, sys\n"
        "data = sys.stdin.buffer.read()\n"
        "print('reader argv', sys.argv[1:], 'bytes', len(data), 'key', 'ANTHROPIC_API_KEY' in os.environ)\n"
    )
    monkeypatch.setattr(pdf, "_EXTRACTOR", stub)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-for-the-child")
    body = _pdf_bytes(tmp_path, ["x"])

    result = await _fetch(body, "application/pdf")

    assert f"reader argv ['-', ''] bytes {len(body)} key False" in result, result[:300]


async def test_a_pdf_past_the_page_read_limit_is_read_whole(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PDF of 6.7 MB cut at the 4 MiB a page gets does not open."""
    body = _pdf_bytes(tmp_path, ["Seite eins", "Seite zwei", "Seite drei"])
    monkeypatch.setattr(web, "_READ_LIMIT_BYTES", 200)

    result = await _fetch(body, "application/pdf")

    assert "PDF: 3 page(s) total" in result, result[:300]
    assert "Seite drei" in result
    assert "read only the first" not in result


async def test_a_pdf_cut_at_its_read_limit_says_so_outside_the_fence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = _pdf_bytes(tmp_path, ["Seite"] * 3)
    monkeypatch.setattr(web, "_READ_LIMIT_BYTES", 200)
    monkeypatch.setattr(web, "_PDF_READ_LIMIT_BYTES", len(body) - 10)

    result = await _fetch(body, "application/pdf")

    note, _, rest = result.partition("\n")
    assert note == (
        f"[web_fetch read only the first {len(body) - 10:,} bytes of this PDF, its read limit. "
        "Pages past them are NOT in this result.]"
    ), result[:300]
    assert "<untrusted_external_content" in rest
    assert "%PDF-" not in result


async def test_a_reader_that_crashes_answers_an_error_with_its_last_line_fenced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    crash = tmp_path / "crash.py"
    crash.write_text("raise ValueError('bad xref')\n")
    monkeypatch.setattr(pdf, "_EXTRACTOR", crash)

    result = await _fetch(_pdf_bytes(tmp_path, ["x"]), "application/pdf")

    assert result == (
        f"Error: Cannot read the PDF at {_URL}; the reader's last line:\n"
        f'<untrusted_external_content source="{_URL}">\nValueError: bad xref\n</untrusted_external_content>'
    ), result


async def test_a_reader_past_its_bound_is_stopped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hang = tmp_path / "hang.py"
    hang.write_text("import time\ntime.sleep(60)\n")
    monkeypatch.setattr(pdf, "_EXTRACTOR", hang)
    monkeypatch.setattr(pdf, "_TIMEOUT_S", 1)

    result = await _fetch(_pdf_bytes(tmp_path, ["x"]), "application/pdf")

    assert (
        result
        == f"Error: Cannot read the PDF at {_URL}: the reader took longer than 1 s and was stopped"
    )
