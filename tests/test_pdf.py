"""Tests for the pdf_read tool (tools/pdf.py)."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.conftest import LoopStall
from tools import ToolRegistry, pdf
from tools.pdf import tool_pdf_read
from tools.pdf_text import parse_page_range


def _write_text_pdf(path: Path, page_texts: list[str]) -> None:
    """Create a minimal PDF with extractable text on each page.

    Generates raw PDF bytes with text content streams — no external
    dependencies beyond pypdf (for verification) needed.
    """
    # Build PDF objects
    objects: list[str] = []
    obj_offsets: list[int] = []

    # Obj 1: Catalog
    objects.append("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    # Obj 2: Pages (placeholder — filled after page objects)
    pages_obj_idx = len(objects)
    objects.append("")  # placeholder

    # Obj 3: Font
    font_obj_num = 3
    objects.append(
        f"{font_obj_num} 0 obj\n"
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\n"
        "endobj\n"
    )

    page_obj_nums: list[int] = []
    next_obj = font_obj_num + 1

    for text in page_texts:
        # Content stream
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        content_obj = next_obj
        objects.append(
            f"{content_obj} 0 obj\n"
            f"<< /Length {len(stream)} >>\n"
            f"stream\n{stream}\nendstream\n"
            f"endobj\n"
        )
        next_obj += 1

        # Page object
        page_obj = next_obj
        page_obj_nums.append(page_obj)
        objects.append(
            f"{page_obj} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 612 792] "
            f"/Contents {content_obj} 0 R "
            f"/Resources << /Font << /F1 {font_obj_num} 0 R >> >> "
            f">>\n"
            f"endobj\n"
        )
        next_obj += 1

    # Fill Pages object
    kids = " ".join(f"{n} 0 R" for n in page_obj_nums)
    objects[pages_obj_idx] = (
        f"2 0 obj\n"
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_nums)} >>\n"
        f"endobj\n"
    )

    # Assemble
    pdf = "%PDF-1.4\n"
    for obj in objects:
        obj_offsets.append(len(pdf))
        pdf += obj

    xref_offset = len(pdf)
    total_objs = next_obj
    pdf += f"xref\n0 {total_objs}\n"
    pdf += "0000000000 65535 f \n"
    for offset in obj_offsets:
        pdf += f"{offset:010d} 00000 n \n"

    pdf += (
        f"trailer\n<< /Size {total_objs} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    )

    path.write_text(pdf)


# ── Page Range Parsing ───────────────────────────────────────────


class TestParsePageRange:
    """Unit tests for parse_page_range."""

    def test_single_page(self) -> None:
        indices, err = parse_page_range("3", total=10)
        assert err is None
        assert indices == [2]

    def test_range(self) -> None:
        indices, err = parse_page_range("2-5", total=10)
        assert err is None
        assert indices == [1, 2, 3, 4]

    def test_comma_separated(self) -> None:
        indices, err = parse_page_range("1,3,5", total=10)
        assert err is None
        assert indices == [0, 2, 4]

    def test_mixed_ranges_and_singles(self) -> None:
        indices, err = parse_page_range("1-3,7,9-10", total=10)
        assert err is None
        assert indices == [0, 1, 2, 6, 8, 9]

    def test_out_of_range_pages_skipped(self) -> None:
        """Pages beyond total are silently excluded."""
        indices, err = parse_page_range("8-15", total=10)
        assert err is None
        assert indices == [7, 8, 9]

    def test_all_out_of_range_returns_empty(self) -> None:
        indices, err = parse_page_range("20", total=10)
        assert err is None
        assert indices == []

    def test_invalid_range_returns_error(self) -> None:
        _, err = parse_page_range("abc", total=10)
        assert err is not None
        assert "Invalid page number" in err

    def test_reversed_range_returns_error(self) -> None:
        _, err = parse_page_range("5-2", total=10)
        assert err is not None
        assert "Invalid page range" in err

    def test_zero_page_returns_error(self) -> None:
        _, err = parse_page_range("0", total=10)
        assert err is not None
        assert "1-indexed" in err

    def test_deduplication(self) -> None:
        """Overlapping ranges don't produce duplicate indices."""
        indices, err = parse_page_range("1-3,2-4", total=10)
        assert err is None
        assert indices == [0, 1, 2, 3]

    def test_empty_parts_ignored(self) -> None:
        """Trailing commas or empty segments are ignored."""
        indices, err = parse_page_range("1,,3,", total=10)
        assert err is None
        assert indices == [0, 2]


# ── Tool: pdf_read ───────────────────────────────────────────────


class TestPdfRead:
    """Integration tests for tool_pdf_read."""

    async def test_file_not_found(self, tmp_path: object) -> None:
        import pathlib

        d = pathlib.Path(str(tmp_path))

        from tools.filesystem import _PATH_ALLOW

        _PATH_ALLOW.clear()
        _PATH_ALLOW.append(str(d))

        result = await tool_pdf_read(str(d / "nonexistent.pdf"))
        assert "not found" in result.lower()

    async def test_path_not_allowed(self) -> None:
        from tools.filesystem import _PATH_ALLOW

        _PATH_ALLOW.clear()
        _PATH_ALLOW.append("/allowed")

        result = await tool_pdf_read("/forbidden/doc.pdf")
        assert "not allowed" in result.lower()

    async def test_not_a_pdf(self, tmp_path: object) -> None:
        """Non-PDF file → error from pypdf."""
        import pathlib

        p = pathlib.Path(str(tmp_path)) / "fake.pdf"
        p.write_bytes(b"not a pdf")

        from tools.filesystem import _PATH_ALLOW

        _PATH_ALLOW.clear()
        _PATH_ALLOW.append(str(p.parent))

        result = await tool_pdf_read(str(p))
        assert "error" in result.lower()

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("pypdf"),
        reason="pypdf not installed",
    )
    async def test_blank_pdf_reports_empty_pages(self, tmp_path: object) -> None:
        """Blank PDF → all pages reported as image-based."""
        import pathlib

        from pypdf import PdfWriter

        p = pathlib.Path(str(tmp_path)) / "blank.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        writer.write(str(p))

        from tools.filesystem import _PATH_ALLOW

        _PATH_ALLOW.clear()
        _PATH_ALLOW.append(str(p.parent))

        result = await tool_pdf_read(str(p))
        assert "1 page(s) total" in result
        assert "no extractable text" in result

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("pypdf"),
        reason="pypdf not installed",
    )
    async def test_text_pdf_extraction(self, tmp_path: object) -> None:
        """PDF with text → text extracted with page headers."""
        import pathlib

        p = pathlib.Path(str(tmp_path)) / "text.pdf"
        _write_text_pdf(p, ["Hello from page one", "Hello from page two"])

        from tools.filesystem import _PATH_ALLOW

        _PATH_ALLOW.clear()
        _PATH_ALLOW.append(str(p.parent))

        result = await tool_pdf_read(str(p))
        assert "2 page(s) total" in result
        assert "--- page 1 ---" in result
        assert "Hello from page one" in result
        assert "--- page 2 ---" in result
        assert "Hello from page two" in result

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("pypdf"),
        reason="pypdf not installed",
    )
    async def test_page_range_selection(self, tmp_path: object) -> None:
        """pages='2' → only page 2 extracted."""
        import pathlib

        p = pathlib.Path(str(tmp_path)) / "multi.pdf"
        _write_text_pdf(
            p, ["Page one content", "Page two content", "Page three content"]
        )

        from tools.filesystem import _PATH_ALLOW

        _PATH_ALLOW.clear()
        _PATH_ALLOW.append(str(p.parent))

        result = await tool_pdf_read(str(p), pages="2")
        assert "3 page(s) total" in result
        assert "reading pages 2" in result
        assert "--- page 2 ---" in result
        assert "Page two content" in result
        assert "Page one content" not in result
        assert "Page three content" not in result

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("pypdf"),
        reason="pypdf not installed",
    )
    async def test_out_of_range_pages_error(self, tmp_path: object) -> None:
        """Requesting pages beyond total → error."""
        import pathlib

        from pypdf import PdfWriter

        p = pathlib.Path(str(tmp_path)) / "short.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        writer.write(str(p))

        from tools.filesystem import _PATH_ALLOW

        _PATH_ALLOW.clear()
        _PATH_ALLOW.append(str(p.parent))

        result = await tool_pdf_read(str(p), pages="5-10")
        assert "out of range" in result.lower()


async def test_a_nul_in_a_pages_text_is_dropped_so_the_result_can_be_stored(
    tmp_path: Path,
) -> None:
    """pypdf passes a PDF string's \\000 through as U+0000, which Postgres cannot store."""
    p = tmp_path / "nul.pdf"
    _write_text_pdf(p, [r"Hello\000World"])
    _allow(tmp_path)

    result = await tool_pdf_read(str(p))

    assert "HelloWorld" in result
    assert "\x00" not in result


# ── Crafted input ────────────────────────────────────────────────

# The reader pdf_read runs (tools/pdf_text.py, the child it kills at its
# bound) must refuse a crafted file at once, not run into the bound: the
# probe runs that child as the tool does, under a test timeout of its own.


def test_pdf_ending_inside_its_xref_table_is_refused_within_seconds(
    tmp_path: Path,
) -> None:
    """GHSA-39mj-jf6j-2qj3: pypdf before 6.20.0 loops forever on a file that
    ends inside its xref table (the 19-byte tail starts with a line feed)."""
    body = (
        b"%PDF-1.0\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[]/Count 0>>endobj\n"
    )
    tail = b"\nstartxref\n%d\n%%%%EOF" % len(body)
    crafted = tmp_path / "truncated-xref.pdf"
    crafted.write_bytes(body + b"xref\n0 3\n0000000000 65535 f \n" + tail)
    try:
        probe = subprocess.run(
            [sys.executable, "-I", str(pdf._EXTRACTOR), str(crafted), ""],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            "pdf_read did not return within 20 s on a PDF that ends inside its xref table"
        )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.startswith("Error: Cannot read PDF:"), probe.stdout


# ── Off the event loop, within a bound ───────────────────────────

# The daemon's HTTP API, bridge replies and healthcheck run on the loop the
# tools run on: pdf_read's extraction runs in a child process, killed at its
# bound (a pure-Python parser in a thread could not be stopped).


def _allow(path: Path) -> None:
    from tools.filesystem import _PATH_ALLOW

    _PATH_ALLOW.clear()
    _PATH_ALLOW.append(str(path))


def _registry() -> ToolRegistry:
    reg = ToolRegistry()
    for spec in pdf.TOOLS:
        reg.register(spec, source="builtin")
    return reg


async def test_pdf_read_leaves_the_event_loop_free_while_it_extracts(
    tmp_path: Path,
    loop_stall: LoopStall,
) -> None:
    """1,200 pages are ~1 s of pypdf on the dev host; the loop keeps ticking."""
    p = tmp_path / "long.pdf"
    _write_text_pdf(p, [f"Line {i}" for i in range(1200)])
    _allow(tmp_path)
    result, took, late = await loop_stall(
        _registry().execute("pdf_read", {"file_path": str(p)})
    )
    assert result["text"].startswith("PDF: 1200 page(s) total"), result["text"][:200]
    assert late < took / 4, f"the loop stalled {late:.2f} s of the call's {took:.2f} s"


async def test_pdf_read_past_its_bound_is_stopped_and_names_the_next_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reader that never returns (pypdf 6.19's xref loop) is killed at the bound."""
    hang = tmp_path / "hang.py"
    hang.write_text(
        "import os, sys, time\n"
        "open(sys.argv[1] + '.pid', 'w').write(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )
    monkeypatch.setattr(pdf, "_EXTRACTOR", hang)
    monkeypatch.setattr(pdf, "_TIMEOUT_S", 1)
    p = tmp_path / "doc.pdf"
    _write_text_pdf(p, ["x"])
    _allow(tmp_path)
    start = time.monotonic()
    result = await pdf.tool_pdf_read(str(p))
    assert time.monotonic() - start < 10
    assert result.startswith("Error: Reading this PDF took longer than 1 s"), result
    assert "pages" in result
    pid = int((tmp_path / "doc.pdf.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


async def test_a_reader_that_crashes_answers_an_error_naming_its_last_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    crash = tmp_path / "crash.py"
    crash.write_text("raise ValueError('bad xref')\n")
    monkeypatch.setattr(pdf, "_EXTRACTOR", crash)
    p = tmp_path / "doc.pdf"
    _write_text_pdf(p, ["x"])
    _allow(tmp_path)
    with caplog.at_level(logging.ERROR, logger="tools.pdf"):
        result = await pdf.tool_pdf_read(str(p))
    assert result == "Error: Cannot read PDF: ValueError: bad xref"
    assert "pdf_read: the reader exited 1" in caplog.text
