"""PDF text extraction for ``pdf_read``, run as a child process the tool can kill.

``tools/pdf.py`` starts ``python -I tools/pdf_text.py <file> <pages>`` and reads
the result from its stdout; a file of ``-`` is the PDF's bytes on stdin (a PDF
``web_fetch`` downloaded). This module imports only the standard library and
``pypdf``, so the child starts in well under a second (``tools/__init__`` pulls
in the tokenizer through ``context``); ``ocr`` imports ``parse_page_range``.

A file ``pypdf`` refuses answers ``Error: Cannot read PDF: …`` with exit 0; any
other failure ends the child with a traceback and a non-zero exit, which the
tool reports by its last line.
"""

from __future__ import annotations

import io
import sys
from typing import IO

from pypdf import PdfReader
from pypdf.errors import PyPdfError

# Upper bound on characters returned per call.  The tool-registry
# truncation (default 30 000 chars) catches anything beyond this.
_MAX_CHARS = 100_000


def parse_page_range(pages: str, total: int) -> tuple[list[int], str | None]:
    """Parse ``'1-5'`` or ``'3,7-9'`` into 0-based page indices.

    Returns ``(indices, error_or_None)``.
    """
    indices: list[int] = []
    for part in pages.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            tokens = part.split("-", 1)
            try:
                start, end = int(tokens[0]), int(tokens[1])
            except ValueError:
                return [], f"Error: Invalid page range: {part!r}"
            if start < 1 or end < start:
                return [], f"Error: Invalid page range: {part!r} (pages are 1-indexed)"
            for i in range(start - 1, min(end, total)):
                if i not in indices:
                    indices.append(i)
        else:
            try:
                p = int(part)
            except ValueError:
                return [], f"Error: Invalid page number: {part!r}"
            if p < 1:
                return [], f"Error: Invalid page number: {p} (pages are 1-indexed)"
            idx = p - 1
            if idx < total and idx not in indices:
                indices.append(idx)
    return indices, None


def extract(source: str | IO[bytes], pages: str) -> str:
    """The text of the requested pages of the PDF (a path, or its bytes as a stream), as pdf_read reports it."""
    try:
        reader = PdfReader(source)
    except (PyPdfError, OSError) as e:
        return f"Error: Cannot read PDF: {e}"

    total_pages = len(reader.pages)
    if total_pages == 0:
        return "PDF has 0 pages."

    # Determine which pages to extract
    if pages:
        indices, parse_err = parse_page_range(pages, total_pages)
        if parse_err:
            return parse_err
        if not indices:
            return (
                f"Error: Requested pages are out of range (PDF has {total_pages} pages)"
            )
    else:
        indices = list(range(total_pages))

    # Extract text page by page
    parts: list[str] = []
    empty_pages: list[int] = []
    total_chars = 0
    truncated = False

    for idx in indices:
        page_num = idx + 1
        # pypdf passes a NUL through (a string's \000, a glyph mapped to code 0); Postgres
        # cannot store U+0000, so a tool result carrying one would fail the session's write.
        page_text = (reader.pages[idx].extract_text() or "").replace("\x00", "")
        if not page_text.strip():
            empty_pages.append(page_num)
            continue

        if total_chars + len(page_text) > _MAX_CHARS:
            remaining = _MAX_CHARS - total_chars
            if remaining > 0:
                parts.append(f"--- page {page_num} ---")
                parts.append(page_text[:remaining])
            parts.append(
                f"[truncated at {_MAX_CHARS:,} chars — "
                f"use pages parameter to read specific sections]"
            )
            truncated = True
            break

        parts.append(f"--- page {page_num} ---")
        parts.append(page_text)
        total_chars += len(page_text)

    # Build header
    header = f"PDF: {total_pages} page(s) total"
    if pages:
        header += f", reading pages {pages}"

    result_parts = [header]

    if empty_pages:
        page_list = ", ".join(str(p) for p in empty_pages)
        result_parts.append(
            f"Pages with no extractable text (likely scanned/image-based): {page_list}"
        )

    if truncated:
        result_parts.append(
            f"[output truncated — extracted {total_chars:,} chars before limit]"
        )

    result_parts.append("")  # blank line before content

    if parts:
        result_parts.extend(parts)
    elif empty_pages:
        result_parts.append(
            "[All requested pages are image-based with no extractable text]"
        )

    return "\n".join(result_parts)


if __name__ == "__main__":
    src: str | IO[bytes] = (
        io.BytesIO(sys.stdin.buffer.read()) if sys.argv[1] == "-" else sys.argv[1]
    )
    sys.stdout.buffer.write(extract(src, sys.argv[2]).encode("utf-8"))
