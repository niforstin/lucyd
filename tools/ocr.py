"""OCR tool — extract text from images and scanned PDFs via Tesseract.

``pdf_read`` only returns a PDF's embedded text layer; scanned or
photographed documents have none, and ``pdf_read`` reports those pages as
"scanned/image-based". This tool fills that gap: it rasterizes the input
and runs Tesseract over it.

* Images (PNG/JPG/TIFF/...) are OCR'd directly.
* PDFs are counted with poppler's ``pdfinfo``, then rendered (``pdf2image``)
  and OCR'd one page at a time, only the pages a call asks for, honouring
  the same ``pages`` range syntax as ``pdf_read``: one page image is in
  memory at a time, and ``pages`` limits the work.

The work runs in a child, ``python -I tools/ocr_text.py``, started with the
secret-scrubbed environment (``shell._safe_env``) and a temporary directory
of its own in a process group of its own: poppler, Tesseract and PIL parse
the outside file there, out of reach of the daemon's keys, and the event
loop keeps serving the HTTP API, bridges and healthcheck meanwhile. A call
has one deadline, ``_TIMEOUT_S``, at which the group is killed. The child
answers a page at a time, so a PDF cut at the deadline returns the pages it
read and names the rest as ``pages``.

A call that names no ``lang`` reads in ``[tools.ocr] lang``, set by
``configure``; the tool schema states that default to the model.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import sys
import tempfile
import time
from collections.abc import AsyncGenerator, Awaitable
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, TypeVar

from . import ToolSpec
from .filesystem import _check_path
from .pdf_text import parse_page_range
from .shell import _safe_env

if TYPE_CHECKING:
    from config import Config

log = logging.getLogger(__name__)

T = TypeVar("T")

# Tesseract languages for a call that names none: [tools.ocr] lang, set by
# configure(); unconfigured, the one every tesseract install carries.
_default_lang: str = "eng"

# Upper bound on characters returned per call (matches pdf_read).
_MAX_CHARS = 100_000

# Seconds one call may take. A 25-page scan takes a few minutes at `eng`
# (~9 s a page at 300 DPI on a modest CPU); with two languages (`eng+deu`) a
# page can take ~23 s on a loaded host. A longer document is read over calls.
_TIMEOUT_S = 600

# The child; ``python -I`` runs it with no script directory on sys.path, so
# tools/*.py cannot shadow a module pdf2image, pytesseract or PIL imports.
_READER = Path(__file__).with_name("ocr_text.py")

# Bytes one line of the child may hold: a page's text as JSON (a non-ASCII
# character escaped to 6 bytes) up to ten times the whole cap. A longer
# line fails the call.
_LINE_LIMIT = 60 * _MAX_CHARS

# A crashed reader's stderr is logged up to its last this many characters.
_LOGGED_STDERR_CHARS = 4000

_IMAGE_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".gif",
    ".pnm",
}


class _Line(TypedDict, total=False):
    """One answer of the reader: an error, a page count, or a page's text."""

    error: str
    pages: int
    page: int
    text: str


class _Stopped(Exception):
    """The call's deadline passed: the reader was killed at it."""


class _Failed(Exception):
    """A failure the tool reports as its whole result (the message is the result)."""


def configure(config: Config | None = None, **_: object) -> None:
    global _default_lang
    if config is None:
        return
    _default_lang = config.ocr_lang
    TOOLS[:] = [_ocr_spec(_default_lang)]


async def tool_ocr(file_path: str, lang: str = "", pages: str = "") -> str:
    """OCR an image or scanned PDF into text via Tesseract; ``lang`` "" = the configured default."""
    lang = lang or _default_lang
    err = _check_path(file_path)
    if err:
        return err

    p = Path(file_path).expanduser()
    if not p.exists():
        return f"Error: File not found: {file_path}"
    if not p.is_file():
        return f"Error: Not a file: {file_path}"

    suffix = p.suffix.lower()
    if suffix != ".pdf" and suffix not in _IMAGE_EXTS:
        return (
            f"Error: Unsupported file type for OCR: {suffix or '(none)'} "
            "— use an image (PNG/JPG/TIFF/...) or a PDF"
        )
    deadline = time.monotonic() + _TIMEOUT_S
    # The child's TMPDIR: what tesseract's binding leaves in it when the
    # child is killed at the deadline goes with it.
    with tempfile.TemporaryDirectory(prefix="lucyd-ocr-") as tmp:
        try:
            if suffix == ".pdf":
                return await _ocr_pdf(p.resolve(), lang, pages, tmp, deadline)
            return await _ocr_image(p.resolve(), lang, tmp, deadline)
        except _Failed as e:
            return str(e)


async def _within(awaitable: Awaitable[T], deadline: float) -> T:
    """*awaitable*, unless the call's deadline passes first (``_Stopped``)."""
    left = deadline - time.monotonic()
    if left <= 0:
        raise _Stopped
    try:
        return await asyncio.wait_for(awaitable, left)
    except TimeoutError:
        raise _Stopped from None


async def _read(args: list[str], tmp: str, deadline: float) -> AsyncGenerator[_Line]:
    """Run the reader with *args* and yield its answers as they come.

    Raises ``_Failed`` with the reader's error line, or with its last stderr
    line when it crashed; ``_Stopped`` when the deadline passes first. The
    reader's process group is killed on the way out (the deadline, an error,
    or a caller that stops reading).
    """
    err_path = Path(tmp) / "reader.err"
    with err_path.open("wb") as err:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            str(_READER),
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=err,
            env={**_safe_env(), "TMPDIR": tmp},
            start_new_session=True,
            limit=_LINE_LIMIT,
        )
    assert proc.stdout is not None  # stdout=PIPE above
    try:
        while True:
            try:
                raw = await _within(proc.stdout.readline(), deadline)
                if not raw:
                    break
                line: _Line = json.loads(raw)
            except ValueError as e:  # a line past _LINE_LIMIT, or not the reader's JSON
                raise _Failed(f"Error: OCR failed: {e}") from None
            if "error" in line:
                raise _Failed(line["error"])
            yield line
        rc = await _within(proc.wait(), deadline)
    finally:
        if proc.returncode is None:  # not reaped, so its group id is still its own
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()
    if rc != 0:
        text = err_path.read_text("utf-8", "replace").strip()
        last = text.splitlines()[-1] if text else f"the reader exited {rc}"
        log.error(
            "ocr: the reader exited %d on %s: %s",
            rc,
            Path(args[1]).name,
            text[-_LOGGED_STDERR_CHARS:],
        )
        raise _Failed(f"Error: OCR failed: {last}")


async def _ocr_image(p: Path, lang: str, tmp: str, deadline: float) -> str:
    text = ""
    try:
        async with contextlib.aclosing(
            _read(["image", str(p), lang], tmp, deadline)
        ) as lines:
            async for line in lines:
                text = line["text"]
    except _Stopped:
        log.warning("ocr: %s took longer than %d s; stopped", p.name, _TIMEOUT_S)
        return f"Error: OCR did not finish within its {_TIMEOUT_S}-second bound and was stopped."
    return _report(
        f"OCR (image, lang={lang})",
        [text] if text else [],
        [] if text else [1],
        truncated_at=None,
        rest=[],
    )


async def _ocr_pdf(p: Path, lang: str, pages: str, tmp: str, deadline: float) -> str:
    total = 0
    try:
        async with contextlib.aclosing(
            _read(["count", str(p)], tmp, deadline)
        ) as lines:
            async for line in lines:
                total = line["pages"]
    except _Stopped:
        return f"Error: OCR did not finish within its {_TIMEOUT_S}-second bound and was stopped."
    if total == 0:
        return "PDF has 0 pages."
    if pages:
        indices, parse_err = parse_page_range(pages, total)
        if parse_err:
            return parse_err
        if not indices:
            return f"Error: Requested pages are out of range (PDF has {total} pages)"
    else:
        indices = list(range(total))

    labels = [i + 1 for i in indices]
    multi = len(labels) > 1
    parts: list[str] = []
    empty: list[int] = []
    total_chars = 0
    truncated_at: int | None = None
    rest: list[int] = []
    read = 0
    try:
        async with contextlib.aclosing(
            _read(["pdf", str(p), lang, *map(str, labels)], tmp, deadline),
        ) as lines:
            async for line in lines:
                label, text = line["page"], line["text"]
                read += 1
                if not text:
                    empty.append(label)
                    continue
                if total_chars + len(text) > _MAX_CHARS:
                    remaining = _MAX_CHARS - total_chars
                    if remaining > 0:
                        if multi:
                            parts.append(f"--- page {label} ---")
                        parts.append(text[:remaining])
                    parts.append(f"[truncated at {_MAX_CHARS:,} chars]")
                    truncated_at = total_chars
                    break
                if multi:
                    parts.append(f"--- page {label} ---")
                parts.append(text)
                total_chars += len(text)
    except _Stopped:
        rest = labels[read:]
        log.warning(
            "ocr: %s took longer than %d s; stopped with %d of %d pages read",
            p.name,
            _TIMEOUT_S,
            read,
            len(labels),
        )

    if rest and not parts and not empty:
        return (
            f"Error: OCR did not finish page {rest[0]} within its {_TIMEOUT_S}-second bound "
            "and was stopped."
        )
    return _report(
        f"OCR (PDF, {len(indices)} page(s), lang={lang})",
        parts,
        empty,
        truncated_at=truncated_at,
        rest=rest,
    )


def _report(
    header: str,
    parts: list[str],
    empty: list[int],
    *,
    truncated_at: int | None,
    rest: list[int],
) -> str:
    """The tool's result: header, notes on empty, truncated and unread pages, then the text."""
    result_parts = [header]
    if empty:
        result_parts.append(
            "Pages with no recognizable text: " + ", ".join(str(n) for n in empty)
        )
    if truncated_at is not None:
        result_parts.append(f"[output truncated — {truncated_at:,} chars before limit]")
    if rest:
        span = _span(rest)
        result_parts.append(
            f"[OCR stopped at its {_TIMEOUT_S}-second bound: pages {span} were not read; "
            f"call ocr again with pages='{span}' for them]"
        )
    result_parts.append("")  # blank line before content
    if parts:
        result_parts.extend(parts)
    else:
        result_parts.append("[OCR found no recognizable text in the file]")
    return "\n".join(result_parts)


def _span(labels: list[int]) -> str:
    """Page numbers in ``pages`` syntax: ``[2, 3, 4, 7]`` → ``'2-4,7'``."""
    runs: list[list[int]] = []
    for n in labels:
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def _ocr_spec(default_lang: str) -> ToolSpec:
    """The ocr tool as the model sees it, stating *default_lang* as the default."""
    return ToolSpec(
        name="ocr",
        description=(
            "Optical character recognition — extract text from an image "
            "(PNG/JPG/TIFF/etc.) or a scanned/image-based PDF using Tesseract. "
            "Use this when pdf_read reports a page is 'scanned/image-based' with "
            "no extractable text, or for photos/screenshots of text. "
            f"Default language is '{default_lang}'; pass lang for others "
            "(e.g. 'eng', 'deu', 'fra'). For PDFs, pass pages (e.g. '1-5') to limit work."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Absolute path to the image or PDF to OCR",
                },
                "lang": {
                    "type": "string",
                    "description": (
                        "Tesseract language code(s), '+'-joined. "
                        f"Default '{default_lang}'. Examples: 'eng', 'deu', 'eng+fra'."
                    ),
                    "default": default_lang,
                },
                "pages": {
                    "type": "string",
                    "description": (
                        "For PDFs only: page range like '1-5', '3', '7-9'. "
                        "Omit to OCR all pages."
                    ),
                    "default": "",
                },
            },
            "required": ["file_path"],
        },
        function=tool_ocr,
    )


TOOLS: list[ToolSpec] = [_ocr_spec(_default_lang)]
