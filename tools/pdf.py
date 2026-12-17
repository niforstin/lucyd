"""PDF reading tool — text extraction with explicit page control.

Replaces the baked-in PDF pipeline that silently extracted text and
fell back to image rendering.  The agent now controls extraction
explicitly: which pages, and gets transparent reporting of page count,
truncation, and scanned (imageless) pages.

The extraction (``tools/pdf_text.py``) runs in a child process killed at
``_TIMEOUT_S``: pypdf is pure Python, and a parser that loops (pypdf 6.19's
truncated-xref loop) would otherwise hold the daemon's event loop, and with
it the HTTP API, the bridges and the healthcheck, for as long as it runs.
``read_pdf`` runs that child for ``pdf_read`` (a file) and for ``web_fetch``
(the bytes of a downloaded PDF), so no outside PDF is parsed in the daemon.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

from . import ToolSpec
from .filesystem import _check_path
from .shell import _safe_env

log = logging.getLogger(__name__)

# The child: ``python -I`` runs it with no script directory on sys.path, so
# tools/*.py cannot shadow a module pypdf imports.
_EXTRACTOR = Path(__file__).with_name("pdf_text.py")

# Seconds one extraction may take: a 250-page PDF reads in well under a minute
# on a modest CPU, even on a busy host; a call past the bound is killed and
# told to read in sections.
_TIMEOUT_S = 300

# A crashed reader's stderr is logged up to its last this many characters:
# the traceback's end, not every warning pypdf printed before it.
_LOGGED_STDERR_CHARS = 4000


class ReaderCrashed(Exception):
    """The reader child exited non-zero; ``str()`` is the last line it printed."""


async def read_pdf(source: Path | bytes, pages: str, *, tool: str, name: str) -> str:
    """The reader's report on a PDF given as a file or as its bytes (sent on the child's stdin).

    Raises ``TimeoutError`` when the child ran past ``_TIMEOUT_S`` (it is
    killed) and ``ReaderCrashed`` when it exited non-zero; both are logged as
    *tool*'s, naming the PDF by *name*.
    """
    data = source if isinstance(source, bytes) else None
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        str(_EXTRACTOR),
        "-" if data is not None else str(source),
        pages,
        stdin=asyncio.subprocess.PIPE
        if data is not None
        else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=_safe_env(),
    )
    try:
        out, errout = await asyncio.wait_for(proc.communicate(data), timeout=_TIMEOUT_S)
    except TimeoutError:
        log.warning("%s: %s took longer than %d s; stopped", tool, name, _TIMEOUT_S)
        raise TimeoutError(
            f"the reader took longer than {_TIMEOUT_S} s and was stopped"
        ) from None
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode != 0:
        text = errout.decode("utf-8", "replace").strip()
        last = text.splitlines()[-1] if text else f"the reader exited {proc.returncode}"
        log.error(
            "%s: the reader exited %d on %s: %s",
            tool,
            proc.returncode,
            name,
            text[-_LOGGED_STDERR_CHARS:],
        )
        raise ReaderCrashed(last)
    return out.decode("utf-8", "replace")


async def tool_pdf_read(file_path: str, pages: str = "") -> str:
    """Read a PDF and extract text from the requested pages."""
    err = _check_path(file_path)
    if err:
        return err

    p = Path(file_path).expanduser()
    if not p.exists():
        return f"Error: File not found: {file_path}"
    if not p.is_file():
        return f"Error: Not a file: {file_path}"

    try:
        return await read_pdf(p.resolve(), pages, tool="pdf_read", name=p.name)
    except TimeoutError:
        return (
            f"Error: Reading this PDF took longer than {_TIMEOUT_S} s and was stopped. "
            "Read it in sections with pages (e.g. '1-20')."
        )
    except ReaderCrashed as e:
        return f"Error: Cannot read PDF: {e}"


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="pdf_read",
        description=(
            "Read a PDF file and extract text content. "
            "Returns page count and extracted text. "
            "Large PDFs are truncated — use pages (e.g. '1-5', '3', '10-20') to read in sections. "
            "Reports which pages have no extractable text (scanned/image-based)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Absolute path to the PDF file",
                },
                "pages": {
                    "type": "string",
                    "description": (
                        "Page range to read, e.g. '1-5', '3', '7-9'. "
                        "Omit to read all pages."
                    ),
                    "default": "",
                },
            },
            "required": ["file_path"],
        },
        function=tool_pdf_read,
    ),
]
