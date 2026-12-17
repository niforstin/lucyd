"""OCR for ``ocr``, run as a child process the tool can kill.

``tools/ocr.py`` starts ``python -I tools/ocr_text.py <mode> …`` with the
secret-scrubbed environment (``shell._safe_env``) in a process group of its
own, and reads one JSON line per answer from its stdout:

* ``count <pdf>``: ``{"pages": N}``, counted by poppler's ``pdfinfo``;
* ``image <file> <lang>``: ``{"page": 1, "text": …}``;
* ``pdf <pdf> <lang> <page>…``: ``{"page": n, "text": …}`` for each page named,
  rendered by poppler's ``pdftoppm`` and read one at a time, each line written
  as soon as its page is read.

A failure the tool reports as its whole result is the line ``{"error": …}``;
anything else ends the child with a traceback and a non-zero exit. Poppler and
Tesseract, which parse the outside file, are this child's children: they
inherit its scrubbed environment and its process group, which the tool kills
at its deadline. The outside image is decoded (PIL) here too, never in the
daemon.
"""

from __future__ import annotations

import json
import sys

import pdf2image
import pytesseract
from pdf2image.exceptions import (
    PDFInfoNotInstalledError,
    PDFPageCountError,
    PDFSyntaxError,
)
from PIL import Image

# Rasterization resolution for PDF pages. 300 DPI is the OCR sweet spot:
# high enough for accurate recognition, low enough to bound memory/time.
_PDF_DPI = 300

# What poppler raises for a PDF it cannot count or render.
_POPPLER_ERRORS = (PDFInfoNotInstalledError, PDFPageCountError, PDFSyntaxError, OSError)


class _Failed(Exception):
    """A failure the tool reports as its whole result (the message is the result)."""


def _say(**line: object) -> None:
    sys.stdout.write(json.dumps(line) + "\n")
    sys.stdout.flush()


def _recognize(image: Image.Image, lang: str) -> str:
    try:
        return str(pytesseract.image_to_string(image, lang=lang)).strip()
    except pytesseract.TesseractNotFoundError:
        raise _Failed(
            "Error: Tesseract OCR engine not found on this host "
            "(the 'tesseract' binary is not installed)"
        ) from None
    except (pytesseract.TesseractError, OSError, TypeError) as e:
        # TypeError: an image format tesseract does not take (e.g. MPO)
        raise _Failed(f"Error: Tesseract OCR failed: {e}") from None


def _image(path: str, lang: str) -> None:
    try:
        image = Image.open(path)
    except (OSError, Image.DecompressionBombError) as e:
        raise _Failed(f"Error: Cannot open image: {e}") from None
    _say(page=1, text=_recognize(image, lang))


def _pdf(mode: str, path: str, rest: list[str]) -> None:
    try:
        if mode == "count":
            _say(pages=int(pdf2image.pdfinfo_from_path(path)["Pages"]))
            return
        lang, labels = rest[0], [int(n) for n in rest[1:]]
        for label in labels:
            text = ""
            for image in pdf2image.convert_from_path(
                path, dpi=_PDF_DPI, first_page=label, last_page=label
            ):
                text = _recognize(image, lang)
            _say(page=label, text=text)
    except _POPPLER_ERRORS as e:
        raise _Failed(f"Error: Cannot rasterize PDF: {e}") from None


def main(argv: list[str]) -> None:
    mode, path, *rest = argv
    try:
        if mode == "image":
            _image(path, rest[0])
        else:
            _pdf(mode, path, rest)
    except _Failed as e:
        _say(error=str(e))


if __name__ == "__main__":
    main(sys.argv[1:])
