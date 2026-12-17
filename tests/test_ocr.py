"""Tests for the ocr tool (tools/ocr.py and its reader, tools/ocr_text.py).

Validation tests run anywhere (no OCR engine needed). Poppler and Tesseract
are the boundary: the other tests put scripted ``pdfinfo``, ``pdftoppm`` and
``tesseract`` first on PATH, real programs the reader really runs. The
real-OCR test is skipped unless the tesseract binary is present — so it runs
on a host or an image that installs tesseract-ocr but is skipped where only
the pip requirements are installed.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import pathlib
import shutil
import time
from typing import Any

import pytest

from config import Config
from tests.conftest import LoopStall
from tools import ToolRegistry, ocr
from tools.ocr import TOOLS, tool_ocr

_HAVE_BINDINGS = (
    importlib.util.find_spec("pytesseract") is not None
    and importlib.util.find_spec("PIL") is not None
)

# Secret-shaped names the daemon's environment holds; no parser child may see one.
_SECRETS = {"LUCYD_PROBE", "PROBE_API_KEY", "PROBE_BOT_TOKEN"}


def _allow(path: pathlib.Path) -> None:
    from tools.filesystem import _PATH_ALLOW

    _PATH_ALLOW.clear()
    _PATH_ALLOW.append(str(path))


# ── Validation (no OCR engine required) ──────────────────────────


class TestOcrValidation:
    def test_registered(self) -> None:
        assert {t.name for t in TOOLS} == {"ocr"}
        spec = TOOLS[0]
        assert "file_path" in spec.input_schema["properties"]
        assert spec.input_schema["required"] == ["file_path"]

    async def test_path_not_allowed(self) -> None:
        _allow(pathlib.Path("/allowed"))
        result = await tool_ocr("/forbidden/scan.png")
        assert "not allowed" in result.lower()

    async def test_file_not_found(self, tmp_path: object) -> None:
        d = pathlib.Path(str(tmp_path))
        _allow(d)
        result = await tool_ocr(str(d / "nope.png"))
        assert "not found" in result.lower()

    async def test_unsupported_extension(self, tmp_path: object) -> None:
        p = pathlib.Path(str(tmp_path)) / "notes.txt"
        p.write_text("hello")
        _allow(p.parent)
        result = await tool_ocr(str(p))
        assert "unsupported file type" in result.lower()


# ── Scripted poppler and tesseract ───────────────────────────────

_RECORD = """#!/bin/sh
d='@DIR@'
awk 'BEGIN { for (k in ENVIRON) print k }' >> "$d/@NAME@.env"
"""

_PDFINFO = (
    _RECORD
    + """echo "$@" >> "$d/pdfinfo.args"
echo "Pages:          $(cat "$d/pages")"
"""
)

# An 8x8 white PPM on stdout, what pdftoppm answers without an output root.
_PDFTOPPM = (
    _RECORD
    + """if [ "$1" = -v ]; then echo 'pdftoppm version 25.03.0' >&2; exit 0; fi
echo "$@" >> "$d/pdftoppm.args"
if [ -f "$d/broken_ppm" ]; then printf 'P6\\n'; exit 0; fi
printf 'P6\\n8 8\\n255\\n'
head -c 192 /dev/zero | tr '\\000' '\\377'
"""
)

# pytesseract runs `tesseract <input> <output base> -l <lang> txt`.
_TESSERACT = (
    _RECORD
    + """echo "$@" >> "$d/tesseract.args"
echo "$$" > "$d/tesseract.pid"
run=$(($(wc -l < "$d/tesseract.args")))
slow=$(cat "$d/slow_from")
if [ "$slow" -gt 0 ] && [ "$run" -ge "$slow" ]; then exec sleep 60; fi
sleep "$(cat "$d/sleep")"
printf 'page text %s' "$run" > "$2.txt"
"""
)


class FakeOcrBinaries:
    """Scripted ``pdfinfo``, ``pdftoppm`` and ``tesseract`` first on PATH.

    Each run appends its environment's names to ``<name>.env`` and its
    arguments to ``<name>.args``, one line a run. ``pdfinfo`` reports
    ``pages`` pages and ``pdftoppm`` an 8x8 white page (a cut header with
    ``broken_ppm``); ``tesseract`` sleeps ``sleep`` seconds and reads
    ``page text <run>``, except that from run ``slow_from`` (0: never) on
    it sleeps for a minute, so only a kill ends it in time.
    """

    def __init__(self, d: pathlib.Path) -> None:
        self.dir = d
        self.set(pages=5, sleep=0.0, slow_from=0)

    def set(
        self,
        *,
        pages: int | None = None,
        sleep: float | None = None,
        slow_from: int | None = None,
        broken_ppm: bool = False,
    ) -> None:
        for name, value in (
            ("pages", pages),
            ("sleep", sleep),
            ("slow_from", slow_from),
        ):
            if value is not None:
                (self.dir / name).write_text(str(value))
        if broken_ppm:
            (self.dir / "broken_ppm").touch()

    def env(self, name: str) -> set[str]:
        """Every variable name any run of *name* saw."""
        f = self.dir / f"{name}.env"
        return set(f.read_text().split()) if f.exists() else set()

    def args(self, name: str) -> list[list[str]]:
        f = self.dir / f"{name}.args"
        return (
            [line.split() for line in f.read_text().splitlines()] if f.exists() else []
        )

    @property
    def tesseract_pid(self) -> int:
        return int((self.dir / "tesseract.pid").read_text())


@pytest.fixture
def bins(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> FakeOcrBinaries:
    d = tmp_path / "bin"
    d.mkdir()
    for name, body in (
        ("pdfinfo", _PDFINFO),
        ("pdftoppm", _PDFTOPPM),
        ("tesseract", _TESSERACT),
    ):
        script = d / name
        script.write_text(body.replace("@DIR@", str(d)).replace("@NAME@", name))
        script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{d}{os.pathsep}{os.environ['PATH']}")
    return FakeOcrBinaries(d)


def _image(tmp_path: pathlib.Path) -> pathlib.Path:
    from PIL import Image

    p = tmp_path / "scan.png"
    Image.new("RGB", (8, 8), "white").save(p)
    _allow(tmp_path)
    return p


def _pdf(tmp_path: pathlib.Path) -> pathlib.Path:
    p = tmp_path / "scan.pdf"
    p.write_bytes(
        b"%PDF-1.4\n"
    )  # poppler is scripted: only the name and the suffix count
    _allow(tmp_path)
    return p


def _lang(bins: FakeOcrBinaries) -> str:
    """The ``-l`` value of tesseract's last run."""
    args = bins.args("tesseract")[-1]
    return args[args.index("-l") + 1]


def _proc_state(pid: int) -> str | None:
    """The process state letter of *pid*, or None once it is reaped (an unreaped dead one reads ``Z``)."""
    try:
        stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return stat.rsplit(") ", 1)[1].split(" ", 1)[0]


# ── Default language ([tools.ocr] lang) ──────────────────────────


@pytest.fixture
def restore_ocr() -> Any:
    """``configure`` rebinds module state; hand the next test the original."""
    saved_tools, saved_lang = list(ocr.TOOLS), ocr._default_lang
    yield
    ocr.TOOLS[:] = saved_tools
    ocr._default_lang = saved_lang


def _configured(lang: str | None) -> Config:
    tools: dict[str, Any] = {} if lang is None else {"ocr": {"lang": lang}}
    return Config(
        {
            "agent": {"name": "A", "workspace": "/tmp"},
            "user": {"name": "u"},
            "models": {"primary": {"provider": "anthropic", "model": "m"}},
            "tools": tools,
        }
    )


@pytest.mark.skipif(not _HAVE_BINDINGS, reason="pytesseract/PIL not installed")
class TestOcrLanguage:
    """Tesseract is the boundary: the test reads the lang it is handed."""

    async def test_configured_lang_reaches_tesseract(
        self,
        tmp_path: pathlib.Path,
        bins: FakeOcrBinaries,
        restore_ocr: None,
    ) -> None:
        image = _image(tmp_path)
        ocr.configure(config=_configured("fra"))
        result = await tool_ocr(str(image))
        assert _lang(bins) == "fra"
        assert "lang=fra" in result

    async def test_a_call_naming_lang_overrides_the_configured_one(
        self,
        tmp_path: pathlib.Path,
        bins: FakeOcrBinaries,
        restore_ocr: None,
    ) -> None:
        image = _image(tmp_path)
        ocr.configure(config=_configured("fra"))
        await tool_ocr(str(image), lang="deu")
        assert _lang(bins) == "deu"

    async def test_unset_lang_reads_english(
        self,
        tmp_path: pathlib.Path,
        bins: FakeOcrBinaries,
        restore_ocr: None,
    ) -> None:
        image = _image(tmp_path)
        ocr.configure(config=_configured(None))
        await tool_ocr(str(image))
        assert _lang(bins) == "eng"

    def test_the_tool_schema_states_the_configured_default(
        self, restore_ocr: None
    ) -> None:
        ocr.configure(config=_configured("eng+ita"))
        spec = ocr.TOOLS[0]
        assert spec.input_schema["properties"]["lang"]["default"] == "eng+ita"
        assert "'eng+ita'" in spec.input_schema["properties"]["lang"]["description"]
        assert "Default language is 'eng+ita'" in spec.description


# ── Real OCR (needs pytesseract + PIL + tesseract binary) ────────


@pytest.mark.skipif(not _HAVE_BINDINGS, reason="pytesseract/PIL not installed")
class TestOcrEngine:
    async def test_image_ocr(self, tmp_path: object) -> None:
        if shutil.which("tesseract") is None:
            pytest.skip("tesseract binary not installed")
        from PIL import Image, ImageDraw, ImageFont

        p = pathlib.Path(str(tmp_path)) / "hello.png"
        img = Image.new("RGB", (640, 140), "white")
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 56
            )
        except OSError:
            font = ImageFont.load_default()
        draw.text((20, 30), "HELLO OCR", fill="black", font=font)
        img.save(str(p))

        _allow(p.parent)
        result = await tool_ocr(str(p), lang="eng")
        assert "OCR (image" in result
        assert "HELLO" in result.upper()


# ── The reader child: off the event loop, within a bound, without the agent's keys ──


def _registry() -> ToolRegistry:
    reg = ToolRegistry()
    for spec in ocr.TOOLS:
        reg.register(spec, source="builtin")
    return reg


@pytest.mark.skipif(not _HAVE_BINDINGS, reason="pytesseract/PIL not installed")
class TestOcrChildren:
    async def test_ocr_leaves_the_event_loop_free_while_tesseract_runs(
        self,
        tmp_path: pathlib.Path,
        bins: FakeOcrBinaries,
        loop_stall: LoopStall,
    ) -> None:
        image = _image(tmp_path)
        bins.set(sleep=1.0)
        result, took, late = await loop_stall(
            _registry().execute("ocr", {"file_path": str(image)})
        )
        assert "page text 1" in result["text"]
        assert late < 0.25, f"the loop stalled {late:.2f} s of the call's {took:.2f} s"

    async def test_tesseract_past_the_bound_stops_the_call_with_an_error(
        self,
        tmp_path: pathlib.Path,
        bins: FakeOcrBinaries,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        image = _image(tmp_path)
        monkeypatch.setattr(ocr, "_TIMEOUT_S", 2)
        bins.set(slow_from=1)
        start = time.monotonic()
        result = await tool_ocr(str(image))
        assert time.monotonic() - start < 10
        assert (
            result
            == "Error: OCR did not finish within its 2-second bound and was stopped."
        )

    async def test_a_pdf_is_rendered_page_by_page_and_only_the_pages_asked_for(
        self,
        tmp_path: pathlib.Path,
        bins: FakeOcrBinaries,
    ) -> None:
        doc = _pdf(tmp_path)
        bins.set(pages=25)
        result = await tool_ocr(str(doc), pages="3-4")
        rendered = [
            (a[a.index("-f") + 1], a[a.index("-l") + 1]) for a in bins.args("pdftoppm")
        ]
        assert rendered == [("3", "3"), ("4", "4")]
        assert len(bins.args("tesseract")) == 2
        assert result.startswith("OCR (PDF, 2 page(s), lang=eng)"), result
        assert (
            "--- page 3 ---\npage text 1" in result
            and "--- page 4 ---\npage text 2" in result
        )

    async def test_a_pdf_cut_at_the_bound_keeps_the_pages_read_names_the_rest_and_leaves_nothing(
        self,
        tmp_path: pathlib.Path,
        bins: FakeOcrBinaries,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        doc = _pdf(tmp_path)
        monkeypatch.setattr(ocr, "_TIMEOUT_S", 5)
        bins.set(slow_from=2)
        result = await tool_ocr(str(doc))
        assert result.startswith("OCR (PDF, 5 page(s), lang=eng)"), result
        assert "page text 1" in result
        assert (
            "[OCR stopped at its 5-second bound: pages 2-5 were not read; "
            "call ocr again with pages='2-5' for them]"
        ) in result
        # The tesseract run the bound cut has ended, and the page image it was
        # handed is gone. It ends a zombie when nothing reaps the orphan its
        # killed parent leaves: that is PID 1's job (a container entrypoint's
        # bash reaps it; a CI job container's PID 1 may not).
        pid = bins.tesseract_pid
        deadline = time.monotonic() + 5
        while _proc_state(pid) not in (None, "Z") and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert _proc_state(pid) in (None, "Z"), (
            f"tesseract (pid {pid}) is still {_proc_state(pid)!r}"
        )
        page_image = pathlib.Path(bins.args("tesseract")[-1][0])
        assert not page_image.exists(), f"{page_image} was left behind"

    async def test_a_reader_that_crashes_answers_its_last_line(
        self,
        tmp_path: pathlib.Path,
        bins: FakeOcrBinaries,
    ) -> None:
        doc = _pdf(tmp_path)
        bins.set(broken_ppm=True)
        result = await tool_ocr(str(doc), pages="1")
        assert result.startswith("Error: OCR failed: ValueError"), result

    async def test_poppler_and_tesseract_get_none_of_the_daemons_secrets(
        self,
        tmp_path: pathlib.Path,
        bins: FakeOcrBinaries,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for name in _SECRETS:
            monkeypatch.setenv(name, "secret")
        doc = _pdf(tmp_path)
        result = await tool_ocr(str(doc), pages="1")
        assert "page text 1" in result, result
        for binary in ("pdfinfo", "pdftoppm", "tesseract"):
            names = bins.env(binary)
            assert "PATH" in names, f"{binary} did not run"
            assert not names & _SECRETS, (
                f"{binary} inherited {sorted(names & _SECRETS)}"
            )

    async def test_tesseract_on_an_image_gets_none_of_the_daemons_secrets(
        self,
        tmp_path: pathlib.Path,
        bins: FakeOcrBinaries,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for name in _SECRETS:
            monkeypatch.setenv(name, "secret")
        image = _image(tmp_path)
        result = await tool_ocr(str(image))
        assert "page text 1" in result, result
        names = bins.env("tesseract")
        assert "PATH" in names, "tesseract did not run"
        assert not names & _SECRETS, f"tesseract inherited {sorted(names & _SECRETS)}"
