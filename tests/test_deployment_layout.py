"""The deployment-layout keys: where a deployment's files live is configuration.

Five values describe one deployment's workspace and user rather than the
framework, and are ``lucyd.toml`` keys:

- ``[behavior.compaction] diary_dir`` — where the nightly diary turn writes
  ``<date>.md``: the weekly reset's proof that today's diary exists, and the
  agent's own files to the maintenance pass and the quiet-night measure.
- ``[maintain] derived_paths`` — the files the substance gate reads as derived
  output rather than new material.
- ``[agent.context] watched_paths`` — the rebuilt files the turn trailer names
  when one changed after the agent last saw it.
- ``[user] sleep_window`` — the hours a fired scheduled turn is steered not to
  message the user.
- ``[tools.ocr] lang`` — the ocr tool's Tesseract languages when a call names none.

Two guards live here. The shipped example's diary prompt must write where the
example's own reset gate looks, or a deployment copied from it can never pass
the reset. And a sample deployment's lines (``SAMPLE_TOML``, the text an
operator adds to lucyd.toml) must give every consumer the behaviour the
deployment configures.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import importlib.util
import logging
import os
import re
import shutil
import tomllib
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import maintain_state
import metrics
import operations as ops
import plugins as plugins_mod
from config import Config
from lucyd import LucydDaemon
from pipeline import _time_of_day_steer

_REPO = Path(__file__).resolve().parent.parent

# A diary file named in a prompt: ``<dir>/{date}.md``.
_DIARY_FILE_RE = re.compile(r"([\w./-]+)/\{date\}\.md")

# A tool the harvest brief tells the agent to call: ``- <what> -> <tool>``.
_BRIEF_TOOL_RE = re.compile(r"-> ([a-z_]+)")

# The keys a sample deployment's lucyd.toml sets, each under the table of the
# same name there ([tools.ocr] is a new table). display_name, pronouns and
# organization are how the framework's own text names the user; their guard is
# test_deployment_text.
SAMPLE_TOML = """\
[user]
sleep_window = "22:00-08:00"
display_name = "Nicolas"
pronouns = "he/him/his"
organization = "Acme"

[maintain]
derived_paths = [
    "notes/company.md", "notes/offer.md", "notes/sales.md", "notes/marketing.md",
    "notes/workshops.md", "notes/admin.md", "notes/finance.md", "notes/tech.md",
    "notes/nicolas.md",
    "notes/artifacts/", "notes/nicolas/", "notes/assets/",
    "notes/index.md",
]

[behavior.compaction]
diary_dir = "notes/diaries"

[agent.context]
watched_paths = ["notes/artifacts/"]

[tools.ocr]
lang = "eng+deu"
"""
_SAMPLE = tomllib.loads(SAMPLE_TOML)
SAMPLE_DIARY_DIR: str = _SAMPLE["behavior"]["compaction"]["diary_dir"]
SAMPLE_DERIVED_PATHS: list[str] = _SAMPLE["maintain"]["derived_paths"]

# The deployment's ``[tools] enabled`` — kept out of SAMPLE_TOML because the
# consumers of that block merge it over their own ``[tools]``.
SAMPLE_TOOLS_ENABLED: list[str] = [
    "read",
    "write",
    "edit",
    "exec",
    "run_script",
    "web_search",
    "web_fetch",
    "memory_search",
    "memory_get",
    "memory_write",
    "memory_forget",
    "record_episode",
    "session_status",
    "sessions_spawn",
    "load_skill",
    "tts",
    "stt",
    "remind_user",
    "schedule_self_task",
    "list_scheduled",
    "cancel_scheduled",
    "send_message",
    "send_file",
    "pdf_read",
    "ocr",
    "open_board",
    "read_pin",
    "add_pin",
    "move_pin",
    "delete_pin",
]

# Six of those names register no tool: ``stt`` is the whisper plugin's
# *preprocessor*, which ``[tools] enabled`` does not gate, and the five pin
# names belong to a plugin the deployment does not install.
SAMPLE_TOOLS_UNREGISTERED = [
    "stt",
    "open_board",
    "read_pin",
    "add_pin",
    "move_pin",
    "delete_pin",
]


def _merge(into: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Merge TOML tables the way one file holding both would read."""
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(into.get(key), dict):
            _merge(into[key], value)
        else:
            into[key] = value
    return into


def _lock_factory() -> Any:
    """get_session_lock stand-in: a real asyncio.Lock per key."""
    locks: dict[str, asyncio.Lock] = {}

    def factory(key: str) -> asyncio.Lock:
        return locks.setdefault(key, asyncio.Lock())

    return factory


def _reset_pool() -> AsyncMock:
    """An open user session from a prior week, the user quiet for three hours."""
    pool = AsyncMock()
    pool.fetchrow = AsyncMock(
        return_value={
            "id": "sess-old",
            "created_at": _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=9),
        }
    )
    pool.fetchval = AsyncMock(
        return_value=(
            _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(hours=3)
        ).timestamp()
    )
    return pool


# ─── The shipped example ─────────────────────────────────────────


def _example_data(workspace: Path) -> dict[str, Any]:
    data = tomllib.loads((_REPO / "lucyd.toml.example").read_text(encoding="utf-8"))
    # The example's models come from providers.d/*.toml, which the repo ships
    # only as *.example: a primary stub is the one required key it cannot supply.
    data.setdefault("models", {})["primary"] = {"provider": "anthropic", "model": "m"}
    data["agent"]["workspace"] = str(workspace)
    return data


def test_example_diary_prompt_writes_into_the_example_diary_dir(tmp_path: Path) -> None:
    cfg = Config(_example_data(tmp_path), config_dir=tmp_path)
    written = _DIARY_FILE_RE.findall(cfg.diary_prompt)
    assert written, (
        f"the example diary_prompt names no <dir>/{{date}}.md file: {cfg.diary_prompt!r}"
    )
    assert set(written) == {cfg.diary_dir}


@pytest.mark.asyncio
async def test_example_reset_passes_once_the_example_diary_prompt_has_written(
    tmp_path: Path,
) -> None:
    """A deployment copied from the example, reset enabled,
    whose diary turn wrote exactly the file its prompt names."""
    data = _merge(
        _example_data(tmp_path), {"session": {"auto_reset": {"enabled": True}}}
    )
    cfg = Config(data, config_dir=tmp_path)
    (written,) = set(_DIARY_FILE_RE.findall(cfg.diary_prompt))
    diary = tmp_path / written / f"{_dt.datetime.now(cfg.user_tz).date()}.md"
    diary.parent.mkdir(parents=True)
    diary.write_text("today")
    mgr = AsyncMock()
    result = await ops.handle_session_reset(cfg, mgr, _reset_pool(), _lock_factory())
    assert result["outcome"] == "reset"
    mgr.roll_over.assert_awaited_once()


def test_example_enables_every_tool_the_harvest_brief_asks_for(tmp_path: Path) -> None:
    """A deployment copied from the example harvests, so it must hold the tools
    the harvest brief tells the agent to call.

    ``[tools] enabled`` is the registration list: a name missing from it
    registers no tool, the brief still demands the call, and the call is
    refused — the harvest loses whatever that tool was to record.
    """
    cfg = Config(_example_data(tmp_path), config_dir=tmp_path)
    assert cfg.consolidation_enabled, "the example no longer runs the harvest"
    brief = ops._build_harvest_brief(
        "a conversation",
        [],
        [],
        mid_conversation=False,
        pronouns=cfg.user_pronouns,
        organization=cfg.user_organization,
    )
    asked_for = set(_BRIEF_TOOL_RE.findall(brief))
    assert asked_for, f"the brief names no tool to call: {brief!r}"
    assert asked_for <= set(cfg.tools_enabled)


# ─── A deployment's lines reproduce its behaviour ────────────────


def _lucy_config(workspace: Path, data_dir: Path) -> Config:
    base: dict[str, Any] = {
        "agent": {"name": "Lucy", "workspace": str(workspace)},
        "user": {"name": "nicolas", "timezone": "Europe/Vienna"},
        "models": {"primary": {"provider": "anthropic", "model": "m"}},
        "paths": {"data_dir": str(data_dir)},
        "maintain": {"enabled": True},
        "session": {"auto_reset": {"enabled": True, "idle_minutes": 60}},
    }
    return Config(_merge(base, tomllib.loads(SAMPLE_TOML)))


@pytest.fixture
def lucy(tmp_path: Path) -> Config:
    ws = tmp_path / "workspace"
    (ws / "notes" / "diaries").mkdir(parents=True)
    (ws / "memory").mkdir()
    return _lucy_config(ws, tmp_path / "data")


@pytest.mark.asyncio
async def test_the_reset_gate_reads_the_configured_diary_dir(lucy: Config) -> None:
    today = _dt.datetime.now(lucy.user_tz).date().isoformat()
    (lucy.workspace / "memory" / f"{today}.md").write_text("not the diary dir")
    mgr = AsyncMock()
    waiting = await ops.handle_session_reset(lucy, mgr, _reset_pool(), _lock_factory())
    assert waiting["outcome"] == "waiting_for_diary"

    (lucy.workspace / "notes" / "diaries" / f"{today}.md").write_text("the diary")
    reset = await ops.handle_session_reset(lucy, mgr, _reset_pool(), _lock_factory())
    assert reset["outcome"] == "reset"


# A workspace's paths, and how the deployment's lines classify each.
_CHANGED = [
    "AGENTS.md",
    "CONTEXT.md",
    "LEDGER.md",
    "MEMORY.md",
    "USER.md",
    "memory/2026-09-15.md",
    "notes/diaries/2026-09-18.md",
    "notes/company.md",
    "notes/offer.md",
    "notes/sales.md",
    "notes/marketing.md",
    "notes/workshops.md",
    "notes/admin.md",
    "notes/finance.md",
    "notes/tech.md",
    "notes/nicolas.md",
    "notes/artifacts/letter-draft.md",
    "notes/nicolas/hiking.md",
    "notes/assets/how-to/agent-prompts.md",
    "notes/index.md",
    "notes/input/idea.md",
    "notes/dump.md",
    "notes/sales/old.md",
    "notes/artifacts.md",
    "notes/diaries.md",
]
_EXTERNAL = [
    "AGENTS.md",
    "USER.md",
    "memory/2026-09-15.md",
    "notes/company.md",
    "notes/offer.md",
    "notes/sales.md",
    "notes/marketing.md",
    "notes/workshops.md",
    "notes/admin.md",
    "notes/finance.md",
    "notes/tech.md",
    "notes/nicolas.md",
    "notes/artifacts/letter-draft.md",
    "notes/nicolas/hiking.md",
    "notes/assets/how-to/agent-prompts.md",
    "notes/index.md",
    "notes/input/idea.md",
    "notes/dump.md",
    "notes/sales/old.md",
    "notes/artifacts.md",
    "notes/diaries.md",
]
_SUBSTANTIVE = [
    "AGENTS.md",
    "USER.md",
    "memory/2026-09-15.md",
    "notes/input/idea.md",
    "notes/dump.md",
    "notes/sales/old.md",
    "notes/artifacts.md",
    "notes/diaries.md",
]


def test_the_maintenance_pass_classifies_the_workspace(lucy: Config) -> None:
    assert (
        maintain_state.externally_changed(
            _CHANGED,
            frozenset(),
            diary_dir=lucy.diary_dir,
        )
        == _EXTERNAL
    )
    assert (
        maintain_state.substantive_changes(
            _CHANGED,
            frozenset(),
            diary_dir=lucy.diary_dir,
            derived_paths=lucy.maintain_derived_paths,
        )
        == _SUBSTANTIVE
    )


def test_the_watched_files_are_the_builds_not_the_filed_notes(
    lucy: Config,
) -> None:
    """The filed notes the agent greps would crowd its builds out of the
    three-line note."""
    for rel in (
        "notes/artifacts/talk-draft.md",
        "notes/artifacts/letter-draft.pdf",
        "notes/artifacts/slide-images/README.md",
        "notes/sales.md",
        "notes/index.md",
    ):
        (lucy.workspace / rel).parent.mkdir(parents=True, exist_ok=True)
        (lucy.workspace / rel).write_text("x")
    assert maintain_state.watched_files(lucy.workspace, lucy.context_watched_paths) == [
        "notes/artifacts/letter-draft.pdf",
        "notes/artifacts/slide-images/README.md",
        "notes/artifacts/talk-draft.md",
    ]


def test_the_quiet_night_measure_counts_the_diary_as_the_agents(lucy: Config) -> None:
    since = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(hours=24)
    watermark = maintain_state.user_watermark_path(lucy.data_dir)
    maintain_state.record_user_message(watermark, since - _dt.timedelta(days=3))
    diary = lucy.workspace / "notes" / "diaries" / "2026-09-19.md"
    diary.write_text("tonight")
    record = maintain_state.self_writes_path(lucy.data_dir)
    assert (
        maintain_state.user_silent_since(
            lucy.workspace, watermark, record, since, diary_dir=lucy.diary_dir
        )
        is True
    )


def test_fired_turns_get_the_configured_sleeping_window_steer(lucy: Config) -> None:
    steer = (
        " That is his sleeping window (22:00–08:00) — do NOT send a proactive "
        "message now unless it is genuinely urgent; hold it (reschedule for "
        "daytime) or NO_REPLY."
    )
    expected = {
        (21, 59): "It is 21:59 Saturday the user's local time.",
        (22, 0): "It is 22:00 Saturday the user's local time." + steer,
        (23, 30): "It is 23:30 Saturday the user's local time." + steer,
        (7, 59): "It is 07:59 Saturday the user's local time." + steer,
        (8, 0): "It is 08:00 Saturday the user's local time.",
    }
    for (hour, minute), line in expected.items():
        now = _dt.datetime(2026, 9, 19, hour, minute)
        assert (
            _time_of_day_steer(
                now,
                lucy.user_sleep_window,
                pronouns=lucy.user_pronouns,
                silent_token=lucy.silent_token,
            )
            == line
        )


@pytest.mark.asyncio
async def test_the_ocr_reads_the_configured_languages_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through the daemon's own tool setup: configure() receives the deployment's config.

    A scripted ``tesseract`` first on PATH records the arguments the ocr
    tool's reader child hands it (``tesseract <input> <output base> -l <lang> txt``).
    """
    from PIL import Image

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    args_file = tmp_path / "tesseract.args"
    fake = bin_dir / "tesseract"
    fake.write_text(
        f'#!/bin/sh\necho "$@" > "{args_file}"\nprintf Rechnung > "$2.txt"\n'
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    image = tmp_path / "scan.png"
    Image.new("RGB", (8, 8), "white").save(image)
    data = _merge(
        {
            "agent": {"name": "Lucy", "workspace": str(tmp_path)},
            "user": {"name": "nicolas", "timezone": "Europe/Vienna"},
            "models": {"primary": {"provider": "anthropic", "model": "m"}},
            "paths": {"data_dir": str(tmp_path / "data")},
            # "read" as in the deployment's config: ocr checks paths against the filesystem
            # tools' allow-list, which only their configure() sets.
            "tools": {
                "enabled": ["read", "ocr"],
                "filesystem": {"allowed_paths": [str(tmp_path)]},
            },
        },
        tomllib.loads(SAMPLE_TOML),
    )
    daemon = LucydDaemon(Config(data, config_dir=tmp_path))
    daemon.session_mgr = MagicMock()
    daemon._init_tools()
    (schema,) = [t for t in daemon.tool_registry.get_schemas() if t["name"] == "ocr"]
    assert schema["input_schema"]["properties"]["lang"]["default"] == "eng+deu"
    result = await daemon.tool_registry.execute("ocr", {"file_path": str(image)})
    assert "Rechnung" in result["text"]
    args = args_file.read_text().split()
    assert args[args.index("-l") + 1] == "eng+deu"


def _install_the_plugins(plugins_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The two plugin files the deployment installs, each with a .toml that activates it."""
    plugins_dir.mkdir(parents=True)
    for name in ("elevenlabs", "whisper"):
        shutil.copy(_REPO / "plugins.d" / f"{name}.py", plugins_dir / f"{name}.py")
    monkeypatch.setenv("LUCYD_TEST_TTS_KEY", "k")
    monkeypatch.setenv("LUCYD_TEST_STT_KEY", "k")
    (plugins_dir / "elevenlabs.toml").write_text(
        'api_key_env = "LUCYD_TEST_TTS_KEY"\ndefault_voice_id = "v"\n'
    )
    (plugins_dir / "whisper.toml").write_text(
        'backend = "openai"\n\n[openai]\napi_key_env = "LUCYD_TEST_STT_KEY"\n'
    )


def test_the_enabled_list_registers_the_tools_the_deployment_runs_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """24 tools, one preprocessor, and one line naming what registers
    nothing — through the daemon's own tool setup, on the shipped plugin files."""
    # The plugin files declare a Prometheus metric at import; the suite has
    # already imported both under their own names, and a second registration
    # of the same metric raises. Load them as a deployment with metrics off.
    monkeypatch.setattr(metrics, "ENABLED", False)
    monkeypatch.setattr(plugins_mod, "_plugin_state", {})
    _install_the_plugins(tmp_path / "plugins.d", monkeypatch)
    (tmp_path / "workspace").mkdir()
    data = _merge(
        {
            "agent": {"name": "Lucy", "workspace": str(tmp_path / "workspace")},
            "user": {"name": "nicolas", "timezone": "Europe/Vienna"},
            "models": {"primary": {"provider": "anthropic", "model": "m"}},
            "paths": {"data_dir": str(tmp_path / "data")},
            "http": {"download_dir": str(tmp_path / "downloads")},
            "tools": {
                "enabled": SAMPLE_TOOLS_ENABLED,
                "filesystem": {"allowed_paths": [str(tmp_path)]},
                "web_search": {
                    "provider": "brave",
                    "api_key_env": "LUCYD_TEST_TTS_KEY",
                },
            },
        },
        tomllib.loads(SAMPLE_TOML),
    )
    daemon = LucydDaemon(Config(data, config_dir=tmp_path))
    daemon.session_mgr = MagicMock()
    daemon.pool = MagicMock()  # run() always creates the pool before _init_tools

    with caplog.at_level(logging.INFO):
        daemon._init_tools()

    assert sorted(daemon.tool_registry.tool_names) == sorted(
        set(SAMPLE_TOOLS_ENABLED) - set(SAMPLE_TOOLS_UNREGISTERED)
    )
    assert len(daemon.tool_registry.tool_names) == 24
    assert [pp.name for pp in daemon._preprocessors] == ["stt"]
    (warning,) = [
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    ]
    for name in SAMPLE_TOOLS_UNREGISTERED:
        assert name in warning


def test_loading_a_plugin_file_writes_no_bytecode_beside_it(tmp_path: Path) -> None:
    """A test that imports a plugin from a checkout leaves it as it found it:
    the suite runs with bytecode writing off (tests/conftest.py)."""
    src = tmp_path / "plugins.d" / "probe.py"
    src.parent.mkdir()
    src.write_text("TOOLS: list[object] = []\n")
    spec = importlib.util.spec_from_file_location("bytecode_probe_plugin", src)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert not (src.parent / "__pycache__").exists()
