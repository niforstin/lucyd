"""State and change-detection helpers for the self-maintenance heartbeat.

The ``/maintain`` heartbeat (operations.py::handle_maintain) runs a periodic
self-maintenance pass as a ``system:maintenance`` LLM turn. This module owns
the small amount of framework-managed state and the change detection the pass
needs to orient itself:

- ``MaintainState`` — the on-disk marker (when the last pass started and when
  it finished) round-tripped through ``<data_dir>/maintain/state.json``. Read
  at the start of every call; written only after a pass actually dispatches.
- ``changed_workspace_files`` — workspace ``*.md`` files (memory/diary,
  MEMORY.md, USER.md, the whole notes vault, …) with an mtime newer than the
  last pass.
- ``facts_created_since`` — structured facts inserted since the last pass.
- ``idle_minutes_since_user`` — minutes since the last ``user:<name>`` message.
  The idle gate reads it, and the brief reports it so the pass knows how long
  the quiet stretch has run.
- ``record_user_message`` / ``load_user_watermark`` / ``displayed_idle_minutes``
  — receipt-time record of the user's last real message. Survives the nightly
  compaction that hard-deletes the message rows the DB measure reads, so the
  brief's rendered "last messaged" line stays true on long-quiet stretches.
- ``user_silent_since`` — whether anything from the user arrived after an
  instant: neither a message nor a workspace file the agent did not write
  itself. The nightly diary turn states it (``pipeline._quiet_night_cue``).
- ``record_self_write`` / ``own_writes`` — the agent's own-write record: the
  mtime each of its ``write``/``edit`` calls left on a workspace file, kept in
  ``<data_dir>/maintain/self-writes.json``, and which files still carry it.
  The identity-change cue (``context.ContextBuilder.stable_changed_since``),
  ``externally_changed`` and the turn trailer's watched files
  (``watched_files``) read it, so a file the agent wrote itself is not "changed by
  someone else".
- ``read_instruction_files`` / ``diff_instruction_files`` /
  ``save_instruction_snapshots`` — the four instruction files as the previous
  pass saw them, copied to ``<data_dir>/maintain/snapshots/`` after every real
  pass, so a flagged one is handed over as a unified diff and one touched
  without an edit is not a change at all.
- ``twin_walk_path`` / ``load_twin_walk`` / ``save_twin_walk`` — where the
  walk over the agent's facts for older near-twins (``memory.fact_twins``) resumes,
  kept in ``<data_dir>/maintain/twin-walk.json``.
- ``held_neighbours_path`` — the fact ids the user's turns' ``memory_write``
  results listed and left live, kept in ``<data_dir>/maintain/held-neighbours.json``
  until a maintenance turn's close has asked about them
  (``pipeline.MessagePipeline._neighbours_check``).
- ``gone_paths_asked_path`` — the ids of the facts naming a gone workspace
  path that a maintenance turn's close asked about, in
  ``<data_dir>/maintain/gone-paths-asked.json``: each is asked once
  (``pipeline.MessagePipeline._gone_paths_check``).
- ``load_fact_ids`` / ``save_fact_ids`` — read and write either id list.

The pass-time brief header (built in operations.py) consumes these.
"""

from __future__ import annotations

import datetime as _dt
import difflib
import fnmatch
import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import asyncpg

log = logging.getLogger("lucyd")

# Workspace files the pass cares about: Markdown memory artefacts. Skill
# bundles, the avatar, and binary assets are out of scope for the diff.
_WORKSPACE_GLOB = "*.md"
_WORKSPACE_SUBDIRS = ("memory", "notes")

# Sub-second precision matters: the completion instant is the cutoff for the
# next pass's diff, and a pass can write its last file in the same second it
# finishes. Flooring to whole seconds would put that write back above the
# cutoff — the exact leak this marker closes.
_ISO_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"

# Workspace files the agent's own scheduled passes author, so seeing them
# "changed" says only that a pass ran — never that there is new material to
# work on. ``LEDGER.md`` (the ask-ledger at the workspace root,
# ``operations._LEDGER_RELPATH``) is written by the maintenance pass itself;
# ``MEMORY.md``, ``CONTEXT.md`` and the dated diaries under
# ``[behavior.compaction] diary_dir`` (the callers' *diary_dir*) are what the
# daily diary/compaction turn writes. Everything else under the workspace —
# above all the notes vault, which the user and any process the deployment
# runs write into — was written by someone else and is shown to the pass as
# such, unless it is still exactly as the agent's own write/edit left it
# (``own_writes``).
_SELF_AUTHORED = frozenset(
    {
        "MEMORY.md",
        "CONTEXT.md",
        "LEDGER.md",
    }
)

# The instruction files: SOUL.md and AGENTS.md are the persona files a
# deployment loads into every turn, MAINTAIN.md is the protocol the pass is
# reading, TOOLS.md is the generated catalog. When one is flagged as changed
# the agent holds the *current* text and never the previous one, so it cannot
# tell a change it reconciled a pass earlier from a new one (a second edit
# minutes after the first reads as "already reconciled"), and a change with no
# changelog line (TOOLS.md, regenerated by the daemon) has no record anywhere.
# A copy of each file as the last pass saw it is what makes the delta
# renderable — and what tells a file touched without an edit apart from a
# changed one.
INSTRUCTION_FILES = ("SOUL.md", "AGENTS.md", "TOOLS.md", "MAINTAIN.md")
# Workspace files that move without anything from the user: MAINTAIN.md is the
# operator's protocol for the pass (its changelog grows with every edit to it),
# TOOLS.md the catalog the daemon regenerates at startup. ``user_silent_since``
# does not count them. The vault's department notes are deliberately not here:
# once a note of the user's in ``input/`` is filed away, the note it was filed into is
# the only trace it leaves.
_NOT_FROM_THE_USER = frozenset({"MAINTAIN.md", "TOOLS.md"})
# Unified-diff context: two lines locate a hunk inside a file the agent already
# holds in full; more would quote the file back at it.
_DIFF_CONTEXT_LINES = 2


@dataclass(frozen=True)
class MaintainState:
    """Framework-managed marker for the maintenance heartbeat.

    Two instants, because the pass asks two different questions of its own
    history:

    - ``last_pass_at`` — when the previous pass *started*. Drives the
      ``quiet_hours`` cadence gate, so a pass's own duration can't push the
      window past the next cron slot, and is what the brief reports back.
    - ``last_pass_completed_at`` — when it *finished*, and so the cutoff for
      the diff (see ``diff_since``).

    Both are ``None`` on first run (no state file yet, or an unreadable/blank
    marker), which the pass treats as "first pass".
    """

    last_pass_at: _dt.datetime | None
    last_pass_completed_at: _dt.datetime | None

    @property
    def diff_since(self) -> _dt.datetime | None:
        """Cutoff for the workspace-file and fact diffs.

        A pass writes throughout its own run — facts it harvests, its ledger,
        any workspace file its MAINTAIN.md has it edit. All of that is
        stamped before it finishes, so measuring the next fire against the
        completion instant is what stops a pass waking its successor with its
        own output.

        A marker holding only a start instant still proves the pass saw
        everything before it, so that is the correct — merely more
        conservative — cutoff: the pass's own writes land after it and get
        shown once more. ``None`` only when no pass has ever run, where there
        is nothing to diff against.
        """
        return self.last_pass_completed_at or self.last_pass_at


def state_path(data_dir: Path) -> Path:
    """Resolve the heartbeat state file under the agent's data dir."""
    return data_dir / "maintain" / "state.json"


def load_state(path: Path) -> MaintainState:
    """Read the heartbeat marker. Missing/invalid → first-run (``None``)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError) as e:
        log.debug("maintain: state file unavailable (%s): %s", path, e)
        return MaintainState(last_pass_at=None, last_pass_completed_at=None)
    return MaintainState(
        last_pass_at=_read_instant(data, "last_pass_at"),
        last_pass_completed_at=_read_instant(data, "last_pass_completed_at"),
    )


def _read_instant(data: dict[str, object], key: str) -> _dt.datetime | None:
    """One ISO8601 UTC instant out of the marker payload, or ``None``."""
    raw = data.get(key)
    if not isinstance(raw, str):
        return None
    return _parse_iso_utc(raw)


def save_last_pass(
    path: Path,
    *,
    started: _dt.datetime,
    completed: _dt.datetime,
) -> None:
    """Persist both pass instants atomically. Called only after a real pass."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "last_pass_at": format_iso_utc(started),
            "last_pass_completed_at": format_iso_utc(completed),
        }
    )
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def changed_workspace_files(
    workspace: Path,
    since: _dt.datetime | None,
) -> list[str]:
    """Workspace ``*.md`` files modified since *since*.

    Root files plus everything under ``memory/`` and ``notes/``, subfolders
    included. ``since=None`` (first pass) returns every file — there is no
    prior marker to diff against, so the whole set is "new" to this pass.
    Paths are returned relative to *workspace*, sorted.
    """
    if not workspace.is_dir():
        return []
    cutoff = since.timestamp() if since is not None else None
    found: list[str] = []
    for path in _iter_workspace_md(workspace):
        try:
            mtime = path.stat().st_mtime
        except OSError as e:
            log.warning("maintain: failed to stat %s: %s", path, e)
            continue
        if cutoff is None or mtime > cutoff:
            found.append(str(path.relative_to(workspace)))
    return sorted(found)


def _iter_workspace_md(workspace: Path) -> list[Path]:
    """Markdown files at the workspace root and anywhere under the tracked subdirs.

    The notes vault has subfolders, which a top-level glob of each tracked
    subdir would never see. Hidden directories are pruned before they are
    entered: Obsidian's ``.trash`` and ``.obsidian`` hold Markdown that is not
    new material, and the vault's own ``.git`` is not worth walking.
    """
    paths: list[Path] = [p for p in workspace.glob(_WORKSPACE_GLOB) if p.is_file()]
    for sub in _WORKSPACE_SUBDIRS:
        sub_dir = workspace / sub
        if not sub_dir.is_dir():
            continue
        for root, dirs, files in os.walk(sub_dir):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            paths.extend(
                Path(root) / f
                for f in files
                if fnmatch.fnmatch(f, _WORKSPACE_GLOB) and (Path(root) / f).is_file()
            )
    return paths


def externally_changed(
    changed_files: list[str],
    own: frozenset[str],
    *,
    diary_dir: str,
) -> list[str]:
    """Subset of *changed_files* that someone other than the agent wrote.

    Used to decide whether a heartbeat fire has real material to work on. A fire
    whose only "changes" are the agent's own ledger and the nightly diary's
    rewrites has nothing new in it — see ``_SELF_AUTHORED``; the diary's files
    are everything under *diary_dir* (``[behavior.compaction] diary_dir``).
    *own* names the files still exactly as the agent's own ``write``/``edit``
    left them (``own_writes``): USER.md is the agent's to edit in conversation,
    and a note it drops into ``notes/input/`` is its own, but neither has a
    name that says so.
    """
    diary_prefix = f"{diary_dir}/"
    return [
        f
        for f in changed_files
        if f not in _SELF_AUTHORED and not f.startswith(diary_prefix) and f not in own
    ]


def substantive_changes(
    changed_files: list[str],
    own: frozenset[str],
    *,
    diary_dir: str,
    derived_paths: list[str],
) -> list[str]:
    """Subset of *changed_files* that can give a maintenance pass work to do.

    ``externally_changed`` answers "who wrote it" and drives the brief, which
    still names every file someone else touched. This answers the narrower
    question the substance gate asks — "is there new material here?" — and
    also drops *derived_paths* (``[maintain] derived_paths``): files another
    process derives from material the agent already has, such as a notes
    keeper's filed notes and builds, which give a pass nothing to act on while
    the indexer carries their words into recall anyway. An entry ending in
    ``/`` covers the directory beneath it, any other names one file — so a
    drop zone or an answers page beside the derived files still counts.
    """
    derived_files = frozenset(p for p in derived_paths if not p.endswith("/"))
    derived_dirs = tuple(p for p in derived_paths if p.endswith("/"))
    return [
        f
        for f in externally_changed(changed_files, own, diary_dir=diary_dir)
        if f not in derived_files and not f.startswith(derived_dirs)
    ]


def self_writes_path(data_dir: Path) -> Path:
    """Resolve the agent's own-write record under the agent's data dir."""
    return data_dir / "maintain" / "self-writes.json"


def record_self_write(
    path: Path,
    workspace: Path,
    written: Path,
    mtime_ns: int,
) -> None:
    """Record that the agent's own ``write``/``edit`` left *written* at *mtime_ns*.

    The change detectors measure mtimes, so without this the agent's own edit of an
    agent-writable file reads as someone else's: the next turn is told USER.md
    "changed after your last turn", and the next ``/maintain`` fire dispatches
    a paid pass on it. The record is persisted, because the writer and the
    reader are often apart by a restart — the nightly diary turn writes, and
    the next user message may arrive after a deploy.

    Keyed by the workspace-relative name the detectors use; a file outside
    *workspace* is not recorded, since no detector looks there. Every call
    also drops the entries whose file no longer carries the recorded mtime
    (deleted, or written since by someone else), so the record never holds
    more than one entry per workspace file its write was the last to touch.

    The filesystem tools call this, and ``tools.filesystem.ChildWriteGuard``
    for what an ``exec`` or ``run_script`` child wrote under ``[agent.context]
    watched_paths``. Any other file a child writes is not recorded and reads
    as someone else's change.

    A failed write is logged and swallowed, like ``record_user_message``:
    losing one entry only makes the agent's write read as someone else's, and must
    never fail the tool call that already wrote the file.
    """
    try:
        name = str(Path(os.path.abspath(written)).relative_to(workspace))
    except ValueError:
        return
    record = _load_self_writes(path)
    kept = {n: m for n, m in record.items() if _left_as_written(workspace, n, record)}
    kept[name] = mtime_ns
    payload = json.dumps(kept, sort_keys=True)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(path)
    except OSError as e:
        log.warning(
            "maintain: failed to record the agent's own write of %s (%s): %s "
            "— the change will read as someone else's",
            name,
            path,
            e,
        )


def own_writes(workspace: Path, self_writes: Path, names: list[str]) -> frozenset[str]:
    """The files among *names* still exactly as the agent's own write left them.

    Read from the own-write record at *self_writes* (``record_self_write``). A
    file changed after the agent's write carries a different mtime and is not
    its own any more, so an operator, NFS/SMB or keeper edit on top of it
    still counts.
    """
    record = _load_self_writes(self_writes)
    return frozenset(n for n in names if _left_as_written(workspace, n, record))


def _left_as_written(workspace: Path, name: str, record: dict[str, int]) -> bool:
    """Whether workspace file *name* still carries the mtime the agent's last write left.

    The one test of "the agent wrote it", shared by the readers (``own_writes``) and
    the record's own pruning.
    """
    recorded = record.get(name)
    if recorded is None:
        return False
    try:
        return (workspace / name).stat().st_mtime_ns == recorded
    except FileNotFoundError:
        return False
    except OSError as e:
        log.warning(
            "maintain: failed to stat %s for the own-write check: %s",
            workspace / name,
            e,
        )
        return False


def _load_self_writes(path: Path) -> dict[str, int]:
    """Read the own-write record. Missing/invalid → empty: nothing is the agent's."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
        log.debug("maintain: own-write record unavailable (%s): %s", path, e)
        return {}
    if not isinstance(data, dict):
        log.warning(
            "maintain: own-write record %s is not a JSON object — ignored", path
        )
        return {}
    return {name: mtime for name, mtime in data.items() if isinstance(mtime, int)}


def watched_files(workspace: Path, watched_paths: Sequence[str]) -> list[str]:
    """The files *watched_paths* names that exist, relative to *workspace*.

    *watched_paths* is ``[agent.context] watched_paths``: an entry ending in
    ``/`` covers every file beneath that directory, any other names one file.
    Any kind of file — a build can be a ``.docx`` or a ``.pdf`` beside its
    text. Hidden directories and files are skipped, as the workspace walk
    skips them. The turn trailer (``pipeline._changed_since_seen``) reads
    these, and ``tools.filesystem.ChildWriteGuard`` records the ones a child
    of the agent's writes.
    """
    found: set[str] = set()
    for entry in watched_paths:
        target = workspace / entry
        if not entry.endswith("/"):
            if target.is_file():
                found.add(entry)
            continue
        for root, dirs, files in os.walk(target):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            found.update(
                (Path(root) / f).relative_to(workspace).as_posix()
                for f in files
                if not f.startswith(".")
            )
    return sorted(found)


def snapshot_dir(data_dir: Path) -> Path:
    """Where the instruction files are copied at the end of every real pass."""
    return data_dir / "maintain" / "snapshots"


def held_dir(data_dir: Path) -> Path:
    """Where a child's write the guard undid or put back is kept.

    ``tools.filesystem.ChildWriteGuard`` puts each one under a directory per
    undo, named by its UTC time, at its workspace-relative path.
    """
    return data_dir / "maintain" / "held"


def read_instruction_files(workspace: Path) -> dict[str, str]:
    """Current text of each instruction file present in *workspace*.

    A missing file is simply absent — a workspace need not carry all four —
    and an unreadable one is logged and skipped, so one bad file cannot stop
    the pass.
    """
    texts: dict[str, str] = {}
    for name in INSTRUCTION_FILES:
        path = workspace / name
        try:
            texts[name] = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            continue
        except OSError as e:
            log.warning("maintain: failed to read %s: %s", path, e)
    return texts


def diff_instruction_files(
    snapshots: Path,
    current: dict[str, str],
    changed_files: list[str],
) -> tuple[list[str], dict[str, str]]:
    """Resolve the flagged instruction files against the previous pass's copies.

    Returns ``(changed_files, diffs)``. The list comes back with every
    instruction file whose text is line-for-line identical to its snapshot
    removed: the flag is mtime-based, and a file touched without an edit is
    not a change and must not wake a full pass. ``diffs`` holds, per flagged
    instruction file that differs from its snapshot, the unified diff from
    that copy to the current text. A flagged instruction file with no
    snapshot — the first pass since snapshots existed, or a lost data dir —
    stays in the list and is absent from ``diffs``; the brief renders the
    flag alone. Files that are not instruction files pass through untouched.
    """
    kept: list[str] = []
    diffs: dict[str, str] = {}
    for name in changed_files:
        if name not in INSTRUCTION_FILES or name not in current:
            kept.append(name)
            continue
        snapshot = snapshots / name
        try:
            previous = snapshot.read_text(encoding="utf-8")
        except FileNotFoundError:
            kept.append(name)
            continue
        except OSError as e:
            log.warning("maintain: failed to read snapshot %s: %s", snapshot, e)
            kept.append(name)
            continue
        diff = _unified_diff(name, previous, current[name])
        if diff:
            kept.append(name)
            diffs[name] = diff
    return kept, diffs


def _unified_diff(name: str, previous: str, current: str) -> str:
    """Unified diff from *previous* to *current*; empty when the lines match."""
    return "\n".join(
        difflib.unified_diff(
            previous.splitlines(),
            current.splitlines(),
            fromfile=f"{name} (as your last pass saw it)",
            tofile=f"{name} (now)",
            n=_DIFF_CONTEXT_LINES,
            lineterm="",
        )
    )


def save_instruction_snapshots(snapshots: Path, texts: dict[str, str]) -> None:
    """Persist the instruction files a pass was briefed against, atomically per file.

    Called next to ``save_last_pass`` and only after a real pass: the copies
    mean "what the last pass saw", and a gated fire saw nothing.
    """
    snapshots.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        path = snapshots / name
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)


def twin_walk_path(data_dir: Path) -> Path:
    """Where the near-twin walk (``memory.fact_twins``) keeps its place."""
    return data_dir / "maintain" / "twin-walk.json"


def load_twin_walk(path: Path) -> int | None:
    """The fact id the near-twin walk resumes below. ``None`` → from the newest.

    A missing file is a walk not started. An unreadable one restarts it,
    loudly: the restart shows the agent again groups it has already settled.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
        log.warning(
            "maintain: twin walk %s unreadable, restarting from the newest fact: %s",
            path,
            e,
        )
        return None
    below = data.get("below") if isinstance(data, dict) else None
    if not isinstance(below, int):
        log.warning(
            "maintain: twin walk %s holds no fact id, restarting from the newest fact",
            path,
        )
        return None
    return below


def save_twin_walk(path: Path, below: int) -> None:
    """Persist where the near-twin walk resumes, atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({"below": below}), encoding="utf-8")
    tmp.replace(path)


def held_neighbours_path(data_dir: Path) -> Path:
    """Where the fact ids the user's turns listed and left live wait for a pass's close."""
    return data_dir / "maintain" / "held-neighbours.json"


def gone_paths_asked_path(data_dir: Path) -> Path:
    """Where the ids of the facts naming a gone workspace path that a pass's close
    has asked about are kept: each is asked once."""
    return data_dir / "maintain" / "gone-paths-asked.json"


def load_fact_ids(path: Path) -> list[int]:
    """The fact ids of a state file, in their order. A missing file holds none; an
    unreadable one holds none, loudly (the held neighbours are then asked about only
    if listed again, the gone paths asked again)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
        log.warning("maintain: fact ids %s unreadable, holding none: %s", path, e)
        return []
    ids = data.get("ids") if isinstance(data, dict) else None
    if not isinstance(ids, list) or not all(isinstance(i, int) for i in ids):
        log.warning("maintain: fact ids %s holds no id list, holding none", path)
        return []
    return ids


def save_fact_ids(path: Path, ids: list[int]) -> None:
    """Persist the fact ids of a state file, atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({"ids": ids}), encoding="utf-8")
    tmp.replace(path)


def user_silent_since(
    workspace: Path,
    watermark_path: Path,
    self_writes: Path,
    since: _dt.datetime,
    *,
    diary_dir: str,
) -> bool:
    """Whether nothing from the user arrived after *since*.

    True when the user's last real message — the receipt-time watermark; the
    message rows themselves are compaction-deleted — is not newer than
    *since*, and no workspace file changed since then that the agent did not
    write itself — neither by name (its scheduled passes' files, the diaries
    under *diary_dir*) nor per the own-write record at *self_writes*. A daily
    note, a note dropped into the vault over the share, an operator edit to an
    identity file: each is something new. ``_NOT_FROM_THE_USER`` is not: a
    MAINTAIN.md or TOOLS.md change alone leaves the night quiet. A missing
    watermark is ``False`` —
    an absent record is not evidence of silence, and the caller states the
    answer to the agent as a fact.
    """
    watermark = load_user_watermark(watermark_path)
    if watermark is None or watermark > since:
        return False
    changed = [
        f
        for f in changed_workspace_files(workspace, since)
        if f not in _NOT_FROM_THE_USER
    ]
    return not externally_changed(
        changed,
        own_writes(workspace, self_writes, changed),
        diary_dir=diary_dir,
    )


def hours_since(moment: _dt.datetime | None, now: _dt.datetime) -> float | None:
    """Hours elapsed from *moment* to *now*. ``None`` if *moment* is ``None``."""
    if moment is None:
        return None
    return (now - moment).total_seconds() / 3600.0


async def facts_created_since(
    pool: asyncpg.Pool,
    since: _dt.datetime | None,
) -> list[asyncpg.Record]:
    """Structured facts inserted since *since*, oldest first.

    Rows carry ``entity``, ``attribute``, ``value`` and ``created_at``; the
    brief renders them (``operations._facts_block``) and needs the stamp to
    say which were written before the conversation it hands over went on.
    ``stored_by`` is the contact of the session whose turn stored the fact
    (``source_session``, ``tools.memory_write``), ``None`` when the store
    names no session it holds: the substance gate leaves out the facts the
    agent's own maintenance session stored.
    ``since=None`` (first pass) returns an empty list — a first pass has no
    prior marker, and dumping the entire fact store into the brief would be
    noise rather than a diff.
    """
    if since is None:
        return []
    rows: list[asyncpg.Record] = await pool.fetch(
        """SELECT f.entity, f.attribute, f.value, f.created_at,
                  s.contact AS stored_by
             FROM knowledge.facts f
             LEFT JOIN sessions.sessions s ON s.id = f.source_session
            WHERE f.created_at > $1
              AND f.invalidated_at IS NULL
            ORDER BY f.created_at""",
        since,
    )
    return rows


async def idle_minutes_since_user(
    pool: asyncpg.Pool,
    user_session_key: str,
    *,
    include_synthetic: bool = False,
) -> float | None:
    """Minutes since the *user's* last message in *user_session_key*.

    ``None`` if the user has never written. Only ``role='user'`` rows count:
    the callers ask "when did the user actually talk", and the agent's own
    rows in that session — a proactive send_message, a scheduled turn — are
    not the user talking. Counting them lets the agent's own outbound read as
    user activity and suppress the very pass that produced it.

    The role filter is not enough on its own: the framework also authors
    ``role='user'`` rows (the diary-cron prompt, compaction summary/marker
    rows, the external-trigger anchor — see ``UserMessage.synthetic``), and
    those made this measure report at most ~20 h of silence however long the
    user was actually gone. By default they are excluded. The two dispatch
    gates (the ``/maintain`` idle gate and the weekly session reset) pass
    ``include_synthetic=True`` to keep the semantics they were assessed
    under — widening what counts as silence there changes when passes
    dispatch, which is a behaviour change of its own, not a
    rendering fix. Rows written before the marker existed carry no key and
    still count as the user until a newer real message outdates them.

    The conceptual key (e.g. ``user:yourname``) lives in
    ``sessions.sessions.contact``; ``sessions.messages.session_id`` is the row
    UUID, so the join is required.
    """
    query = """SELECT EXTRACT(EPOCH FROM MAX(m.created_at))
             FROM sessions.messages m
             JOIN sessions.sessions s ON s.id = m.session_id
            WHERE s.contact = $1
              AND m.role = 'user'"""
    if not include_synthetic:
        query += "\n              AND NOT COALESCE((m.content->>'synthetic')::boolean, false)"
    last_ts: float | None = await pool.fetchval(query, user_session_key)
    if last_ts is None:
        return None
    now = _dt.datetime.now(_dt.timezone.utc).timestamp()
    return max(0.0, (now - float(last_ts)) / 60.0)


def user_watermark_path(data_dir: Path) -> Path:
    """Resolve the user-message watermark file under the agent's data dir."""
    return data_dir / "maintain" / "user-watermark.json"


def record_user_message(path: Path, when: _dt.datetime) -> None:
    """Persist the receipt instant of a real user message, atomically.

    Written by the pipeline whenever a non-synthetic ``role='user'`` message
    lands in the user session. Exists because the message rows themselves are
    not durable: nightly compaction hard-deletes them, after which
    ``idle_minutes_since_user`` reads the newest *surviving* row and overstates
    silence without bound.
    A failed write is logged and swallowed — losing one update can only make
    the rendered line older, and must never fail the user's turn.
    """
    payload = json.dumps({"last_user_message_at": format_iso_utc(when)})
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(path)
    except OSError as e:
        log.warning("maintain: failed to record user watermark (%s): %s", path, e)


def load_user_watermark(path: Path) -> _dt.datetime | None:
    """Read the receipt-time watermark. Missing/invalid → ``None``."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError) as e:
        log.debug("maintain: user watermark unavailable (%s): %s", path, e)
        return None
    return _read_instant(data, "last_user_message_at")


async def displayed_idle_minutes(
    pool: asyncpg.Pool,
    user_session_key: str,
    watermark_path: Path,
) -> float | None:
    """Minutes since the user last talked, for the brief's rendered line.

    ``idle_minutes_since_user`` reads ``MAX(created_at)`` over *surviving*
    rows, and compaction deletes rows — so on quiet stretches the DB measure
    drifts monotonically wrong. The receipt-time watermark survives
    compaction but misses rows written before it existed. Whichever source
    shows the more recent activity wins; that is correct in both gap
    directions. The dispatch gates keep their own assessed measure — this is
    the rendering truth, not a gate input.
    """
    db_idle = await idle_minutes_since_user(pool, user_session_key)
    watermark = load_user_watermark(watermark_path)
    if watermark is None:
        return db_idle
    now = _dt.datetime.now(_dt.timezone.utc)
    wm_idle = max(0.0, (now - watermark).total_seconds() / 60.0)
    return wm_idle if db_idle is None else min(db_idle, wm_idle)


def _parse_iso_utc(raw: str) -> _dt.datetime | None:
    """Parse an ISO8601 UTC string (``...Z``) to an aware datetime, or None."""
    try:
        return _dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        log.debug("maintain: unparseable last_pass_at: %r", raw)
        return None


def format_iso_utc(when: _dt.datetime) -> str:
    """Format an aware datetime as a UTC ``...Z`` ISO8601 string.

    Fixed-width and zero-padded, so records stamped with it sort and compare
    lexicographically — a reader filtering the maintenance log by time can
    string-compare instead of parsing.
    """
    return when.astimezone(_dt.timezone.utc).strftime(_ISO_FORMAT)
