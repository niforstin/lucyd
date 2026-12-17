"""File operation tools — read, write, edit.

``write`` and ``edit`` record every workspace file they write in the agent's
own-write record (``maintain_state.record_self_write``), so the change
detectors can tell the agent's own edit from someone else's.

``ChildWriteGuard`` is the same for a child process: ``exec`` and
``run_script`` run one under it, which records what it built under the watched
paths and, on a turn with no conversation or an operator's, undoes what write
and edit refuse.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import logging
import os
import stat
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import diary_index
import maintain_state
from config import DEFAULT_PRONOUNS, Pronouns, Talker

from . import ToolSpec, dispatching_talker, refuse_correction_scene

if TYPE_CHECKING:
    from config import Config

log = logging.getLogger(__name__)

# Allowed path prefixes — set at startup via configure()
_PATH_ALLOW: list[str] = []
_default_read_limit: int = 2000

# Character budget for a read, mirrored from [tools] output_truncation at
# startup. read paginates itself for the same reason pdf and ocr do: the
# registry's generic fallback is a head+tail cut that removes the MIDDLE of a
# numbered read and leaves both ends intact, so the result is indistinguishable
# from a complete one — a membership test on the missing region answers "absent"
# with no way to tell truncation from absence. Stopping on a line boundary and
# naming the resume offset keeps the one honest contract read already has.
# 0 = unbounded (the line limit alone governs).
_output_budget: int = 0

# Room held back from _output_budget for the continuation marker itself.
_CONTINUATION_RESERVE: int = 120

# The workspace and the agent's own-write record (maintain_state.self_writes_path),
# set at startup via configure(config=…); unset, write and edit record nothing
# and refuse a locked basename in any directory (_locked_name).
_workspace: Path | None = None
_self_writes: Path | None = None

# The workspace files loaded into every turn ([agent.context] stable and
# semi_stable), set at startup via configure(config=…): write and edit refuse a
# correction scene added to one (refuse_correction_scene). Unset, nothing is
# checked.
_context_files: tuple[str, ...] = ()

# [behavior.compaction] diary_index_entry_chars and diary_dir, set at startup via
# configure(config=…): write and edit hold the workspace MEMORY.md's diary index
# entries to the cap (_diary_index_refused), and so does ChildWriteGuard for an
# exec or run_script child on every turn (_hold_index_cap); 0 = no cap.
_diary_index_cap: int = 0
_diary_dir: str = ""
# [agent.context] diary_index_load_days, set the same way: write keeps the
# index entries the prompt's copy of MEMORY.md leaves out; 0 = nothing is left out.
_diary_index_load_days: int = 0

# How a refusal names the user: [user] display_name, and the object pronoun of
# [user] pronouns, set at startup via configure(config=…).
_user_display_name: str = "the user"
_user_pronouns: Pronouns = DEFAULT_PRONOUNS

# Operator-owned protocol files at the workspace root: who the agent is and how
# it runs. write and edit refuse them in every session, before the allowlist
# check, and name the user to raise the change with (_guard_locked). An exec or
# run_script child runs at the daemon's uid and writes them where these two
# refuse: on a turn with no conversation in it or an operator's
# ChildWriteGuard puts them back after it, on a user turn nothing does. A hard
# lock is a read-only mount.
_LOCKED_BASENAMES: frozenset[str] = frozenset(
    {"SOUL.md", "AGENTS.md", "TOOLS.md", "MAINTAIN.md"},
)

# The workspace directory the user's filer takes notes from (a deployment's
# notes keeper may file them on, e.g. into a notes vault). A note there acts in
# the user's name, so it goes in only after the user says yes in conversation.
_INPUT_DIR = Path("notes") / "input"

# Talkers of a turn with nobody in it to ask: a system turn (a maintenance
# pass, a system event), an agent turn (a scheduled self-task, a reminder), and
# a sub-agent either one spawns, which inherits its talker. On one, write and
# edit refuse a note into _INPUT_DIR (_input_note_refused), and what an exec
# or run_script child wrote there or into a locked file is undone
# (ChildWriteGuard).
_NO_CONVERSATION: frozenset[Talker] = frozenset({"system", "agent"})

# The talker of an administrator's turn (agentctl), and of a sub-agent one
# spawns: not the agent's conversation, so nothing of it may stay in what it
# keeps. Its context loads the workspace's files and its index reads them, so on one
# write and edit refuse every target in the workspace
# (_operator_write_refused), and what an exec or run_script child changed
# there is put back (ChildWriteGuard). Reading is unchanged.
_OPERATOR: Talker = "operator"

# Held one at a time, so the copy a child is compared with is the state no
# other guarded child is midway through changing: two in one batch otherwise
# each put back what the other wrote, or keep it.
_CHILD_LOCK = asyncio.Lock()


def configure(
    allowed_paths: list[str] | None = None,
    default_read_limit: int | None = None,
    config: Config | None = None,
    **_: object,
) -> None:
    global \
        _PATH_ALLOW, \
        _default_read_limit, \
        _output_budget, \
        _workspace, \
        _self_writes, \
        _user_display_name, \
        _user_pronouns, \
        _context_files, \
        _diary_index_cap, \
        _diary_dir, \
        _diary_index_load_days
    if config is not None and allowed_paths is None:
        allowed_paths = config.filesystem_allowed_paths
    if config is not None and default_read_limit is None:
        default_read_limit = config.filesystem_default_read_limit
    if config is not None:
        _output_budget = config.output_truncation
        _workspace = config.workspace
        _self_writes = maintain_state.self_writes_path(config.data_dir)
        _user_display_name = config.user_display_name
        _user_pronouns = config.user_pronouns
        _context_files = (*config.context_stable, *config.context_semi_stable)
        _diary_index_cap = config.diary_index_entry_chars
        _diary_dir = config.diary_dir
        _diary_index_load_days = config.diary_index_load_days
    if allowed_paths is not None:
        _PATH_ALLOW = allowed_paths
        # Patch file_path descriptions with allowed paths
        paths_str = ", ".join(allowed_paths)
        for tool in TOOLS:
            schema = tool.input_schema["properties"].get("file_path", {})
            if schema:
                schema["description"] = (
                    f"Absolute path to the file. Allowed paths: {paths_str}"
                )
    if default_read_limit is not None:
        _default_read_limit = default_read_limit


def _check_path(file_path: str) -> str | None:
    """Validate file path against allowlist. Returns error or None if OK.

    A relative path resolves against the daemon's working directory, not the
    workspace, so its refusal says so and names where it landed — a bare "not
    allowed" leaves the agent guessing.
    """
    path = Path(file_path).expanduser()
    try:
        resolved = str(path.resolve())
    except (ValueError, OSError):
        return f"Error: Invalid path: {file_path}"
    if not _PATH_ALLOW:
        return "Error: No allowed paths configured — filesystem access denied"
    for prefix in _PATH_ALLOW:
        if resolved == prefix or resolved.startswith(prefix + os.sep):
            return None
    if not path.is_absolute():
        return (
            f"Error: Path not allowed: {file_path} — a relative path resolves against the "
            f"daemon's working directory ({resolved}); give the absolute path"
        )
    return f"Error: Path not allowed: {file_path}"


def _locked_name(file_path: str) -> str | None:
    """The locked workspace-root file *file_path* writes to, or None.

    The target is compared resolved, so a ``..`` or a symlink that lands on a
    locked file counts and a same-named file in any other directory does not.
    When the target cannot be placed (no workspace configured, or a path that
    does not resolve) a locked basename counts in any directory: fail closed.
    """
    path = Path(file_path).expanduser()
    if _workspace is not None:
        try:
            target = path.resolve()
        except (ValueError, OSError):
            # A NUL byte, or a relative path under a removed cwd: judged by
            # its basename below, as with no workspace.
            pass
        else:
            for name in _LOCKED_BASENAMES:
                if (_workspace / name).resolve() == target:
                    return name
            return None
    return path.name if path.name in _LOCKED_BASENAMES else None


def _locked_rule(name: str, display_name: str) -> str:
    """Why a locked file is not the agent's to change, and who to ask instead."""
    return f"{name} is operator-owned; raise changes with {display_name}, don't edit it directly."


def _guard_locked(file_path: str) -> str | None:
    """Refuse writes to operator-owned protocol files. Returns error or None."""
    name = _locked_name(file_path)
    if name is not None:
        return f"Error: {_locked_rule(name, _user_display_name)}"
    return None


def _input_rule(display_name: str, pronouns: Pronouns) -> str:
    """Why a note did not go into the input directory, and where it goes instead.

    The refusal names the next action rather than only the rule: a result
    that reads as a bare "no" leaves the finding nowhere.
    """
    them = pronouns.object
    return (
        f"a note goes into {_INPUT_DIR.as_posix()}/ only after {display_name} says yes "
        "in conversation, and no conversation is in this turn. Keep what you found "
        "as facts, and write one line where your workspace keeps what you are "
        f"holding for {them}, saying what the note would say; ask {them} about it "
        "the next time you talk."
    )


def _lands_in(file_path: str, directory: Path) -> bool:
    """Whether *file_path* lands in *directory*, both compared resolved.

    Resolved as ``_locked_name`` compares, so a ``..`` or a symlink that lands
    inside counts. A path that does not resolve lands nowhere: it is left to
    ``_check_path``.
    """
    try:
        target = Path(file_path).expanduser().resolve()
    except (ValueError, OSError):
        return False
    return target.is_relative_to(directory.resolve())


def _input_note_refused(file_path: str) -> str | None:
    """Refuse a note into the input directory on a turn with no conversation.

    With no workspace configured there is no directory to place, and nothing
    is refused.
    """
    if _workspace is None or dispatching_talker() not in _NO_CONVERSATION:
        return None
    if not _lands_in(file_path, _workspace / _INPUT_DIR):
        return None
    return f"Error: Not written — {_input_rule(_user_display_name, _user_pronouns)}"


def _operator_rule() -> str:
    """Why a write into the workspace did not stay on an operator turn, and what to do instead."""
    return (
        "on an operator turn your workspace stays as it is, so nothing from this "
        "session becomes part of what you keep; give what you would have written "
        "in your reply."
    )


def _operator_write_refused(file_path: str) -> str | None:
    """Refuse a write into the workspace on an operator turn.

    With no workspace configured there is nothing to place, and nothing is
    refused.
    """
    if _workspace is None or dispatching_talker() != _OPERATOR:
        return None
    if not _lands_in(file_path, _workspace):
        return None
    return f"Error: Not written — {_operator_rule()}"


def _context_name(file_path: str) -> str | None:
    """The every-turn context file *file_path* writes to, or None.

    Compared resolved, as ``_locked_name`` does: a same-named file anywhere
    but the workspace root is not one.
    """
    if _workspace is None:
        return None
    try:
        target = Path(file_path).expanduser().resolve()
    except (ValueError, OSError):
        return None
    for name in _context_files:
        if (_workspace / name).resolve() == target:
            return name
    return None


def _diary_index_refused(path: Path, content: str, *, whole_file: bool) -> str | None:
    """The refusal of a write that breaks the diary index's rules, or None.

    Only the workspace's own MEMORY.md, compared resolved as ``_context_name``
    does. Refused: an entry over the cap (``write`` and ``edit``), and, for
    a ``write`` of the whole file (*whole_file*), the loss of an entry the
    prompt's copy leaves out. With no workspace, or neither rule set, nothing
    is refused.
    """
    keep_left_out = whole_file and _diary_index_load_days > 0
    if _workspace is None or (_diary_index_cap <= 0 and not keep_left_out):
        return None
    try:
        target = path.resolve()
    except (ValueError, OSError):
        return None
    if target != (_workspace / diary_index.RELPATH).resolve():
        return None
    before = (
        target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
    )
    if _diary_index_cap > 0:
        refused = diary_index.refuse_long_entry(
            content, before, _diary_index_cap, _workspace / _diary_dir
        )
        if refused:
            return refused
    return (
        diary_index.refuse_dropped_entries(content, before, _diary_index_load_days)
        if keep_left_out
        else None
    )


def _write_file(p: Path, content: str) -> None:
    """Write *content* to *p* and record the write as the agent's own.

    The mtime is read from the still-open file, so a writer that replaces the
    file after this one closes it cannot get its change recorded as the agent's. A
    file an ``exec`` or ``run_script`` child writes is recorded only under the
    watched paths (``ChildWriteGuard``); anywhere else it reads as someone
    else's change.
    """
    with p.open("w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        mtime_ns = os.fstat(f.fileno()).st_mtime_ns
    if _workspace is not None and _self_writes is not None:
        maintain_state.record_self_write(_self_writes, _workspace, p, mtime_ns)


def tool_read(file_path: str, offset: int = 0, limit: int = 0) -> str:
    """Read a file with optional offset and line limit."""
    if limit <= 0:
        limit = _default_read_limit
    err = _check_path(file_path)
    if err:
        return err
    p = Path(file_path).expanduser()
    if not p.exists():
        return f"Error: File not found: {file_path}"
    if not p.is_file():
        return f"Error: Not a file: {file_path}"
    try:
        with p.open(encoding="utf-8") as f:
            lines = f.readlines()
    except UnicodeDecodeError:
        return f"Error: Cannot read binary file: {file_path}"
    except PermissionError:
        return f"Error: Permission denied: {file_path}"

    total = len(lines)
    selected = lines[offset : offset + limit]
    result = ""
    next_line = offset + len(selected)  # 0-based index of the first unread line
    for i, line in enumerate(selected, start=offset + 1):
        # Truncate very long lines
        if len(line) > 2000:
            line = line[:2000] + "...\n"
        entry = f"{i:>6}\t{line}"
        # Stop on a line boundary before the registry would cut the middle out.
        # ``result`` guards the first line through unconditionally, so a read
        # never comes back empty however tight the budget is.
        if (
            _output_budget
            and result
            and len(result) + len(entry) > _output_budget - _CONTINUATION_RESERVE
        ):
            next_line = i - 1
            break
        result += entry

    if next_line < total:
        result += (
            f"\n[... {total - next_line} more lines"
            f" — read again with offset={next_line}]"
        )

    return result


def tool_write(file_path: str, content: str) -> str:
    """Write content to a file, creating directories as needed."""
    locked = (
        _guard_locked(file_path)
        or _operator_write_refused(file_path)
        or _input_note_refused(file_path)
    )
    if locked:
        return locked
    err = _check_path(file_path)
    if err:
        return err
    p = Path(file_path).expanduser()
    try:
        context_name = _context_name(file_path)
        if context_name is not None:
            replaced = (
                p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
            )
            refused = refuse_correction_scene(
                content, f"{context_name} not changed", replaced
            )
            if refused:
                return refused
        refused = _diary_index_refused(p, content, whole_file=True)
        if refused:
            return refused
        p.parent.mkdir(parents=True, exist_ok=True)
        _write_file(p, content)
        return f"Written {len(content)} chars to {file_path}"
    except PermissionError:
        return f"Error: Permission denied: {file_path}"


# What a model types in ASCII where a file holds the typographic character,
# or the reverse. `edit` reads the two as equal once its exact match misses:
# a byte-for-byte miss on a curly quote sends the agent round the tool
# through `exec`, past the guards an edit carries.
_TYPOGRAPHIC_FOLD = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u00a0": " ",
    "\u202f": " ",
}


def _fold_typography(text: str) -> tuple[str, list[int]]:
    """*text* folded to ASCII punctuation, and each folded character's index in *text* (its length last)."""
    folded: list[str] = []
    origin: list[int] = []
    for index, char in enumerate(text):
        plain = _TYPOGRAPHIC_FOLD.get(char, char)
        folded.append(plain)
        origin.extend([index] * len(plain))
    origin.append(len(text))
    return "".join(folded), origin


def _folded_span(content: str, old_string: str) -> tuple[int, int] | None:
    """The one span of *content* equal to *old_string* once both are folded; None with none or several.

    The span is whole characters of the file: a match that begins or ends
    inside the three dots one ellipsis folds to is none.
    """
    needle, _ = _fold_typography(old_string)
    haystack, origin = _fold_typography(content)
    start = haystack.find(needle)
    if start < 0 or haystack.find(needle, start + 1) >= 0:
        return None
    end = start + len(needle)
    if (start and origin[start - 1] == origin[start]) or origin[end - 1] == origin[end]:
        return None
    return origin[start], origin[end]


def tool_edit(
    file_path: str, old_string: str, new_string: str, replace_all: bool = False
) -> str:
    """Edit a file by string replacement: the exact match, else the one span equal in all but typography."""
    locked = (
        _guard_locked(file_path)
        or _operator_write_refused(file_path)
        or _input_note_refused(file_path)
    )
    if locked:
        return locked
    err = _check_path(file_path)
    if err:
        return err
    p = Path(file_path).expanduser()
    if not p.exists():
        return f"Error: File not found: {file_path}"
    try:
        with p.open(encoding="utf-8") as f:
            content = f.read()
    except UnicodeDecodeError:
        return f"Error: Cannot read binary file: {file_path}"

    if old_string not in content:
        span = _folded_span(content, old_string)
        if span is None:
            return (
                f"Error: old_string not found in {file_path}. "
                f"Ensure exact match including whitespace and newlines. "
                f"Use read to verify current content."
            )
        old_string = content[span[0] : span[1]]

    context_name = _context_name(file_path)
    if context_name is not None:
        refused = refuse_correction_scene(
            new_string, f"{context_name} not changed", old_string
        )
        if refused:
            return refused

    if not replace_all:
        count = content.count(old_string)
        if count > 1:
            return f"Error: old_string found {count} times in {file_path}. Use replace_all=true or provide more context."
        content = content.replace(old_string, new_string, 1)
    else:
        count = content.count(old_string)
        content = content.replace(old_string, new_string)

    refused = _diary_index_refused(p, content, whole_file=False)
    if refused:
        return refused
    try:
        _write_file(p, content)
    except PermissionError:
        return f"Error: Permission denied: {file_path}"

    if replace_all:
        return f"Replaced {count} occurrences in {file_path}"
    return f"Edited {file_path}"


@dataclass(frozen=True)
class _FileState:
    """A file as a guarded child found or left it: its bytes, permission bits and mtime."""

    content: bytes
    mode: int
    mtime_ns: int


def _file_state(path: Path) -> _FileState | None:
    """*path*'s state, or None when there is no file there."""
    try:
        with path.open("rb") as f:
            st = os.fstat(f.fileno())
            return _FileState(f.read(), stat.S_IMODE(st.st_mode), st.st_mtime_ns)
    except FileNotFoundError:
        return None


def _files_under(root: Path) -> dict[Path, _FileState]:
    """Every file under *root*, with its state."""
    files: dict[Path, _FileState] = {}
    if root.is_dir():
        for path in root.rglob("*"):
            state = _file_state(path) if path.is_file() else None
            if state is not None:  # gone between listing and read: the filer took it
                files[path] = state
    return files


def _guarded_files(workspace: Path, talker: str) -> dict[Path, _FileState]:
    """What a child on *talker*'s turn may not leave changed, as it is now.

    On an operator turn every file of the workspace; on a turn with no
    conversation the input directory's files and the locked files.
    """
    if talker == _OPERATOR:
        return _files_under(workspace)
    files = _files_under(workspace / _INPUT_DIR)
    for name in sorted(_LOCKED_BASENAMES):
        state = _file_state(workspace / name)
        if state is not None:
            files[workspace / name] = state
    return files


@dataclass(frozen=True)
class ChildWriteGuard:
    """Hold an ``exec`` or ``run_script`` child to what write and edit do.

    write and edit record each workspace file they write as the agent's; on every
    turn, a file the child created or changed under *watched*
    (``[agent.context] watched_paths``) is recorded the same way in the
    own-write record at *self_writes*, so the turn trailer does not name the
    agent's own build as someone else's change (``pipeline._changed_since_seen``). A
    build command often does not name its output (``soffice --outdir``, a
    script), so the trailer's "the agent saw it" time cannot cover it. The record
    compares the watched files' mtimes before and after the child: a write by
    someone else that lands while the child runs is recorded as the agent's too.

    write and edit refuse a note into the input directory on a turn with no
    conversation in it (``_input_note_refused``), every workspace file on an
    operator turn (``_operator_write_refused``) and a locked file in every
    session (``_guard_locked``). A child process runs at the daemon's uid and
    writes wherever it likes, and a maintenance pass writes the workspace
    through ``exec`` more often than through write and edit. No command is
    parsed: on those turns ``run`` compares what the child left with what was
    there before it started (``_guarded_files``: on an operator turn every
    file of the workspace; on a turn with no conversation the input
    directory's files and the locked files), and puts back each file that is
    new, changed (bytes, mode or mtime) or missing, with its bytes, mode and
    mtime, so no mtime reader takes a restored file for a changed one. What the
    child left is kept under *held* (``maintain_state.held_dir``) and logged
    with its path, and the result tells the agent what was undone and why. A
    file that left the input directory is not put back: the filer moves notes
    out of it on its own schedule.

    The comparison cannot tell who wrote. What the user or another process
    writes into a compared file while the child runs is undone too, and is
    found under *held* by its log line. On a user turn, and outside a turn,
    nothing of this is compared.

    The diary index's cap (``[behavior.compaction] diary_index_entry_chars``)
    holds on every turn: an index entry the child left in MEMORY.md over it
    that the file did not hold before is put back as it stood
    (``_hold_index_cap``), the rest of the call's writes stay, and the result
    says so in edit's words. With the cap set every child runs under the lock.
    """

    workspace: Path
    held: Path
    display_name: str
    pronouns: Pronouns
    watched: tuple[str, ...]
    self_writes: Path

    @classmethod
    def from_config(cls, config: Config) -> ChildWriteGuard:
        return cls(
            workspace=config.workspace,
            held=maintain_state.held_dir(config.data_dir),
            display_name=config.user_display_name,
            pronouns=config.user_pronouns,
            watched=tuple(config.context_watched_paths),
            self_writes=maintain_state.self_writes_path(config.data_dir),
        )

    async def run(self, child: Callable[[], Awaitable[str]]) -> str:
        """*child*'s result, followed by what of its writes was undone and why."""
        talker = dispatching_talker()
        guarded = talker == _OPERATOR or talker in _NO_CONVERSATION
        watched = self._watched_mtimes()
        try:
            if not guarded and _diary_index_cap <= 0:
                return await child()
            async with _CHILD_LOCK:
                before = _guarded_files(self.workspace, talker) if guarded else {}
                index = self._index_text()
                try:
                    result = await child()
                finally:
                    notices = self._undo(talker, before) if guarded else []
                    notices.extend(self._hold_index_cap(index))
            return "\n\n".join([result, *notices])
        finally:
            self._record_builds(watched)

    @property
    def _index_path(self) -> Path:
        return self.workspace / diary_index.RELPATH

    def _index_text(self) -> str:
        """The diary index's file as it is; "" when it does not exist."""
        path = self._index_path
        return (
            path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        )

    def _hold_index_cap(self, before: str) -> list[str]:
        """Put each index entry the child left over the cap back as *before* held it; the notices saying so.

        write and edit refuse such an entry (``_diary_index_refused``); a
        child's call cannot be refused, so the entry is put back
        (``diary_index.put_back_long_entries``) and the rest of what the call
        wrote stays. The file the child left is kept under *held* and logged
        with its path, as ``_put_back`` keeps one.
        """
        if _diary_index_cap <= 0 or not self._index_path.is_file():
            return []
        left = self._index_text()
        content, notices = diary_index.put_back_long_entries(
            left, before, _diary_index_cap, self.workspace / _diary_dir
        )
        if notices:
            stamp = _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%S.%fZ")
            kept = self.held / stamp / diary_index.RELPATH
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(left, encoding="utf-8")
            log.warning(
                "Diary index: put back what a child wrote over the cap in %s; "
                "what it wrote is kept at %s",
                diary_index.RELPATH,
                kept,
            )
            self._index_path.write_text(content, encoding="utf-8")
        return notices

    def _watched_mtimes(self) -> dict[str, int]:
        """Each file under the watched paths, workspace-relative, with its mtime in ns."""
        mtimes: dict[str, int] = {}
        for name in maintain_state.watched_files(self.workspace, self.watched):
            try:
                mtimes[name] = (self.workspace / name).stat().st_mtime_ns
            except FileNotFoundError:  # removed between the walk and the stat
                continue
        return mtimes

    def _record_builds(self, before: dict[str, int]) -> None:
        """Record each watched file the child created or changed as the agent's own write."""
        for name, mtime_ns in self._watched_mtimes().items():
            if before.get(name) != mtime_ns:
                maintain_state.record_self_write(
                    self.self_writes, self.workspace, self.workspace / name, mtime_ns
                )

    def _undo(self, talker: str, before: dict[Path, _FileState]) -> list[str]:
        """Put back what the child changed of *before*; the notices saying what and why."""
        stamp = _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        inputs = self.workspace / _INPUT_DIR
        after = _guarded_files(self.workspace, talker)
        undone: list[str] = []
        for path in sorted(before.keys() | after.keys()):
            was, now = before.get(path), after.get(path)
            if was == now or (now is None and path.is_relative_to(inputs)):
                continue
            self._put_back(path, now, was, stamp)
            undone.append(path.relative_to(self.workspace).as_posix())
        return self._notices(talker, undone)

    def _notices(self, talker: str, undone: list[str]) -> list[str]:
        """One notice for *undone* on an operator turn; else one for the input
        directory's files and one per locked file."""
        if not undone:
            return []
        if talker == _OPERATOR:
            return [f"Not written: undone in {', '.join(undone)} — {_operator_rule()}"]
        notes = [name for name in undone if name not in _LOCKED_BASENAMES]
        notices = (
            [
                f"Not written: undone in {', '.join(notes)} — "
                f"{_input_rule(self.display_name, self.pronouns)}"
            ]
            if notes
            else []
        )
        notices.extend(
            f"Not written: {name} is back as it was — "
            f"{_locked_rule(name, self.display_name)}"
            for name in undone
            if name in _LOCKED_BASENAMES
        )
        return notices

    def _put_back(
        self,
        path: Path,
        now: _FileState | None,
        before: _FileState | None,
        stamp: str,
    ) -> None:
        """Keep what the child left at *path* under *held*, then restore *before*."""
        relative = path.relative_to(self.workspace)
        if now is None:
            log.warning(
                "%s turn: a child removed %s; put back", dispatching_talker(), relative
            )
        else:
            kept = self.held / stamp / relative
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_bytes(now.content)
            log.warning(
                "%s turn: a child wrote %s; undone, what it wrote is kept at %s",
                dispatching_talker(),
                relative,
                kept,
            )
        if before is None:
            path.unlink()
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(before.content)
        os.chmod(path, before.mode)
        os.utime(path, ns=(before.mtime_ns, before.mtime_ns))


def tool_send_file(file_path: str) -> dict[str, str | list[str]]:
    """Send a file as an attachment to the user."""
    err = _check_path(file_path)
    if err:
        return {"text": err, "attachments": []}
    p = Path(file_path)
    if not p.exists():
        return {"text": f"Error: File not found: {file_path}", "attachments": []}
    if not p.is_file():
        return {"text": f"Error: Not a file: {file_path}", "attachments": []}
    return {
        "text": f"Sending {p.name} ({p.stat().st_size} bytes)",
        "attachments": [file_path],
    }


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="read",
        description=(
            "Read a file. Returns numbered lines. Use offset/limit for large files."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Absolute path to the file",
                },
                "offset": {
                    "type": "integer",
                    "description": "Line offset (0-based)",
                    "default": 0,
                },
                "limit": {
                    "type": "integer",
                    "description": "Max lines to read",
                    "default": 2000,
                },
            },
            "required": ["file_path"],
        },
        function=tool_read,
    ),
    ToolSpec(
        name="write",
        description="Write content to a file. Creates directories as needed. Overwrites existing files.",
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Absolute path to the file",
                },
                "content": {"type": "string", "description": "Content to write"},
            },
            "required": ["file_path", "content"],
        },
        function=tool_write,
    ),
    ToolSpec(
        name="edit",
        description="Edit a file by exact string replacement. old_string must be unique unless replace_all is true.",
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Absolute path to the file",
                },
                "old_string": {"type": "string", "description": "Exact text to find"},
                "new_string": {"type": "string", "description": "Replacement text"},
                "replace_all": {
                    "type": "boolean",
                    "description": "Replace all occurrences",
                    "default": False,
                },
            },
            "required": ["file_path", "old_string", "new_string"],
        },
        function=tool_edit,
    ),
    ToolSpec(
        name="send_file",
        description=(
            "Send a file to the user as an attachment. "
            "Use after creating or converting a file that the user needs."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Absolute path to the file to send",
                },
            },
            "required": ["file_path"],
        },
        function=tool_send_file,
    ),
]
