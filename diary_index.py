"""The diary's rolling index in the workspace's MEMORY.md, and the rule that keeps it.

The index is the section of ``RELPATH`` under ``HEADING``, up to the next
markdown heading: one entry per day, a line opening with its ``[YYYY-MM-DD]``
tag and the ``[Source: …]`` line directly under it (``_section``, the one
grammar every reader here shares). The nightly pass deletes the entries past
``[behavior.compaction] diary_index_days`` (``prune``, called by
``operations.handle_compact``); the prompt's copy of the file carries only the
newest ``[agent.context] diary_index_load_days`` of them (``newest``, called
by ``context.ContextBuilder``); ``write``/``edit`` refuse an entry longer than
``[behavior.compaction] diary_index_entry_chars`` (``refuse_long_entry``), an
``exec`` or ``run_script`` child's such entry is put back as it stood before
the call (``put_back_long_entries``), and ``write`` refuses to drop an entry
that copy left out (``refuse_dropped_entries``), all called by
``tools.filesystem``.
"""

from __future__ import annotations

import datetime as _dt
import logging
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("lucyd")

RELPATH = "MEMORY.md"
HEADING = "## Rolling Diary Index"
ENTRY_RE = re.compile(r"\[(\d{4}-\d{2}-\d{2})\]")
SOURCE_PREFIX = "[Source:"
_MD_HEADING_RE = re.compile(r"#{1,6} ")


def prune(path: Path, cutoff: _dt.date) -> list[str]:
    """Delete the diary index entries dated *cutoff* or earlier; return their entry lines.

    Each returned line is the ``[YYYY-MM-DD] …`` line as the file held it
    (its ``[Source: …]`` line not): ``operations.handle_compact`` shows them
    to the diary turn, so a rule the agent set in one does not go unseen.

    An entry is its ``[YYYY-MM-DD]`` line, the ``[Source: …]`` line under it
    and one blank line after them, if there is one. Only lines between
    ``HEADING`` and the next heading are candidates; every other
    byte of the file stays as it is. The test is age, not an exact date, so
    an entry a missed night left behind goes the next night. A date tag that
    is not a calendar date is left alone and logged.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    except FileNotFoundError:
        log.warning("Diary index: %s does not exist — nothing pruned", path)
        return []
    entries = _section(lines)
    if entries is None:
        log.warning(
            "Diary index: no %r heading in %s — nothing pruned; the "
            "entries past the window stay until the heading is back",
            HEADING,
            path,
        )
        return []
    gone: list[_Entry] = []
    for entry in entries:
        dated = _date(entry)
        if dated is None:
            log.warning(
                "Diary index: %s line %d carries [%s], not a calendar date — left alone",
                path.name,
                entry.start + 1,
                entry.tag,
            )
        elif dated <= cutoff:
            gone.append(entry)
    if gone:
        path.write_text(_without(lines, gone), encoding="utf-8")
    return [lines[entry.start].rstrip("\r\n") for entry in gone]


def newest(text: str, days: int) -> tuple[str, list[str]]:
    """*text* with the index entries more than *days* older than its newest left out, and their tags.

    The window counts from the newest calendar-dated entry *text* holds, never
    from the clock, so the copy changes only when the file does (the nightly
    diary turn), and a session's cached prompt meets no change at midnight.
    An entry dated the newest's date minus *days*, or earlier, is left out as
    ``prune`` deletes one; every other byte of *text* stays. The tags come in
    file order. *days* 0, no ``HEADING`` or no dated entry: *text* as it is.
    """
    if days <= 0:
        return text, []
    lines = text.splitlines(keepends=True)
    dated = [
        (entry, d) for entry in _section(lines) or [] if (d := _date(entry)) is not None
    ]
    if not dated:
        return text, []
    cutoff = max(d for _, d in dated) - _dt.timedelta(days=days)
    out = [entry for entry, d in dated if d <= cutoff]
    if not out:
        return text, []
    return _without(lines, out), [entry.tag for entry in out]


def refuse_dropped_entries(content: str, before: str, days: int) -> str | None:
    """The refusal of a whole-file write that drops an entry the prompt's copy left out, or None.

    *before* is the file as it is, *content* the file as the write would leave
    it. The prompt shows the index's newest *days* only (``newest``), so an
    entry it leaves out was never in front of the agent, and a ``write`` of
    the whole file cannot have meant to drop it. An entry counts as kept when
    *content*'s index holds its date tag. ``edit`` names the text it replaces
    and is not checked here. The refusal names the next action.
    """
    _, left_out = newest(before, days)
    kept = {tag for tag, _ in _entries(content)}
    dropped = [tag for tag in left_out if tag not in kept]
    if not dropped:
        return None
    span = (
        f"[{dropped[0]}]" if len(dropped) == 1 else f"[{dropped[0]}] to [{dropped[-1]}]"
    )
    log.info(
        "Diary index: refused a write of %s that drops %d entries the prompt leaves out (%s)",
        RELPATH,
        len(dropped),
        span,
    )
    return (
        f"Error: {RELPATH} not changed — this write drops {len(dropped)} of its Rolling Diary "
        f"Index entries ({span}) that your prompt's copy of the file leaves out (it shows the "
        f"newest {days} days); they stay in the file. Make the change with edit, which "
        "replaces only the text you name."
    )


def refuse_long_entry(
    content: str, before: str, cap: int, diary_dir: Path
) -> str | None:
    """The refusal of a write whose index gains an entry longer than *cap*, or None.

    *content* is the file as the write would leave it, *before* the file as it
    is. An entry line *before* already holds, character for character, is not
    this write's to answer for: the old ones stay as they are and age out under
    ``prune``. The refusal names the next action, a result that reads as a bare
    "no" leaves the day's text nowhere.
    """
    held = {line for _, line in _entries(before)}
    for date, line in _entries(content):
        if len(line) <= cap or line in held:
            continue
        return (
            f"Error: {RELPATH} not changed — its diary index entry [{date}] "
            f"{_too_long(date, len(line), cap, diary_dir)}"
        )
    return None


def put_back_long_entries(
    content: str, before: str, cap: int, diary_dir: Path
) -> tuple[str, list[str]]:
    """*content* with each entry ``refuse_long_entry`` would refuse put back as *before* held it, and a notice per entry.

    An ``exec`` or ``run_script`` child writes the file whole, often beside
    other files in one call, so nothing can refuse the call: the entry line
    of a date *before* holds goes back to *before*'s line, an entry *before*
    does not hold leaves (its line, its ``[Source: …]`` line and the blank
    line after them), and every other byte of *content* stays as the child
    left it. The notice names the entry and the next action in
    ``refuse_long_entry``'s words. No entry over *cap*: *content* and no notice.
    """
    held = {line for _, line in _entries(before)}
    had = {tag: line for tag, line in reversed(_entries(before))}
    lines = content.splitlines(keepends=True)
    gone: list[_Entry] = []
    notices: list[str] = []
    for entry in _section(lines) or []:
        line = lines[entry.start].rstrip("\r\n")
        if len(line) <= cap or line in held:
            continue
        if entry.tag in had:
            lines[entry.start] = had[entry.tag] + lines[entry.start][len(line) :]
            done = "is back as it stood before this call"
        else:
            gone.append(entry)
            done = "was not kept"
        notices.append(
            f"Not written: {RELPATH}'s diary index entry [{entry.tag}] {done} (the "
            f"call's other changes stay) — it {_too_long(entry.tag, len(line), cap, diary_dir)}"
        )
    return _without(lines, gone), notices


def _too_long(date: str, chars: int, cap: int, diary_dir: Path) -> str:
    """What a refused entry of *chars* characters is told, from "would be" on; its log line written."""
    log.info(
        "Diary index: refused a %d-character entry [%s] (cap %d)", chars, date, cap
    )
    return (
        f"would be {chars:,} characters; an entry holds at most {cap:,}. Write that entry "
        "whole again in 1-3 sentences instead of adding to it; what else the day held "
        f"goes into its diary file, {diary_dir / f'{date}.md'}."
    )


def _entries(text: str) -> list[tuple[str, str]]:
    """The ``[YYYY-MM-DD]`` lines of *text*'s index section, each with its date tag; no line ends."""
    lines = text.splitlines()
    return [(entry.tag, lines[entry.start]) for entry in _section(lines) or []]


@dataclass(frozen=True)
class _Entry:
    """One entry of the index, as line indexes into the lines it was read from."""

    tag: str  # the date between the brackets, as written
    start: int  # its [YYYY-MM-DD] line
    gap: int  # one past its last line: the [Source: …] line under it and one blank line after, each if there


def _section(lines: list[str]) -> list[_Entry] | None:
    """The entries of the index section of *lines*; None when no line is ``HEADING``.

    The one entry grammar of this module: an entry is a line opening with its
    ``[YYYY-MM-DD]`` tag, the ``[Source: …]`` line directly under it and the
    blank line after them, if there is one; the section runs from ``HEADING``
    to the next markdown heading. Any other line of the section is not part
    of an entry. *lines* may keep their line ends or not.
    """
    try:
        i = (
            next(n for n, line in enumerate(lines) if line.rstrip("\r\n") == HEADING)
            + 1
        )
    except StopIteration:
        return None
    entries: list[_Entry] = []
    while i < len(lines) and not _MD_HEADING_RE.match(lines[i]):
        m = ENTRY_RE.match(lines[i])
        if m is None:
            i += 1
            continue
        end = i + 1
        if end < len(lines) and lines[end].startswith(SOURCE_PREFIX):
            end += 1
        gap = end + 1 if end < len(lines) and not lines[end].strip() else end
        entries.append(_Entry(m.group(1), i, gap))
        i = end
    return entries


def _date(entry: _Entry) -> _dt.date | None:
    try:
        return _dt.date.fromisoformat(entry.tag)
    except ValueError:
        return None


def _without(lines: list[str], entries: list[_Entry]) -> str:
    """*lines* joined, less each of *entries* with the blank line after it."""
    drop = {n for entry in entries for n in range(entry.start, entry.gap)}
    return "".join(line for n, line in enumerate(lines) if n not in drop)
