"""Tests for tools/filesystem.py — configure, _check_path, read, write, edit."""

import json
import os
import time
from pathlib import Path

import pytest

import maintain_state
from tools.filesystem import _check_path, configure, tool_edit, tool_read, tool_write

# ─── Path Validation ─────────────────────────────────────────────


class TestPathValidation:
    def test_allowed_path_passes(self, fs_workspace):
        result = _check_path(str(fs_workspace / "hello.txt"))
        assert result is None

    def test_disallowed_path_rejected(self, fs_workspace):
        result = _check_path("/etc/passwd")
        assert result is not None
        assert result.startswith("Error: Path not allowed")

    def test_relative_path_refusal_says_an_absolute_path_is_required(
        self, fs_workspace, monkeypatch
    ):
        """A relative read("notes/nicolas.md") resolves against the daemon's cwd, so
        the refusal says why instead of a bare "Path not allowed"."""
        monkeypatch.chdir("/")
        result = _check_path("notes/nicolas.md")
        assert result == (
            "Error: Path not allowed: notes/nicolas.md — a relative path resolves against "
            "the daemon's working directory (/notes/nicolas.md); give the absolute path"
        )

    def test_absolute_path_refusal_keeps_its_wording(self, fs_workspace):
        assert _check_path("/etc/passwd") == "Error: Path not allowed: /etc/passwd"

    def test_traversal_blocked(self, fs_workspace):
        """Path with ../ is resolved before checking — traversal can't escape."""
        evil = str(fs_workspace / "subdir" / ".." / ".." / "etc" / "passwd")
        result = _check_path(evil)
        assert result is not None
        assert result.startswith("Error: Path not allowed")

    def test_empty_allowlist_exact_message(self):
        """Empty allowed_paths config denies with exact error message (fail-closed)."""
        from tools import filesystem

        original = filesystem._PATH_ALLOW
        filesystem._PATH_ALLOW = []
        try:
            result = _check_path("/tmp/anything")
            assert (
                result
                == "Error: No allowed paths configured — filesystem access denied"
            )
        finally:
            filesystem._PATH_ALLOW = original

    def test_error_lists_allowed_prefixes(self, tmp_path):
        """Denied path error shows allowed prefixes separated by ', '."""
        from tools import filesystem

        original = filesystem._PATH_ALLOW
        filesystem._PATH_ALLOW = ["/allowed/a", "/allowed/b"]
        try:
            result = _check_path("/etc/passwd")
            assert result is not None
            assert "not allowed" in result.lower()
            # Verify allowed prefixes are NOT leaked to the LLM
            assert "/allowed/a" not in result
            assert "/allowed/b" not in result
        finally:
            filesystem._PATH_ALLOW = original

    def test_tilde_expansion(self, tmp_path):
        """Tilde paths are expanded and resolved."""
        configure(["/home/"])
        result = _check_path("~/somefile")
        assert result is None or "not allowed" in result
        configure([str(tmp_path)])  # restore

    def test_symlink_escape_blocked(self, fs_workspace):
        """Symlink inside allowed dir pointing outside is blocked."""
        import os

        link = fs_workspace / "evil_link"
        try:
            os.symlink("/etc/passwd", str(link))
        except OSError:
            pytest.skip("Cannot create symlink")
        result = _check_path(str(link))
        assert result is not None
        assert result.startswith("Error: Path not allowed")

    def test_sibling_directory_name_rejected(self, fs_workspace):
        """Sibling dir whose name starts with the allowed prefix is blocked."""
        from pathlib import Path

        sibling = Path(str(fs_workspace) + "evil")
        sibling.mkdir(exist_ok=True)
        secret = sibling / "secret.txt"
        secret.write_text("gotcha")
        try:
            result = _check_path(str(secret))
            assert result is not None
            assert "not allowed" in result.lower()
        finally:
            secret.unlink()
            sibling.rmdir()

    def test_exact_prefix_directory_allowed(self, fs_workspace):
        """The allowed directory path itself (exact match) is accepted."""
        result = _check_path(str(fs_workspace))
        assert result is None


# ─── Read ────────────────────────────────────────────────────────


class TestRead:
    def test_simple_file_numbered_lines(self, fs_workspace):
        result = tool_read(str(fs_workspace / "hello.txt"))
        # Lines start at 1, not 0
        assert result.lstrip().startswith("1\t")
        assert "line one" in result
        assert "line two" in result

    def test_line_numbers_start_at_one(self, fs_workspace):
        """Line numbers must start at 1 for offset=0."""
        result = tool_read(str(fs_workspace / "hello.txt"))
        lines = result.strip().split("\n")
        # First line should be "     1\tline one\n"
        first_line = lines[0].strip()
        assert first_line.startswith("1\t")

    def test_line_numbers_with_offset(self, fs_workspace):
        """Line numbers reflect the offset — offset=1 means line numbers start at 2."""
        result = tool_read(str(fs_workspace / "hello.txt"), offset=1, limit=1)
        # Should show line 2 (offset 1 = second line, 0-indexed)
        stripped = result.strip().split("\n")[0].strip()
        assert stripped.startswith("2\t")
        assert "line two" in stripped

    def test_result_starts_clean(self, fs_workspace):
        """Result string starts with whitespace + line number, not garbage prefix."""
        result = tool_read(str(fs_workspace / "hello.txt"))
        # The result should start with spaces + "1" + tab, not "XXXX"
        assert not result.startswith("XXXX")

    def test_offset_and_limit(self, fs_workspace):
        result = tool_read(str(fs_workspace / "hello.txt"), offset=1, limit=1)
        assert "line two" in result
        assert "line one" not in result

    def test_file_not_found(self, fs_workspace):
        result = tool_read(str(fs_workspace / "nope.txt"))
        assert result.startswith("Error:")
        assert "not found" in result

    def test_directory_rejected(self, fs_workspace):
        result = tool_read(str(fs_workspace / "subdir"))
        assert result.startswith("Error:")
        assert "Not a file" in result

    def test_long_line_truncated(self, fs_workspace):
        result = tool_read(str(fs_workspace / "long.txt"))
        # long.txt has 3000 chars on one line, should be truncated at 2000
        assert "..." in result

    def test_truncation_boundary_at_2001_chars(self, fs_workspace):
        """A line of exactly 2001 chars (len > 2000) IS truncated."""
        # Write 2000 visible chars + \n = readlines gives a string of len 2001
        (fs_workspace / "boundary.txt").write_text("A" * 2000 + "\n")
        result = tool_read(str(fs_workspace / "boundary.txt"))
        assert "..." in result

    def test_no_truncation_at_2000_chars(self, fs_workspace):
        """A line of exactly 2000 chars (len == 2000, NOT > 2000) is NOT truncated."""
        # Write 1999 visible chars + \n = readlines gives a string of len 2000
        (fs_workspace / "exact.txt").write_text("B" * 1999 + "\n")
        result = tool_read(str(fs_workspace / "exact.txt"))
        assert "..." not in result

    def test_truncation_preserves_exactly_2000_chars(self, fs_workspace):
        """Truncated line has exactly 2000 chars of content, then '...\\n'."""
        content = "X" * 3000 + "\n"
        (fs_workspace / "trunc_exact.txt").write_text(content)
        result = tool_read(str(fs_workspace / "trunc_exact.txt"))
        # Extract the line content after the line number prefix
        line_content = result.split("\t", 1)[1]
        # Should be exactly 2000 X's followed by "...\n"
        assert line_content.startswith("X" * 2000)
        # Must NOT have 2001 X's (mutmut_35 would produce [:2001])
        assert not line_content.startswith("X" * 2001)
        # Truncation marker must be exactly "...\n", not "XX...\nXX"
        truncated_part = line_content[2000:]
        assert truncated_part == "...\n"

    def test_remaining_count_footer(self, fs_workspace):
        result = tool_read(str(fs_workspace / "hello.txt"), offset=0, limit=1)
        assert "more lines" in result

    def test_remaining_count_exact(self, fs_workspace):
        """Remaining count = total - offset - limit."""
        # hello.txt has 3 lines
        result = tool_read(str(fs_workspace / "hello.txt"), offset=0, limit=1)
        # Should show "[... 2 more lines]"
        assert "2 more lines" in result

    def test_no_remaining_when_all_shown(self, fs_workspace):
        """When limit covers all lines, no 'more lines' footer."""
        result = tool_read(str(fs_workspace / "hello.txt"), offset=0, limit=10)
        assert "more lines" not in result

    def test_no_remaining_at_exact_boundary(self, fs_workspace):
        """When offset + limit == total, no footer (< not <=)."""
        # hello.txt has 3 lines. offset=0, limit=3 → offset+limit == total → no footer
        result = tool_read(str(fs_workspace / "hello.txt"), offset=0, limit=3)
        assert "more lines" not in result

    def test_remaining_with_offset(self, fs_workspace):
        """Remaining count with offset: total(3) - offset(1) - limit(1) = 1."""
        result = tool_read(str(fs_workspace / "hello.txt"), offset=1, limit=1)
        assert "1 more lines" in result

    def test_default_limit_is_2000(self, fs_workspace):
        """Default limit=2000: file with 2002 lines returns exactly 2000."""
        content = "".join(f"line {i}\n" for i in range(2002))
        (fs_workspace / "big.txt").write_text(content)
        result = tool_read(str(fs_workspace / "big.txt"))  # no limit arg
        assert "2 more lines" in result
        # Count numbered content lines (line number prefix pattern)
        import re

        numbered_lines = re.findall(r"^\s*\d+\t", result, re.MULTILINE)
        assert len(numbered_lines) == 2000

    def test_blocked_path(self, fs_workspace):
        result = tool_read("/etc/passwd")
        assert result.startswith("Error:")
        assert "not allowed" in result


# ─── Read: character budget ──────────────────────────────────────


@pytest.fixture
def budget():
    """Set the read char budget for one test, restore the module global after."""
    from tools import filesystem

    original = filesystem._output_budget

    def _set(value):
        filesystem._output_budget = value

    yield _set
    filesystem._output_budget = original


def _rendered_line_numbers(result):
    """The line numbers read actually emitted, in order."""
    import re

    return [int(n) for n in re.findall(r"^\s*(\d+)\t", result, re.MULTILINE)]


class TestReadOutputBudget:
    """read paginates itself so the registry never head+tail cuts its middle.

    The defect these cover: a MEMORY.md grown past [tools] output_truncation
    came back from every read with thousands of chars removed from the MIDDLE
    and both ends intact. A membership test for an
    entry in the dropped region answered "absent" for an entry that was present.
    """

    @pytest.fixture
    def ledger(self, fs_workspace):
        """A file shaped like MEMORY.md: dated entries, well past any budget."""
        lines = [
            f"[2026-06-{i % 28 + 1:02d}] entry {i} " + "x" * 80 for i in range(400)
        ]
        (fs_workspace / "ledger.md").write_text("\n".join(lines) + "\n")
        return str(fs_workspace / "ledger.md")

    def test_no_hole_in_the_middle(self, ledger, budget):
        """The emitted lines are contiguous — the defect was a gap between ends."""
        budget(8000)
        nums = _rendered_line_numbers(tool_read(ledger))
        assert nums, "read returned no lines at all"
        assert nums == list(range(nums[0], nums[-1] + 1)), (
            "read skipped lines in the middle"
        )
        assert nums[0] == 1

    def test_stops_under_budget(self, ledger, budget):
        budget(8000)
        assert len(tool_read(ledger)) <= 8000

    def test_names_the_resume_offset(self, ledger, budget):
        budget(8000)
        result = tool_read(ledger)
        assert "more lines" in result
        import re

        m = re.search(r"read again with offset=(\d+)", result)
        assert m, f"no resume offset in continuation marker: {result[-120:]!r}"
        # The named offset is 0-based and points at the first unread line.
        last_shown = _rendered_line_numbers(result)[-1]
        assert int(m.group(1)) == last_shown

    def test_paging_reconstructs_the_whole_file(self, ledger, budget):
        """Following the offsets yields every line exactly once, in order."""
        budget(8000)
        import re

        seen, offset = [], 0
        for _ in range(50):  # bounded: 400 lines can't need 50 pages
            result = tool_read(ledger, offset=offset)
            seen.extend(_rendered_line_numbers(result))
            m = re.search(r"read again with offset=(\d+)", result)
            if not m:
                break
            offset = int(m.group(1))
        assert seen == list(range(1, 401))

    def test_entry_in_the_dropped_region_is_reachable(self, ledger, budget):
        """The exact production symptom: the registry cut kept both ends.

        Under the old behaviour the entry existed in the file and was absent
        from the read with no marker at its position. Now it is either present
        or the read says where to continue — never silently gone.
        """
        budget(8000)
        from tools import _smart_truncate

        result = _smart_truncate(tool_read(ledger), 8000, "read")
        nums = _rendered_line_numbers(result)
        assert nums == list(range(nums[0], nums[-1] + 1))
        assert "more lines" in result

    def test_zero_budget_is_unbounded(self, ledger, budget):
        """0 disables the char budget — the line limit alone governs."""
        budget(0)
        assert len(_rendered_line_numbers(tool_read(ledger))) == 400

    def test_always_emits_at_least_one_line(self, ledger, budget):
        """However tight the budget, a read never comes back empty."""
        budget(10)
        nums = _rendered_line_numbers(tool_read(ledger))
        assert nums == [1]

    def test_short_file_unaffected(self, fs_workspace, budget):
        budget(30000)
        result = tool_read(str(fs_workspace / "hello.txt"))
        assert "more lines" not in result


# ─── Write ───────────────────────────────────────────────────────


class TestWrite:
    def test_creates_file(self, fs_workspace):
        path = str(fs_workspace / "new.txt")
        result = tool_write(path, "hello world")
        assert "Written" in result
        assert (fs_workspace / "new.txt").read_text() == "hello world"

    def test_creates_parent_dirs(self, fs_workspace):
        path = str(fs_workspace / "a" / "b" / "deep.txt")
        result = tool_write(path, "deep content")
        assert "Written" in result
        assert (fs_workspace / "a" / "b" / "deep.txt").exists()

    def test_returns_char_count(self, fs_workspace):
        path = str(fs_workspace / "counted.txt")
        result = tool_write(path, "12345")
        assert "5" in result

    def test_blocked_path(self, fs_workspace):
        result = tool_write("/etc/evil.txt", "bad")
        assert result.startswith("Error:")
        assert "not allowed" in result


# ─── Edit ────────────────────────────────────────────────────────


class TestEdit:
    def test_single_replacement(self, fs_workspace):
        path = str(fs_workspace / "hello.txt")
        result = tool_edit(path, "line one", "LINE ONE")
        assert "Edited" in result
        content = (fs_workspace / "hello.txt").read_text()
        assert "LINE ONE" in content
        assert "line one" not in content

    def test_ambiguous_match_error(self, fs_workspace):
        # Write a file with repeated text
        path = str(fs_workspace / "repeat.txt")
        tool_write(path, "aaa\naaa\n")
        result = tool_edit(path, "aaa", "bbb")
        assert result.startswith("Error:")
        assert "2 times" in result

    def test_replace_all(self, fs_workspace):
        path = str(fs_workspace / "repeat.txt")
        tool_write(path, "aaa\naaa\n")
        result = tool_edit(path, "aaa", "bbb", replace_all=True)
        assert "Replaced 2" in result
        content = (fs_workspace / "repeat.txt").read_text()
        assert "aaa" not in content
        assert content.count("bbb") == 2

    def test_string_not_found(self, fs_workspace):
        path = str(fs_workspace / "hello.txt")
        result = tool_edit(path, "NONEXISTENT", "replacement")
        assert result.startswith("Error:")
        assert "not found" in result

    def test_blocked_path(self, fs_workspace):
        result = tool_edit("/etc/passwd", "root", "hacker")
        assert result.startswith("Error:")
        assert "not allowed" in result


class TestEditReadsTypographicCharactersAsTheirAsciiForm:
    """A model types `'`, `"`, `-` or `...` where the file holds ’, “ ”, — or
    … (or the reverse). Byte for byte the edit misses, and the model rewrites the
    line through `exec`, past every guard `edit` carries. After an exact
    miss the edit takes the one span that is equal once both sides are
    folded; anything else stays the miss it is."""

    FILE = "She said “fine” — and it’s done… for now.\nNext line.\n"

    def test_ascii_typed_for_the_files_typographic_characters_matches(
        self, fs_workspace
    ):
        target = fs_workspace / "notes.md"
        target.write_text(self.FILE, encoding="utf-8")
        result = tool_edit(
            str(target), 'said "fine" - and it\'s done... for', "said yes, done for"
        )
        assert result == f"Edited {target}"
        assert target.read_text(encoding="utf-8") == (
            "She said yes, done for now.\nNext line.\n"
        )

    def test_typographic_typed_for_the_files_ascii_matches(self, fs_workspace):
        target = fs_workspace / "notes.md"
        target.write_text('it\'s "done" - really...\n', encoding="utf-8")
        result = tool_edit(str(target), "it’s “done” – really…", "over")
        assert result == f"Edited {target}"
        assert target.read_text(encoding="utf-8") == "over\n"

    def test_a_no_break_space_reads_as_a_space(self, fs_workspace):
        target = fs_workspace / "notes.md"
        target.write_text("€\u00a0350 net\n", encoding="utf-8")
        assert tool_edit(str(target), "€ 350", "€ 300").startswith("Edited")
        assert target.read_text(encoding="utf-8") == "€ 300 net\n"

    def test_the_exact_match_wins_where_the_file_holds_both_forms(self, fs_workspace):
        target = fs_workspace / "notes.md"
        target.write_text("first it’s here\nthen it's there\n", encoding="utf-8")
        assert tool_edit(str(target), "it's", "it is").startswith("Edited")
        assert target.read_text(encoding="utf-8") == (
            "first it’s here\nthen it is there\n"
        )

    def test_two_spans_equal_once_folded_stay_a_miss(self, fs_workspace):
        target = fs_workspace / "notes.md"
        text = "one “quote”\ntwo „quote”\n"
        target.write_text(text, encoding="utf-8")
        result = tool_edit(str(target), '"quote"', "x")
        assert result.startswith("Error: old_string not found")
        assert target.read_text(encoding="utf-8") == text

    def test_a_match_that_ends_inside_an_ellipsis_is_no_span_of_the_file(
        self, fs_workspace
    ):
        target = fs_workspace / "notes.md"
        target.write_text("wait… what\n", encoding="utf-8")
        result = tool_edit(str(target), "wait..", "hold")
        assert result.startswith("Error: old_string not found")
        assert target.read_text(encoding="utf-8") == "wait… what\n"

    def test_replace_all_takes_the_one_folded_span(self, fs_workspace):
        target = fs_workspace / "notes.md"
        target.write_text("it’s here\n", encoding="utf-8")
        result = tool_edit(str(target), "it's", "it is", replace_all=True)
        assert result == f"Replaced 1 occurrences in {target}"
        assert target.read_text(encoding="utf-8") == "it is here\n"

    def test_text_that_differs_in_more_than_typography_stays_a_miss(self, fs_workspace):
        target = fs_workspace / "notes.md"
        target.write_text(self.FILE, encoding="utf-8")
        result = tool_edit(str(target), 'said "fine" -- and', "x")
        assert result.startswith("Error: old_string not found")
        assert target.read_text(encoding="utf-8") == self.FILE


# ─── Operator-owned write-guard ──────────────────────────────────


class TestLockedFileGuard:
    """write/edit refuse the operator-owned protocol files at the workspace root:
    the resolved target is compared, so a symlink or ``..`` onto one is refused
    and a same-named file elsewhere is not."""

    LOCKED = ["SOUL.md", "AGENTS.md", "TOOLS.md", "MAINTAIN.md"]

    @staticmethod
    def _refusal(name):
        # agent_fs's [user] name is "nicolas" and it sets no display_name.
        return (
            f"Error: {name} is operator-owned; raise changes with nicolas, "
            "don't edit it directly."
        )

    @staticmethod
    def _agent(tmp_path, agent_fs):
        """The daemon's wiring: a workspace, allowlisted through its parent."""
        ws = tmp_path / "workspace"
        (ws / "notes").mkdir(parents=True)
        agent_fs(ws, tmp_path / "data")
        return ws

    @pytest.mark.parametrize("name", LOCKED)
    def test_write_refuses_locked_file_at_the_workspace_root(
        self, tmp_path, agent_fs, name
    ):
        ws = self._agent(tmp_path, agent_fs)
        assert tool_write(str(ws / name), "tampered") == self._refusal(name)
        assert not (ws / name).exists()

    @pytest.mark.parametrize("name", LOCKED)
    def test_edit_refuses_locked_file_at_the_workspace_root(
        self, tmp_path, agent_fs, name
    ):
        ws = self._agent(tmp_path, agent_fs)
        (ws / name).write_text("original line\n")
        assert tool_edit(str(ws / name), "original", "tampered") == self._refusal(name)
        assert (ws / name).read_text() == "original line\n"

    @pytest.mark.parametrize("name", LOCKED)
    def test_the_reference_deployments_root_files_stay_refused(
        self, tmp_path, agent_fs, name
    ):
        """Its [agent] workspace is /data/workspace; a note below it is not locked."""
        from tools import filesystem

        agent_fs(Path("/data/workspace"), tmp_path / "data")
        assert filesystem._guard_locked(f"/data/workspace/{name}") == self._refusal(
            name
        )
        assert filesystem._guard_locked(f"/data/workspace/notes/input/{name}") is None

    def test_a_path_that_climbs_back_to_the_root_is_refused(self, tmp_path, agent_fs):
        ws = self._agent(tmp_path, agent_fs)
        assert tool_write(str(ws / "notes" / ".." / "SOUL.md"), "x") == self._refusal(
            "SOUL.md"
        )

    def test_a_symlink_that_resolves_to_a_locked_file_is_refused(
        self, tmp_path, agent_fs
    ):
        ws = self._agent(tmp_path, agent_fs)
        (ws / "AGENTS.md").write_text("rules\n")
        link = tmp_path / "elsewhere" / "shortcut.md"
        link.parent.mkdir()
        link.symlink_to(ws / "AGENTS.md")
        assert tool_write(str(link), "mine") == self._refusal("AGENTS.md")
        assert tool_edit(str(link), "rules", "mine") == self._refusal("AGENTS.md")
        assert (ws / "AGENTS.md").read_text() == "rules\n"

    def test_a_symlinked_directory_onto_the_workspace_is_refused(
        self, tmp_path, agent_fs
    ):
        ws = self._agent(tmp_path, agent_fs)
        (tmp_path / "ws-link").symlink_to(ws)
        assert tool_write(
            str(tmp_path / "ws-link" / "MAINTAIN.md"), "x"
        ) == self._refusal("MAINTAIN.md")
        assert not (ws / "MAINTAIN.md").exists()

    @pytest.mark.parametrize("where", ["outside", "below-the-root"])
    def test_a_locked_name_off_the_workspace_root_is_writable(
        self,
        tmp_path,
        agent_fs,
        where,
    ):
        ws = self._agent(tmp_path, agent_fs)
        target = (tmp_path / "x" if where == "outside" else ws / "notes") / "AGENTS.md"
        assert tool_write(str(target), "a note").startswith("Written")
        assert target.read_text() == "a note"

    def test_edit_of_a_locked_name_below_the_workspace_root_goes_through(
        self,
        tmp_path,
        agent_fs,
    ):
        ws = self._agent(tmp_path, agent_fs)
        target = ws / "notes" / "SOUL.md"
        target.write_text("draft\n")
        assert tool_edit(str(target), "draft", "final") == f"Edited {target}"
        assert target.read_text() == "final\n"

    def test_a_locked_name_off_the_root_still_meets_the_allowlist(
        self, tmp_path, agent_fs
    ):
        self._agent(tmp_path, agent_fs)
        assert tool_write("/etc/SOUL.md", "x").startswith("Error: Path not allowed")

    def test_a_locked_file_at_the_root_is_refused_outside_the_allowlist(
        self,
        tmp_path,
        agent_fs,
    ):
        ws = self._agent(tmp_path, agent_fs)
        configure([str(tmp_path / "elsewhere")])
        assert tool_write(str(ws / "SOUL.md"), "x") == self._refusal("SOUL.md")

    def test_a_path_that_does_not_resolve_is_judged_by_its_basename(
        self,
        tmp_path,
        agent_fs,
    ):
        ws = self._agent(tmp_path, agent_fs)
        assert tool_write(str(ws / "a\0b" / "SOUL.md"), "x") == self._refusal("SOUL.md")

    def test_with_no_workspace_the_locked_names_are_refused_in_any_directory(
        self,
        fs_workspace,
        monkeypatch,
    ):
        """Fail closed: without a workspace the guard cannot place the root."""
        from tools import filesystem

        monkeypatch.setattr(filesystem, "_workspace", None)
        assert "operator-owned" in tool_write(
            str(fs_workspace / "subdir" / "AGENTS.md"), "x"
        )
        assert "operator-owned" in tool_write("/etc/SOUL.md", "x")
        assert not (fs_workspace / "subdir" / "AGENTS.md").exists()

    def test_write_allows_non_locked_md(self, fs_workspace):
        """A different .md (e.g. MEMORY.md, USER.md) is writable."""
        for name in ("MEMORY.md", "USER.md", "NOTES.md"):
            result = tool_write(str(fs_workspace / name), "content")
            assert "Written" in result

    def test_edit_allows_non_locked_md(self, fs_workspace):
        target = fs_workspace / "MEMORY.md"
        target.write_text("old text\n")
        result = tool_edit(str(target), "old", "new")
        assert "Edited" in result
        assert target.read_text() == "new text\n"


# ─── A correction kept as a scene ────────────────────────────────


class TestCorrectionSceneGuard:
    """write and edit refuse a correction scene added to a file loaded into
    every turn: a pass can write such a line into MEMORY.md even with "never
    the scene" in its brief."""

    LINE = (
        "[2026-09-30] Evening, light: the user sent a crossword puzzle (cryptic) for "
        "fun — I botched the first read by guessing the wrong grid's clue "
        "numbering, the user caught it clean with a photo, no fuss."
    )
    SOURCE = "[Source: /data/workspace/notes/diaries/2026-09-30.md]"

    @staticmethod
    def _agent(tmp_path, agent_fs):
        ws = tmp_path / "workspace"
        (ws / "notes" / "diaries").mkdir(parents=True)
        (ws / "MEMORY.md").write_text("## Rolling Diary Index\n\n")
        agent_fs(ws, tmp_path / "data")
        return ws

    def test_an_edit_adding_a_scene_to_an_always_loaded_file_is_refused(
        self, tmp_path, agent_fs
    ):
        ws = self._agent(tmp_path, agent_fs)
        result = tool_edit(
            str(ws / "MEMORY.md"),
            "## Rolling Diary Index\n",
            f"## Rolling Diary Index\n{self.LINE}\n{self.SOURCE}\n",
        )
        assert result.startswith("Error: MEMORY.md not changed")
        assert '"botched", "caught it"' in result
        assert (ws / "MEMORY.md").read_text() == "## Rolling Diary Index\n\n"

    def test_a_write_adding_a_scene_to_an_always_loaded_file_is_refused(
        self, tmp_path, agent_fs
    ):
        ws = self._agent(tmp_path, agent_fs)
        result = tool_write(str(ws / "CONTEXT.md"), f"## Mood lately\n{self.LINE}\n")
        assert result.startswith("Error: CONTEXT.md not changed")
        assert not (ws / "CONTEXT.md").exists()

    def test_the_line_without_the_scene_is_written(self, tmp_path, agent_fs):
        ws = self._agent(tmp_path, agent_fs)
        line = (
            "[2026-09-30] Evening, light: the user sent a crossword puzzle (cryptic) "
            "for fun; the finished grid took them twenty minutes."
        )
        assert (
            tool_edit(
                str(ws / "MEMORY.md"),
                "## Rolling Diary Index\n",
                f"## Rolling Diary Index\n{line}\n",
            )
            == f"Edited {ws / 'MEMORY.md'}"
        )

    def test_an_edit_keeping_a_scene_already_in_the_file_goes_through(
        self, tmp_path, agent_fs
    ):
        """Step A-pre extends yesterday's line; a phrase it already carried is not new."""
        ws = self._agent(tmp_path, agent_fs)
        (ws / "MEMORY.md").write_text(f"## Rolling Diary Index\n{self.LINE}\n")
        result = tool_edit(
            str(ws / "MEMORY.md"),
            self.LINE,
            self.LINE + " Later the user named their long-term plan in one sentence.",
        )
        assert result == f"Edited {ws / 'MEMORY.md'}"

    def test_a_write_keeping_a_scene_already_in_the_file_goes_through(
        self, tmp_path, agent_fs
    ):
        ws = self._agent(tmp_path, agent_fs)
        (ws / "MEMORY.md").write_text(f"{self.LINE}\n")
        assert tool_write(str(ws / "MEMORY.md"), f"# Memory\n{self.LINE}\n").startswith(
            "Written"
        )

    def test_the_diary_keeps_its_scene(self, tmp_path, agent_fs):
        """The diary is the agent's own: it is not loaded into every turn and is not checked."""
        ws = self._agent(tmp_path, agent_fs)
        diary = ws / "notes" / "diaries" / "2026-09-30.md"
        assert tool_write(str(diary), self.LINE).startswith("Written")

    def test_a_same_named_file_off_the_workspace_root_is_not_checked(
        self, tmp_path, agent_fs
    ):
        ws = self._agent(tmp_path, agent_fs)
        (ws / "notes" / "input").mkdir()
        assert tool_write(
            str(ws / "notes" / "input" / "MEMORY.md"), self.LINE
        ).startswith("Written")


# ─── The agent's own-write record ────────────────────────────────


class TestOwnWriteRecord:
    """write and edit record the mtime they left, so the change detectors can
    tell the agent's own write from someone else's.

    USER.md is the agent's to edit, and without the record its own edit reads
    as an operator's: the next turn is told the file "changed after your last
    turn", and the next /maintain fire dispatches a paid pass on it.
    """

    @staticmethod
    def _agent(tmp_path, agent_fs):
        ws = tmp_path / "workspace"
        (ws / "notes" / "input").mkdir(parents=True)
        (ws / "USER.md").write_text("# User\n")
        data_dir = tmp_path / "data"
        agent_fs(ws, data_dir)
        return ws, maintain_state.self_writes_path(data_dir)

    def test_write_records_the_mtime_it_left(self, tmp_path, agent_fs):
        ws, record = self._agent(tmp_path, agent_fs)
        target = ws / "notes" / "input" / "idea.md"
        assert tool_write(str(target), "an idea").startswith("Written")
        assert json.loads(record.read_text()) == {
            "notes/input/idea.md": target.stat().st_mtime_ns
        }

    def test_edit_records_the_mtime_it_left(self, tmp_path, agent_fs):
        ws, record = self._agent(tmp_path, agent_fs)
        assert (
            tool_edit(str(ws / "USER.md"), "# User", "# User\n- moved to Porto")
            == f"Edited {ws / 'USER.md'}"
        )
        assert json.loads(record.read_text()) == {
            "USER.md": (ws / "USER.md").stat().st_mtime_ns
        }

    def test_the_name_is_the_workspace_relative_path_the_detectors_use(
        self,
        tmp_path,
        agent_fs,
    ):
        ws, record = self._agent(tmp_path, agent_fs)
        tool_write(str(ws / "notes" / ".." / "USER.md"), "# User\n")
        assert list(json.loads(record.read_text())) == ["USER.md"]

    def test_a_write_the_os_refuses_records_nothing(
        self, tmp_path, agent_fs, monkeypatch
    ):
        ws, record = self._agent(tmp_path, agent_fs)
        target = ws / "USER.md"
        # The OS refusal is raised at the filesystem boundary, not provoked with
        # chmod: root (the CI container) is never refused by file modes.
        real_open = Path.open

        def refuse_writes(self: Path, mode: str = "r", *args: object, **kwargs: object):
            if "w" in mode:
                raise PermissionError(13, "Permission denied", str(self))
            return real_open(self, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", refuse_writes)
        assert tool_write(str(target), "x").startswith("Error: Permission denied")
        assert tool_edit(str(target), "# User", "x").startswith(
            "Error: Permission denied"
        )
        assert not record.exists()

    def test_a_refused_or_unmatched_edit_records_nothing(self, tmp_path, agent_fs):
        ws, record = self._agent(tmp_path, agent_fs)
        (ws / "AGENTS.md").write_text("rules\n")
        assert "operator-owned" in tool_edit(str(ws / "AGENTS.md"), "rules", "mine")
        assert "operator-owned" in tool_write(str(ws / "SOUL.md"), "mine")
        assert "not found" in tool_edit(str(ws / "USER.md"), "no such text", "x")
        assert "not allowed" in tool_write("/etc/lucyd-test.md", "x")
        assert not record.exists()

    def test_a_write_outside_the_workspace_records_nothing(self, tmp_path, agent_fs):
        _ws, record = self._agent(tmp_path, agent_fs)
        assert tool_write(str(tmp_path / "scratch.md"), "x").startswith("Written")
        assert not record.exists()

    def test_the_record_keeps_only_files_still_as_the_agent_left_them(
        self,
        tmp_path,
        agent_fs,
    ):
        """Bounded: one entry per file whose current mtime is the agent's last write's."""
        ws, record = self._agent(tmp_path, agent_fs)
        for name in ("gone.md", "users-now.md", "kept.md"):
            tool_write(str(ws / "notes" / "input" / name), name)
        (ws / "notes" / "input" / "gone.md").unlink()
        later = time.time() + 5
        os.utime(ws / "notes" / "input" / "users-now.md", (later, later))
        tool_write(str(ws / "USER.md"), "# User\n")
        assert sorted(json.loads(record.read_text())) == [
            "USER.md",
            "notes/input/kept.md",
        ]

    def test_an_unwritable_record_never_fails_the_write(
        self,
        tmp_path,
        agent_fs,
        caplog,
    ):
        ws = tmp_path / "workspace"
        ws.mkdir()
        blocker = tmp_path / "data"
        blocker.write_text("a file where the data dir should be")
        agent_fs(ws, blocker)
        assert tool_write(str(ws / "USER.md"), "# User\n").startswith("Written")
        assert (ws / "USER.md").read_text() == "# User\n"
        assert "own write" in caplog.text


# ─── A note into notes/input/ on a turn with nobody to ask ──────


@pytest.fixture
def talker():
    """Set the dispatching talker as the pipeline does; reset it after."""
    from tools import set_dispatching_talker

    yield set_dispatching_talker
    set_dispatching_talker("")


class TestInputNoteGuard:
    """write and edit refuse a note into notes/input/ on a system or agent
    turn: the agent asks the user before it writes a note to the input folder,
    and on a maintenance pass nobody can be asked; on a user turn asking first
    is the agent's judgment."""

    # agent_fs's [user] name is "nicolas", no display_name, no pronouns.
    REFUSAL = (
        "Error: Not written — a note goes into notes/input/ only after nicolas says "
        "yes in conversation, and no conversation is in this turn. Keep what you "
        "found as facts, and write one line where your workspace keeps what you are "
        "holding for them, saying what the note would say; ask them about it the "
        "next time you talk."
    )

    @staticmethod
    def _agent(tmp_path, agent_fs):
        ws = tmp_path / "workspace"
        (ws / "notes" / "input").mkdir(parents=True)
        (ws / "notes" / "sales").mkdir()
        agent_fs(ws, tmp_path / "data")
        return ws

    @pytest.mark.parametrize("who", ["system", "agent"])
    def test_a_turn_with_no_conversation_writes_no_input_note(
        self,
        tmp_path,
        agent_fs,
        talker,
        who,
    ):
        ws = self._agent(tmp_path, agent_fs)
        talker(who)
        assert (
            tool_write(str(ws / "notes" / "input" / "x.md"), "a draft") == self.REFUSAL
        )
        assert not (ws / "notes" / "input" / "x.md").exists()

    @pytest.mark.parametrize("who", ["user", ""])
    def test_a_turn_with_someone_to_ask_writes_it(
        self, tmp_path, agent_fs, talker, who
    ):
        ws = self._agent(tmp_path, agent_fs)
        talker(who)
        assert tool_write(str(ws / "notes" / "input" / "x.md"), "a draft").startswith(
            "Written"
        )
        assert (ws / "notes" / "input" / "x.md").read_text() == "a draft"

    def test_a_path_that_climbs_into_the_input_directory_is_refused(
        self,
        tmp_path,
        agent_fs,
        talker,
    ):
        ws = self._agent(tmp_path, agent_fs)
        talker("system")
        climbing = ws / "notes" / "sales" / ".." / "input" / "x.md"
        assert tool_write(str(climbing), "a draft") == self.REFUSAL
        assert not (ws / "notes" / "input" / "x.md").exists()

    def test_a_symlink_into_the_input_directory_is_refused(
        self, tmp_path, agent_fs, talker
    ):
        ws = self._agent(tmp_path, agent_fs)
        (tmp_path / "drop").symlink_to(ws / "notes" / "input")
        talker("system")
        assert tool_write(str(tmp_path / "drop" / "x.md"), "a draft") == self.REFUSAL
        assert not (ws / "notes" / "input" / "x.md").exists()

    def test_an_edit_of_the_users_input_note_is_refused(
        self, tmp_path, agent_fs, talker
    ):
        ws = self._agent(tmp_path, agent_fs)
        note = ws / "notes" / "input" / "users.md"
        note.write_text("the user's idea\n")
        talker("system")
        assert (
            tool_edit(str(note), "the user's idea", "the agent's rewrite")
            == self.REFUSAL
        )
        assert note.read_text() == "the user's idea\n"

    def test_a_write_elsewhere_in_the_workspace_goes_through(
        self, tmp_path, agent_fs, talker
    ):
        ws = self._agent(tmp_path, agent_fs)
        talker("system")
        assert tool_write(
            str(ws / "CONTEXT.md"), "## Holding\n- the draft\n"
        ).startswith("Written")
        assert tool_write(str(ws / "notes" / "inputs.md"), "x").startswith("Written")

    def test_a_locked_file_keeps_its_own_refusal(self, tmp_path, agent_fs, talker):
        ws = self._agent(tmp_path, agent_fs)
        talker("system")
        assert tool_write(str(ws / "AGENTS.md"), "x") == (
            "Error: AGENTS.md is operator-owned; raise changes with nicolas, "
            "don't edit it directly."
        )


# ─── An operator turn writes nothing into the workspace ─────────


OPERATOR_RULE = (
    "on an operator turn your workspace stays as it is, so nothing from this "
    "session becomes part of what you keep; give what you would have written in "
    "your reply."
)


class TestOperatorTurnWritesNoWorkspaceFile:
    """On an operator turn write and edit refuse every target in the workspace:
    the agent's context loads its files and its index reads them, and nothing an
    administrator says may become the agent's. Reading stays."""

    REFUSAL = f"Error: Not written — {OPERATOR_RULE}"

    @staticmethod
    def _agent(tmp_path, agent_fs):
        ws = tmp_path / "workspace"
        (ws / "notes" / "input").mkdir(parents=True)
        (ws / "MEMORY.md").write_text("# Memory\n")
        agent_fs(ws, tmp_path / "data")
        return ws

    @pytest.mark.parametrize(
        "name",
        [
            "MEMORY.md",
            "CONTEXT.md",
            "notes/diaries/2026-12-07.md",
            "notes/input/x.md",
            "skills/new/SKILL.md",
        ],
    )
    def test_write_refuses_every_workspace_file(self, tmp_path, agent_fs, talker, name):
        ws = self._agent(tmp_path, agent_fs)
        before = {p: p.read_bytes() for p in ws.rglob("*") if p.is_file()}
        talker("operator")
        assert tool_write(str(ws / name), "the operator said") == self.REFUSAL
        assert {p: p.read_bytes() for p in ws.rglob("*") if p.is_file()} == before

    def test_edit_refuses_a_workspace_file(self, tmp_path, agent_fs, talker):
        ws = self._agent(tmp_path, agent_fs)
        talker("operator")
        assert tool_edit(str(ws / "MEMORY.md"), "# Memory", "# Mine") == self.REFUSAL
        assert (ws / "MEMORY.md").read_text() == "# Memory\n"

    def test_a_path_that_climbs_back_into_the_workspace_is_refused(
        self, tmp_path, agent_fs, talker
    ):
        ws = self._agent(tmp_path, agent_fs)
        (tmp_path / "elsewhere").mkdir()
        talker("operator")
        climbing = tmp_path / "elsewhere" / ".." / "workspace" / "x.md"
        assert tool_write(str(climbing), "x") == self.REFUSAL
        assert not (ws / "x.md").exists()

    def test_reading_and_a_file_outside_the_workspace_stay_open(
        self, tmp_path, agent_fs, talker
    ):
        ws = self._agent(tmp_path, agent_fs)
        talker("operator")
        assert "# Memory" in tool_read(str(ws / "MEMORY.md"))
        assert tool_write(str(tmp_path / "draft.md"), "x").startswith("Written")
        assert tool_edit(str(tmp_path / "draft.md"), "x", "y") == (
            f"Edited {tmp_path / 'draft.md'}"
        )

    def test_a_locked_file_keeps_its_own_refusal(self, tmp_path, agent_fs, talker):
        ws = self._agent(tmp_path, agent_fs)
        talker("operator")
        assert tool_write(str(ws / "SOUL.md"), "x") == (
            "Error: SOUL.md is operator-owned; raise changes with nicolas, "
            "don't edit it directly."
        )

    @pytest.mark.parametrize("who", ["user", "system", "agent", ""])
    def test_every_other_turn_writes_the_workspace_as_before(
        self, tmp_path, agent_fs, talker, who
    ):
        ws = self._agent(tmp_path, agent_fs)
        talker(who)
        assert tool_write(str(ws / "CONTEXT.md"), "## Holding\n").startswith("Written")
        assert tool_edit(str(ws / "MEMORY.md"), "# Memory", "# Mine") == (
            f"Edited {ws / 'MEMORY.md'}"
        )


# ─── An exec or run_script child on a turn with nobody to ask ───


class TestChildWriteGuard:
    """What write and edit refuse, an exec or run_script child cannot leave
    behind on a system or agent turn either: a model can make its file changes
    through exec writes, past every write/edit guard. The effect is compared,
    not the command."""

    INPUT_RULE = (
        "a note goes into notes/input/ only after nicolas says yes in conversation, "
        "and no conversation is in this turn. Keep what you found as facts, and write "
        "one line where your workspace keeps what you are holding for them, saying "
        "what the note would say; ask them about it the next time you talk."
    )

    @staticmethod
    def _agent(tmp_path, monkeypatch):
        """A workspace with one note of the user's in input/ and AGENTS.md, guarded."""
        from config import DEFAULT_PRONOUNS
        from tools import shell
        from tools.filesystem import ChildWriteGuard

        ws = tmp_path / "workspace"
        (ws / "notes" / "input").mkdir(parents=True)
        (ws / "notes" / "input" / "users.md").write_text("the user's idea\n")
        (ws / "AGENTS.md").write_text("the rules\n")
        guard = ChildWriteGuard(
            workspace=ws,
            held=tmp_path / "held",
            display_name="nicolas",
            pronouns=DEFAULT_PRONOUNS,
            watched=(),
            self_writes=tmp_path / "self-writes.json",
        )
        monkeypatch.setattr(shell, "_guard", guard)
        return ws, tmp_path / "held"

    @staticmethod
    def _held(held):
        return sorted(
            p.relative_to(held).parts[1:] for p in held.rglob("*") if p.is_file()
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("who", ["system", "agent"])
    async def test_a_note_the_command_writes_into_input_is_taken_out_and_held(
        self,
        tmp_path,
        monkeypatch,
        talker,
        who,
    ):
        from tools.shell import tool_exec

        ws, held = self._agent(tmp_path, monkeypatch)
        talker(who)
        result = await tool_exec(f"printf 'a draft' > {ws}/notes/input/x.md; echo done")
        assert (
            result
            == f"done\n\n\nNot written: undone in notes/input/x.md — {self.INPUT_RULE}"
        )
        assert not (ws / "notes" / "input" / "x.md").exists()
        assert (ws / "notes" / "input" / "users.md").read_text() == "the user's idea\n"
        assert self._held(held) == [("notes", "input", "x.md")]
        (kept,) = [p for p in held.rglob("x.md")]
        assert kept.read_text() == "a draft"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("who", ["user", ""])
    async def test_a_turn_with_someone_to_ask_keeps_what_the_command_wrote(
        self,
        tmp_path,
        monkeypatch,
        talker,
        who,
    ):
        from tools.shell import tool_exec

        ws, held = self._agent(tmp_path, monkeypatch)
        talker(who)
        result = await tool_exec(f"printf 'a draft' > {ws}/notes/input/x.md; echo done")
        assert result == "done\n"
        assert (ws / "notes" / "input" / "x.md").read_text() == "a draft"
        assert not held.exists()

    @pytest.mark.asyncio
    async def test_the_users_note_the_command_changed_is_put_back(
        self, tmp_path, monkeypatch, talker
    ):
        from tools.shell import tool_exec

        ws, held = self._agent(tmp_path, monkeypatch)
        talker("agent")
        result = await tool_exec(f"echo 'an addition' >> {ws}/notes/input/users.md")
        assert (
            result
            == f"(no output)\n\nNot written: undone in notes/input/users.md — {self.INPUT_RULE}"
        )
        assert (ws / "notes" / "input" / "users.md").read_text() == "the user's idea\n"
        (kept,) = [p for p in held.rglob("users.md")]
        assert kept.read_text() == "the user's idea\nan addition\n"

    @pytest.mark.asyncio
    async def test_a_note_in_a_new_subdirectory_is_taken_out(
        self, tmp_path, monkeypatch, talker
    ):
        from tools.shell import tool_exec

        ws, held = self._agent(tmp_path, monkeypatch)
        talker("system")
        result = await tool_exec(
            f"mkdir -p {ws}/notes/input/drafts && printf x > {ws}/notes/input/drafts/y.md"
        )
        assert "Not written: undone in notes/input/drafts/y.md — " in result
        assert not (ws / "notes" / "input" / "drafts" / "y.md").exists()
        assert self._held(held) == [("notes", "input", "drafts", "y.md")]

    @pytest.mark.asyncio
    async def test_a_command_that_only_reads_is_untouched(
        self, tmp_path, monkeypatch, talker
    ):
        from tools.shell import tool_exec

        ws, held = self._agent(tmp_path, monkeypatch)
        talker("system")
        assert (
            await tool_exec(f"ls {ws}/notes/input; cat {ws}/AGENTS.md")
            == "users.md\nthe rules\n"
        )
        assert not held.exists()

    @pytest.mark.asyncio
    async def test_a_note_that_left_input_while_the_command_ran_stays_gone(
        self,
        tmp_path,
        monkeypatch,
        talker,
    ):
        """The filer moves notes out of input/ on its own schedule; a vanished
        note is no evidence of the child, and putting it back files it twice."""
        from tools.shell import tool_exec

        ws, held = self._agent(tmp_path, monkeypatch)
        talker("system")
        assert await tool_exec(f"rm {ws}/notes/input/users.md") == "(no output)"
        assert not (ws / "notes" / "input" / "users.md").exists()
        assert not held.exists()

    @pytest.mark.asyncio
    async def test_a_locked_file_the_command_rewrote_is_put_back(
        self,
        tmp_path,
        monkeypatch,
        talker,
    ):
        from tools.shell import tool_exec

        ws, held = self._agent(tmp_path, monkeypatch)
        talker("system")
        result = await tool_exec(
            f"python3 -c \"open('{ws}/AGENTS.md', 'w').write('my rules')\""
        )
        assert result == (
            "(no output)\n\nNot written: AGENTS.md is back as it was — AGENTS.md is "
            "operator-owned; raise changes with nicolas, don't edit it directly."
        )
        assert (ws / "AGENTS.md").read_text() == "the rules\n"
        (kept,) = [p for p in held.rglob("AGENTS.md")]
        assert kept.read_text() == "my rules"

    @pytest.mark.asyncio
    async def test_a_locked_file_the_command_created_or_removed_is_put_back(
        self,
        tmp_path,
        monkeypatch,
        talker,
    ):
        from tools.shell import tool_exec

        ws, held = self._agent(tmp_path, monkeypatch)
        talker("system")
        result = await tool_exec(f"rm {ws}/AGENTS.md; printf mine > {ws}/SOUL.md")
        assert "Not written: AGENTS.md is back as it was — " in result
        assert "Not written: SOUL.md is back as it was — " in result
        assert (ws / "AGENTS.md").read_text() == "the rules\n"
        assert not (ws / "SOUL.md").exists()
        assert self._held(held) == [("SOUL.md",)]

    @pytest.mark.asyncio
    async def test_a_file_put_back_has_its_mode_and_mtime_back(
        self, tmp_path, monkeypatch, talker
    ):
        """A restored file with a new mtime reads as changed to every mtime
        reader: a restored AGENTS.md or USER.md raises the identity-change cue
        in the user's next turn though its text is the same."""
        from tools.shell import tool_exec

        ws, _held = self._agent(tmp_path, monkeypatch)
        os.chmod(ws / "AGENTS.md", 0o640)
        os.utime(ws / "AGENTS.md", ns=(1_000_000_000, 1_000_000_000))
        talker("system")
        await tool_exec(f"rm {ws}/AGENTS.md; printf mine > {ws}/AGENTS.md")
        st = (ws / "AGENTS.md").stat()
        assert (ws / "AGENTS.md").read_text() == "the rules\n"
        assert (st.st_mtime_ns, st.st_mode & 0o777) == (1_000_000_000, 0o640)

    @pytest.mark.asyncio
    async def test_a_command_that_timed_out_is_still_compared(
        self,
        tmp_path,
        monkeypatch,
        talker,
    ):
        from tools.shell import tool_exec

        ws, _held = self._agent(tmp_path, monkeypatch)
        talker("system")
        result = await tool_exec(
            f"printf x > {ws}/notes/input/x.md; sleep 5", timeout=1
        )
        assert result.startswith(
            "Error: Command timed out after 1s\n\nNot written: undone in "
            "notes/input/x.md — "
        )
        assert not (ws / "notes" / "input" / "x.md").exists()

    @pytest.mark.asyncio
    async def test_a_second_child_in_the_batch_starts_after_the_first_is_undone(
        self,
        tmp_path,
        monkeypatch,
        talker,
    ):
        """Two guarded children at once would each compare against the other's
        half-done state: the second could keep the first's write as its own
        "before" and put it back after the first undid it."""
        import asyncio

        from tools import filesystem
        from tools.shell import tool_exec

        ws, _held = self._agent(tmp_path, monkeypatch)
        monkeypatch.setattr(filesystem, "_CHILD_LOCK", asyncio.Lock())
        talker("system")
        first, second = await asyncio.gather(
            tool_exec(f"printf mine > {ws}/AGENTS.md; sleep 0.3"),
            tool_exec(f"sleep 0.1; cat {ws}/AGENTS.md"),
        )
        assert "Not written: AGENTS.md is back as it was" in first
        assert second == "the rules\n"
        assert (ws / "AGENTS.md").read_text() == "the rules\n"

    @pytest.mark.asyncio
    async def test_a_run_script_child_is_guarded_the_same(
        self, tmp_path, monkeypatch, talker
    ):
        import asyncio

        import tools.scripting as scripting
        from tool_rpc import CapabilityStore
        from tools import ToolRegistry, ToolSpec, shell

        ws, held = self._agent(tmp_path, monkeypatch)
        monkeypatch.setattr(scripting, "_guard", shell._guard)
        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                name="read",
                description="d",
                input_schema={"type": "object", "properties": {}},
                function=lambda: "r",
            ),
            source="test",
        )
        monkeypatch.setattr(scripting, "_store", CapabilityStore())
        monkeypatch.setattr(scripting, "_registry", registry)

        class _Proc:
            returncode = 0

            async def communicate(self):
                (ws / "notes" / "input" / "x.md").write_text("from the script")
                return (b"ok\n", b"")

        async def _spawn(*_args, **_kwargs):
            return _Proc()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _spawn)
        talker("system")
        result = await scripting.tool_run_script("print('ok')")
        assert (
            result
            == f"ok\n\n\nNot written: undone in notes/input/x.md — {self.INPUT_RULE}"
        )
        assert not (ws / "notes" / "input" / "x.md").exists()
        assert self._held(held) == [("notes", "input", "x.md")]

    def test_the_daemon_keeps_held_copies_under_the_maintain_directory(self, tmp_path):
        from config import Config
        from tools.filesystem import ChildWriteGuard

        cfg = Config(
            {
                "agent": {"name": "Lucy", "workspace": str(tmp_path / "ws")},
                "user": {
                    "name": "nicolas",
                    "display_name": "Nicolas",
                    "pronouns": "he/him/his",
                },
                "models": {
                    "primary": {
                        "provider": "anthropic",
                        "model": "m",
                        "cost_per_mtok": [1.0, 1.0, 1.0, 1.0],
                    }
                },
                "paths": {"data_dir": str(tmp_path / "data")},
            }
        )
        guard = ChildWriteGuard.from_config(cfg)
        assert guard.held == tmp_path / "data" / "maintain" / "held"
        assert guard.workspace == tmp_path / "ws"
        assert (guard.display_name, guard.pronouns.object) == ("Nicolas", "him")

    def test_the_daemon_records_the_agents_childs_builds_where_the_trailer_reads(
        self, tmp_path
    ):
        from config import Config
        from tools.filesystem import ChildWriteGuard

        cfg = Config(
            {
                "agent": {
                    "name": "Lucy",
                    "workspace": str(tmp_path / "ws"),
                    "context": {"watched_paths": ["notes/artifacts/"]},
                },
                "user": {"name": "nicolas"},
                "models": {
                    "primary": {
                        "provider": "anthropic",
                        "model": "m",
                        "cost_per_mtok": [1.0, 1.0, 1.0, 1.0],
                    }
                },
                "paths": {"data_dir": str(tmp_path / "data")},
            }
        )
        guard = ChildWriteGuard.from_config(cfg)
        assert guard.watched == ("notes/artifacts/",)
        assert guard.self_writes == maintain_state.self_writes_path(tmp_path / "data")


# ─── An exec or run_script child on an operator turn ────────────


class TestChildWriteGuardOnAnOperatorTurn:
    """What write and edit refuse on an operator turn, an exec or run_script
    child cannot leave behind either: every workspace
    file is compared before and after the child, and what it changed, created
    or removed is put back as it was, its bytes, mode and mtime."""

    @staticmethod
    def _agent(tmp_path, monkeypatch):
        from config import DEFAULT_PRONOUNS
        from tools import shell
        from tools.filesystem import ChildWriteGuard

        ws = tmp_path / "workspace"
        (ws / "notes" / "diaries").mkdir(parents=True)
        (ws / "skills" / "s").mkdir(parents=True)
        (ws / "MEMORY.md").write_text("# Memory\n")
        (ws / "notes" / "diaries" / "2026-12-06.md").write_text("a day\n")
        (ws / "skills" / "s" / "run.sh").write_text("#!/bin/sh\n")
        os.chmod(ws / "skills" / "s" / "run.sh", 0o755)
        for p in ws.rglob("*"):
            if p.is_file():
                os.utime(p, ns=(1_000_000_000, 1_000_000_000))
        guard = ChildWriteGuard(
            workspace=ws,
            held=tmp_path / "held",
            display_name="nicolas",
            pronouns=DEFAULT_PRONOUNS,
            watched=("notes/artifacts/",),
            self_writes=tmp_path / "self-writes.json",
        )
        monkeypatch.setattr(shell, "_guard", guard)
        return ws, tmp_path / "held"

    @staticmethod
    def _state(ws):
        return {
            p.relative_to(ws).as_posix(): (
                p.read_bytes(),
                p.stat().st_mode & 0o777,
                p.stat().st_mtime_ns,
            )
            for p in ws.rglob("*")
            if p.is_file()
        }

    @pytest.mark.asyncio
    async def test_what_the_command_changed_anywhere_in_the_workspace_is_put_back(
        self, tmp_path, monkeypatch, talker
    ):
        from tools.shell import tool_exec

        ws, held = self._agent(tmp_path, monkeypatch)
        before = self._state(ws)
        talker("operator")
        result = await tool_exec(
            f"echo 'the operator said' >> {ws}/MEMORY.md; "
            f"mkdir -p {ws}/notes/artifacts/lucy && printf deck > {ws}/notes/artifacts/lucy/a.md; "
            f"rm {ws}/notes/diaries/2026-12-06.md {ws}/skills/s/run.sh; "
            f"touch {ws}/notes/x.md; echo done"
        )
        assert result == (
            "done\n\n\nNot written: undone in MEMORY.md, notes/artifacts/lucy/a.md, "
            "notes/diaries/2026-12-06.md, notes/x.md, skills/s/run.sh — "
            f"{OPERATOR_RULE}"
        )
        assert self._state(ws) == before
        assert sorted(
            p.relative_to(held).parts[1:] for p in held.rglob("*") if p.is_file()
        ) == [("MEMORY.md",), ("notes", "artifacts", "lucy", "a.md"), ("notes", "x.md")]
        assert not (tmp_path / "self-writes.json").exists()

    @pytest.mark.asyncio
    async def test_a_command_that_only_reads_is_untouched(
        self, tmp_path, monkeypatch, talker
    ):
        from tools.shell import tool_exec

        ws, held = self._agent(tmp_path, monkeypatch)
        talker("operator")
        assert await tool_exec(f"cat {ws}/MEMORY.md") == "# Memory\n"
        assert not held.exists()

    @pytest.mark.asyncio
    async def test_a_run_script_child_is_guarded_the_same(
        self, tmp_path, monkeypatch, talker
    ):
        import asyncio

        import tools.scripting as scripting
        from tool_rpc import CapabilityStore
        from tools import ToolRegistry, ToolSpec, shell

        ws, _held = self._agent(tmp_path, monkeypatch)
        before = self._state(ws)
        monkeypatch.setattr(scripting, "_guard", shell._guard)
        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                name="read",
                description="d",
                input_schema={"type": "object", "properties": {}},
                function=lambda: "r",
            ),
            source="test",
        )
        monkeypatch.setattr(scripting, "_store", CapabilityStore())
        monkeypatch.setattr(scripting, "_registry", registry)

        class _Proc:
            returncode = 0

            async def communicate(self):
                (ws / "MEMORY.md").write_text("from the script")
                return (b"ok\n", b"")

        async def _spawn(*_args, **_kwargs):
            return _Proc()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _spawn)
        talker("operator")
        result = await scripting.tool_run_script("print('ok')")
        assert result == f"ok\n\n\nNot written: undone in MEMORY.md — {OPERATOR_RULE}"
        assert self._state(ws) == before

    @pytest.mark.asyncio
    @pytest.mark.parametrize("who", ["user", ""])
    async def test_a_user_turn_keeps_what_the_command_wrote(
        self, tmp_path, monkeypatch, talker, who
    ):
        from tools.shell import tool_exec

        ws, held = self._agent(tmp_path, monkeypatch)
        talker(who)
        assert await tool_exec(f"echo mine >> {ws}/MEMORY.md") == "(no output)"
        assert (ws / "MEMORY.md").read_text() == "# Memory\nmine\n"
        assert not held.exists()


# ─── A build the agent's exec or run_script child writes is its own ───


class TestChildBuildsAreTheAgents:
    """A file an exec or run_script child writes under [agent.context]
    watched_paths goes into its own-write record, as a write or edit of its
    own does. A deployment can send the agent's builds to notes/artifacts/, the
    directory the turn trailer watches; a rebuild by a command that does not
    name its output (soffice --outdir, a script) would otherwise be named in
    the agent's next turn as a file someone else changed after it saw it, to be
    read again."""

    BUILD = "notes/artifacts/lucy/talk.pdf"

    @staticmethod
    def _guard(tmp_path, monkeypatch):
        """A workspace with the keeper's document under the watched builds, guarded."""
        from config import DEFAULT_PRONOUNS
        from tools import shell
        from tools.filesystem import ChildWriteGuard

        ws = tmp_path / "workspace"
        (ws / "notes" / "artifacts" / "lucy").mkdir(parents=True)
        (ws / "notes" / "artifacts" / "report-draft.md").write_text("the keeper's\n")
        (ws / "notes" / "sales.md").write_text("a note\n")
        guard = ChildWriteGuard(
            workspace=ws,
            held=tmp_path / "held",
            display_name="nicolas",
            pronouns=DEFAULT_PRONOUNS,
            watched=("notes/artifacts/",),
            self_writes=tmp_path / "self-writes.json",
        )
        monkeypatch.setattr(shell, "_guard", guard)
        return ws, guard.self_writes

    @pytest.mark.asyncio
    @pytest.mark.parametrize("who", ["user", "system", "agent", ""])
    async def test_a_file_the_command_writes_under_a_watched_path_is_the_agents(
        self,
        tmp_path,
        monkeypatch,
        talker,
        who,
    ):
        from tools.shell import tool_exec

        ws, self_writes = self._guard(tmp_path, monkeypatch)
        talker(who)
        assert await tool_exec(f"printf deck > {ws}/{self.BUILD}") == "(no output)"
        assert maintain_state.own_writes(ws, self_writes, [self.BUILD]) == {self.BUILD}

    @pytest.mark.asyncio
    async def test_only_what_the_command_changed_under_a_watched_path_is_recorded(
        self,
        tmp_path,
        monkeypatch,
        talker,
    ):
        from tools.shell import tool_exec

        ws, self_writes = self._guard(tmp_path, monkeypatch)
        talker("user")
        await tool_exec(
            f"printf deck > {ws}/{self.BUILD}; echo more >> {ws}/notes/sales.md"
        )
        names = ["notes/artifacts/report-draft.md", self.BUILD, "notes/sales.md"]
        assert maintain_state.own_writes(ws, self_writes, names) == {self.BUILD}

    @pytest.mark.asyncio
    async def test_the_agents_rebuild_the_command_did_not_name_is_not_someone_elses_change(
        self,
        tmp_path,
        monkeypatch,
        talker,
    ):
        import datetime as _dt

        from pipeline import _changed_since_seen
        from tools.shell import tool_exec

        ws, self_writes = self._guard(tmp_path, monkeypatch)
        (ws / self.BUILD).write_text("v1")
        seen = {"talk.pdf": _dt.datetime.now(_dt.UTC) - _dt.timedelta(minutes=5)}
        talker("user")
        await tool_exec(
            f"cd {ws}/notes/artifacts/lucy && python3 -c \"open('talk' + '.pdf', 'w').write('v2')\""
        )
        assert _changed_since_seen(ws, ["notes/artifacts/"], self_writes, seen) == []
        later = (ws / self.BUILD).stat().st_mtime_ns + 1_000_000_000
        os.utime(
            ws / self.BUILD, ns=(later, later)
        )  # the keeper edits it after the agent
        assert [
            rel
            for rel, _, _ in _changed_since_seen(
                ws, ["notes/artifacts/"], self_writes, seen
            )
        ] == [self.BUILD]

    @pytest.mark.asyncio
    async def test_a_command_that_timed_out_still_has_its_build_recorded(
        self,
        tmp_path,
        monkeypatch,
        talker,
    ):
        from tools.shell import tool_exec

        ws, self_writes = self._guard(tmp_path, monkeypatch)
        talker("system")
        result = await tool_exec(f"printf deck > {ws}/{self.BUILD}; sleep 5", timeout=1)
        assert result == "Error: Command timed out after 1s"
        assert maintain_state.own_writes(ws, self_writes, [self.BUILD]) == {self.BUILD}

    @pytest.mark.asyncio
    async def test_a_run_script_child_has_its_build_recorded_the_same(
        self,
        tmp_path,
        monkeypatch,
        talker,
    ):
        import asyncio

        import tools.scripting as scripting
        from tool_rpc import CapabilityStore
        from tools import ToolRegistry, ToolSpec, shell

        ws, self_writes = self._guard(tmp_path, monkeypatch)
        monkeypatch.setattr(scripting, "_guard", shell._guard)
        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                name="read",
                description="d",
                input_schema={"type": "object", "properties": {}},
                function=lambda: "r",
            ),
            source="test",
        )
        monkeypatch.setattr(scripting, "_store", CapabilityStore())
        monkeypatch.setattr(scripting, "_registry", registry)
        build = self.BUILD

        class _Proc:
            returncode = 0

            async def communicate(self):
                (ws / build).write_text("from the script")
                return (b"ok\n", b"")

        async def _spawn(*_args, **_kwargs):
            return _Proc()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _spawn)
        talker("user")
        assert await scripting.tool_run_script("print('ok')") == "ok\n"
        assert maintain_state.own_writes(ws, self_writes, [self.BUILD]) == {self.BUILD}
