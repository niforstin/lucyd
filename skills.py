"""Skill loader — reads skill definitions from workspace.

A skill is ``<skills dir>/<directory>/SKILL.md``: optional frontmatter
(``name``, ``description``) and a markdown body. ``_parse_frontmatter`` reads
the frontmatter, a stated subset of YAML parsed without a YAML library (see its
docstring); anything outside the subset is left out of the metadata with a
warning naming the file, never guessed at. ``SkillLoader`` scans the directory
into a name → skill snapshot, warning when two directories claim one name, and
the ``load_skill`` tool serves bodies from it. A ``load_skill`` miss rescans
once and then calls the rescan hook the daemon wires in ``configure``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path

from tools import ToolSpec

log = logging.getLogger(__name__)

# Opens and closes the frontmatter. Only a column-0 line counts, so an
# indented "---" inside a literal block scalar is content.
_DELIMITER = "---"
# The block scalar headers read: folded ">" or literal "|", optionally with a
# chomping indicator.
_BLOCK_HEADER = re.compile(r"[>|][-+]?")
# YAML's comment rule for an unquoted value: "#" at its start or after whitespace.
_COMMENT = re.compile(r"(?:^|\s)#")
# A quoted value, optionally followed by a comment. Greedy, so the last matching
# quote on the line closes it.
_QUOTED = re.compile(r"""(["'])(.*)\1(?:\s+#.*)?""")


def _parse_frontmatter(text: str, path: Path) -> tuple[dict[str, str], str]:
    """Split a skill file's text into frontmatter metadata and body.

    The frontmatter opens with ``---`` as the first line and closes at the next
    ``---`` line in column 0; the body is everything after that. Without the
    opening line the whole text is the body. Without the closing line the file
    is read as having no frontmatter, so a body line such as ``name: x`` cannot
    rename the skill, and a warning names ``path``.

    This is not a YAML parser. Between the delimiters it reads:

    - ``key: value`` lines starting in column 0. A value inside matching ``"``
      or ``'`` quotes loses the quotes; escape sequences inside are kept as
      written. In an unquoted value a ``#`` at its start or after whitespace
      begins a comment, as in YAML: ``C#`` stays, ``x # note`` reads ``x``.
      Quote the value to keep a `` #``.
    - ``>`` (folded) and ``|`` (literal) block scalars, with an optional ``-``
      or ``+`` chomping indicator. The block's lines are dedented by the
      indentation of its first line; ``|`` keeps the line breaks, ``>`` joins
      lines with a space, folds extra-indented lines the same way, and turns
      each blank line into a line break. Block values are stripped of
      surrounding whitespace, so the chomping indicator changes nothing.
    - Blank lines, and lines whose first non-blank character is ``#``.

    Anything else — nested mappings, lists, multi-line plain or quoted values,
    flow collections, other block headers, lines that are not ``key: value`` —
    is left out of the metadata, and one warning names ``path`` and each
    construct. A repeated key is named in the same warning; its last
    occurrence decides.
    """
    lines = text.split("\n")
    if lines[0].rstrip() != _DELIMITER:
        return {}, text
    end = next(
        (i for i in range(1, len(lines)) if lines[i].rstrip() == _DELIMITER), None
    )
    if end is None:
        log.warning(
            "Skill file %s opens its frontmatter with '---' but has no closing '---' "
            "line; read as having no frontmatter, so the skill is named after its "
            "directory and the whole file is its body. Add the closing line.",
            path,
        )
        return {}, text
    meta, problems = _parse_meta(lines[1:end])
    if problems:
        log.warning(
            "Skill file %s: frontmatter outside the supported subset: %s. The format "
            "is documented in workspace.example/skills/example-skill/SKILL.md.",
            path,
            "; ".join(problems),
        )
    return meta, "\n".join(lines[end + 1 :])


def _parse_meta(lines: list[str]) -> tuple[dict[str, str], list[str]]:
    """Read the lines between the delimiters into metadata.

    Returns the metadata and one message per construct outside the subset
    ``_parse_frontmatter`` documents.
    """
    meta: dict[str, str] = {}
    problems: list[str] = []
    nested_under: list[str] = []  # keys followed by indented or list lines, in order
    key = ""  # the last column-0 key read
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        nested = line[0].isspace() or line[0] == "-"
        if nested and key:
            if key not in nested_under:
                nested_under.append(key)
            if meta.get(key) == "":
                # Only indented lines follow the key: its value is a nested
                # mapping or a list, which this parser does not read.
                del meta[key]
            continue
        name, colon, raw = line.partition(":")
        name = name.strip()
        if nested or not colon or not name:
            problems.append(
                f"line {line.strip()!r} ignored (not a column-0 'key: value' pair)"
            )
            continue
        key = name
        if key in meta:
            problems.append(f"{key!r} is set more than once, the last one decides")
            del meta[key]
        value = raw.strip()
        if value[:1] in ('"', "'"):
            quoted = _QUOTED.fullmatch(value)
            if quoted is None:
                problems.append(
                    f"{key!r} left out (a quoted value must end at its closing quote, "
                    "or at a comment after it)"
                )
            else:
                meta[key] = quoted.group(2)
            continue
        comment = _COMMENT.search(value)
        if comment is not None:
            value = value[: comment.start()].rstrip()
        if value[:1] in ("[", "{"):
            problems.append(f"{key!r} left out (flow collections are not supported)")
        elif value[:1] in (">", "|"):
            block, i = _block_lines(lines, i)
            if _BLOCK_HEADER.fullmatch(value) is None:
                problems.append(
                    f"{key!r} left out (block header {value!r} is not '>' or '|' "
                    "with an optional '-' or '+')"
                )
            elif value[0] == ">":
                meta[key] = _fold(block)
            else:
                meta[key] = "\n".join(block).strip()
        else:
            meta[key] = value
    if nested_under:
        keys = ", ".join(repr(k) for k in nested_under)
        problems.append(
            f"indented lines under {keys} ignored (nested mappings, lists and "
            "multi-line values are not supported)"
        )
    return meta, problems


def _block_lines(lines: list[str], start: int) -> tuple[list[str], int]:
    """Collect the block scalar whose content starts at ``lines[start]``.

    The block ends at the first non-blank line indented less than its first
    non-blank line, or in column 0. Returns the lines dedented by that first
    line's indentation (blank lines as ``""``) and the index after the block.
    """
    block: list[str] = []
    indent = 0
    i = start
    while i < len(lines):
        line = lines[i]
        if line.strip():
            depth = len(line) - len(line.lstrip())
            if depth == 0 or depth < indent:
                break
            indent = indent or depth
            block.append(line[indent:])
        else:
            block.append("")
        i += 1
    return block, i


def _fold(block: list[str]) -> str:
    """Join block lines the way a ``>`` scalar does: a line break between two
    text lines becomes a space, and each blank line becomes a line break."""
    folded = ""
    breaks = 0
    for line in block:
        text = line.strip()
        if not text:
            breaks += 1
            continue
        if folded:
            folded += "\n" * breaks if breaks else " "
        folded += text
        breaks = 0
    return folded


class SkillLoader:
    """Loads skills from workspace directory."""

    def __init__(self, workspace: Path, skills_dir: str = "skills"):
        self.workspace = workspace
        self.skills_dir = skills_dir
        self._skills: dict[str, dict[str, str]] = {}
        self._loaded = False

    def scan(self) -> None:
        """Scan skills directory for SKILL.md files."""
        skills_path = self.workspace / self.skills_dir
        if not skills_path.exists():
            log.debug("Skills directory not found: %s", skills_path)
            return

        self._skills = {}
        for skill_dir in sorted(skills_path.iterdir()):
            if not skill_dir.is_dir():
                continue
            skill_file = skill_dir / "SKILL.md"
            if not skill_file.exists():
                continue

            try:
                text = skill_file.read_text(encoding="utf-8")
                meta, body = _parse_frontmatter(text, skill_file)

                name = meta.get("name") or skill_dir.name
                description = meta.get("description", "")
                if name in self._skills:
                    log.warning(
                        "Skills %s and %s both declare the name %r; %s is used, the "
                        "later directory in sorted order. Rename one of them.",
                        self._skills[name]["path"],
                        skill_file,
                        name,
                        skill_file,
                    )

                self._skills[name] = {
                    "name": name,
                    "description": description,
                    "body": body.strip(),
                    "path": str(skill_file),
                }
                log.debug("Loaded skill: %s", name)
            except Exception as e:
                log.warning(
                    "Failed to load skill from %s: %s", skill_dir, e, exc_info=True
                )

        self._loaded = True
        log.info("Loaded %d skills from %s", len(self._skills), skills_path)

    def get_skill(self, name: str) -> dict[str, str] | None:
        """Return the skill's ``name``, ``description``, ``body`` and ``path``.

        Scans on first use only: a name missing from the snapshot returns None
        (``tool_load_skill`` rescans once on a miss).
        """
        if not self._loaded:
            self.scan()
        return self._skills.get(name)

    def list_skill_names(self) -> list[str]:
        """List all available skill names."""
        if not self._loaded:
            self.scan()
        return list(self._skills.keys())

    def build_index(self, always_on: list[str]) -> str:
        """The index of the skills ``load_skill`` offers, sorted by name.

        One ``- **name**: description`` line per skill (the name alone when
        it has no description). The ``always_on`` skills are left out: their
        text is in the system prompt already (``get_skills``).
        """
        if not self._loaded:
            self.scan()

        lines = []
        for name, skill in sorted(self._skills.items()):
            if name in always_on:
                continue
            desc = skill["description"]
            if desc:
                lines.append(f"- **{name}**: {desc}")
            else:
                lines.append(f"- **{name}**")
        return "\n".join(lines)

    def get_skills(self, names: list[str]) -> list[dict[str, str]]:
        """The named skills, as ``get_skill`` returns them, in the order given.

        For the always-on injection. A name with no skill is skipped;
        ``LucydDaemon._init_skills`` warns about those at startup.
        """
        if not self._loaded:
            self.scan()
        return [self._skills[name] for name in names if name in self._skills]


# ─── Tool interface (load_skill) ─────────────────────────────────

# Set once at daemon startup via configure()
_skill_loader: SkillLoader | None = None
# Called after the miss-rescan in tool_load_skill: the daemon regenerates
# TOOLS.md from the new snapshot.
_on_skills_rescanned: Callable[[], None] | None = None


def configure(
    skill_loader: SkillLoader | None = None,
    on_skills_rescanned: Callable[[], None] | None = None,
    **_: object,
) -> None:
    """Wire dependencies from daemon bootstrap."""
    global _skill_loader, _on_skills_rescanned
    if skill_loader is not None:
        _skill_loader = skill_loader
    _on_skills_rescanned = on_skills_rescanned


def tool_load_skill(name: str) -> str:
    """Load a skill's full content by name."""
    if _skill_loader is None:
        return "Error: Skill loader not initialized"
    skill = _skill_loader.get_skill(name)
    if skill is None:
        # The registry is a startup snapshot; a skill added or edited since
        # then is absent from it until rescanned. Rescan once on miss so a
        # newly-added skill is loadable without a daemon restart.
        _skill_loader.scan()
        if _on_skills_rescanned is not None:
            _on_skills_rescanned()
        skill = _skill_loader.get_skill(name)
    if skill is None:
        available = _skill_loader.list_skill_names()
        return f"Error: Skill '{name}' not found. Available: {', '.join(available)}"
    return str(skill["body"])


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="load_skill",
        description="Load a skill's full instructions by name. Use the skills index to see available skills.",
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Skill name to load"},
            },
            "required": ["name"],
        },
        function=tool_load_skill,
    ),
]
