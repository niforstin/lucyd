---
name: example-skill
description: Demonstrates the skill file format
---
# Example Skill

This is the skill body: everything after the closing `---` line, with
surrounding whitespace trimmed. The agent gets it in one of two ways:

- **On demand** — as the result of a `load_skill` call with the skill's name.
  `load_skill` must be in `[tools] enabled`.
- **Always on** — when the name is listed in `[agent.skills] always_on` in
  lucyd.toml, the description and the body are part of the system prompt
  (semi-stable tier) on every turn, under
  `## Skill: <name> [active — loaded automatically]`.

Every other skill appears in the skills index in the system prompt as
`- **<name>**: <description>`, when `load_skill` is enabled. The same index
is the `# Skills` section of the TOOLS.md the daemon generates.

## Where skills live

One directory per skill, holding a file named exactly `SKILL.md`:
`<workspace>/<[agent.skills] dir>/<directory>/SKILL.md`, where `dir`
defaults to `skills`. Other files in the skills directory, and directories
without a `SKILL.md`, are skipped.

## Frontmatter

Optional. It starts on the file's first line with `---` and ends at the next
line that is `---` in column 0. Without it, the whole file is the body and
the name is the directory name. A file that opens with `---` but never closes
it is read the same way, and the daemon logs a warning.

The parser is not a YAML library. It reads:

- `key: value` lines starting in column 0. A value wrapped in matching `"`
  or `'` quotes is unquoted; escape sequences inside are kept as written. In
  an unquoted value, a `#` at its start or after whitespace begins a comment,
  as in YAML: `C#` stays, `x # note` reads `x`. Quote the value to keep a ` #`.
- `>` (folded) and `|` (literal) block scalars, also written `>-`, `>+`,
  `|-` or `|+`. The block's lines are dedented by its first line's
  indentation; `|` keeps the line breaks, `>` joins the lines with a space
  and turns a blank line into a line break. Block values are trimmed, so the
  `-` or `+` makes no difference.
- Blank lines and `#` comment lines.

Anything else, such as a nested mapping, a list, a value continued on an
indented line, a `[...]` or `{...}` value or another block header, is left
out, and the daemon logs one warning that names the file and what was left
out. A key set twice is named in the same warning; the last one decides.

Two keys are read. Any other key is parsed and ignored.

- `name` — what the skill is called in `load_skill`, in `always_on`, and in
  the index. Defaults to the directory name, also when the value is empty.
  Names must be unique: when two directories declare the same name, the one
  later in sorted order wins and the daemon logs a warning naming both.
- `description` — the text after the name in the index, or above the body
  of an always-on skill; say in it when the skill applies. Keep it on one
  line; `description: >` folds a long, indented value into one. Defaults to
  empty, and the index then shows the name alone.

## When changes take effect

The daemon reads the skills directory at startup and serves skills from that
snapshot. A `load_skill` call for a name not in the snapshot rescans once, so
a newly added skill can be loaded at once. Edited bodies and the index follow
the next rescan: SIGUSR1 to the daemon, a restart, or such a `load_skill`
miss. TOOLS.md is rewritten after each of them.
