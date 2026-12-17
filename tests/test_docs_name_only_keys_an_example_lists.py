"""Every config key the docs name is a key an example file lists.

The ``*.example`` files are the complete key lists (``lucyd.toml.example``,
``providers.d/*.toml.example``, ``plugins.d/*.toml.example``): a key a doc
writes as ``[table] key`` must be set or shown commented out in one of them. A
doc that outlives its key tells an operator to set what nothing reads, such as
a ``[behavior]`` key a doc still names after the code that read it is gone.
"""

import re
from collections.abc import Iterable
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
_DOCS = [_REPO / "README.md", *sorted((_REPO / "docs").glob("*.md"))]
_EXAMPLES = [
    _REPO / "lucyd.toml.example",
    *sorted((_REPO / "providers.d").glob("*.toml.example")),
    *sorted((_REPO / "plugins.d").glob("*.toml.example")),
]
_TABLE = re.compile(r"^#?\s*\[([A-Za-z0-9_.-]+)\]\s*(#.*)?$")
_KEY = re.compile(r"^#?\s?([A-Za-z_][A-Za-z0-9_]*)\s*=")
_MENTION = re.compile(r"`\[([a-z0-9_.]+)\]\s+([a-z_][a-z0-9_]*)`")


def _listed_keys(examples: Iterable[str]) -> set[tuple[str, str]]:
    """(table, key) of every key the example texts set or show commented out.

    A table counts as a key of its parent: ``[agent.skills.talkers]`` lists
    ``[agent.skills] talkers``.
    """
    keys: set[tuple[str, str]] = set()
    for text in examples:
        table = ""
        for line in text.splitlines():
            if m := _TABLE.match(line):
                table = m.group(1)
                parent, _, last = table.rpartition(".")
                keys.add((parent, last))
            elif m := _KEY.match(line):
                keys.add((table, m.group(1)))
    return keys


def _named_keys(doc: str) -> set[tuple[str, str]]:
    """(table, key) of every ``[table] key`` the doc text writes in backticks."""
    return {(m.group(1), m.group(2)) for m in _MENTION.finditer(doc)}


def test_every_config_key_the_docs_name_is_listed_in_an_example_file() -> None:
    listed = _listed_keys(p.read_text(encoding="utf-8") for p in _EXAMPLES)
    named = {
        (doc.name, table, key)
        for doc in _DOCS
        for table, key in _named_keys(doc.read_text(encoding="utf-8"))
    }
    assert ("configuration.md", "behavior", "agent_timeout_seconds") in named, (
        "the docs no longer write a key as `[table] key`: this test reads nothing"
    )
    unlisted = sorted(
        f"{doc}: [{table}] {key}"
        for doc, table, key in named
        if (table, key) not in listed
    )
    assert unlisted == [], "docs name config keys no *.example file lists"


def test_a_key_shown_commented_out_or_as_a_table_counts_as_listed() -> None:
    listed = _listed_keys(
        [
            "[behavior]\n"
            "agent_timeout_seconds = 600\n"
            "# max_turns_per_message = 50      # commented default\n"
            "# A sentence about quiet_hours = 4 is no key.\n"
            "# [agent.skills.talkers]            # a table shown commented out\n"
            '# reviewer = ["operator"]\n'
        ]
    )
    assert ("behavior", "agent_timeout_seconds") in listed
    assert ("behavior", "max_turns_per_message") in listed
    assert ("agent.skills", "talkers") in listed
    assert ("agent.skills.talkers", "reviewer") in listed
    assert ("behavior", "quiet_hours") not in listed
    assert ("behavior", "A") not in listed


def test_only_a_backticked_table_and_key_is_a_mention() -> None:
    doc = (
        "The bound is `[behavior] agent_timeout_seconds` + 60 s; see `[tools]`, "
        "the `[models.<name>] model` of a route, [a link] text and "
        "`[tools.web_search] api_url`."
    )
    assert _named_keys(doc) == {
        ("behavior", "agent_timeout_seconds"),
        ("tools.web_search", "api_url"),
    }
