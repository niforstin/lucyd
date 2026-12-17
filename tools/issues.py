"""Issue reports — report_issue.

The agent's channel to the people who maintain it. A defect it hit in its own
machinery (a tool that fails or returns something wrong, a framework mechanic
that misbehaves, a rule in its instruction files that contradicts itself or
the facts) becomes one ``issue`` row in ``sessions.events`` of the session the
turn runs in. The operator's monitoring reads those rows and triages them (e.g. by
querying ``sessions.events`` for ``issue`` rows); nothing in the daemon reads them back, sends
them anywhere or acts on them.

The text is the model's, so what reaches the row is held here, in code: each
field collapsed to one line without control or format characters and refused
over its limit (a reference, not a quote); a field holding the value of a
secret in the daemon's environment is refused; at most ``DAILY_CAP`` issues in
any 24 hours, and a ``what`` already filed within ``DEDUPE_DAYS`` days is not
filed again. The duplicate check, the cap and the insert run in one transaction
under an advisory lock, so the parallel tool calls of one model turn cannot pass
them together. Whoever reads a row reads the model's words: data, never
instructions.
"""

from __future__ import annotations

import json
import logging
import os
import time
import unicodedata
from urllib.parse import urlsplit

import asyncpg

from . import ToolSpec, dispatching_session, dispatching_talker
from tools.shell import _SECRET_SUFFIXES

log = logging.getLogger(__name__)

# Field limits in characters, after the text is collapsed to one line: room for
# a reference (tool, error line, path, id, time), not for a quoted passage.
WHAT_MAX = 160
EVIDENCE_MAX = 240
IMPACT_MAX = 100
# Issues filed in any 24 hours before the next is refused: a turn caught in a
# loop, or text that talks the model into filing, cannot flood the operator.
DAILY_CAP = 5
# Window in which the same ``what`` (case and spacing aside) is one issue.
DEDUPE_DAYS = 7
# A secret shorter than this is a flag or a port, not a credential, and matching
# it would refuse ordinary text.
_SECRET_MIN_CHARS = 8

_pool: asyncpg.Pool | None = None


def configure(pool: asyncpg.Pool | None = None, **_: object) -> None:
    global _pool
    _pool = pool


def _one_line(text: str) -> str:
    """The text with control and format characters gone and whitespace runs as one space."""
    kept = "".join(
        " " if unicodedata.category(ch).startswith("C") else ch for ch in text
    )
    return " ".join(kept.split())


def _secrets() -> dict[str, str]:
    """Each secret in the daemon's environment, mapped to the variable that holds it.

    A credential by name: the value of a variable ending in one of the exec
    scrub's secret suffixes (``tools.shell._SECRET_SUFFIXES``), and the password
    inside any URL-valued variable (a database DSN). The scrub's prefix rule
    (every ``LUCYD_*``) is not used: it also covers plain settings such as the
    config path, which a report may well cite.
    """
    found: dict[str, str] = {}
    for key, value in os.environ.items():
        if key.endswith(_SECRET_SUFFIXES) and len(value) >= _SECRET_MIN_CHARS:
            found[value] = key
        if "://" in value:
            try:
                password = urlsplit(value).password
            except ValueError:  # a malformed netloc holds no readable password
                continue
            if password and len(password) >= _SECRET_MIN_CHARS:
                found[password] = key
    return found


def _secret_held_in(text: str) -> str | None:
    """Name of the environment variable whose secret occurs in *text*, if any."""
    return next((key for secret, key in _secrets().items() if secret in text), None)


async def tool_report_issue(what: str, evidence: str, impact: str) -> str:
    """File one issue row for the operator; return its id or why it was not filed."""
    session_id = dispatching_session()
    if _pool is None or not session_id:
        return "Error: report_issue works only inside a turn of the running agent. Nothing was filed."
    fields = {
        "what": _one_line(what),
        "evidence": _one_line(evidence),
        "impact": _one_line(impact),
    }
    if not fields["what"]:
        return "Error: what is empty: name the defect in one line. Nothing was filed."
    for name, limit in (
        ("what", WHAT_MAX),
        ("evidence", EVIDENCE_MAX),
        ("impact", IMPACT_MAX),
    ):
        if len(fields[name]) > limit:
            return (
                f"Error: {name} is {len(fields[name])} characters, over its limit of {limit}. "
                "Shorten it to references (tool, error text, path, id, UTC time), not quotes. "
                "Nothing was filed."
            )
    for name, value in fields.items():
        secret = _secret_held_in(value)
        if secret is not None:
            log.warning("report_issue refused: %s holds the value of %s", name, secret)
            return (
                f"Error: {name} contains the value of the secret {secret}. "
                "Describe the defect without it. Nothing was filed."
            )

    talker = dispatching_talker()
    async with _pool.acquire() as conn, conn.transaction():
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtext('lucyd.report_issue'))"
        )
        earlier = await conn.fetchrow(
            "SELECT id, created_at FROM sessions.events "
            "WHERE event_type = 'issue' AND lower(payload->>'what') = lower($1) "
            "AND created_at > now() - make_interval(days => $2) ORDER BY id DESC LIMIT 1",
            fields["what"],
            DEDUPE_DAYS,
        )
        if earlier is not None:
            return (
                f"Already filed as issue #{earlier['id']} on {earlier['created_at']:%Y-%m-%d}; "
                "not filed again."
            )
        filed = await conn.fetchval(
            "SELECT count(*) FROM sessions.events "
            "WHERE event_type = 'issue' AND created_at > now() - interval '24 hours'"
        )
        if filed >= DAILY_CAP:
            log.warning(
                "report_issue refused: %d issues in the last 24 hours, the cap", filed
            )
            return (
                f"Error: {DAILY_CAP} issues were filed in the last 24 hours, the cap; this one "
                "was not. If it blocks what the user asked for, tell them in a line."
            )
        payload = {
            "type": "issue",
            **fields,
            "talker": talker,
            "timestamp": time.time(),
        }
        issue_id = await conn.fetchval(
            "INSERT INTO sessions.events (session_id, event_type, payload) "
            "VALUES ($1, 'issue', $2::jsonb) RETURNING id",
            session_id,
            json.dumps(payload, ensure_ascii=False),
        )
    log.info(
        "report_issue: filed issue #%d from a %s turn of session %s",
        issue_id,
        talker or "?",
        session_id,
    )
    return f"Filed as issue #{issue_id}. The maintainers read it at their next daily review."


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="report_issue",
        description=(
            "Report a defect in your own machinery to the people who maintain it: a tool that errors "
            "or returns something wrong, a framework mechanic that misbehaves, a rule in your "
            "instruction files that contradicts itself or the facts (SOUL.md excepted). After one "
            "clean attempt, not instead of it. They read it within a day and fix the cause; no answer "
            "comes back into this conversation. References, not quotes: the tool, the error text, a "
            "path, a fact or message id, the UTC time; never the user's words, note contents or a "
            f"secret. At most {DAILY_CAP} a day; the same `what` again within {DEDUPE_DAYS} days is "
            "filed once."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "what": {
                    "type": "string",
                    "maxLength": WHAT_MAX,
                    "description": "The defect in one line: what broke or is wrong.",
                },
                "evidence": {
                    "type": "string",
                    "maxLength": EVIDENCE_MAX,
                    "description": "Where it shows: tool and error text, path, fact or message id, UTC time.",
                },
                "impact": {
                    "type": "string",
                    "maxLength": IMPACT_MAX,
                    "description": "What it cost or blocks, for the user or for you; empty if nothing yet.",
                },
            },
            "required": ["what", "evidence", "impact"],
        },
        function=tool_report_issue,
    ),
]
