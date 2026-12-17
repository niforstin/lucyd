"""Scheduled-task tools — `remind_user` and `schedule_self_task`.

Both use the OS ``at`` daemon (started by the container's entrypoint, with the spool
host-mounted via named volume so jobs survive container recreation).

Everything the agent does is an agent action. Both tools fire as an
agent:self turn at the scheduled time (``POST /api/v1/agent/action``,
``sender="self"``); they differ only in intent marker, which the
pipeline uses to frame the turn:

- ``remind_user`` — the **user's** item. The user asked to be reminded of
  something. Fires with the ``[Reminder]`` marker. At fire time the
  agent delivers the reminder's substance to the user, woven into the
  current situation. Delivery is mandatory; weaving is about fit.

- ``schedule_self_task`` — the **agent's** own deferred work. Fires
  with the ``[Scheduled task]`` marker. The agent does the work and sends
  nothing; what concerns the user is held for their next opening.

Both get the recent user-conversation tail injected into the fire-time
turn (see pipeline) so delivery fits what's actually happening rather
than firing context-blind. Instructions/messages MUST be self-contained
because compaction may erase the conversation that led to scheduling.

``/api/v1/outbound/send`` (verbatim, no agent turn) is not a reminder
path: neither tool schedules against it. Its body stays frozen for any
at-job an older build spooled there (the at-job stability boundary in
docs/architecture.md).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import re
import shlex
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from . import ToolSpec
from config import DEFAULT_PRONOUNS, KEEPING_TALKERS, USER_CLOCK_FMT, Pronouns
from hardening import AT_JOB_SIG_HEADER, at_job_signature
from log_utils import redact_content
from tools.shell import _safe_env

if TYPE_CHECKING:
    from config import Config

log = logging.getLogger(__name__)

# Far-future cap: 1 year. A sanity bound — far-future instructions must
# be self-contained per the schedule_self_task contract.
_MAX_DELAY = dt.timedelta(days=366)

# curl retries a daemon that answers 503 while it drains for shutdown and one
# that refuses the connection because it is not listening yet — atd runs a job
# that came due while the container was down as soon as the next container
# starts, seconds before the daemon. Backoff 1 s, 2 s, 4 s …: 10 retries span
# about 17 min, and none starts after 20 min.
_AT_JOB_RETRIES = 10
_AT_JOB_RETRY_MAX_SECONDS = 1200


# DI-injected at daemon startup.
_http_auth_token: str = ""
_http_port: int = 8100
_user_tz: dt.tzinfo = dt.timezone.utc


def configure(
    config: Config | None = None,
    *,
    http_auth_token: str = "",
    http_port: int = 8100,
    user_tz: dt.tzinfo = dt.timezone.utc,
    **_: object,
) -> None:
    """Wire dependencies. Called once at daemon startup.

    The daemon passes *config*; the keyword values stand in for it in tests.
    """
    global _http_auth_token, _http_port, _user_tz
    if config is not None:
        _http_auth_token = config.http_auth_token
        _http_port = config.http_port
        _user_tz = config.user_tz
        TOOLS[:] = _tool_specs(config.user_pronouns)
    else:
        _http_auth_token = http_auth_token
        _http_port = http_port
        _user_tz = user_tz


def _missing_binary(binary: str) -> str:
    """Error for a scheduling binary the daemon's host does not provide."""
    return (
        f"Error: '{binary}' is not on PATH — scheduling needs the 'at' package "
        "installed and its atd daemon running wherever lucyd runs. Ask the "
        "operator to install it (Debian: apt-get install at)."
    )


def _resolve_when(when: str) -> tuple[str, str, str]:
    """Resolve an absolute local datetime to an ``at -t`` UTC stamp.

    ``when`` is ISO 8601 in the user's timezone (e.g. '2026-05-26 14:00').
    The framework — never the model — does all clock math: attach the user
    tz if the value is naive, convert to UTC, validate 1 min to 1 year out.
    Returns ``(stamp, human_display, "")`` on success or ``("", "", error)``.
    ``stamp`` is ``YYYYMMDDHHMM`` UTC; ``human_display`` echoes weekday +
    local time so the caller can verify the date it actually scheduled.
    """
    try:
        parsed = dt.datetime.fromisoformat(when.strip())
    except ValueError:
        return (
            "",
            "",
            (
                "Error: 'when' must be an absolute ISO 8601 local datetime like "
                f"'2026-05-26 14:00' or '2026-05-26T14:00' (got {when!r})"
            ),
        )
    local = parsed.replace(tzinfo=_user_tz) if parsed.tzinfo is None else parsed
    target_utc = local.astimezone(dt.timezone.utc)
    delta = target_utc - dt.datetime.now(dt.timezone.utc)
    if delta < dt.timedelta(minutes=1):
        return "", "", "Error: 'when' must be at least 1 minute in the future"
    if delta > _MAX_DELAY:
        return "", "", "Error: 'when' must be within 1 year"
    return (
        target_utc.strftime("%Y%m%d%H%M"),
        # From the UTC instant, not the input: a local time the DST change skips
        # (02:30 on the spring-forward night) fires an hour later, and says so.
        target_utc.astimezone(_user_tz).strftime(USER_CLOCK_FMT),
        "",
    )


def _to_user_tz_display(at_when: str) -> str:
    """Render an ``at -l`` UTC timestamp in the user's timezone (DST-aware).

    ``tool_list_scheduled`` runs ``TZ=UTC at -l``, so job times arrive in UTC. Parse and convert
    to ``_user_tz`` so the agent sees reminders in the user's local wall-clock.
    On an unexpected ``at`` output format, return the raw string so one odd
    entry never breaks the whole listing.
    """
    try:
        utc = dt.datetime.strptime(at_when, "%a %b %d %H:%M:%S %Y").replace(
            tzinfo=dt.timezone.utc
        )
    except ValueError:
        return at_when
    return utc.astimezone(_user_tz).strftime(USER_CLOCK_FMT)


async def _schedule_at_job(script_body: str, at_stamp: str) -> str:
    """Write the script to a tempfile and submit it via ``at -t``.

    ``at_stamp`` is a UTC ``YYYYMMDDHHMM``; ``TZ=UTC`` pins ``at -t``'s
    interpretation regardless of container tz. Returns an error string on
    failure, empty string on success.
    """
    if not shutil.which("at"):
        return _missing_binary("at")

    script = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".sh",
        prefix="lucyd-scheduled-",
        delete=False,
    )
    script_path = script.name
    script.write("#!/bin/sh\n")
    script.write(script_body)
    script.write(f"\nrm -f {shlex.quote(script_path)}\n")
    script.close()
    Path(script_path).chmod(0o700)

    cmd = f"TZ=UTC at -t {shlex.quote(at_stamp)} -f {shlex.quote(script_path)}"
    try:
        # `at` snapshots the *submitting* process's environment into the spooled
        # job, which the job owner (this uid) can read back via `at -c`. Without
        # scrubbing, that snapshot would carry every LUCYD_* secret to any
        # exec/run_script child. Pass the secret-scrubbed env; the job body
        # itself needs no LUCYD_* var (TZ is set inline, and the curl carries a
        # signature over its own body instead of the bearer: _at_job_body).
        proc = await asyncio.create_subprocess_shell(
            cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=_safe_env(),
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=10)
        err = stderr.decode("utf-8", errors="replace") if stderr else ""
        if proc.returncode != 0:
            Path(script_path).unlink(missing_ok=True)
            return f"Error: failed to schedule via at: {err}"
        return ""
    except (OSError, TimeoutError) as e:
        Path(script_path).unlink(missing_ok=True)
        return f"Error: failed to schedule via at: {type(e).__name__}: {e}"


async def _run_at(cmd: str) -> tuple[int, str, str]:
    """Run an ``at``/``atrm`` command, returning (rc, stdout, stderr)."""
    proc = await asyncio.create_subprocess_shell(
        cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await asyncio.wait_for(proc.communicate(), timeout=10)
    rc = proc.returncode if proc.returncode is not None else -1
    return (
        rc,
        out.decode("utf-8", errors="replace"),
        err.decode("utf-8", errors="replace"),
    )


# `at -l` line: "<id>\t<Day Mon DD HH:MM:SS YYYY> <queue> <user>".
_AT_LIST_RE = re.compile(r"^(\d+)\s+(.+?)\s+\w\s+\S+$")
# Pull the [Reminder]/[Scheduled task] intent from a spooled job's curl payload.
_JOB_MSG_RE = re.compile(r'"(?:message|text)":\s*"((?:[^"\\]|\\.)*)"')


async def _job_intent(job_id: str) -> str:
    """Best-effort one-line intent of a spooled job, for list_scheduled."""
    try:
        rc, out, _ = await _run_at(f"at -c {shlex.quote(job_id)}")
    except (OSError, TimeoutError):
        return "(unreadable)"
    if rc != 0:
        return "(unreadable)"
    m = _JOB_MSG_RE.search(out)
    if not m:
        return "(no intent found)"
    raw = m.group(1).encode("utf-8").decode("unicode_escape", errors="replace")
    return raw[:160]


def _at_job_body(framed_message: str) -> str:
    """Build the curl-POST at-job script body for a framed agent:self message.

    The spooled job is readable by the daemon's uid, so it carries no operator
    bearer: it authenticates with ``hardening.at_job_signature`` over its exact
    body, which ``/api/v1/agent/action`` alone accepts. A reader of the pending
    job can replay that one body, nothing else. ``--data-binary`` posts the
    signed bytes verbatim; ``json.dumps`` escapes non-ASCII and newlines, so
    the payload is one ASCII line. The ``--retry`` flags carry the job over a
    daemon that is draining or not listening yet (``_AT_JOB_RETRIES``).
    """
    payload = json.dumps({"message": framed_message, "sender": "self"})
    headers = '-H "Content-Type: application/json"'
    if _http_auth_token:
        signature = at_job_signature(_http_auth_token, payload.encode())
        headers += f' -H "{AT_JOB_SIG_HEADER}: {signature}"'
    retry = (
        f"--retry {_AT_JOB_RETRIES} --retry-connrefused "
        f"--retry-max-time {_AT_JOB_RETRY_MAX_SECONDS}"
    )
    return (
        f"curl -s {retry} -X POST http://localhost:{_http_port}/api/v1/agent/action "
        f"{headers} --data-binary {shlex.quote(payload)}\n"
    )


def _spooled_request(script: str) -> tuple[str, str] | None:
    """``(framed message, curl line)`` of a job script ``_at_job_body`` wrote, else None.

    *script* is ``at -c``'s print of the job: atd's preamble, then the script
    the job was submitted with. A job of another shape (an older build's
    ``/outbound/send`` or ``-d`` job, a hand-made one) is not this module's to
    re-spool: its body is not one ``_at_job_body`` would post.
    """
    for line in script.splitlines():
        if not line.startswith("curl ") or "/api/v1/agent/action" not in line:
            continue
        argv = shlex.split(line)
        payload = (
            argv[argv.index("--data-binary") + 1]
            if "--data-binary" in argv[:-1]
            else ""
        )
        try:
            body = json.loads(payload)
        except ValueError:
            return None
        message = body.get("message") if isinstance(body, dict) else None
        if (
            not isinstance(message, str)
            or json.dumps({"message": message, "sender": "self"}) != payload
        ):
            return None
        return message, line
    return None


# A job's own temp script, which its last line deletes when it fires.
_JOB_SCRIPT_RE = re.compile(r"^rm -f (\S+)$", re.MULTILINE)


async def resign_spooled_jobs() -> int:
    """Re-spool every pending job this daemon would not post as it is, at its time, as it would.

    A ``LUCYD_HTTP_TOKEN`` rotation changes the key ``hardening.at_job_signature``
    derives, so a job spooled before it would post a signature
    ``/api/v1/agent/action`` refuses (401), and one spooled before an ``[http]
    port`` change would post to no daemon: the reminder would never reach the
    user. Run once at daemon start, after ``configure``: each job whose curl
    line is not the one ``_at_job_body`` writes now for its framed message gets
    that one, at the same UTC minute, as a new job; the old one and its temp
    script go. The body it posts is the same bytes. A job already running,
    overdue or of another shape is left as it is. Returns the number
    re-spooled; logs job ids only, never a message. Raises ``OSError`` or
    ``TimeoutError`` when the spool cannot be listed; one job that cannot be
    re-spooled is logged and left.
    """
    if not _http_auth_token or not shutil.which("at"):
        return 0
    rc, out, err = await _run_at("TZ=UTC at -l")
    if rc != 0:
        raise OSError(f"at -l exited {rc}: {err.strip()}")
    now = dt.datetime.now(dt.timezone.utc)
    moved = 0
    for listed in out.splitlines():
        m = _AT_LIST_RE.match(listed.strip())
        if not m:
            continue
        job_id = m.group(1)
        try:
            when = dt.datetime.strptime(
                m.group(2).strip(), "%a %b %d %H:%M:%S %Y"
            ).replace(tzinfo=dt.timezone.utc)
        except ValueError:
            log.warning(
                "at-job re-sign: job %s has an unreadable time; left as it is", job_id
            )
            continue
        if when <= now:
            continue
        rc, script, err = await _run_at(f"at -c {shlex.quote(job_id)}")
        request = _spooled_request(script) if rc == 0 else None
        if request is None:
            continue
        message, line = request
        body = _at_job_body(message)
        if line + "\n" == body:
            continue
        failed = await _schedule_at_job(body, when.strftime("%Y%m%d%H%M"))
        if failed:
            log.error(
                "at-job re-sign: job %s could not be re-spooled (%s); it will be refused when it fires",
                job_id,
                failed,
            )
            continue
        rc, _, err = await _run_at(f"atrm {shlex.quote(job_id)}")
        if rc != 0:
            log.error(
                "at-job re-sign: job %s was re-spooled but atrm failed (%s): it will also fire, refused",
                job_id,
                err.strip(),
            )
        for old_script in _JOB_SCRIPT_RE.findall(script):
            if Path(old_script).name.startswith("lucyd-scheduled-"):
                Path(old_script).unlink(missing_ok=True)
        moved += 1
        log.info(
            "at-job re-sign: job %s re-spooled for %s UTC under this daemon's token and port",
            job_id,
            when.strftime("%Y-%m-%d %H:%M"),
        )
    return moved


async def tool_remind_user(message: str, when: str) -> str:
    """Schedule a user-requested reminder, delivered as a situational agent turn."""
    if not message.strip():
        return "Error: message must not be empty"
    at_stamp, display, err = _resolve_when(when)
    if err:
        return err
    err = await _schedule_at_job(_at_job_body(f"[Reminder] {message}"), at_stamp)
    if err:
        return err
    log.info("remind_user scheduled for %s: %s", display, redact_content(message, 80))
    return f"Scheduled: reminder for {display}"


async def tool_schedule_self_task(instruction: str, when: str) -> str:
    """Schedule a future agent:self work turn at an absolute time."""
    if not instruction.strip():
        return "Error: instruction must not be empty"
    at_stamp, display, err = _resolve_when(when)
    if err:
        return err
    err = await _schedule_at_job(
        _at_job_body(f"[Scheduled task] {instruction}"), at_stamp
    )
    if err:
        return err
    log.info("schedule_self_task scheduled for %s: %s", display, instruction[:80])
    return f"Scheduled: self-task for {display}"


async def tool_list_scheduled() -> str:
    """List your pending scheduled jobs (reminders + self-tasks) with id, time, intent."""
    if not shutil.which("at"):
        return _missing_binary("at")
    try:
        # `at -l` prints in its own TZ; the listing below reads UTC, as at -t writes it.
        rc, out, err = await _run_at("TZ=UTC at -l")
    except (OSError, TimeoutError) as e:
        return f"Error: failed to list scheduled jobs: {type(e).__name__}: {e}"
    if rc != 0:
        return f"Error: failed to list scheduled jobs: {err.strip()}"
    lines = [ln for ln in out.splitlines() if ln.strip()]
    if not lines:
        return "No scheduled jobs pending."
    rendered: list[str] = []
    for ln in lines:
        m = _AT_LIST_RE.match(ln.strip())
        if not m:
            continue
        job_id, when_str = m.group(1), m.group(2).strip()
        rendered.append(
            f"  [{job_id}] {_to_user_tz_display(when_str)} — {await _job_intent(job_id)}"
        )
    if not rendered:
        return "No scheduled jobs pending."
    return (
        "Pending scheduled jobs (times in the user's local timezone):\n"
        + "\n".join(rendered)
        + "\nTo reschedule: cancel_scheduled the old id, then create the new one."
    )


async def tool_cancel_scheduled(job_id: int) -> str:
    """Cancel a pending scheduled job by its id (from list_scheduled)."""
    if not shutil.which("atrm"):
        return _missing_binary("atrm")
    try:
        rc, _, err = await _run_at(f"atrm {int(job_id)}")
    except (OSError, TimeoutError) as e:
        return f"Error: failed to cancel job: {type(e).__name__}: {e}"
    if rc != 0:
        return f"Error: could not cancel job {job_id} ({err.strip() or 'no such job?'})"
    log.info("cancel_scheduled removed job %s", job_id)
    return f"Cancelled scheduled job {job_id}."


# English verb agreement for the user's subject pronoun: "they", singular too,
# takes the plural form ("they want"); every other subject pronoun the singular.
_PLURAL_SUBJECT = "they"


def _agree(pronouns: Pronouns, singular: str, plural: str) -> str:
    """The verb form the user's subject pronoun takes: "he wants", "they want"."""
    return plural if pronouns.subject.lower() == _PLURAL_SUBJECT else singular


def _tool_specs(pronouns: Pronouns) -> list[ToolSpec]:
    """The scheduling tools as the model sees them, naming the user by *pronouns*."""
    subj, obj, poss = pronouns
    wants = _agree(pronouns, "wants", "want")
    needs = _agree(pronouns, "needs", "need")
    writes = _agree(pronouns, "writes", "write")
    return [
        ToolSpec(
            name="remind_user",
            description=(
                f"Set a reminder the user asked for: {subj} said 'remind me to X', "
                "'remind me in an hour', 'we need to do Y in two weeks', or otherwise "
                f"{wants} to be brought back to something later. It is {poss} item. "
                "Work you decide to do later yourself (research, cleanup, a "
                "follow-up you chose) is schedule_self_task.\n\n"
                "When it fires you wake as an agent turn with the recent "
                "conversation in view. Your reply on that turn is silent: the "
                f"reminder reaches {obj} only through send_message, and its "
                "substance is sent every time; the wording fits what is going on.\n\n"
                "'when' is a local date and time in the user's timezone, e.g. "
                f"'2026-05-26 14:00', not a duration: give the wall-clock time {subj} "
                f"{wants}, and the framework does the date and offset arithmetic. "
                "The result names the weekday and date it scheduled; check that it "
                "is the day you meant.\n\n"
                "To move or cancel a reminder: list_scheduled gives its id, "
                "cancel_scheduled removes it, then set the new one. A reminder you "
                "told the user you moved or cancelled stays scheduled until "
                "cancel_scheduled has run."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": (
                            f"What {subj} {needs} reminded of (the substance/intent). You "
                            "deliver it in-context at fire time — it is not sent "
                            "verbatim, so capture what it is about, not its wording."
                        ),
                    },
                    "when": {
                        "type": "string",
                        "description": (
                            "Absolute local datetime in the user's timezone, ISO "
                            "8601, e.g. '2026-05-26 14:00'. Must be 1 min to 1 year "
                            "out. The framework converts and validates — never pass "
                            "a duration or do offset math yourself."
                        ),
                    },
                },
                "required": ["message", "when"],
            },
            function=tool_remind_user,
            talkers=KEEPING_TALKERS,
        ),
        ToolSpec(
            name="schedule_self_task",
            description=(
                "Schedule work you decide to do later: research, cleanup, a "
                "follow-up check, processing something on a future date. A "
                "reminder the user asked for is remind_user.\n\n"
                "When it fires you wake as an agent turn with all tools and the "
                f"recent conversation in view, and do the work. That turn sends {obj} "
                f"nothing: a self-task opens no conversation with {obj}, so it is no "
                f"way to message {obj} at a set time. If what you found concerns "
                f"{obj}, write it down where your workspace keeps what you are "
                f"holding for {obj}; it reaches {obj} when {subj} next {writes} to "
                f"you. Work that does not concern {obj} is simply done.\n\n"
                "'when' is a local date and time in the user's timezone (e.g. "
                "'2026-05-26 14:00'), not a duration; the result names the weekday "
                "it scheduled, so check it. To move a task: list_scheduled, "
                "cancel_scheduled the old id, then schedule the new one.\n\n"
                "The instruction is what that turn has of why it was set: the "
                "conversation that led to it may be gone to compaction by then, so "
                "write it for someone who was not here: the goal stated outright (not 'finish what we "
                "discussed'); the steps, if there are several; every value it "
                "needs (file paths, names, parameters); durable context named "
                "where it lives ('see /data/workspace/X.md', 'recall memory about "
                f"Y'); and what, if anything, to hold for {obj}. For example: 'Read "
                "/data/workspace/notes/tech.md, identify the root cause of the "
                "test_indexer failure, store it as a fact, and hold a one-line "
                f"summary for {obj}.'"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "instruction": {
                        "type": "string",
                        "description": "Self-contained plan future-you will execute",
                    },
                    "when": {
                        "type": "string",
                        "description": (
                            "Absolute local datetime in the user's timezone, ISO "
                            "8601, e.g. '2026-05-26 14:00'. Must be 1 min to 1 year "
                            "out. The framework converts and validates — never pass "
                            "a duration or do offset math yourself."
                        ),
                    },
                },
                "required": ["instruction", "when"],
            },
            function=tool_schedule_self_task,
            talkers=KEEPING_TALKERS,
        ),
        ToolSpec(
            name="list_scheduled",
            description=(
                "List your pending scheduled jobs — reminders and self-tasks you've "
                "set for the future — with each job's id, fire time, and a one-line "
                "intent. Use this before rescheduling or cancelling, and any time "
                "you're unsure what's already queued (so you don't double-book or "
                "leave a stale duplicate). Takes no arguments."
            ),
            input_schema={"type": "object", "properties": {}},
            function=tool_list_scheduled,
        ),
        ToolSpec(
            name="cancel_scheduled",
            description=(
                "Cancel a pending scheduled job by its id (get the id from "
                "list_scheduled). Use this to remove a reminder/task that's no "
                "longer right, or as the first half of a reschedule (cancel the old "
                "one, then create the corrected one). If you told the user you'd "
                "move or drop a reminder, calling this is how you actually do it — "
                "do not claim it's done without cancelling."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "job_id": {
                        "type": "integer",
                        "description": "The job id to cancel, as shown by list_scheduled.",
                    },
                },
                "required": ["job_id"],
            },
            function=tool_cancel_scheduled,
        ),
    ]


# Rendered for the defaults until configure() renders them for the deployment.
TOOLS: list[ToolSpec] = _tool_specs(DEFAULT_PRONOUNS)
