"""Shell execution tool — exec.

Security boundary: exec runs at the daemon's own uid (1000 in the image). It is
NOT a sandbox against a determined caller — same-uid means a command can invoke
an inline interpreter or spell paths differently, so no command-string filter
is real protection (none is enforced). The container is the security boundary.

What IS enforced, in layers:
- The child's environment is scrubbed of secret-shaped vars (_safe_env), so the
  child process itself never sees the LUCYD_* keys.
- The command runs with a timeout in its own process group (killed as a group
  on timeout), and there is no shell escalation beyond the daemon's uid.
- On a turn with no conversation in it (system, agent), a note the command
  left in the workspace's input directory or a locked file it changed is
  undone after it exits (filesystem.ChildWriteGuard). That keeps the agent's
  own rules the same whichever tool it writes with; it is no barrier to a
  child that waits out the comparison.
- The daemon (and each channel bridge) marks itself non-dumpable at startup
  (hardening.set_non_dumpable → prctl PR_SET_DUMPABLE 0). That re-owns
  /proc/<daemon-pid>/{environ,mem,maps} to root and makes same-uid ptrace fail,
  so a child cannot lift the secrets out of the parent's /proc. The flag resets
  on execve, so the child's own /proc is normal.

The remaining on-disk secret files (`/config/.env`,
`/etc/lucyd/cron-auth.header`) are locked away from the daemon's uid at the
deployment layer: the compose file provides the secrets via `env_file` rather than
mounting `.env` into the container (or, if mounted, lock it root:0600 —
config._load_dotenv tolerates an unreadable .env and relies on the
already-exported env), and the container's entrypoint writes the cron jobs' bearer header
root:0600 in a root:0700 directory. Set `[http] trust_localhost = false` so a child
still cannot reach the admin API without the bearer token.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from dataclasses import replace
from typing import TYPE_CHECKING

from . import ToolSpec
from .filesystem import ChildWriteGuard

if TYPE_CHECKING:
    from config import Config

log = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 120
_MAX_TIMEOUT = 600

# What the command may not leave changed on a turn with no conversation in it,
# set at startup via configure(config=…); unset, nothing is compared.
_guard: ChildWriteGuard | None = None

# Environment variable patterns to filter out of child processes
_SECRET_PREFIXES = ("LUCYD_",)
_SECRET_SUFFIXES = (
    "_KEY",
    "_KEY_ID",
    "_TOKEN",
    "_SECRET",
    "_PASSWORD",
    "_CREDENTIALS",
    "_CODE",
    "_PASS",
)


def configure(
    default_timeout: int | None = None,
    max_timeout: int | None = None,
    config: Config | None = None,
    **_: object,
) -> None:
    global _DEFAULT_TIMEOUT, _MAX_TIMEOUT, _guard
    if config is not None:
        _guard = ChildWriteGuard.from_config(config)
        if default_timeout is None:
            default_timeout = config.exec_timeout
        if max_timeout is None:
            max_timeout = config.exec_max_timeout
        TOOLS[:] = [
            replace(spec, description=_exec_description(config.output_truncation))
            if spec.name == "exec"
            else spec
            for spec in TOOLS
        ]
    if default_timeout is not None:
        _DEFAULT_TIMEOUT = default_timeout
    if max_timeout is not None:
        _MAX_TIMEOUT = max_timeout


def _safe_env() -> dict[str, str]:
    """Build environment dict with secret variables filtered out."""
    env = {}
    for key, val in os.environ.items():
        if any(key.startswith(p) for p in _SECRET_PREFIXES):
            continue
        if any(key.endswith(s) for s in _SECRET_SUFFIXES):
            continue
        env[key] = val
    return env


async def tool_exec(command: str, timeout: int | None = None) -> str:
    """Execute a shell command and return stdout + stderr.

    No command-string path filtering: exec runs at the daemon's uid, so such a
    filter is trivially bypassable and gives false confidence. See the module
    docstring for the actual security boundary. The command runs under
    ``filesystem.ChildWriteGuard``, which compares the effect instead: what it
    wrote under the watched paths is recorded as the agent's, and on a turn with no
    conversation in it a note it left in the input directory or a locked file
    it changed is undone, and on every turn a diary index entry it wrote over
    the cap is put back; the result says so.
    """
    if _guard is None:
        return await _run_command(command, timeout)
    return await _guard.run(lambda: _run_command(command, timeout))


async def _run_command(command: str, timeout: int | None) -> str:
    """Run *command* in its own process group and return what it printed."""
    if timeout is None:
        timeout = _DEFAULT_TIMEOUT
    timeout = min(timeout, _MAX_TIMEOUT)

    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=_safe_env(),
            start_new_session=True,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(),
            timeout=timeout,
        )
    except TimeoutError:
        try:
            # Kill entire process group to prevent orphans
            os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()
        except (OSError, ProcessLookupError):
            log.debug(
                "killpg failed during timeout cleanup (pid=%s)", proc.pid, exc_info=True
            )
            try:
                proc.kill()
                await proc.wait()
            except (OSError, ProcessLookupError):
                log.debug("proc.kill() also failed (pid=%s)", proc.pid, exc_info=True)
        return f"Error: Command timed out after {timeout}s"
    except OSError as e:
        return f"Error: Command execution failed: {e}"

    result = ""
    out = stdout.decode("utf-8", errors="replace") if stdout else ""
    err = stderr.decode("utf-8", errors="replace") if stderr else ""

    if out:
        result += out
    if err:
        if result:
            result += "\n"
        result += f"STDERR:\n{err}"

    exit_code = proc.returncode
    if exit_code != 0:
        result += f"\n[exit code: {exit_code}]"

    return result or "(no output)"


_EXEC_DESCRIPTION = (
    "Execute a shell command. Returns stdout, stderr, and exit code. "
    "Working directory is the daemon's startup directory — use absolute paths. "
    "Secret environment variables are filtered (LUCYD_* and any ending in "
    "_KEY, _TOKEN, _SECRET, _PASSWORD are removed)."
)


def _exec_description(output_truncation: int) -> str:
    """The exec description, naming the cap a result is cut at.

    ``[tools] output_truncation`` is the registry's limit for a tool that
    sets no ``max_output``, so it is the number the model must read — a
    deployment may have raised it well past the framework default.
    """
    return f"{_EXEC_DESCRIPTION} Output is truncated at {output_truncation} characters."


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="exec",
        description=_EXEC_DESCRIPTION,
        input_schema={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds (default: 120, max: 600)",
                },
            },
            "required": ["command"],
        },
        function=tool_exec,
    ),
]
