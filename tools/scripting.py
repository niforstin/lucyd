"""Programmatic tool calling — the run_script tool.

The model writes one Python script that calls a read-only subset of tools as
functions; what the script produced returns — its stdout, a ``STDERR:`` block
and an exit code when there are any — so a multi-step pipeline costs one turn.
The script runs as a child process (exec's uid, secret env scrubbed) and reaches
tools only over a loopback, capability-scoped RPC to /api/v1/tool/invoke. See
tool_rpc.py for the capability model. Disabled unless 'run_script' is in
[tools] enabled.

The subprocess discipline (timeout, own process group, group SIGKILL on
timeout, scrubbed env) is the same as tools.shell.tool_exec — same uid, same
boundary. The added enforcement is the capability nonce: it is written to a
file in the child's temp dir (never env, which is scrubbed), scopes the child
to an explicit read-only allow-list, and is revoked the moment the script ends.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
)  # Any justified: tool input_schema is JSON (dict[str, Any])

from tool_rpc import CapabilityStore, InnerCall, generate_stub_module
from tools.shell import _safe_env

from . import ToolSpec, dispatching_session, dispatching_talker, head_of
from .filesystem import ChildWriteGuard

if TYPE_CHECKING:
    from config import Config
    from tools import ToolRegistry

log = logging.getLogger(__name__)

# The complete set of tools a script may EVER call — a hard cap, not a default.
# All are read-only. config [tools.scripting] allowed_tools can only NARROW
# within this set; it can never widen to a mutating/recursing tool (exec, write,
# send_message, memory_write, run_script, …) even if an operator lists one.
_SCRIPT_SAFE_TOOLS: frozenset[str] = frozenset(
    {"read", "web_search", "web_fetch", "memory_search", "memory_get"}
)

# Grace added to the capability TTL beyond the subprocess timeout so the nonce
# can't expire mid-call while the script's last request is still in flight.
_CAP_TTL_GRACE_SECONDS = 30

# What the marker of one cut inner result takes, reserved from the output's limit.
_MARKER_RESERVE = 240
# How much of a call's first text argument its marker quotes.
_LABEL_CHARS = 80

_store: CapabilityStore | None = None
_registry: ToolRegistry | None = None
_port: int = 8100
_timeout: int = 120
_allowed: tuple[str, ...] = ()
# What the script may not leave changed on a turn with no conversation in it
# (filesystem.ChildWriteGuard), set via configure(config=…); unset, nothing is
# compared.
_guard: ChildWriteGuard | None = None


def configure(
    capability_store: CapabilityStore | None = None,
    tool_registry: ToolRegistry | None = None,
    config: Config | None = None,
    **_: object,
) -> None:
    global _store, _registry, _port, _timeout, _allowed, _guard
    if capability_store is not None:
        _store = capability_store
    if tool_registry is not None:
        _registry = tool_registry
    if config is not None:
        _port = config.http_port
        _timeout = config.scripting_timeout
        _allowed = tuple(config.scripting_allowed_tools)
        _guard = ChildWriteGuard.from_config(config)
    TOOLS[:] = [
        replace(spec, description=_description(_callable_tools())) for spec in TOOLS
    ]


def _callable_tools() -> tuple[str, ...]:
    """The tools a script may call here, in a stable order for the description.

    The same set ``_resolve_allowed`` starts from, minus its registry
    intersection: ``configure()`` runs before ``tools.web`` and
    ``tools.memory_read`` register anything (``LucydDaemon._TOOL_MODULES``
    order), so the registry cannot answer this question yet.
    """
    requested = frozenset(_allowed) if _allowed else _SCRIPT_SAFE_TOOLS
    return tuple(sorted(requested & _SCRIPT_SAFE_TOOLS))


def _resolve_allowed(registry: ToolRegistry) -> frozenset[str]:
    """Effective tool allow-list for a script: the tools the description names,
    intersected with what's actually registered. Fail-closed — config can only
    subtract, never add a tool outside the cap.
    """
    return frozenset(_callable_tools()) & frozenset(registry.tool_names)


def _assemble_output(stdout: bytes, stderr: bytes, exit_code: int | None) -> str:
    """Build the tool result string from a finished process — mirrors tool_exec."""
    result = ""
    out = stdout.decode("utf-8", errors="replace") if stdout else ""
    err = stderr.decode("utf-8", errors="replace") if stderr else ""
    if out:
        result += out
    if err:
        if result:
            result += "\n"
        result += f"STDERR:\n{err}"
    if exit_code != 0:
        result += f"\n[exit code: {exit_code}]"
    return result or "(no output)"


def _call_label(call: InnerCall) -> str:
    """The call as its marker names it: the tool and its first text argument."""
    text = next((v for v in call.arguments.values() if isinstance(v, str)), "")
    if len(text) > _LABEL_CHARS:
        text = text[: _LABEL_CHARS - 1] + "…"
    return f'{call.name} "{text}"' if text else call.name


def _shares(sizes: list[int], budget: int) -> list[int]:
    """Split *budget* over items of *sizes*: one that fits its even share keeps
    all of it, the rest share what is left evenly."""
    shares = [0] * len(sizes)
    left, remaining = budget, len(sizes)
    for i in sorted(range(len(sizes)), key=lambda i: sizes[i]):
        shares[i] = min(sizes[i], left // remaining)
        left -= shares[i]
        remaining -= 1
    return shares


def _fit_inner_results(output: str, calls: list[InnerCall], limit: int) -> str:
    """*output* within *limit*: each inner result it printed whole cut to its share.

    A script that prints several tool results one after another can pass the
    limit as a whole, and the registry's head-and-tail cut would drop the
    results in the middle unseen (and the next turn re-runs none). Each result
    found in the output as it was answered, in call order, keeps its head (a
    ranked result's best lines) and a marker naming its call; the script's own
    text stays whole. Results the script did not print whole are not found and
    stay as printed; whatever still passes the limit the registry cuts.
    """
    if len(output) <= limit:
        return output
    spans: list[tuple[int, int, InnerCall]] = []
    pos = 0
    for call in calls:
        at = output.find(call.text, pos) if call.text else -1
        if at >= 0:
            spans.append((at, at + len(call.text), call))
            pos = at + len(call.text)
    printed = sum(end - start for start, end, _ in spans)
    budget = limit - (len(output) - printed) - _MARKER_RESERVE * len(spans)
    if not spans or budget <= 0:
        return output
    parts: list[str] = []
    last = 0
    cut = 0
    shares = _shares([end - start for start, end, _ in spans], budget)
    for (start, end, call), share in zip(spans, shares, strict=True):
        parts.append(output[last:start])
        if share >= end - start:
            parts.append(call.text)
        else:
            head = head_of(call.text, share)
            parts.append(
                f"{head}\n[{_call_label(call)}: the first {len(head):,} of "
                f"{len(call.text):,} chars; the rest did not fit this script's "
                "output — run that call alone, or ask it for less]"
            )
            cut += 1
        last = end
    parts.append(output[last:])
    log.info(
        "run_script: %d of %d inner results cut to fit %d chars (output %d)",
        cut,
        len(spans),
        limit,
        len(output),
    )
    return "".join(parts)


async def tool_run_script(script: str) -> str:
    """Run a Python script that calls read-only tools, return its output.

    The output is what ``_assemble_output`` builds: the script's stdout, a
    ``STDERR:`` block when it wrote to stderr, and ``[exit code: N]`` when it
    exited non-zero.

    Mints a capability scoped to the configured read-only allow-list (filtered
    to tools the registry actually has), materializes an auto-generated
    ``lucyd_tools`` stub module + the script in a temp dir, runs the script as a
    child process with secret env scrubbed and its own process group, and
    revokes the capability when the run finishes. The script's own file writes
    go through no tool: the run is under ``filesystem.ChildWriteGuard``, as an
    ``exec`` command is.
    """
    if _guard is None:
        return await _run_script(script)
    return await _guard.run(lambda: _run_script(script))


async def _run_script(script: str) -> str:
    """Mint the capability, run *script* as a child process, revoke it."""
    if _store is None or _registry is None:
        return "Error: run_script is not available (scripting not configured)."

    allowed = _resolve_allowed(_registry)
    if not allowed:
        return "Error: run_script has no callable tools (none of the allow-list is registered)."

    nonce = _store.mint(
        allowed,
        ttl_seconds=_timeout + _CAP_TTL_GRACE_SECONDS,
        session_id=dispatching_session(),
        talker=dispatching_talker(),
    )
    try:
        with tempfile.TemporaryDirectory(prefix="lucyd-script-") as tmp:
            tmp_path = Path(tmp)
            nonce_path = tmp_path / "lucyd.cap"
            nonce_path.write_text(nonce, encoding="utf-8")

            specs: list[tuple[str, str, dict[str, Any]]] = [
                (s["name"], s["description"], s["input_schema"])
                for s in _registry.get_schemas()
                if s["name"] in allowed
            ]
            (tmp_path / "lucyd_tools.py").write_text(
                generate_stub_module(specs, _port, str(nonce_path), _timeout),
                encoding="utf-8",
            )
            (tmp_path / "script.py").write_text(script, encoding="utf-8")

            try:
                proc = await asyncio.create_subprocess_exec(
                    "python3",
                    "script.py",
                    cwd=tmp,
                    env=_safe_env(),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=_timeout,
                )
            except TimeoutError:
                try:
                    # Kill the whole process group to prevent orphans.
                    os.killpg(proc.pid, signal.SIGKILL)
                    await proc.wait()
                except (OSError, ProcessLookupError):
                    log.debug(
                        "killpg failed during timeout cleanup (pid=%s)",
                        proc.pid,
                        exc_info=True,
                    )
                    try:
                        proc.kill()
                        await proc.wait()
                    except (OSError, ProcessLookupError):
                        log.debug(
                            "proc.kill() also failed (pid=%s)", proc.pid, exc_info=True
                        )
                return f"Error: Script timed out after {_timeout}s"
            except OSError as e:
                return f"Error: Script execution failed: {e}"

            output = _assemble_output(stdout, stderr, proc.returncode)
            return _fit_inner_results(
                output,
                _store.calls(nonce),
                _registry.result_limit("run_script", output),
            )
    finally:
        _store.revoke(nonce)


def _description(callable_tools: tuple[str, ...]) -> str:
    """The run_script description, listing the tools a script may call here."""
    names = ", ".join(callable_tools) if callable_tools else "none configured"
    return (
        "Run a Python script that calls read-only tools as functions "
        f"({names}) by importing them from the auto-generated `lucyd_tools` module, "
        "e.g. `from lucyd_tools import web_search`. Call these functions with keyword "
        "arguments only (e.g. `read(file_path=...)`, not `read(...)`); each returns "
        "the tool's text output as a str (`read` returns the file contents with "
        "`cat -n` line-number prefixes). You get back what the script produced: its "
        "stdout, a `STDERR:` block if it wrote to stderr, and `[exit code: N]` if it "
        "exited non-zero — print what you need. Use this to collapse a multi-step "
        "read/search/fetch pipeline into one turn instead of many tool calls."
    )


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="run_script",
        description=_description(_callable_tools()),
        input_schema={
            "type": "object",
            "properties": {
                "script": {
                    "type": "string",
                    "description": "Python 3 source. Import tools from lucyd_tools; print results.",
                },
            },
            "required": ["script"],
        },
        function=tool_run_script,
    ),
]
