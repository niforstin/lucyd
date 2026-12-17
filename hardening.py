"""Same-uid secret containment.

Single responsibility: keep the secrets a long-running process holds (the
daemon, the channel bridges) out of reach of a same-uid attacker.

Lucyd runs the ``exec`` and ``run_script`` tools at the daemon's own uid (1000).
A prompt-injected command therefore shares the daemon's uid and, by default,
could read the daemon's secrets straight out of ``/proc/<daemon-pid>/environ``
(the LUCYD_* keys) or attach to it via ptrace (the host runs
``kernel.yama.ptrace_scope=0``). Scrubbing the *child's* environment does not
help — the secrets live in the *parent's* /proc. Anything the daemon writes
under its own uid is just as readable, the ``at`` spool included.

Two primitives:

- ``set_non_dumpable`` — the secrets in the process's own /proc.
- ``at_job_signature`` — the credential a spooled ``at`` job carries in place
  of the operator bearer (``tools.reminder`` signs, ``api`` verifies).

``set_non_dumpable`` closes the /proc class of vector. ``prctl(PR_SET_DUMPABLE, 0)``
flips the process's "dumpable" flag off, which makes the kernel re-own
``/proc/<pid>/{environ,mem,maps,...}`` to ``root:root`` and makes
``__ptrace_may_access`` refuse a same-uid, non-root tracer. The flag is
per-process and — crucially — reset to dumpable on ``execve``, so the exec /
run_script children the daemon spawns behave normally (they can still read
their own /proc, run ``ps``, etc.). Reading one's *own* /proc/self/environ or
mem is refused once non-dumpable, but no Lucyd code path does that; Prometheus
process metrics read /proc/self/{stat,statm,fd,limits}, which stay readable.

There is no stdlib wrapper for prctl, so ``set_non_dumpable`` calls libc
directly via ctypes. Linux-only; a no-op that returns False elsewhere.
"""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import logging
import os
import platform

log = logging.getLogger(__name__)

# <sys/prctl.h>
_PR_SET_DUMPABLE = 4
_PR_GET_DUMPABLE = 3
# <linux/sched/coredump.h>: SUID_DUMP_DISABLE
_SUID_DUMP_DISABLE = 0

# Request header an at-job sends its signature in.
AT_JOB_SIG_HEADER = "X-Lucyd-Job-Sig"
# Domain-separation label: derives the at-job signing key from the bearer, so
# the key is no other HMAC of the bearer and a leaked key is not the bearer.
_AT_JOB_KEY_LABEL = b"lucyd at-job v1"


def set_non_dumpable() -> bool:
    """Mark this process non-dumpable (prctl ``PR_SET_DUMPABLE`` = 0).

    Makes ``/proc/<pid>/{environ,mem,maps,...}`` root-owned and refuses
    same-uid ptrace, so a same-uid exec/run_script child cannot read this
    process's secrets. Call once at startup, before any tool can spawn a
    child.

    Returns True when the flag was applied and reads back as disabled, False on
    a non-Linux platform (no-op). Raises OSError if prctl fails on Linux — a
    hardening step that silently didn't take effect would be worse than loud.
    """
    if platform.system() != "Linux":
        log.debug("set_non_dumpable: no-op on %s", platform.system())
        return False

    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]
    libc.prctl.restype = ctypes.c_int

    rc = libc.prctl(_PR_SET_DUMPABLE, _SUID_DUMP_DISABLE, 0, 0, 0)
    if rc != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, f"prctl(PR_SET_DUMPABLE, 0) failed: {os.strerror(errno)}")

    current = libc.prctl(_PR_GET_DUMPABLE, 0, 0, 0, 0)
    if current != _SUID_DUMP_DISABLE:
        raise OSError(
            f"prctl(PR_SET_DUMPABLE, 0) did not take effect (dumpable={current})",
        )

    log.info(
        "Process marked non-dumpable — /proc/<pid>/environ and same-uid ptrace now denied"
    )
    return True


def at_job_signature(http_token: str, body: bytes) -> str:
    """Hex HMAC-SHA256 of an at-job's exact request body.

    A ``remind_user`` / ``schedule_self_task`` job is spooled as the daemon's
    uid, so every exec/run_script child can read it back (``at -c``). It
    therefore carries this signature, never the operator bearer, and the API
    accepts the signature on ``POST /api/v1/agent/action`` alone. The key is
    ``HMAC-SHA256(http_token, _AT_JOB_KEY_LABEL)``: derived from the bearer, so
    there is no second secret to provision.

    What stays exposed: a process that reads a pending job can replay that one
    body to ``/agent/action`` (fire that reminder early, or again). It cannot
    reach any other route or send any other body. Rotating the bearer changes
    the key; the daemon re-spools at start every pending job signed under an
    earlier one (``tools.reminder.resign_spooled_jobs``).
    """
    key = hmac.new(http_token.encode(), _AT_JOB_KEY_LABEL, hashlib.sha256).digest()
    return hmac.new(key, body, hashlib.sha256).hexdigest()
