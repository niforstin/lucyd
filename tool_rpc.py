"""Capability-scoped RPC for programmatic tool calling.

The ``run_script`` tool spawns a child Python process that calls a read-only
subset of Lucyd's tools as functions. The child authenticates back to the
daemon's ``/api/v1/tool/invoke`` endpoint with a per-run capability nonce —
NOT the HTTP bearer token. The scripting child has secret-shaped env vars
scrubbed (tools.shell._safe_env), so it cannot read LUCYD_HTTP_TOKEN, and the
bearer is the operator token (wrong trust level). A capability is minted per
run, scoped to an explicit tool allow-list, expires, and is revoked when the
script finishes. Single-process / single-tenant: the store is a plain dict on
the daemon's event-loop thread.
"""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass
from typing import (
    Any,
)  # Any justified: tool input_schema is JSON (dict[str, Any]) per the codebase convention


@dataclass(frozen=True)
class Capability:
    """A live, expiring grant for a script to call a fixed set of tools.

    ``session_id`` and ``talker`` are the turn that minted it. The tools the
    script calls run in the daemon's HTTP handler, outside that turn's
    context, so they meter and gate as the turn would only because the grant
    carries both.
    """

    allowed_tools: frozenset[str]
    expires_at: float
    session_id: str
    talker: str


@dataclass(frozen=True)
class InnerCall:
    """One tool call a script made under a capability, with the text it was answered."""

    name: str
    arguments: dict[str, Any]
    text: str


class CapabilityStore:
    """Process-global store of live script capabilities (mint/check/revoke),
    with the tool calls each run made (record/calls)."""

    def __init__(self) -> None:
        self._caps: dict[str, Capability] = {}
        self._calls: dict[str, list[InnerCall]] = {}

    def mint(
        self,
        allowed_tools: frozenset[str],
        ttl_seconds: float,
        *,
        session_id: str,
        talker: str,
        now: float | None = None,
    ) -> str:
        """Create a capability for the turn *session_id*/*talker*, return its nonce token."""
        ts = time.time() if now is None else now
        token = secrets.token_urlsafe(32)
        self._caps[token] = Capability(
            allowed_tools=allowed_tools,
            expires_at=ts + ttl_seconds,
            session_id=session_id,
            talker=talker,
        )
        return token

    def check(
        self, token: str, tool_name: str, now: float | None = None
    ) -> Capability | None:
        """The capability, iff the token is live, unexpired, and grants ``tool_name``."""
        ts = time.time() if now is None else now
        cap = self._caps.get(token)
        if cap is None or ts > cap.expires_at or tool_name not in cap.allowed_tools:
            return None
        return cap

    def record(
        self, token: str, name: str, arguments: dict[str, Any], text: str
    ) -> None:
        """Keep the call *name* a script made under *token* and the text it was answered."""
        if token in self._caps:
            self._calls.setdefault(token, []).append(InnerCall(name, arguments, text))

    def calls(self, token: str) -> list[InnerCall]:
        """The calls the script of *token* made, in order; none once it is revoked."""
        return list(self._calls.get(token, []))

    def revoke(self, token: str) -> None:
        """Drop a capability and its calls (idempotent)."""
        self._caps.pop(token, None)
        self._calls.pop(token, None)


def generate_stub_module(
    specs: list[tuple[str, str, dict[str, Any]]],
    port: int,
    nonce_path: str,
    timeout: int,
) -> str:
    """Return source for a ``lucyd_tools.py`` the child script imports.

    ``specs`` is a list of (tool_name, description, input_schema). Each becomes a
    ``**kwargs`` stub that round-trips a JSON tool call over the loopback
    /api/v1/tool/invoke endpoint, authenticated by the nonce read from
    ``nonce_path``. A refusal (4xx) is raised as a ``RuntimeError`` carrying the
    endpoint's own ``error`` text, so a script learns that its capability does
    not cover the tool rather than seeing a bare HTTP status.

    Non-identifier tool names are skipped (a ``def`` for one would be
    broken/injectable source); descriptions are embedded via ``repr()`` so
    quotes/newlines can't break the source. The emitted module is stdlib-only:
    a child script runs outside the daemon's environment.
    """
    header = (
        "import json as _json\n"
        "import urllib.error as _ue\n"
        "import urllib.request as _ur\n"
        f"_PORT = {int(port)}\n"
        f"_NONCE = open({nonce_path!r}).read().strip()\n"
        f"_TIMEOUT = {int(timeout)}\n\n"
        "def _refusal(_err):\n"
        "    try:\n"
        "        _body = _json.loads(_err.read())\n"
        "    except (ValueError, OSError):\n"
        "        _body = None\n"
        '    if isinstance(_body, dict) and _body.get("error"):\n'
        "        return f\"{_body['error']} (HTTP {_err.code})\"\n"
        '    return f"HTTP {_err.code} {_err.reason}"\n\n'
        "def _call(_name, _arguments):\n"
        "    _req = _ur.Request(\n"
        '        f"http://127.0.0.1:{_PORT}/api/v1/tool/invoke",\n'
        '        data=_json.dumps({"name": _name, "arguments": _arguments}).encode(),\n'
        '        headers={"Content-Type": "application/json", "X-Tool-Cap": _NONCE},\n'
        "    )\n"
        "    try:\n"
        "        with _ur.urlopen(_req, timeout=_TIMEOUT) as _resp:  # noqa: S310 — loopback only\n"
        "            _data = _json.loads(_resp.read())\n"
        "    except _ue.HTTPError as _err:\n"
        '        raise RuntimeError(f"tool {_name} failed: {_refusal(_err)}") from _err\n'
        '    return _data["text"]\n\n'
    )
    stubs = []
    for name, description, schema in specs:
        if not name.isidentifier():
            # Can't emit a safe stub for a non-identifier tool name; skip it.
            # (All current tools are identifiers; this guards future plugins.)
            continue
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}
        required = set(schema.get("required", []) if isinstance(schema, dict) else [])
        param_list = (
            ", ".join(f"{p}" + ("" if p in required else " (optional)") for p in props)
            or "none"
        )
        doc = repr(f"{name}: {description}\nparameters: {param_list}")
        stubs.append(
            f"def {name}(**kwargs):\n    {doc}\n    return _call({name!r}, kwargs)\n"
        )
    return header + "\n".join(stubs)
