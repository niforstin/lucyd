"""A provider section's keys in turn: when one cannot pay, the same call goes to the next.

A provider file's ``api_key_env`` names the first key and ``pool_key_envs`` the
keys after it, in order (one model, one provider: who answers does not change).
Every call goes to the first key that is not out. A key whose provider raises
``OutOfCredit`` (its credit used up, a spend limit reached) is marked out and the
same call goes to the next key, carrying only the thinking that key signed. An
out key comes back only through ``probe``, never on a call of a turn: a small
call of its own, made from the maintenance cron once the time its denial named
has passed, else a day after the denial (credits refresh on a day the framework
does not know: each account's own renewal); the key is in again the first time
it answers. The deploy's smoke probes every key (``POST /api/v1/keys/probe``):
the keys bill to different organizations, and a beta a turn needs may be open
to one and not the other. When every key is out the call goes to each in turn anyway and
fails with the last denial when none pays. Which keys are out, since when and
when each is next probed lives in ``KeyState``'s file under ``data_dir``, so a
restart keeps it; one state serves every pool of the daemon, since a key may
serve several sections. So does the list of the thinking each key signed: a
block one section's call got under a key goes back in any section's request to
that key (the diary's request begins with the user's last one). It is kept in a file
per key under that key's fingerprint, so a restart keeps it too and a key whose
value changed starts with none.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from messages import Message

from . import (
    CacheScope,
    LLMProvider,
    LLMResponse,
    ModelCapabilities,
    OutOfCredit,
    SystemPrompt,
)

log = logging.getLogger(__name__)


# An out key is probed again this long after its denial when the denial names
# no time: once a day.
_RETRY_AFTER = _dt.timedelta(days=1)
# The probe's whole request: one word back is an answer. Its rows are two
# pipeline turns (``turn_note``) in the form every turn sends, each note a
# turn-scoped system message whose beta it proves: the first withholds the
# one tool the request lists (a tool removal, as a background turn sends) and
# the second offers it again (the re-add a user turn sends after a sink-less
# turn kept in the user's session), and on a section whose level differs from the
# request's the call carries a per-message effort, so each of those betas is
# proven on every key too.
_PROBE_SYSTEM = "This call checks that the key answers."
_PROBE_TOOL: dict[str, Any] = {
    "name": "probe",
    "description": "Not offered: this call only checks that the key answers.",
    "input_schema": {"type": "object", "properties": {}},
}
_PROBE_ASK = "Reply with the single word: ok"
_PROBE: list[Message] = [
    {
        "role": "user",
        "content": _PROBE_ASK,
        "turn_note": "",
        "turn_withheld": [_PROBE_TOOL["name"]],
    },
    {"role": "agent", "text": "ok"},
    {"role": "user", "content": _PROBE_ASK, "turn_note": ""},
]
# The thinking signatures a key keeps, newest last: every section's calls on
# the key, typically about 100 a day at most even with every section on one
# key, so a week's open session keeps all of its blocks.
_SIGNED_KEPT = 2000


def _block_id(block: dict[str, Any]) -> str:
    return str(block.get("signature") or block.get("data") or "")


def _signed_by(
    messages: list[dict[str, Any]], own: dict[str, None]
) -> list[dict[str, Any]]:
    """*messages* with every thinking block left out that is not in *own*.

    A block was signed under the key that returned it, and whether another
    organization's key takes that signature is undocumented; Anthropic's
    prefix-checks page allows leaving blocks out (the oldest, the newest,
    all). A pool runs on the anthropic wire alone (``create_provider``), so its
    blocks are Anthropic's. *messages* comes back unchanged, the same object,
    when it holds no other key's block.
    """

    def foreign(b: Any) -> bool:
        return (
            isinstance(b, dict)
            and b.get("type") in ("thinking", "redacted_thinking")
            and _block_id(b) not in own
        )

    if not any(
        foreign(b)
        for m in messages
        if isinstance(m.get("content"), list)
        for b in m["content"]
    ):
        return messages
    return [
        dict(m, content=[b for b in m["content"] if not foreign(b)])
        if isinstance(m.get("content"), list)
        else m
        for m in messages
    ]


class _Formatted(list[dict[str, Any]]):
    """A request ``KeyPool.format_messages`` made, and the key it made it for (``key_env``).

    The loop sends one formatted request again after a transient error, and
    the keys' state can change in between: what decides whether the key that
    answers took the call over is the key the request was formatted for.
    """

    key_env = ""


class KeyState:
    """What the daemon knows of each key: whether it is out of credit, and the thinking it signed.

    The keys out live in one JSON file, ``{env: {"since": iso, "until": iso}}``:
    ``until`` is when the key is next probed. An entry stays until its key
    answers again, so ``since`` is the start of the whole stretch out, across
    every denial since; it is written whole through a temporary file and
    ``os.replace``. Each key's signatures live in ``key-signed/<env>`` beside
    it: the key's fingerprint on the first line, then one signature per line,
    oldest first, appended as a response brings one (``add_signed``) and read
    back when the daemon builds the key's pool (``load_signed``).
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._out: dict[str, dict[str, str]] = (
            json.loads(path.read_text()) if path.exists() else {}
        )
        self._signed: dict[str, dict[str, None]] = {}

    def _signed_path(self, env: str) -> Path:
        return self.path.parent / "key-signed" / env

    def load_signed(self, env: str, key: str) -> None:
        """Read the signatures *env* kept, when they were written under *key*; else start it with none.

        A block goes back only to the key that signed it, and a rotation can
        put another organization's key in *env*: the file's first line is
        *key*'s fingerprint (the first 16 hex digits of its SHA-256), and a
        file under another starts over. The newest ``_SIGNED_KEPT`` are kept
        and the file is written again with them. A key already read (a second
        section on it) keeps its record.
        """
        if env in self._signed:
            return
        fingerprint = hashlib.sha256(key.encode()).hexdigest()[:16]
        path = self._signed_path(env)
        lines = path.read_text().splitlines() if path.exists() else []
        kept = lines[1:][-_SIGNED_KEPT:] if lines[:1] == [fingerprint] else []
        self._signed[env] = dict.fromkeys(kept)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{env}.")
        with os.fdopen(fd, "w") as f:
            f.write("".join(f"{line}\n" for line in [fingerprint, *kept]))
        os.replace(tmp, path)

    def signed(self, env: str) -> dict[str, None]:
        """The signatures of the thinking *env*'s responses brought, newest last (``load_signed`` first)."""
        return self._signed[env]

    def add_signed(self, env: str, signatures: list[str]) -> None:
        """Record *signatures*, which a response under *env* brought, in its list and its file."""
        own = self._signed[env]
        new = [s for s in signatures if s not in own]
        own.update(dict.fromkeys(new))
        while len(own) > _SIGNED_KEPT:
            del own[next(iter(own))]
        if new:
            with self._signed_path(env).open("a") as f:
                f.write("".join(f"{s}\n" for s in new))

    def out(self, env: str) -> bool:
        return env in self._out

    def due(self, env: str, now: _dt.datetime) -> bool:
        """Whether out *env* is to be probed at *now*."""
        entry = self._out.get(env)
        return entry is not None and _dt.datetime.fromisoformat(entry["until"]) <= now

    def until(self, env: str) -> str:
        """When out *env* is next probed, "" when it is in."""
        return self._out.get(env, {}).get("until", "")

    def since(self, env: str) -> str:
        """When *env*'s stretch out began, "" when it is in."""
        return self._out.get(env, {}).get("since", "")

    def mark_out(self, env: str, until: _dt.datetime, now: _dt.datetime) -> None:
        since = self._out.get(env, {}).get("since", now.isoformat())
        self._out[env] = {"since": since, "until": until.isoformat()}
        self._write()

    def mark_in(self, env: str) -> bool:
        """Forget *env*'s entry; True when it had one."""
        if self._out.pop(env, None) is None:
            return False
        self._write()
        return True

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".key-pool.")
        with os.fdopen(fd, "w") as f:
            json.dump(self._out, f, indent=1, sort_keys=True)
        os.replace(tmp, self.path)


class KeyPool:
    """One section's providers, one per key, in order; the provider of its calls."""

    def __init__(
        self,
        section: str,
        members: list[tuple[str, LLMProvider]],
        state: KeyState,
    ) -> None:
        first = members[0][1]
        self.section = section
        self._members = members
        self._state = state
        self.model = first.model
        self.provider_name = first.provider_name
        out = [
            f"{env} since {state.since(env)}, probed from {state.until(env)}"
            for env, _ in members
            if state.out(env)
        ]
        log.info(
            "Key pool [models.%s]: %d keys (%s); in use %s; out: %s",
            section,
            len(members),
            ", ".join(self.key_envs),
            self._in_order()[0][0],
            "; ".join(out) or "none",
        )

    @property
    def key_envs(self) -> list[str]:
        return [env for env, _ in self._members]

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._members[0][1].capabilities

    def _in_order(self) -> list[tuple[str, LLMProvider]]:
        """The keys not out, in order; every key when all are out."""
        ready = [m for m in self._members if not self._state.out(m[0])]
        return ready or list(self._members)

    def format_tools(
        self, tools: list[dict[str, Any]], withheld: frozenset[str] = frozenset()
    ) -> list[dict[str, Any]]:
        return self._members[0][1].format_tools(tools, withheld)

    def format_system(
        self, blocks: list[dict[str, str]], *, cache_scope: CacheScope = "loop"
    ) -> SystemPrompt:
        return self._members[0][1].format_system(blocks, cache_scope=cache_scope)

    def format_messages(
        self,
        messages: list[Message],
        *,
        cache_scope: CacheScope = "loop",
        trailer: str = "",
    ) -> list[dict[str, Any]]:
        """Formatted for the key the call will go to: what its member may replay."""
        env, member = self._in_order()[0]
        formatted = _Formatted(
            member.format_messages(messages, cache_scope=cache_scope, trailer=trailer)
        )
        formatted.key_env = env
        return formatted

    def cache_lifetime(self, scope: CacheScope) -> float:
        return self._members[0][1].cache_lifetime(scope)

    def _mark_out(self, env: str, denial: OutOfCredit, now: _dt.datetime) -> None:
        until = denial.until or now + _RETRY_AFTER
        self._state.mark_out(env, until, now)
        log.warning(
            "Key pool [models.%s]: %s cannot pay (%s), out since %s, probed from %s",
            self.section,
            env,
            denial.reason,
            self._state.since(env),
            until.isoformat(),
        )

    async def _ask(
        self,
        env: str,
        provider: LLMProvider,
        system: SystemPrompt,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        """*provider*'s answer, its request carrying only the thinking *env* signed."""
        response = await provider.complete(
            system, _signed_by(messages, self._state.signed(env)), tools, **kwargs
        )
        self._state.add_signed(
            env,
            [
                _block_id(block)
                for block in response._content_blocks or []
                if block.get("type") in ("thinking", "redacted_thinking")
            ],
        )
        response.key_env = env
        return response

    async def complete(
        self,
        system: SystemPrompt,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        """The call on the first key that pays; the same call on the next after a denial.

        The response is ``key_switched`` when the key that answered is not the
        one the request was formatted for (``format_messages``; a request made
        elsewhere counts as formatted for the first key in order now).
        """
        now = _dt.datetime.now(_dt.timezone.utc)
        formatted_for = (
            messages.key_env
            if isinstance(messages, _Formatted)
            else self._in_order()[0][0]
        )
        denial: OutOfCredit | None = None
        for env, provider in self._in_order():
            try:
                response = await self._ask(
                    env, provider, system, messages, tools, **kwargs
                )
            except OutOfCredit as e:
                self._mark_out(env, e, now)
                denial = e
                continue
            if self._state.mark_in(env) or denial is not None:
                log.warning(
                    "Key pool [models.%s]: calls now go to %s", self.section, env
                )
            response.key_switched = env != formatted_for
            return response
        log.error(
            "Key pool [models.%s]: every key is out of credit (%s): the call fails",
            self.section,
            ", ".join(self.key_envs),
        )
        assert denial is not None  # the loop ran at least one member and each denied
        raise denial

    async def probe(
        self, *, every: bool = False
    ) -> list[tuple[str, LLMResponse | str]]:
        """One small call on each out key that is due, or on every key (*every*); a key that answers is in again.

        Never on a call of a turn: the daemon calls it from the maintenance
        cron for the out keys (``LucydDaemon._handle_maintain``) and from
        ``POST /api/v1/keys/probe`` for every key (the deploy's smoke). A key
        whose organization refuses what a turn's request needs answers
        nothing, so it is not proven back. A denial marks the key out (its
        ``since`` kept, probed again a day later or at the time it names); any
        other error leaves it as it was, for the next cron. Each probed key
        comes back with its answer, for the caller to meter, or with the name
        of what ended its call.
        """
        now = _dt.datetime.now(_dt.timezone.utc)
        probed: list[tuple[str, LLMResponse | str]] = []
        for env, provider in self._members:
            if not every and not self._state.due(env, now):
                continue
            try:
                response = await self._ask(
                    env,
                    provider,
                    provider.format_system(
                        [{"text": _PROBE_SYSTEM, "tier": "dynamic"}]
                    ),
                    provider.format_messages(_PROBE, cache_scope="none"),
                    provider.format_tools(
                        [_PROBE_TOOL], frozenset({_PROBE_TOOL["name"]})
                    ),
                )
            except OutOfCredit as e:
                self._mark_out(env, e, now)
                probed.append((env, f"OutOfCredit: {e.reason}"))
                continue
            except Exception as e:  # noqa: BLE001 — any other failure: the key is not proven; the next cron asks again
                log.warning(
                    "Key pool [models.%s]: probe of %s failed (%s); %s",
                    self.section,
                    env,
                    type(e).__name__,
                    "stays out" if self._state.out(env) else "stays in",
                )
                probed.append((env, type(e).__name__))
                continue
            if self._state.mark_in(env):
                log.warning(
                    "Key pool [models.%s]: %s answers again; calls go to %s",
                    self.section,
                    env,
                    self._in_order()[0][0],
                )
            probed.append((env, response))
        return probed
