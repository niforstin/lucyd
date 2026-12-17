"""The client of a host-side exit filter, which every text passes before it leaves for the user's channel.

A deployment may run a filter outside the container that rewrites what the channel must not carry (for example
personal data of third parties that the channel's provider may not receive) and keeps the whole text where the user
can open it. ``[bridges]
exit_socket`` names its Unix socket; unset, nothing here runs and every text goes out as written. The Telegram
bridge passes every text, caption and file name through ``clear`` and every text document through
``names_third_party``; the daemon asks ``names_third_party`` before it renders a voice script, which the bridge
cannot read once it is audio. It guards the channel only: what the agent stores (facts, episodes, compaction
summaries) never asks it.

The protocol is one JSON line each way per connection:

    {"text": ..., "via": <which path sends it>, "mode": "exit"}  ->  {"text": what may go out, "url": link or null,
                                                                      "label": the link's button text (optional)}
    {"text": ..., "via": <which path sends it>, "mode": "scan"}  ->  {"hit": true | false}
    a request the filter cannot judge                            ->  {"error": ...}

``url`` links to the whole text, kept where the user can open it, whenever the filter rewrote something; ``label``
names where that is (the filter knows; ``DEFAULT_LABEL`` when it says nothing). Anything
but a well-formed answer within ``EXIT_TIMEOUT_S`` raises ``ExitUnavailable``, and the caller sends nothing of the
text: a filter that cannot be asked fails closed.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass

# How long one request may take. A filter that starts a process per connection answers in a fraction of a second;
# five seconds is far past that and short enough that a dead filter holds a reply back quickly.
EXIT_TIMEOUT_S = 5.0
# The longest answer line read: a reply is a few KiB, a text document can be more.
_ANSWER_LIMIT_BYTES = 8 * 1024 * 1024
DEFAULT_LABEL = "Details"
# At most this many requests of one process are open at the filter at once. The tools of one model reply run at
# once, and each voice script is scanned before it renders; a filter may start a process per connection and turn
# away connections past a limit of its own, and the bridge asks it from its own process beside the daemon. A request waits for a free slot outside EXIT_TIMEOUT_S, so only the filter's own answer is timed: the wait
# is bounded by the requests ahead of it, each bounded by that timeout.
CONCURRENT_REQUESTS = 4
# The slots, made for the event loop that first asks (an asyncio.Semaphore binds to one loop when it first waits).
_slots: tuple[asyncio.AbstractEventLoop, asyncio.Semaphore] | None = None


class ExitUnavailable(Exception):
    """The exit filter gave no usable answer, so nothing of the text may go out."""


@dataclass(frozen=True)
class Cleared:
    """A text as the channel may get it, and the link to the whole text (with its button text) when the filter
    rewrote it."""

    text: str
    details_url: str | None
    details_label: str = DEFAULT_LABEL


def _slots_here() -> asyncio.Semaphore:
    """The ``CONCURRENT_REQUESTS`` slots of the running event loop."""
    global _slots
    loop = asyncio.get_running_loop()
    if _slots is None or _slots[0] is not loop:
        _slots = (loop, asyncio.Semaphore(CONCURRENT_REQUESTS))
    return _slots[1]


async def _ask(socket_path: str, request: dict[str, str]) -> dict[str, object]:
    """Send one request, return the answer object; raise ``ExitUnavailable`` for anything else."""
    try:
        async with (
            _slots_here(),
            asyncio.timeout(EXIT_TIMEOUT_S),
        ):  # the wait for a slot is not timed
            reader, writer = await asyncio.open_unix_connection(
                socket_path, limit=_ANSWER_LIMIT_BYTES
            )
            try:
                writer.write(json.dumps(request).encode() + b"\n")
                await writer.drain()
                line = await reader.readline()
            finally:
                writer.close()
    except TimeoutError as e:
        raise ExitUnavailable(
            f"no answer from {socket_path} within {EXIT_TIMEOUT_S:g} s"
        ) from e
    except ValueError as e:  # the answer line outgrew the reader's limit
        raise ExitUnavailable(
            f"answer from {socket_path} over {_ANSWER_LIMIT_BYTES} bytes"
        ) from e
    except OSError as e:  # no socket, refused, permission, reset
        raise ExitUnavailable(
            f"cannot reach {socket_path}: {type(e).__name__}: {e.strerror or e}"
        ) from e
    try:
        answer = json.loads(line)
    except ValueError as e:
        raise ExitUnavailable(
            f"answer from {socket_path} is not JSON ({len(line)} bytes)"
        ) from e
    if not isinstance(answer, dict):
        raise ExitUnavailable(f"answer from {socket_path} is not an object")
    if "error" in answer:
        # The filter's own words; by its contract they never carry the text.
        raise ExitUnavailable(
            f"the filter could not judge it: {str(answer['error'])[:200]}"
        )
    return answer


async def clear(socket_path: str, text: str, via: str) -> Cleared:
    """The text as the channel may get it (mode ``exit``).

    ``via`` names the path that sends it (``reply``, ``send``, ``caption``, ``file``), for the filter's log.
    """
    answer = await _ask(socket_path, {"text": text, "via": via, "mode": "exit"})
    cleared, url, label = answer.get("text"), answer.get("url"), answer.get("label")
    if (
        not isinstance(cleared, str)
        or not (url is None or isinstance(url, str))
        or not (label is None or isinstance(label, str))
    ):
        raise ExitUnavailable(
            "answer lacks a string text, or its url or label is neither a string nor null"
        )
    return Cleared(cleared, url, label or DEFAULT_LABEL)


async def names_third_party(socket_path: str, text: str, via: str) -> bool:
    """Whether the filter would rewrite something in the text (mode ``scan``); the filter keeps and logs nothing.

    ``via`` names the path that asks (``voice``, ``document``).
    """
    answer = await _ask(socket_path, {"text": text, "via": via, "mode": "scan"})
    hit = answer.get("hit")
    if not isinstance(hit, bool):
        raise ExitUnavailable("scan answer lacks a boolean hit")
    return hit
