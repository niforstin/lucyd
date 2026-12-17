"""Async helpers for offloading blocking work.

Uses daemon threads with asyncio.Event signaling — no polling, no busy-wait.
Avoids asyncio.to_thread() and the default executor to prevent shutdown hangs
in containerized environments.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from functools import partial
from typing import Any, TypeVar, cast

T = TypeVar("T")


async def run_blocking(func: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Run blocking work in a daemon thread and await the result."""
    call = partial(func, *args, **kwargs)
    loop = asyncio.get_running_loop()
    done = asyncio.Event()
    result: list[Any] = []  # [ok: bool, value: T | BaseException]

    def _worker() -> None:
        # Catch BaseException — not just Exception — so KeyboardInterrupt /
        # SystemExit in the worker thread get re-raised on the main thread
        # instead of killing the worker and leaving done.wait() to deadlock.
        try:
            result.extend((True, call()))
        except BaseException as exc:  # noqa: BLE001 — thread-bridge contract
            result.extend((False, exc))
        loop.call_soon_threadsafe(done.set)

    thread = threading.Thread(target=_worker, name="lucyd-blocking", daemon=True)
    thread.start()
    await done.wait()
    if result[0]:
        return cast(T, result[1])
    raise result[1]
