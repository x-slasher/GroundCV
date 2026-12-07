"""Small asyncio helpers (Stage 11: independent model calls run at the same time)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Sequence
from typing import Any


async def together(awaitables: Sequence[Awaitable[Any]]) -> list[Any]:
    """Run awaitables at the same time and return their results in the given order.

    If one fails, the others are cancelled and the original error is raised as it is (not
    wrapped in an ExceptionGroup), so callers see the same errors as when they ran one after
    another. Cancelling the caller (the Stop button, R62) cancels all of them. How many model
    requests really run at once is capped by the client (`llm_parallel`).
    """
    tasks: list[asyncio.Future[Any]] = [asyncio.ensure_future(a) for a in awaitables]
    if not tasks:
        return []
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for task in tasks:  # the first failure in argument order, if several ended at once
            if task not in done:
                continue
            if task.cancelled():
                raise asyncio.CancelledError
            error = task.exception()
            if error is not None:
                raise error
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return [task.result() for task in tasks]


async def both[A, B](first: Awaitable[A], second: Awaitable[B]) -> tuple[A, B]:
    """`together` for two awaitables of different types."""
    a, b = await together([first, second])
    return a, b
