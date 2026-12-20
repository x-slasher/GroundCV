"""Small asyncio helpers (Stage 11: independent model calls run at the same time)."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Sequence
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


async def in_thread[**P, R](func: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
    """Run blocking work in a worker thread, so the server keeps answering meanwhile.

    A thread cannot be interrupted. When the caller is cancelled (the Stop button), this waits
    for the thread to end before passing the cancellation on, so the thread never writes into
    a temporary folder that the caller has already removed.
    """
    work = asyncio.ensure_future(asyncio.to_thread(func, *args, **kwargs))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        while not work.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait([work])
        if not work.cancelled():
            work.exception()  # seen here: the result of a stopped step is dropped
        raise
