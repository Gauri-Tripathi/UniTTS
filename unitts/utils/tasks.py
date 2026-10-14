"""Cancellation-safe ownership of work that cannot be interrupted safely."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import TypeVar

T = TypeVar("T")


async def await_owned(work: Awaitable[T]) -> T:
    """Propagate cancellation only after owned work finishes, even on repeated cancel()."""
    task = asyncio.ensure_future(work)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
        except BaseException:
            break
    if cancelled:
        # Retrieve failures so abandoned operations never report unhandled exceptions.
        if not task.cancelled():
            task.exception()
        raise asyncio.CancelledError
    return task.result()
