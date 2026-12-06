"""The one helper every awaitable form of `the.aio` runs its call through: start the `Task`, await it, stop it.

Example:
    >>> import asyncio, tempfile
    >>> from thought_embeddings import _native
    >>> from thought_embeddings.aio._task import started
    >>> asyncio.run(started(_native.start_demo_workspace, tempfile.mkdtemp()))['model']
    'tiny-bert'
"""

import asyncio
from collections.abc import Callable
from typing import Any

from .._native import Cancel, Task

# A `Task`'s result is typed `object` by the native module; the sync wrapper an awaitable form copies narrows the value
# exactly as it narrows the sync call's, so the awaited value is handed on untyped rather than cast twice.
type Untyped = Any
"""The value a `Task` resolves with, as its native call returns it."""


async def started(
    start: Callable[..., Task], /, *args: object, cancel: Cancel | None = None, **kwargs: object
) -> Untyped:
    """Starts a call's `Task` on a token of its own and awaits its result.

    The call runs on a child of `cancel` (or a fresh token), so a `Cancel` several calls share is never fired here.
    Cancelling the awaiting task fires the call's own token, then waits for the call to stop before raising.

    Args:
        start (Callable[..., Task]): The native `start_<name>` form of the call.
        *args (object): Its positional arguments.
        cancel (Cancel | None): Stops the call when fired.
        **kwargs (object): Its keyword arguments, `cancel` aside.

    Returns:
        Untyped: The call's result, as its sync form's native call returns it.

    Raises:
        asyncio.CancelledError: The awaiting task was cancelled; the call has stopped by then.
    """
    job = cancel.child() if cancel is not None else Cancel()
    task = start(*args, cancel=job, **kwargs)

    try:
        return await task.result()
    except asyncio.CancelledError:
        job.cancel()
        await asyncio.shield(task.stopped())
        raise


__all__ = ['started']
