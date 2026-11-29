# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.
# Render again with `uv run python tools/aio-gen/aio_gen.py --write` in bindings/python.

"""Awaitable forms of `the.dash`: each takes its sync call's arguments and gives its result.

A call awaited here holds no thread while it waits; cancelling the awaiting task stops that call only.

Example:
    >>> import inspect
    >>> import the
    >>> inspect.iscoroutinefunction(the.aio.dash.serve)
    True
"""

import asyncio
import webbrowser
from collections.abc import Sequence
from os import PathLike
from pathlib import Path

from .._native import Cancel
from .._native import dash as _native
from ..dash import Dashboard
from ..store import Store
from ._task import started


async def serve(  # noqa: PLR0913
    store: Store,
    *,
    bind: str = '127.0.0.1',
    port: int = 7878,
    control: bool = True,
    open: bool = False,
    cancel: Cancel | None = None,
) -> Dashboard:
    """Awaits `the.dash.serve`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store.
        bind (str): The address to bind.
        port (int): The port; 0 for a free one.
        control (bool): Whether pause, resume, stop and seal are served.
        open (bool): Whether to open the URL in the system's browser.
        cancel (Cancel | None): Stops the start when fired; Ctrl-C fires only the call's own child of it. A dashboard
            already running is stopped with its `stop()`.

    Returns:
        Dashboard: The running dashboard.

    Raises:
        ValueError: `bind` is not an IP address.
        DashError: The address cannot be bound.
        StoreError: `cancel` fired before the server ran.

    Example:
        >>> import asyncio
        >>> import tempfile
        >>> import the
        >>> served = asyncio.run(the.aio.dash.serve(the.Store(tempfile.mkdtemp()), port=0))
        >>> served.running
        True
        >>> served.stop()
        >>> served.running
        False
    """
    served = await started(_native.start_serve, store, bind=bind, port=port, control=control, cancel=cancel)

    if open:
        await asyncio.to_thread(webbrowser.open, served.url)

    return served


async def snapshot(
    store: Store,
    path: str | PathLike[str],
    *,
    plan: str | None = None,
    runs: Sequence[str] = (),
    cancel: Cancel | None = None,
) -> Path:
    """Awaits `the.dash.snapshot`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store.
        path (str | PathLike[str]): The HTML file to write.
        plan (str | None): Every run of this plan, by its pin's name or a prefix of its key.
        runs (Sequence[str]): These runs, by key, unique prefix or name; used when no plan is named.
        cancel (Cancel | None): Stops the snapshot when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Path: The file written.

    Raises:
        ValueError: Neither a plan nor a run is named, or both are.
        DashError: The selection names nothing, or the file cannot be written.

    Example:
        >>> import asyncio
        >>> import tempfile
        >>> import the
        >>> try:
        ...     asyncio.run(the.aio.dash.snapshot(the.Store(tempfile.mkdtemp()), 'page.html'))
        ... except ValueError as error:
        ...     print(error)
        name a plan, or at least one run
    """
    return Path(
        await started(_native.start_snapshot, store, Path(path), plan=plan, runs=list(runs) or None, cancel=cancel)
    )


__all__ = ['serve', 'snapshot']
