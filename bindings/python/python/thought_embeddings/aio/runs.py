# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.
# Render again with `uv run python tools/aio-gen/aio_gen.py --write` in bindings/python.

"""Awaitable forms of `the.runs`: each takes its sync call's arguments and gives its result.

A call awaited here holds no thread while it waits; cancelling the awaiting task stops that call only.

Example:
    >>> import inspect
    >>> import the
    >>> inspect.iscoroutinefunction(the.aio.runs.read)
    True
"""

from .._native import Cancel
from .._native import runs as _native
from ..runs import Run, RunLog, Summary
from ..store import Store
from ._task import started


async def read(run: Run, /, *, cancel: Cancel | None = None) -> RunLog:
    """Awaits `the.runs.Run.read`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        run (Run): The `Run` whose `read` this awaits.
        cancel (Cancel | None): Stops the read when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        RunLog: The log.

    Raises:
        RunsError: The run's log does not read.
        StoreError: The store failed.
        KeyboardInterrupt: The read was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.runs.read)
        True
    """
    return await started(run.start_read, cancel=cancel)


async def summary(store: Store, plan: str, *, label: str, cancel: Cancel | None = None) -> Summary:
    """Awaits `the.runs.summary`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store.
        plan (str): The plan: its pin's name (with or without `plan.`), its key, or a unique prefix of its key.
        label (str): The gallery, by the label its cards carry.
        cancel (Cancel | None): Stops the summary when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Summary: A read-only mapping from each scored `(arm, seed)` to its `verdict.Loso` (every fold's card and the
        summary over them), whose `unscored` lists the cells left out and why.

    Raises:
        RunsError: The plan is unknown or ambiguous.
        VerdictError: The cards cannot be summarised.
        StoreError: The store failed.
        KeyboardInterrupt: The work was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.runs.summary)
        True
    """
    return await started(_native.start_summary, store, plan, label=label, cancel=cancel)


__all__ = ['read', 'summary']
