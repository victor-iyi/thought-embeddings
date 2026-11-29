# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.
# Render again with `uv run python tools/aio-gen/aio_gen.py --write` in bindings/python.

"""Awaitable forms of `the.compute`: each takes its sync call's arguments and gives its result.

A call awaited here holds no thread while it waits; cancelling the awaiting task stops that call only.

Example:
    >>> import inspect
    >>> import the
    >>> inspect.iscoroutinefunction(the.aio.compute.warm)
    True
"""

from .._native import Cancel
from .._native import compute as _native
from ..compute import DeviceName, WarmedRun, WarmReport
from ..store import Store
from ._task import started


async def warm(
    store: Store, experiment: str, dataset: str, *, device: DeviceName = 'auto', cancel: Cancel | None = None
) -> WarmReport:
    """Awaits `the.compute.warm`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store the dataset and the plan live in.
        experiment (str): The catalogue's experiment.
        dataset (str): The dataset it is planned on.
        device (DeviceName): The device, as `resolve` takes it.
        cancel (Cancel | None): Stops the work between two steps when fired; Ctrl-C fires only the call's own child.

    Returns:
        WarmReport: The runs warmed, each with its shapes and the time of each shape's first pass.

    Raises:
        ComputeError: The device name does not parse or names no device here, or the experiment cannot be planned or
            run.
        ModelError: No workspace encloses the working directory, or its registry does not read.
        StoreError: The store failed.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.compute.warm)
        True
    """
    runs = tuple(
        WarmedRun._from(record)
        for record in await started(_native.start_warm, store, experiment, dataset, device=device, cancel=cancel)
    )

    return WarmReport(
        runs=runs,
        count=sum(run.count for run in runs),
        total_ms=sum(run.total_ms for run in runs),
    )


__all__ = ['warm']
