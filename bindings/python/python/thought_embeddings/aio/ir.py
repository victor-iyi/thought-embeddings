# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.
# Render again with `uv run python tools/aio-gen/aio_gen.py --write` in bindings/python.

"""Awaitable forms of `the.ir`: each takes its sync call's arguments and gives its result.

A call awaited here holds no thread while it waits; cancelling the awaiting task stops that call only.

Example:
    >>> import inspect
    >>> import the
    >>> inspect.iscoroutinefunction(the.aio.ir.dataset)
    True
"""

from .._native import Cancel
from .._native import ir as _native
from ..ir.dataset import Dataset
from ..store import Store
from ._task import started


async def dataset(store: Store, dataset_id: str, *, cancel: Cancel | None = None) -> Dataset | None:
    """Awaits `the.ir.dataset`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store the dataset was built into.
        dataset_id (str): The dataset id, such as `'zuco1'`.
        cancel (Cancel | None): Stops the lookup when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Dataset | None: The dataset, or None if it was never built into this store.

    Raises:
        IrError: The pinned index or one of its recordings cannot be read or fails its checks.
        IngestError: Nothing is pinned under `dataset_id` and no adapter implements it (a mistyped id).
        StoreError: The store failed, or the lookup was stopped.
        KeyboardInterrupt: Ctrl-C stopped the lookup of the recordings.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.ir.dataset)
        True
    """
    record = await started(_native.start_dataset_index, store, dataset_id, cancel=cancel)

    if record is None:
        return None

    return Dataset._from(record)


__all__ = ['dataset']
