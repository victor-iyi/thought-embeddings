# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.
# Render again with `uv run python tools/aio-gen/aio_gen.py --write` in bindings/python.

"""Awaitable forms of `the.nn`: each takes its sync call's arguments and gives its result.

A call awaited here holds no thread while it waits; cancelling the awaiting task stops that call only.

Example:
    >>> import inspect
    >>> import the
    >>> inspect.iscoroutinefunction(the.aio.nn.embed)
    True
"""

from .._native import Cancel
from .._native import nn as _native
from ..compute import DeviceName
from ..nn import Embedded, EmbedRole
from ..store import Store
from ._task import started


async def embed(
    store: Store, run: str, *, role: EmbedRole = 'test', device: DeviceName = 'auto', cancel: Cancel | None = None
) -> Embedded:
    """Awaits `the.nn.embed`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store the run lives in.
        run (str): The run, by key, name or a unique prefix of its key.
        role (EmbedRole): Which readings: one role of the run's fold, or `all` of them.
        device (DeviceName): The device that embeds what the store lacks, as `compute.resolve` takes it.
        cancel (Cancel | None): Stops the work when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Embedded: The embeddings: the artifact's `key`, the `run`, each row's `units` and `roles`, the `vectors` and the
        `readings`.

    Raises:
        NnError: The run is unknown, or has not finished (the message names its key).
        ValueError: The role is not one `embed` takes.
        ComputeError: The device name does not parse, or names no device here.
        StoreError: The store failed, or the work was stopped.
        KeyboardInterrupt: The work was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.nn.embed)
        True
    """
    return await started(_native.start_embed, store, run, role=role, device=device, cancel=cancel)


__all__ = ['embed']
