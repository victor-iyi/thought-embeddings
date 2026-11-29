# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.
# Render again with `uv run python tools/aio-gen/aio_gen.py --write` in bindings/python.

"""Awaitable forms of `the.weights`: each takes its sync call's arguments and gives its result.

A call awaited here holds no thread while it waits; cancelling the awaiting task stops that call only.

Example:
    >>> import inspect
    >>> import the
    >>> inspect.iscoroutinefunction(the.aio.weights.export)
    True
"""

from os import PathLike
from pathlib import Path

from .._native import Cancel
from .._native import weights as _native
from ..store import Store
from ..weights import Format, Naming
from ._task import started


async def export(  # noqa: PLR0913
    store: Store,
    run: str,
    path: str | PathLike[str],
    *,
    format: Format = 'safetensors',
    naming: Naming = 'burn',
    state: bool = False,
    cancel: Cancel | None = None,
) -> Path:
    """Awaits `the.weights.export`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store the run lives in.
        run (str): The run, by key, name or a unique prefix of its key.
        path (str | PathLike[str]): The file to write.
        format (Format): The container to write.
        naming (Naming): The tensor names to write: Burn's, or PyTorch's.
        state (bool): Whether the optimiser's state rides along.
        cancel (Cancel | None): Stops the export when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Path: The path written.

    Raises:
        WeightsError: The container cannot hold what is asked (PyTorch names in a `bpk` or an ONNX graph, Burn names
            in a `torch` file, the optimiser state in `torch` or `onnx`), the run is unknown or has not finished, it
            kept no last state when `state` is asked, or the file cannot be written.
        ValueError: The format or the naming is not one this call knows.
        ComputeError: The CPU device cannot be opened.
        StoreError: The store failed, or the export was stopped.
        KeyboardInterrupt: The work was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.weights.export)
        True
    """
    return await started(
        _native.start_export, store, run, path, format=format, naming=naming, state=state, cancel=cancel
    )


__all__ = ['export']
