# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.
# Render again with `uv run python tools/aio-gen/aio_gen.py --write` in bindings/python.

"""Awaitable forms of the long calls: each takes its sync call's arguments and gives its result.

A call awaited here holds no thread while it waits, and cancelling the awaiting task stops that
call only: a `Cancel` passed as `cancel=` is never fired by it. The areas mirror the package:
`the.aio.ingest`, `the.aio.models`, `the.aio.runs` and so on; `demo_workspace` and `obtain` sit here.

Example:
    >>> import asyncio, tempfile
    >>> import the
    >>> asyncio.run(the.aio.demo_workspace(tempfile.mkdtemp())).model
    'tiny-bert'
"""

from collections.abc import Sequence
from os import PathLike
from pathlib import Path

from .. import DemoWorkspace, Obtained, _native, _obtained
from .._native import Cancel
from ..store import Store
from . import compute, dash, ingest, ir, models, nn, runs, store, text, train, verdict, view, weights
from ._task import started


async def demo_workspace(root: str | PathLike[str], *, cancel: Cancel | None = None) -> DemoWorkspace:
    """Awaits `the.demo_workspace`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        root (str | PathLike[str]): The folder to make the workspace in; created if needed.
        cancel (Cancel | None): The flag the call runs under; the writer is short and runs to its end.

    Returns:
        DemoWorkspace: Where everything is.

    Raises:
        OSError: A file or folder could not be written.
        StoreError: The store failed.
        KeyboardInterrupt: The work was interrupted.

    Example:
        >>> import asyncio
        >>> import tempfile
        >>> import thought_embeddings
        >>> demo = asyncio.run(thought_embeddings.aio.demo_workspace(tempfile.mkdtemp()))
        >>> (demo.root / 'experiments' / 'catalog.toml').is_file(), demo.model
        (True, 'tiny-bert')
    """
    record = await started(_native.start_demo_workspace, Path(root), cancel=cancel)

    return DemoWorkspace(
        root=Path(record['root']),
        store=Path(record['store']),
        model=record['model'],
        experiment=record['experiment'],
        dataset=record['dataset'],
        trials=record['trials'],
    )


async def obtain(  # noqa: PLR0913
    store: Store,
    *,
    datasets: Sequence[str] = (),
    models: Sequence[str] = (),
    build: bool = True,
    token: str | None = None,
    cancel: Cancel | None = None,
) -> Obtained:
    """Awaits `the.obtain`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store everything becomes artifacts of.
        datasets (Sequence[str]): The dataset ids, such as `'zuco1'`.
        models (Sequence[str]): The model names, as the registry lists them.
        build (bool): Build each dataset as its files land.
        token (str | None): A Hub access token for a gated model; `THE_HF_TOKEN` when None.
        cancel (Cancel | None): Stops the call when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Obtained: Each dataset's fetch and build, and each model's state.

    Raises:
        IngestError: A dataset id has no adapter, or its fetch or build failed.
        ModelError: A model is unknown, or its fetch failed.
        StoreError: The store failed, or the call was stopped.
        KeyboardInterrupt: The call was interrupted.

    Example:
        >>> import asyncio
        >>> import tempfile
        >>> import thought_embeddings
        >>> asyncio.run(thought_embeddings.aio.obtain(thought_embeddings.Store(tempfile.mkdtemp())))
        Obtained(datasets=(), models=())
    """
    record = await started(
        _native.start_obtain,
        store,
        datasets=list(datasets),
        models=list(models),
        build=build,
        token=token,
        cancel=cancel,
    )

    return _obtained(record)


__all__ = [
    'compute',
    'dash',
    'demo_workspace',
    'ingest',
    'ir',
    'models',
    'nn',
    'obtain',
    'runs',
    'store',
    'text',
    'train',
    'verdict',
    'view',
    'weights',
]
