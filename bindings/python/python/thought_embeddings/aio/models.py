# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.
# Render again with `uv run python tools/aio-gen/aio_gen.py --write` in bindings/python.

"""Awaitable forms of `the.models`: each takes its sync call's arguments and gives its result.

A call awaited here holds no thread while it waits; cancelling the awaiting task stops that call only.

Example:
    >>> import inspect
    >>> import the
    >>> inspect.iscoroutinefunction(the.aio.models.add)
    True
"""

from os import PathLike

from .._native import Cancel
from .._native import models as _native
from ..models import ModelState, Parity
from ..store import Store
from ._task import started


async def add(store: Store, name: str, source: str | PathLike[str], *, cancel: Cancel | None = None) -> ModelState:
    """Awaits `the.models.add`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store the files become artifacts of.
        name (str): The model's name.
        source (str | PathLike[str]): The folder that holds the files, at the paths the registry lists.
        cancel (Cancel | None): Stops the import when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        ModelState: The model's state after the import.

    Raises:
        ModelError: The model is unknown, a file is missing from the folder, or differs from the registry's.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.models.add)
        True
    """
    return ModelState._from(await started(_native.start_add, store, name, source, cancel=cancel))


async def fetch(
    store: Store, *names: str, token: str | None = None, cancel: Cancel | None = None
) -> tuple[ModelState, ...]:
    """Awaits `the.models.fetch`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store the files become artifacts of.
        *names (str): The models to fetch.
        token (str | None): A Hub access token for a gated model; `THE_HF_TOKEN` when None.
        cancel (Cancel | None): Stops the fetch when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        tuple[ModelState, ...]: One state per model, as `status` returns it, after the fetch.

    Raises:
        ModelError: A model is unknown, unpinned or of a licence that is not accepted, or a file differs from the
            registry's size or checksum.
        KeyboardInterrupt: The fetch was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.models.fetch)
        True
    """
    return tuple(
        ModelState._from(record)
        for record in await started(_native.start_fetch, store, *names, token=token, cancel=cancel)
    )


async def parity(store: Store, name: str, reference: str | PathLike[str], *, cancel: Cancel | None = None) -> Parity:
    """Awaits `the.models.parity`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store the model's files and the record live in.
        name (str): The model's name.
        reference (str | PathLike[str]): The reference file (`.npz`) made by the reference implementation.
        cancel (Cancel | None): Stops the gate when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Parity: The record.

    Raises:
        TextError: A file is not in the store, the reference is malformed or names another revision, or the entry is
            not a BERT-family encoder.
        KeyboardInterrupt: The gate was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.models.parity)
        True
    """
    return Parity._from(await started(_native.start_parity, store, name, reference, cancel=cancel))


async def pin(
    name: str, *, revision: str = 'main', token: str | None = None, write: bool = False, cancel: Cancel | None = None
) -> str:
    """Awaits `the.models.pin`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        name (str): The model's name.
        revision (str): The branch, tag or commit to pin; the entry records the commit it resolves to.
        token (str | None): A Hub access token for a gated model; `THE_HF_TOKEN` when None.
        write (bool): Replace the model's table in `models/registry.toml` with the result.
        cancel (Cancel | None): Stops the requests when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        str: The entry's `[[model]]` table as TOML text, with every size and SHA-256 filled in.

    Raises:
        ModelError: The model is unknown, the Hub's answer lacks what is needed, a header fails the shape check, or
            the registry cannot be rewritten.
        KeyboardInterrupt: The requests were interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.models.pin)
        True
    """
    return await started(_native.start_pin, name, revision=revision, token=token, write=write, cancel=cancel)


async def verify(store: Store, name: str, *, cancel: Cancel | None = None) -> ModelState:
    """Awaits `the.models.verify`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store the files are artifacts of.
        name (str): The model's name.
        cancel (Cancel | None): Stops the check when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        ModelState: The model's state after the check.

    Raises:
        ModelError: The model is unknown, or a stored file differs from the registry's size or checksum.
        KeyboardInterrupt: The check was interrupted.

    Example:
        >>> import asyncio
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> store = the.Store(demo.store)
        >>> with contextlib.chdir(demo.root):
        ...     asyncio.run(the.aio.models.verify(store, 'tiny-bert')).complete
        True
    """
    return ModelState._from(await started(_native.start_verify, store, name, cancel=cancel))


__all__ = ['add', 'fetch', 'parity', 'pin', 'verify']
