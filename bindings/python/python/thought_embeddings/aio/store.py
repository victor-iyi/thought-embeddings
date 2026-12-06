# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.
# Render again with `uv run python tools/aio-gen/aio_gen.py --write` in bindings/python.

"""Awaitable forms of `the.store`: each takes its sync call's arguments and gives its result.

A call awaited here holds no thread while it waits; cancelling the awaiting task stops that call only.

Example:
    >>> import inspect
    >>> import the
    >>> inspect.iscoroutinefunction(the.aio.store.put_many)
    True
"""

import collections.abc
from collections.abc import Iterable, Sequence

from .._native import Cancel
from ..store import Key, Outcome, Store, Verification
from ._task import started


async def put_many(
    store: Store,
    /,
    items: Iterable[tuple[str, str, collections.abc.Buffer] | tuple[str, str, collections.abc.Buffer, str]],
    *,
    cancel: Cancel | None = None,
) -> list[tuple[Key, Outcome]]:
    """Awaits `the.store.Store.put_many`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The `Store` whose `put_many` this awaits.
        items (Iterable[tuple[str, str, collections.abc.Buffer] | tuple[str, str, collections.abc.Buffer, str]]):
            `(kind, name, data)` or `(kind, name, data, params_json)` per file, `params_json` being `'{}'` when left
            out; `data` is any C-contiguous buffer.
        cancel (Cancel | None): Stops the call when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        list[tuple[Key, Outcome]]: One `(key, outcome)` per item, in order, as `put_bytes` returns them.

    Raises:
        StoreError: A name is refused, parameters are not JSON, writing fails, or the call was stopped.
        TypeError: An item is not of the forms above, or its data is not a C-contiguous buffer.
        KeyboardInterrupt: The call was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.store.put_many)
        True
    """
    return await started(store.start_put_many, items, cancel=cancel)


async def verify_many(
    store: Store, /, keys: Sequence[Key], force: bool = False, *, cancel: Cancel | None = None
) -> list[tuple[Key, Verification | None, str | None]]:
    """Awaits `the.store.Store.verify_many`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The `Store` whose `verify_many` this awaits.
        keys (Sequence[Key]): The artifacts' keys.
        force (bool): Hash every file even when its size and change time are unchanged since the last check.
        cancel (Cancel | None): Stops the check when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        list[tuple[Key, Verification | None, str | None]]: One `(key, how, error)` per key, in the order of `keys`.
        For an artifact that passed, `how` is `'hashed'` or `'stamped'` and `error` is `None`. For one that did not,
        `how` is `None` and `error` says why: the store does not hold it, or a file does not match (the artifact is
        then quarantined).

    Raises:
        StoreError: One of `keys` is not a key; nothing is verified then.
        KeyboardInterrupt: The check was interrupted and cancelled.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.store.verify_many)
        True
    """
    return await started(store.start_verify_many, keys, force, cancel=cancel)


__all__ = ['put_many', 'verify_many']
