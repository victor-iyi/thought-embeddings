# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.
# Render again with `uv run python tools/aio-gen/aio_gen.py --write` in bindings/python.

"""Awaitable forms of `the.train`: each takes its sync call's arguments and gives its result.

A call awaited here holds no thread while it waits; cancelling the awaiting task stops that call only.

Example:
    >>> import inspect
    >>> import the
    >>> inspect.iscoroutinefunction(the.aio.train.plan)
    True
"""

from collections.abc import Sequence

from .._native import Cancel
from .._native import train as _native
from ..store import Store
from ..train import Plan
from ._task import started


async def plan(  # noqa: PLR0913
    store: Store,
    experiment: str,
    dataset: str,
    *,
    arms: Sequence[str] | None = None,
    folds: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    cancel: Cancel | None = None,
) -> Plan:
    """Awaits `the.train.plan`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store the dataset lives in.
        experiment (str): The experiment, by its name in the catalogue.
        dataset (str): The dataset, by id.
        arms (Sequence[str] | None): The arms, by name; every arm when None.
        folds (Sequence[str] | None): The folds, by held-out subject; every fold of the protocol on the dataset when
            None.
        seeds (Sequence[int] | None): The seeds, among the experiment's; all of them when None.
        cancel (Cancel | None): Stops the planning when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Plan: The plan.

    Raises:
        TrainError: The catalogue has no such experiment, arm, fold or seed, or the dataset lacks what it needs.
        ModelError: The registry does not read, or lacks the recipe's text model.
        ComputeError: The CPU device cannot be opened.
        StoreError: The store failed.
        KeyboardInterrupt: The planning was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.train.plan)
        True
    """
    return await started(
        _native.start_plan, store, experiment, dataset, arms=arms, folds=folds, seeds=seeds, cancel=cancel
    )


__all__ = ['plan']
