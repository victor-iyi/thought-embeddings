# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.
# Render again with `uv run python tools/aio-gen/aio_gen.py --write` in bindings/python.

"""Awaitable forms of `the.view`: each takes its sync call's arguments and gives its result.

A call awaited here holds no thread while it waits; cancelling the awaiting task stops that call only.

Example:
    >>> import inspect
    >>> import the
    >>> inspect.iscoroutinefunction(the.aio.view.band_power)
    True
"""

from collections.abc import Iterable
from typing import Literal, SupportsFloat, SupportsIndex

from .._native import Cancel
from ..ir import EventKind
from ..view import (
    BandPower,
    Containment,
    Epochs,
    Fitted,
    FoldFrame,
    Frame,
    Masks,
    Measure,
    Nan,
    Per,
    Policy,
    Prepared,
    Protocol,
    Role,
    Splits,
    Transform,
    View,
)
from ._task import started


async def band_power(
    frame: Frame,
    /,
    bands: list[tuple[str, float, float]] | None = None,
    measure: Measure = 'amplitude',
    transition: SupportsFloat | SupportsIndex = 1.0,
    *,
    cancel: Cancel | None = None,
) -> BandPower:
    """Awaits `the.view.Frame.band_power`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        frame (Frame): The `Frame` whose `band_power` this awaits.
        bands (list[tuple[str, float, float]] | None): `(name, low_hz, high_hz)` per band; the classic delta, theta,
            alpha, beta and gamma when None.
        measure (Measure): Average the envelope (`amplitude`, the default) or its square (`power`).
        transition (SupportsFloat | SupportsIndex): How far outside each edge the gain falls to zero, in Hz;
            positive.
        cancel (Cancel | None): Stops the build when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        BandPower: The band power.

    Raises:
        ValueError: No band, or a measure that is not `amplitude` or `power`.
        ViewError: A band is not inside 0 to half the frame's rate, or the transition is not finite and positive.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.view.band_power)
        True
    """
    return await started(frame.start_band_power, bands, measure, transition, cancel=cancel)


async def epochs(  # noqa: PLR0913
    view: View,
    /,
    anchor: EventKind,
    stream: str,
    *,
    window: tuple[SupportsIndex, SupportsIndex] | None = None,
    policy: Policy = 'all',
    containment: Containment = 'exclude',
    cancel: Cancel | None = None,
) -> Epochs:
    """Awaits `the.view.View.epochs`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        view (View): The `View` whose `epochs` this awaits.
        anchor (EventKind): The event kind each epoch is anchored on.
        stream (str): The stream's name (see `stream`).
        window (tuple[SupportsIndex, SupportsIndex] | None): `(start_ns, end_ns)` around each anchor's onset; the
            anchor's own extent when None.
        policy (Policy): Which of the anchors sharing a parent make epochs: all (the default), the first, the
            largest, or all concatenated.
        containment (Containment): Whether anchors with an extent outside their ancestors' are excluded (the
            default) or kept (and flagged).
        cancel (Cancel | None): Stops the build when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Epochs: The epochs.

    Raises:
        ViewError: The dataset lacks the capability or some recordings lack the stream; nothing was computed.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.view.epochs)
        True
    """
    return await started(
        view.start_epochs, anchor, stream, window=window, policy=policy, containment=containment, cancel=cancel
    )


async def fit(  # noqa: PLR0913
    frame: Frame,
    /,
    transform: Transform,
    *,
    roles: Role | Iterable[Role] | None = None,
    per: Per | None = None,
    shrinkage: SupportsFloat | SupportsIndex = 0.0,
    cancel: Cancel | None = None,
) -> Fitted:
    """Awaits `the.view.Frame.fit`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        frame (Frame): The `Frame` whose `fit` this awaits.
        transform (Transform): `zscore` (per-channel mean and standard deviation) or `euclidean` (alignment by the
            inverse square root of the mean epoch covariance).
        roles (Role | Iterable[Role] | None): The roles whose epochs the fit sees; by default the training role for
            `zscore` and every role for `euclidean`. Outside a fold every epoch is seen.
        per (Per | None): Pool every subject, or fit each on its own; by default `pool` for `zscore`, `subject` for
            `euclidean`.
        shrinkage (SupportsFloat | SupportsIndex): For `euclidean`, how far the covariance is pulled toward its mean
            eigenvalue, 0 to 1.
        cancel (Cancel | None): Stops the fit when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Fitted: The fit, whose `basis` says what it saw.

    Raises:
        ViewError: No role, a shrinkage outside 0 to 1, or no epoch to see.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.view.fit)
        True
    """
    return await started(frame.start_fit, transform, roles=roles, per=per, shrinkage=shrinkage, cancel=cancel)


async def fold(
    frame: Frame, /, masks: Masks, splits: Splits, fold: SupportsIndex, *, cancel: Cancel | None = None
) -> Frame:
    """Awaits `the.view.Frame.fold`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        frame (Frame): The `Frame` whose `fold` this awaits.
        masks (Masks): Masks over the frame's epochs, of the split's unit kind.
        splits (Splits): The split.
        fold (SupportsIndex): The fold's index in `splits.folds`.
        cancel (Cancel | None): Stops the build when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Frame: The frame in the fold; its `id` changes, so fits do not carry over between folds.

    Raises:
        ViewError: The masks are over other epochs, of another unit kind than the split, or the fold does not exist.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.view.fold)
        True
    """
    return await started(frame.start_fold, masks, splits, fold, cancel=cancel)


async def folds(  # noqa: PLR0913
    frame: Frame,
    /,
    masks: Masks,
    splits: Splits,
    folds: Iterable[int] | Literal['all'] | None = None,
    *,
    transform: Transform | None = None,
    roles: Role | Iterable[Role] | None = None,
    per: Per | None = None,
    shrinkage: SupportsFloat | SupportsIndex = 0.0,
    cancel: Cancel | None = None,
) -> tuple[FoldFrame, ...]:
    """Awaits `the.view.Frame.folds`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        frame (Frame): The `Frame` whose `folds` this awaits.
        masks (Masks): Masks over the frame's epochs, of the split's unit kind.
        splits (Splits): The split.
        folds (Iterable[int] | Literal['all'] | None): The folds' indexes in `splits.folds`, in the order wanted;
            `'all'`, or None, is every fold, in order.
        transform (Transform | None): `zscore` or `euclidean` to fit in each fold's frame; no fit when None.
        roles (Role | Iterable[Role] | None): The roles whose epochs each fit sees, as `fit` takes them.
        per (Per | None): Pool every subject, or fit each on its own, as `fit` takes it.
        shrinkage (SupportsFloat | SupportsIndex): For `euclidean`, how far the covariance is pulled toward its mean
            eigenvalue, 0 to 1.
        cancel (Cancel | None): Stops the build when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        tuple[FoldFrame, ...]: One `FoldFrame` per fold, in the order given.

    Raises:
        ValueError: An unknown transform, role or fold list.
        ViewError: The masks are over other epochs or of another unit kind than the split, a fold does not exist, or
            a fit fails; the first failing fold is the one reported.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.view.folds)
        True
    """
    return await started(
        frame.start_folds,
        masks,
        splits,
        folds,
        transform=transform,
        roles=roles,
        per=per,
        shrinkage=shrinkage,
        cancel=cancel,
    )


async def frame(
    view: View,
    /,
    epochs: Epochs,
    *,
    reference: str = 'native',
    rate: SupportsFloat | SupportsIndex | None = None,
    cancel: Cancel | None = None,
) -> Frame:
    """Awaits `the.view.View.frame`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        view (View): The `View` whose `frame` this awaits.
        epochs (Epochs): Epochs of this view's dataset.
        reference (str): `'native'` (as released), `'average'` (the common average), or a kept channel's name.
        rate (SupportsFloat | SupportsIndex | None): The rate in Hz to resample every recording to (each once,
            stored); the recordings' own when None.
        cancel (Cancel | None): Stops the build when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Frame: The frame, outside any fold (see `Frame.fold`).

    Raises:
        ViewError: The kept channels differ between recordings, the reference is not a good kept channel, the
            rates differ and no rate is given, or the rate cannot be reached.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.view.frame)
        True
    """
    return await started(view.start_frame, epochs, reference=reference, rate=rate, cancel=cancel)


async def masks(view: View, /, epochs: Epochs, unit: EventKind, *, cancel: Cancel | None = None) -> Masks:
    """Awaits `the.view.View.masks`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        view (View): The `View` whose `masks` this awaits.
        epochs (Epochs): Epochs of this view's dataset.
        unit (EventKind): The unit event kind (words under fixation epochs, trials under trial epochs).
        cancel (Cancel | None): Stops the build when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Masks: The masks.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.view.masks)
        True
    """
    return await started(view.start_masks, epochs, unit, cancel=cancel)


async def nan(view: View, /, stream: str, *, cancel: Cancel | None = None) -> Nan:
    """Awaits `the.view.View.nan`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        view (View): The `View` whose `nan` this awaits.
        stream (str): The stream's name.
        cancel (Cancel | None): Stops the scan when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Nan: The NaN runs.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.view.nan)
        True
    """
    return await started(view.start_nan, stream, cancel=cancel)


async def prepare(  # noqa: PLR0913
    view: View,
    /,
    anchor: EventKind,
    stream: str,
    *,
    unit: EventKind,
    window: tuple[SupportsIndex, SupportsIndex] | None = None,
    policy: Policy = 'all',
    containment: Containment = 'exclude',
    protocol: Protocol = 'loso',
    seed: SupportsIndex = 0,
    percent: SupportsIndex = 20,
    groups: SupportsIndex = 2,
    reference: str = 'native',
    rate: SupportsFloat | SupportsIndex | None = None,
    fold: SupportsIndex | None = None,
    folds: Iterable[int] | Literal['all'] | None = None,
    transform: Transform | None = None,
    roles: Role | Iterable[Role] | None = None,
    per: Per | None = None,
    shrinkage: SupportsFloat | SupportsIndex = 0.0,
    cancel: Cancel | None = None,
) -> Prepared:
    """Awaits `the.view.View.prepare`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        view (View): The `View` whose `prepare` this awaits.
        anchor (EventKind): The event kind each epoch is anchored on.
        stream (str): The stream's name.
        unit (EventKind): The unit event kind of the masks and the split.
        window (tuple[SupportsIndex, SupportsIndex] | None): `(start_ns, end_ns)` around each anchor's onset; the
            anchor's own extent when None.
        policy (Policy): Which of the anchors sharing a parent make epochs; `'all'` by default.
        containment (Containment): Whether anchors with an extent outside their ancestors' are excluded or kept;
            `'exclude'` by default.
        protocol (Protocol): How the split holds subjects, stimuli or tasks out; `'loso'` by default.
        seed (SupportsIndex): The seed of every choice the protocol makes.
        percent (SupportsIndex): The share of stimuli held out or used to calibrate, 1 to 99.
        groups (SupportsIndex): How many disjoint held-out groups, for `hold_out_groups`; 2 by default.
        reference (str): `'native'`, `'average'`, or a kept channel's name.
        rate (SupportsFloat | SupportsIndex | None): The rate in Hz to resample every recording to, or the
            recordings' own.
        fold (SupportsIndex | None): The one fold to put the frame in.
        folds (Iterable[int] | Literal['all'] | None): The folds to prepare, or `'all'`.
        transform (Transform | None): `zscore` or `euclidean`, fitted in the frame or in each fold's frame.
        roles (Role | Iterable[Role] | None): The roles whose epochs each fit sees, as `Frame.fit` takes them.
        per (Per | None): Pool every subject, or fit each on its own.
        shrinkage (SupportsFloat | SupportsIndex): For `euclidean`, how far the covariance is pulled toward its mean
            eigenvalue, 0 to 1.
        cancel (Cancel | None): Stops the build when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Prepared: The prepared views.

    Raises:
        ValueError: `fold` and `folds` are both given, or an argument is unknown; nothing was computed.
        ViewError: A view cannot be built; the first failing view, in build order, is the one reported.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.view.prepare)
        True
    """
    return await started(
        view.start_prepare,
        anchor,
        stream,
        unit=unit,
        window=window,
        policy=policy,
        containment=containment,
        protocol=protocol,
        seed=seed,
        percent=percent,
        groups=groups,
        reference=reference,
        rate=rate,
        fold=fold,
        folds=folds,
        transform=transform,
        roles=roles,
        per=per,
        shrinkage=shrinkage,
        cancel=cancel,
    )


async def splits(  # noqa: PLR0913
    view: View,
    /,
    protocol: Protocol,
    unit: EventKind,
    *,
    seed: SupportsIndex = 0,
    percent: SupportsIndex = 20,
    groups: SupportsIndex = 2,
    cancel: Cancel | None = None,
) -> Splits:
    """Awaits `the.view.View.splits`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        view (View): The `View` whose `splits` this awaits.
        protocol (Protocol): Leave one subject out; the same on held-out stimuli; train on one task and test on
            another; calibrate on some of the held-out subject's stimuli and test on the rest; hold out disjoint
            groups of subjects, one model per group; or hold out stimuli every subject read, one model on every
            subject.
        unit (EventKind): The unit event kind a fold assigns roles to.
        seed (SupportsIndex): The seed of every choice the protocol makes.
        percent (SupportsIndex): The share of stimuli held out (`loso_stimulus`, `hold_out_stimuli`) or used to
            calibrate (`enrollment`), 1 to 99.
        groups (SupportsIndex): How many disjoint held-out groups (`hold_out_groups`), at least 2.
        cancel (Cancel | None): Stops the build when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Splits: The split.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.view.splits)
        True
    """
    return await started(view.start_splits, protocol, unit, seed=seed, percent=percent, groups=groups, cancel=cancel)


__all__ = ['band_power', 'epochs', 'fit', 'fold', 'folds', 'frame', 'masks', 'nan', 'prepare', 'splits']
