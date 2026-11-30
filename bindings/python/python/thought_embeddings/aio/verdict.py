# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.
# Render again with `uv run python tools/aio-gen/aio_gen.py --write` in bindings/python.

"""Awaitable forms of `the.verdict`: each takes its sync call's arguments and gives its result.

A call awaited here holds no thread while it waits; cancelling the awaiting task stops that call only.

Example:
    >>> import inspect
    >>> import the
    >>> inspect.iscoroutinefunction(the.aio.verdict.floors)
    True
"""

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Literal, SupportsFloat, SupportsIndex

from .._native import Cancel
from .._native import verdict as _native
from ..runs import Summary as Summary2
from ..store import Store
from ..verdict import Embeddings, FloorSweep, Gallery, Loso, Readings, Scorecard
from ..view import Frame, Masks, Splits, View
from ._task import started

if TYPE_CHECKING:
    import numpy.typing


async def floors(  # noqa: PLR0913
    embeddings: Embeddings,
    *,
    gallery: Gallery = 'cross-reader',
    tol: SupportsIndex | None = None,
    holdout: str | None = None,
    queries: numpy.typing.ArrayLike | None = None,
    floors: Sequence[str] | None = None,
    seed: SupportsIndex = 0,
    resamples: SupportsIndex = 2000,
    level: SupportsFloat | SupportsIndex = 0.95,
    dataset: str | None = None,
    store: Store | None = None,
    drop_non_finite: bool = False,
    cancel: Cancel | None = None,
) -> dict[str, Scorecard]:
    """Awaits `the.verdict.floors`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        embeddings (Embeddings): The readings (and piece counts) to build the floors from; the vectors are read only to
            drop non-finite ones.
        gallery (Gallery): As `score`.
        tol (SupportsIndex | None): As `score`.
        holdout (str | None): As `score`.
        queries (numpy.typing.ArrayLike | None): As `score`.
        floors (Sequence[str] | None): As `score`.
        seed (SupportsIndex): As `score`.
        resamples (SupportsIndex): As `score`.
        level (SupportsFloat | SupportsIndex): As `score`.
        dataset (str | None): As `score`.
        store (Store | None): As `score`.
        drop_non_finite (bool): Build the gallery without the non-finite vectors, as a `score` with the same flag does,
            so the floors stay on the model's basis.
        cancel (Cancel | None): As `score`.

    Returns:
        dict[str, Scorecard]: Each floor's scorecard, by the floor's name (`'length:0'`, `'signature:total'`, ...).

    Raises:
        ValueError: As `score`.
        VerdictError: Nothing to score, or a floor cannot run on this gallery.
        KeyboardInterrupt: Ctrl-C stopped the scoring.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.verdict.floors)
        True
    """
    return await started(
        _native.start_floors,
        embeddings,
        gallery=gallery,
        tol=tol,
        holdout=holdout,
        queries=queries,
        floors=floors,
        seed=seed,
        resamples=resamples,
        level=level,
        dataset=dataset,
        store=store,
        drop_non_finite=drop_non_finite,
        cancel=cancel,
    )


async def floors_over(  # noqa: PLR0913
    view: View,
    frame: Frame,
    masks: Masks,
    splits: Splits,
    *,
    store: Store,
    gallery: Gallery = 'cross-reader',
    tol: SupportsIndex | None = None,
    folds: Iterable[int] | Literal['all'] | None = None,
    floors: Sequence[str] | None = None,
    seed: SupportsIndex = 0,
    resamples: SupportsIndex = 2000,
    level: SupportsFloat | SupportsIndex = 0.95,
    cancel: Cancel | None = None,
) -> FloorSweep:
    """Awaits `the.verdict.floors_over`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        view (View): The view the frame was made from.
        frame (Frame): The frame before any fold.
        masks (Masks): The masks a fold is made with, of the split's unit kind.
        splits (Splits): The leave-one-subject-out split whose rows are the folds.
        store (Store): The store that keeps each floor's ranking and the readings behind it.
        gallery (Gallery): What each query is ranked against, as `score` takes it; `'cross-reader'` by default.
        tol (SupportsIndex | None): The band's half-width in words; required by the banded galleries, refused by the
            others.
        folds (Iterable[int] | Literal['all'] | None): The folds to take, as rows of the split, in order; `'all'`, or
            None, is every fold.
        floors (Sequence[str] | None): The floors, as `'length:TOL'`, `'position'`, or `'signature:total'`,
            `'signature:multiset'`, `'signature:profile'`; the defaults for the gallery (length at 0, 1 and 2, position
            on a reader gallery, the signatures when the pieces are known) when None.
        seed (SupportsIndex): The bootstrap's seed.
        resamples (SupportsIndex): The bootstrap's resamples.
        level (SupportsFloat | SupportsIndex): The intervals' coverage.
        cancel (Cancel | None): Stops the call when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        FloorSweep: Every fold's floors, and each floor's spread over the folds when more than one ran.

    Raises:
        ValueError: An unknown gallery, floor or fold list, or a tolerance that does not fit the gallery.
        VerdictError: A fold cannot be made or its readings read, no query could be scored, or a floor cannot run on
            this gallery.
        ViewError: A fold does not exist.
        StoreError: The store failed, or the call was stopped.
        KeyboardInterrupt: Ctrl-C stopped the sweep.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.verdict.floors_over)
        True
    """
    return await started(
        _native.start_floors_over,
        view,
        frame,
        masks,
        splits,
        store=store,
        gallery=gallery,
        tol=tol,
        folds=folds,
        floors=floors,
        seed=seed,
        resamples=resamples,
        level=level,
        cancel=cancel,
    )


async def loso(  # noqa: PLR0913
    embeddings: Embeddings,
    *,
    trained_on: Sequence[str] | Literal['undeclared', 'all-but-holdout'],
    gallery: Gallery = 'cross-reader',
    tol: SupportsIndex | None = None,
    subjects: Sequence[str] | None = None,
    floors: Sequence[str] | None = None,
    seed: SupportsIndex = 0,
    resamples: SupportsIndex = 2000,
    level: SupportsFloat | SupportsIndex = 0.95,
    dataset: str | None = None,
    store: Store | None = None,
    drop_non_finite: bool = False,
    cancel: Cancel | None = None,
) -> Loso:
    """Awaits `the.verdict.loso`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        embeddings (Embeddings): The vectors and readings to score.
        trained_on (Sequence[str] | Literal['undeclared', 'all-but-holdout']): As `score`; `'all-but-holdout'` leaves
            out each fold's own subject, which suits one archive made by a checkpoint per fold only when the archive
            holds that fold's checkpoint.
        gallery (Gallery): As `score`.
        tol (SupportsIndex | None): As `score`.
        subjects (Sequence[str] | None): The subjects to hold out, each once, in order; every subject of the readings
            when None.
        floors (Sequence[str] | None): As `score`.
        seed (SupportsIndex): As `score`.
        resamples (SupportsIndex): As `score`.
        level (SupportsFloat | SupportsIndex): As `score`.
        dataset (str | None): As `score`.
        store (Store | None): As `score`.
        drop_non_finite (bool): As `score`.
        cancel (Cancel | None): As `score`.

    Returns:
        Loso: The folds' scorecards by subject, and their summary.

    Raises:
        ValueError: As `score`, or a repeated subject.
        KeyError: A subject the readings do not hold.
        VerdictError: As `score`, or the folds were not scored on one basis.
        KeyboardInterrupt: Ctrl-C stopped the sweep.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.verdict.loso)
        True
    """
    return await started(
        _native.start_loso,
        embeddings,
        trained_on=trained_on,
        gallery=gallery,
        tol=tol,
        subjects=subjects,
        floors=floors,
        seed=seed,
        resamples=resamples,
        level=level,
        dataset=dataset,
        store=store,
        drop_non_finite=drop_non_finite,
        cancel=cancel,
    )


async def plan_summaries(
    store: Store, plan: str, *, labels: Iterable[str], cancel: Cancel | None = None
) -> dict[str, Summary2]:
    """Awaits `the.verdict.plan_summaries`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store.
        plan (str): The plan: its pin's name (with or without `plan.`), its key, or a unique prefix of its key.
        labels (Iterable[str]): The galleries, by the label their cards carry; a label that repeats is summarised once.
        cancel (Cancel | None): Stops the call when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        dict[str, Summary2]: Each label, in the order given, and its `runs.Summary`.

    Raises:
        RunsError: The plan is unknown or ambiguous.
        VerdictError: The cards cannot be summarised.
        StoreError: The store failed, or the call was stopped.
        KeyboardInterrupt: The work was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.verdict.plan_summaries)
        True
    """
    return await started(_native.start_plan_summaries, store, plan, labels=labels, cancel=cancel)


async def readings(view: View, frame: Frame, *, cancel: Cancel | None = None) -> Readings:
    """Awaits `the.verdict.Readings.from_frame`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        view (View): The view the frame was made from.
        frame (Frame): The frame, usually inside one fold.
        cancel (Cancel | None): Stops the build when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Readings: The readings, each with its epoch row and fold role.

    Raises:
        VerdictError: The frame was made from another dataset.
        ViewError: A recording's epochs cannot be read.
        KeyboardInterrupt: Ctrl-C stopped the build.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.verdict.readings)
        True
    """
    return await started(Readings.start_from_frame, view, frame, cancel=cancel)


async def score(  # noqa: PLR0913
    embeddings: Embeddings,
    *,
    trained_on: Sequence[str] | Literal['undeclared', 'all-but-holdout'],
    gallery: Gallery = 'cross-reader',
    tol: SupportsIndex | None = None,
    holdout: str | None = None,
    queries: numpy.typing.ArrayLike | None = None,
    floors: Sequence[str] | None = None,
    seed: SupportsIndex = 0,
    resamples: SupportsIndex = 2000,
    level: SupportsFloat | SupportsIndex = 0.95,
    dataset: str | None = None,
    store: Store | None = None,
    drop_non_finite: bool = False,
    cancel: Cancel | None = None,
) -> Scorecard:
    """Awaits `the.verdict.score`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        embeddings (Embeddings): The vectors and readings to score.
        trained_on (Sequence[str] | Literal['undeclared', 'all-but-holdout']): The subjects the model that made the
            vectors was trained on, as a list of names; `'undeclared'` when that is not known (the basis then says so);
            or `'all-but-holdout'` for a checkpoint that held out `holdout`. A scored query of a trained subject raises
            `VerdictError`.
        gallery (Gallery): What each query is ranked against: other readers of the same stimulus (`'cross-reader'`), the
            same within a word-count band (`'cross-reader-band'`), the texts (`'text'`), or the texts in a band
            (`'text-band'`); `'cross-reader'` by default.
        tol (SupportsIndex | None): The band's half-width in words; required by the banded galleries, refused by the
            others.
        holdout (str | None): Score only this subject's readings as queries (they are never their own candidates).
        queries (numpy.typing.ArrayLike | None): Score these reading positions as queries instead, each once; not with
            `holdout`. Every reading when neither.
        floors (Sequence[str] | None): The floors, as `'length:TOL'`, `'position'`, or `'signature:total'`,
            `'signature:multiset'`, `'signature:profile'`; when None, length 0, 1 and 2 (those narrower than a banded
            gallery's bin), position on a reader gallery, plus each signature when the archive has piece counts.
        seed (SupportsIndex): The bootstrap's seed; the same seed gives the same intervals on any number of threads.
        resamples (SupportsIndex): The bootstrap's resamples.
        level (SupportsFloat | SupportsIndex): The intervals' coverage.
        dataset (str | None): What the basis calls the dataset; the embeddings' name when None.
        store (Store | None): A store that keeps the scorecard and each floor's ranking, so the same scoring again finds
            them.
        drop_non_finite (bool): Drop queries and candidates whose vector is not finite, and count them in the basis,
            instead of refusing them.
        cancel (Cancel | None): Stops the scoring when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Scorecard: The scorecard: top-1, top-5, top-10, MRR and rank percentile, each with its floors.

    Raises:
        ValueError: An unknown gallery or floor, a tolerance that does not fit, both `holdout` and `queries`, a
            repeated query, or a `trained_on` that is not a list, `'undeclared'` or `'all-but-holdout'`.
        KeyError: An unknown `holdout` subject, or a trained subject the readings lack.
        VerdictError: A trained subject is a scored query, a vector is not finite, no query could be scored, a floor
            cannot run on this gallery, or a text gallery has no texts.
        KeyboardInterrupt: Ctrl-C stopped the scoring.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.verdict.score)
        True
    """
    return await started(
        _native.start_score,
        embeddings,
        trained_on=trained_on,
        gallery=gallery,
        tol=tol,
        holdout=holdout,
        queries=queries,
        floors=floors,
        seed=seed,
        resamples=resamples,
        level=level,
        dataset=dataset,
        store=store,
        drop_non_finite=drop_non_finite,
        cancel=cancel,
    )


__all__ = ['floors', 'floors_over', 'loso', 'plan_summaries', 'readings', 'score']
