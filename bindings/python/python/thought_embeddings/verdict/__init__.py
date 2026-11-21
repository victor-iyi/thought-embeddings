"""Embeddings scored on a gallery, with every metric carrying its interval, chance level, basis and floors.

Everything is computed in Rust on all cores. A `Metric` is never a bare number: its `repr` and `str` print the value
with its bootstrap interval, chance level, binomial tail, the basis it was measured on (dataset, gallery, positives,
denominator, candidates, fit) and every brain-free floor, cleared or not. The classes mirror the Rust crate
`the-verdict`:

- `Readings`: who read what, as columns (from arrays, from names, or from a view's frame with `Readings.from_frame`).
- `Embeddings`: one vector per reading, from arrays or from a `savez` archive with `Embeddings.load`.
- `score`: the embeddings ranked on a gallery (`'cross-reader'`, `'cross-reader-band'`, `'text'`, `'text-band'`; the
  banded ones take a keyword-only `tol`), returning a `Scorecard` of `Metric`s, each with its floors. An archive
  cannot show which subjects its encoder saw, so `trained_on` is required: the subjects, `'all-but-holdout'`, or
  `'undeclared'` (the basis then prints it). A scored subject among the trained ones is refused.
- `loso`: one scorecard per held-out subject and their `LosoSummary`; `floors`: the floors alone; `floors_over`: the
  floors of a view's folds, fold by fold through a store, as a `FloorSweep`.
- `plan_summaries`: a plan's summary for several gallery labels, each cell's report read once.
- `bootstrap`, `paired_bootstrap`, `binomial_tail`: the statistics beneath, callable alone.

Arrays go in through the buffer protocol (one copy into the scorer's `f64` layout); every array that comes out is a
read-only NumPy view of Rust memory without a copy.

Example:
    >>> import numpy
    >>> from the import verdict
    >>> readings = verdict.Readings.from_names(
    ...     subject=['A', 'A', 'A', 'B', 'B', 'B'], stimulus=[1, 2, 3, 1, 2, 3], length=[3, 4, 5, 3, 4, 5]
    ... )
    >>> vectors = numpy.eye(3, dtype=numpy.float32)[[0, 1, 2, 0, 1, 2]]
    >>> embeddings = verdict.Embeddings(vectors, readings, name='toy')
    >>> card = verdict.score(embeddings, trained_on='undeclared', holdout='A', floors=['length:0'], resamples=200)
    >>> card.top1.value, round(card.top1.chance, 4)
    (1.0, 0.3333)
    >>> card.top1.basis.queries.scored
    3
    >>> [floor.cleared for floor in card.top1.floors]
    [False]
    >>> 'chance' in str(card.top1) and 'basis' in str(card.top1)
    True
"""

from typing import Final, Literal, cast

from .._native import verdict as _native

type Gallery = Literal['cross-reader', 'cross-reader-band', 'text', 'text-band']
"""What each query is ranked against, as `score` takes it."""

type MetricName = Literal['top-1', 'top-5', 'top-10', 'mrr', 'rank_percentile']
"""A metric of a scorecard, as `Scorecard.__getitem__` takes it."""

Readings = _native.Readings
"""Who read what: subject, task, stimulus id and word count of each reading."""

Embeddings = _native.Embeddings
"""One vector per reading, with the readings and what the floors and text galleries need."""

Scorecard = _native.Scorecard
"""The metrics of one scoring, each with its floors, and the per-query values behind them."""

Loso = _native.Loso
"""A leave-one-subject-out sweep: one scorecard per held-out subject, and their summary."""

FloorSweep = _native.FloorSweep
"""The floors of a view's folds from `floors_over`, and each floor's spread over the folds."""

FoldFloors = _native.FoldFloors
"""One fold's floors: each floor's scorecard and how its ranking was obtained."""

LosoSummary = _native.LosoSummary
"""A sweep's metrics summarised over the folds, and how many folds beat chance."""

Spread = _native.Spread
"""One metric's mean, deviation, range and chance level over the folds of a sweep."""

Metric = _native.Metric
"""A metric with its interval, chance level, binomial tail, basis and floors."""

Basis = _native.Basis
"""What a number was measured on: dataset, gallery, positives, denominator, candidates and fit."""

FloorOutcome = _native.FloorOutcome
"""A brain-free floor scored on the same basis as a metric, and whether the metric clears it."""

Interval = _native.Interval
"""A confidence interval with its level."""

Queries = _native.Queries
"""How many queries were offered, scored, excluded for lack of a positive, or unlabelled."""

Summary = _native.Summary
"""The mean, median and range of a count, such as the candidates per query."""

VerdictError = _native.VerdictError
"""Raised by a scoring: readings that do not fit, a gallery that cannot be built, nothing to score, a bad archive."""

score = _native.score
"""Scores embeddings on a gallery, with every floor beside every metric."""

loso = _native.loso
"""Scores each subject in turn as the held-out one and summarises the folds."""

floors = _native.floors
"""Scores the brain-free floors alone, on the gallery a scoring would use."""

floors_over = _native.floors_over
"""Scores the brain-free floors of a view's folds through a store, the next fold prepared while one ranks."""

plan_summaries = _native.plan_summaries
"""A plan's held-out summary for several gallery labels, reading each cell's report once."""

bootstrap = _native.bootstrap
"""The percentile bootstrap interval of the mean of some values."""

paired_bootstrap = _native.paired_bootstrap
"""The paired bootstrap interval of the mean of `score - floor`."""

binomial_tail = _native.binomial_tail
"""The exact probability of `hits` or more successes in `n` trials, summed in log space."""

chance_rank_percentile = _native.chance_rank_percentile
"""The expected rank percentile of a random ranking with `k` positives among `n` candidates."""

GALLERIES: Final = cast('tuple[Gallery, ...]', tuple(_native.GALLERIES))
"""The galleries `score` takes."""

METRICS: Final = cast('tuple[MetricName, ...]', tuple(_native.METRICS))
"""The metrics a scorecard holds, in order."""

__all__ = [
    'GALLERIES',
    'METRICS',
    'Basis',
    'Embeddings',
    'FloorOutcome',
    'FloorSweep',
    'FoldFloors',
    'Gallery',
    'Interval',
    'Loso',
    'LosoSummary',
    'Metric',
    'MetricName',
    'Queries',
    'Readings',
    'Scorecard',
    'Spread',
    'Summary',
    'VerdictError',
    'binomial_tail',
    'bootstrap',
    'chance_rank_percentile',
    'floors',
    'floors_over',
    'loso',
    'paired_bootstrap',
    'plan_summaries',
    'score',
]
