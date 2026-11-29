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

from typing import Final, Literal, TypedDict

from .._native import verdict as _native

FitKind = _native.FitKind
Gallery = _native.Gallery
ModelFitKind = _native.ModelFitKind
Positives = _native.Positives

type MetricName = Literal['top-1', 'top-5', 'top-10', 'mrr', 'rank_percentile']
"""A metric of a scorecard, as `Scorecard.__getitem__` takes it."""

# The records below are what each class's `to_dict` returns: the dict its Rust record serialises to, keys sorted. A
# number that is not finite (an interval with nothing to resample, say) is None, so those fields read `float | None`.


class IntervalRecord(TypedDict):
    """A confidence interval, as `Interval.to_dict` returns it.

    Attributes:
        low (float | None): The lower bound, or None when there was nothing to resample.
        high (float | None): The upper bound, or None when there was nothing to resample.
        level (float): The confidence level, 0.95 for a 95% interval.

    Example:
        >>> from thought_embeddings import verdict
        >>> record: IntervalRecord = verdict.bootstrap([0.0, 1.0, 1.0, 0.0, 1.0], seed=1).to_dict()
        >>> sorted(record), record['level']
        (['high', 'level', 'low'], 0.95)
    """

    low: float | None
    high: float | None
    level: float


class QueriesRecord(TypedDict):
    """How many queries a scoring was offered and what became of them, as `Queries.to_dict` returns it.

    Attributes:
        total (int): The queries offered.
        scored (int): The queries scored.
        excluded_no_positive (int): The queries left out for want of a positive in the gallery.
        unlabelled (int): The queries left out for want of a stimulus label.
        non_finite (int): The queries left out because their vector is not finite.

    Example:
        >>> record: QueriesRecord = {
        ...     'total': 3, 'scored': 3, 'excluded_no_positive': 0, 'unlabelled': 0, 'non_finite': 0
        ... }
        >>> record['scored'] == record['total']
        True
    """

    total: int
    scored: int
    excluded_no_positive: int
    unlabelled: int
    non_finite: int


class SummaryRecord(TypedDict):
    """The mean, median and range of a count, such as the candidates per query, as `Summary.to_dict` returns it.

    Attributes:
        mean (float | None): The mean, or None over no values.
        median (float | None): The median, or None over no values.
        min (float | None): The smallest, or None over no values.
        max (float | None): The largest, or None over no values.

    Example:
        >>> record: SummaryRecord = {'mean': 3.0, 'median': 3.0, 'min': 3.0, 'max': 3.0}
        >>> record['min'] == record['max']
        True
    """

    mean: float | None
    median: float | None
    min: float | None
    max: float | None


class UnbandedGalleryRecord(TypedDict):
    """A gallery without a length band, as a basis stores it.

    Attributes:
        kind (Literal['cross_reader', 'text']): Every other reader's readings, or one candidate per text.

    Example:
        >>> record: UnbandedGalleryRecord = {'kind': 'cross_reader'}
        >>> record['kind']
        'cross_reader'
    """

    kind: Literal['cross_reader', 'text']


class BandedGalleryRecord(TypedDict):
    """A gallery narrowed to candidates within a length band, as a basis stores it.

    Attributes:
        kind (Literal['cross_reader_length_band', 'text_length_band']): Which gallery is narrowed.
        tol (int): The band's half-width in words.

    Example:
        >>> record: BandedGalleryRecord = {'kind': 'text_length_band', 'tol': 1}
        >>> record['tol']
        1
    """

    kind: Literal['cross_reader_length_band', 'text_length_band']
    tol: int


type GallerySpecRecord = UnbandedGalleryRecord | BandedGalleryRecord
"""A gallery as a basis stores it: its `kind`, and its `tol` when it has a length band.

Example:
    >>> record: GallerySpecRecord = {'kind': 'text_length_band', 'tol': 1}
    >>> record.get('tol')
    1
"""


class NoFitRecord(TypedDict):
    """Nothing was fitted before the scoring.

    Attributes:
        kind (Literal['none']): The tag.

    Example:
        >>> record: NoFitRecord = {'kind': 'none'}
        >>> record['kind']
        'none'
    """

    kind: Literal['none']


class TrainSplitFitRecord(TypedDict):
    """A transform fitted on the training split before the scoring.

    Attributes:
        kind (Literal['train_split']): The tag.
        rows (int): The readings fitted on.

    Example:
        >>> record: TrainSplitFitRecord = {'kind': 'train_split', 'rows': 40}
        >>> record['rows']
        40
    """

    kind: Literal['train_split']
    rows: int


class EnrollmentFitRecord(TypedDict):
    """A transform fitted with enrollment readings of the held-out subject before the scoring.

    Attributes:
        kind (Literal['enrollment']): The tag.
        calibration (int): The calibration readings fitted on.

    Example:
        >>> record: EnrollmentFitRecord = {'kind': 'enrollment', 'calibration': 8}
        >>> record['calibration']
        8
    """

    kind: Literal['enrollment']
    calibration: int


type FitBasisRecord = NoFitRecord | TrainSplitFitRecord | EnrollmentFitRecord
"""What a basis says was fitted before a scoring: its `kind` (a `FitKind`) and how many rows it saw.

Example:
    >>> record: FitBasisRecord = {'kind': 'train_split', 'rows': 40}
    >>> record['kind']
    'train_split'
"""


class UndeclaredModelRecord(TypedDict):
    """The caller did not say which subjects the model was trained on.

    Attributes:
        kind (Literal['undeclared']): The tag.

    Example:
        >>> record: UndeclaredModelRecord = {'kind': 'undeclared'}
        >>> record['kind']
        'undeclared'
    """

    kind: Literal['undeclared']


class DeclaredModelRecord(TypedDict):
    """The subjects the caller declared the model was trained on.

    Attributes:
        kind (Literal['declared']): The tag.
        trained_on (list[str]): The training subjects.

    Example:
        >>> record: DeclaredModelRecord = {'kind': 'declared', 'trained_on': ['B']}
        >>> record['trained_on']
        ['B']
    """

    kind: Literal['declared']
    trained_on: list[str]


type ModelFitRecord = UndeclaredModelRecord | DeclaredModelRecord
"""What a basis says the model was trained on: its `kind` (a `ModelFitKind`) and, when declared, the subjects.

Example:
    >>> record: ModelFitRecord = {'kind': 'declared', 'trained_on': ['B']}
    >>> record['kind']
    'declared'
"""


class BasisRecord(TypedDict):
    """What a number was measured on, as `Basis.to_dict` returns it.

    Attributes:
        dataset (str): What the scoring called the dataset.
        gallery (GallerySpecRecord): The gallery each query was ranked against.
        gallery_key (str): The gallery's store key, as 64 hex digits.
        positives (Positives): Which candidates counted as correct.
        queries (QueriesRecord): The queries offered and scored.
        denominator (int): The queries every rate is out of.
        candidates (SummaryRecord): The candidates per query.
        fit (FitBasisRecord): What was fitted before the scoring.
        model (ModelFitRecord): What the model was declared to be trained on.
        non_finite_candidates (int): The candidates dropped because their vector is not finite.

    Example:
        >>> import numpy
        >>> from thought_embeddings import verdict
        >>> readings = verdict.Readings.from_names(subject=['A', 'A', 'B', 'B'], stimulus=[1, 2] * 2, length=[3, 4] * 2)
        >>> embeddings = verdict.Embeddings(numpy.eye(2, dtype=numpy.float32)[[0, 1, 0, 1]], readings, name='toy')
        >>> card = verdict.score(embeddings, trained_on='undeclared', holdout='A', resamples=50)
        >>> record: BasisRecord = card.top1.basis.to_dict()
        >>> record['gallery'], record['positives'], record['model']
        ({'kind': 'cross_reader'}, 'other_readers', {'kind': 'undeclared'})
    """

    dataset: str
    gallery: GallerySpecRecord
    gallery_key: str
    positives: Positives
    queries: QueriesRecord
    denominator: int
    candidates: SummaryRecord
    fit: FitBasisRecord
    model: ModelFitRecord
    non_finite_candidates: int


class LengthFloorRecord(TypedDict):
    """The length floor: 1 when a candidate's word count is within `tol` of the query's, else 0.

    Attributes:
        floor (Literal['length']): The tag.
        tol (int): The word-count tolerance.

    Example:
        >>> record: LengthFloorRecord = {'floor': 'length', 'tol': 0}
        >>> record['tol']
        0
    """

    floor: Literal['length']
    tol: int


class SignatureFloorRecord(TypedDict):
    """The piece-signature floor: 1 when a candidate's stimulus has the query's sub-word piece signature, else 0.

    Attributes:
        floor (Literal['signature']): The tag.
        kind (Literal['total', 'multiset', 'profile']): Which signature: the total, the counts unordered, or in order.

    Example:
        >>> record: SignatureFloorRecord = {'floor': 'signature', 'kind': 'total'}
        >>> record['kind']
        'total'
    """

    floor: Literal['signature']
    kind: Literal['total', 'multiset', 'profile']


class FeaturesFloorRecord(TypedDict):
    """The cosine on a brain-free per-reading feature set, standardised on the train split.

    Attributes:
        floor (Literal['features']): The tag.
        name (str): The feature set's name.

    Example:
        >>> record: FeaturesFloorRecord = {'floor': 'features', 'name': 'gaze'}
        >>> record['name']
        'gaze'
    """

    floor: Literal['features']
    name: str


class FeaturesToTextFloorRecord(TypedDict):
    """A ridge map from a brain-free feature set to the text vectors, ranked against a text gallery.

    Attributes:
        floor (Literal['features_to_text']): The tag.
        name (str): The feature set's name.
        ridge (int): The ridge, in thousandths.

    Example:
        >>> record: FeaturesToTextFloorRecord = {'floor': 'features_to_text', 'name': 'gaze', 'ridge': 1000}
        >>> record['ridge'] / 1000
        1.0
    """

    floor: Literal['features_to_text']
    name: str
    ridge: int


type FloorSpecRecord = LengthFloorRecord | SignatureFloorRecord | FeaturesFloorRecord | FeaturesToTextFloorRecord
"""A brain-free floor as a record stores it: its `floor` tag and that floor's parameters.

Example:
    >>> record: FloorSpecRecord = {'floor': 'length', 'tol': 0}
    >>> record['floor']
    'length'
"""


class FloorOutcomeRecord(TypedDict):
    """A floor scored on the same basis as a metric, as `FloorOutcome.to_dict` returns it.

    Attributes:
        floor (FloorSpecRecord): The floor.
        value (float | None): The floor's value of the metric.
        difference (IntervalRecord): The paired bootstrap interval of the metric minus the floor.
        cleared (bool): Whether the metric clears the floor: the interval lies above zero.
        fit (FitBasisRecord): What the floor fitted before it ranked.

    Example:
        >>> import numpy
        >>> from thought_embeddings import verdict
        >>> readings = verdict.Readings.from_names(subject=['A', 'A', 'B', 'B'], stimulus=[1, 2] * 2, length=[3, 4] * 2)
        >>> embeddings = verdict.Embeddings(numpy.eye(2, dtype=numpy.float32)[[0, 1, 0, 1]], readings, name='toy')
        >>> card = verdict.score(embeddings, trained_on='undeclared', holdout='A', floors=['length:0'], resamples=50)
        >>> record: FloorOutcomeRecord = card.top1.floors[0].to_dict()
        >>> record['floor'], record['cleared']
        ({'floor': 'length', 'tol': 0}, False)
    """

    floor: FloorSpecRecord
    value: float | None
    difference: IntervalRecord
    cleared: bool
    fit: FitBasisRecord


class TopMetricRecord(TypedDict):
    """The top-K metric's name: the probability that the first positive is within the top `k`.

    Attributes:
        metric (Literal['top']): The tag.
        k (int): The rank cut-off.

    Example:
        >>> record: TopMetricRecord = {'metric': 'top', 'k': 1}
        >>> f"{record['metric']}-{record['k']}"
        'top-1'
    """

    metric: Literal['top']
    k: int


class RankMetricRecord(TypedDict):
    """The name of a metric of the first positive's rank: its reciprocal (`mrr`) or its percentile.

    Attributes:
        metric (Literal['mrr', 'rank_percentile']): Which metric.

    Example:
        >>> record: RankMetricRecord = {'metric': 'mrr'}
        >>> record['metric']
        'mrr'
    """

    metric: Literal['mrr', 'rank_percentile']


type MetricNameRecord = TopMetricRecord | RankMetricRecord
"""A metric's name as a record stores it: `{'metric': 'top', 'k': K}`, `{'metric': 'mrr'}` or the rank percentile.

Example:
    >>> record: MetricNameRecord = {'metric': 'top', 'k': 5}
    >>> record['metric']
    'top'
"""


class MetricRecord(TypedDict):
    """A metric with its interval, chance level, binomial tail, basis and floors, as `Metric.to_dict` returns it.

    Attributes:
        name (MetricNameRecord): Which metric.
        value (float | None): Its value.
        ci (IntervalRecord): Its bootstrap interval.
        chance (float | None): Its value under a random ranking.
        p (float | None): The binomial tail of the hits against chance, for the top-K metrics; else None.
        basis (BasisRecord): What it was measured on.
        floors (list[FloorOutcomeRecord]): Every brain-free floor on the same basis.

    Example:
        >>> import numpy
        >>> from thought_embeddings import verdict
        >>> readings = verdict.Readings.from_names(subject=['A', 'A', 'B', 'B'], stimulus=[1, 2] * 2, length=[3, 4] * 2)
        >>> embeddings = verdict.Embeddings(numpy.eye(2, dtype=numpy.float32)[[0, 1, 0, 1]], readings, name='toy')
        >>> card = verdict.score(embeddings, trained_on='undeclared', holdout='A', resamples=50)
        >>> record: MetricRecord = card.top1.to_dict()
        >>> record['name'], record['value'], record['chance']
        ({'k': 1, 'metric': 'top'}, 1.0, 0.5)
    """

    name: MetricNameRecord
    value: float | None
    ci: IntervalRecord
    chance: float | None
    p: float | None
    basis: BasisRecord
    floors: list[FloorOutcomeRecord]


class PerQueryRecord(TypedDict):
    """The per-query values behind a scorecard's metrics, one entry per scored query.

    Attributes:
        rows (list[int]): Each query's reading row.
        rank_percentile (list[float | None]): Each query's rank percentile of its first positive.
        reciprocal (list[float | None]): Each query's reciprocal rank of its first positive.
        ks (list[int]): The top-K cut-offs `hit_at` is listed for.
        hit_at (list[list[float | None]]): For each cut-off of `ks`, each query's chance of a hit within it.

    Example:
        >>> record: PerQueryRecord = {
        ...     'rows': [0], 'rank_percentile': [1.0], 'reciprocal': [1.0], 'ks': [1], 'hit_at': [[1.0]]
        ... }
        >>> len(record['hit_at']) == len(record['ks'])
        True
    """

    rows: list[int]
    rank_percentile: list[float | None]
    reciprocal: list[float | None]
    ks: list[int]
    hit_at: list[list[float | None]]


class ScorecardRecord(TypedDict):
    """One scoring's metrics with their floors, and the per-query values, as `Scorecard.to_dict` returns it.

    Attributes:
        metrics (list[MetricRecord]): Top-1, top-5, top-10, MRR and rank percentile, in that order.
        per_query (PerQueryRecord): The values behind them.

    Example:
        >>> import numpy
        >>> from thought_embeddings import verdict
        >>> readings = verdict.Readings.from_names(subject=['A', 'A', 'B', 'B'], stimulus=[1, 2] * 2, length=[3, 4] * 2)
        >>> embeddings = verdict.Embeddings(numpy.eye(2, dtype=numpy.float32)[[0, 1, 0, 1]], readings, name='toy')
        >>> card = verdict.score(embeddings, trained_on='undeclared', holdout='A', resamples=50)
        >>> record: ScorecardRecord = card.to_dict()
        >>> len(record['metrics']), record['per_query']['rows']
        (5, [0, 1])
    """

    metrics: list[MetricRecord]
    per_query: PerQueryRecord


class SpreadRecord(TypedDict):
    """One metric's mean, deviation, range and chance level over a sweep's folds, as `Spread.to_dict` returns it.

    Attributes:
        name (MetricNameRecord): Which metric.
        folds (int): The folds it is summarised over.
        mean (float | None): Its mean over the folds.
        sd (float | None): Its standard deviation over the folds.
        min (float | None): Its smallest fold value.
        max (float | None): Its largest fold value.
        chance (float | None): Its mean chance level over the folds.

    Example:
        >>> import numpy
        >>> from thought_embeddings import verdict
        >>> readings = verdict.Readings.from_names(subject=['A', 'A', 'B', 'B'], stimulus=[1, 2] * 2, length=[3, 4] * 2)
        >>> embeddings = verdict.Embeddings(numpy.eye(2, dtype=numpy.float32)[[0, 1, 0, 1]], readings, name='toy')
        >>> sweep = verdict.loso(embeddings, trained_on='all-but-holdout', resamples=50)
        >>> record: SpreadRecord = sweep.summary.spreads[0].to_dict()
        >>> record['name'], record['folds'], record['mean']
        ({'k': 1, 'metric': 'top'}, 2, 1.0)
    """

    name: MetricNameRecord
    folds: int
    mean: float | None
    sd: float | None
    min: float | None
    max: float | None
    chance: float | None


class FoldBasisRecord(TypedDict):
    """What one fold of a sweep was scored on, beyond what every fold shares.

    Attributes:
        gallery_key (str): The fold's gallery's store key, as 64 hex digits.
        queries (QueriesRecord): The fold's queries.
        fit (FitBasisRecord): What the fold fitted before it scored.
        model (ModelFitRecord): What the fold's model was declared to be trained on.

    Example:
        >>> record: FoldBasisRecord = {
        ...     'gallery_key': '0' * 64,
        ...     'queries': {'total': 2, 'scored': 2, 'excluded_no_positive': 0, 'unlabelled': 0, 'non_finite': 0},
        ...     'fit': {'kind': 'none'},
        ...     'model': {'kind': 'declared', 'trained_on': ['B']},
        ... }
        >>> record['queries']['scored']
        2
    """

    gallery_key: str
    queries: QueriesRecord
    fit: FitBasisRecord
    model: ModelFitRecord


class LosoSummaryRecord(TypedDict):
    """A sweep's metrics summarised over the folds, as `LosoSummary.to_dict` returns it.

    Attributes:
        folds (int): The folds summarised.
        dataset (str): What the scoring called the dataset.
        gallery (GallerySpecRecord): The gallery every fold ranked against.
        positives (Positives): Which candidates counted as correct.
        per_fold (list[FoldBasisRecord]): Each fold's own basis, in fold order.
        denominator (int): The queries scored over every fold.
        spreads (list[SpreadRecord]): Each metric's spread over the folds.
        top1_significant (int): The folds whose top-1 binomial tail is significant.
        top1_above_chance (int): The folds whose top-1 is above chance.

    Example:
        >>> import numpy
        >>> from thought_embeddings import verdict
        >>> readings = verdict.Readings.from_names(subject=['A', 'A', 'B', 'B'], stimulus=[1, 2] * 2, length=[3, 4] * 2)
        >>> embeddings = verdict.Embeddings(numpy.eye(2, dtype=numpy.float32)[[0, 1, 0, 1]], readings, name='toy')
        >>> sweep = verdict.loso(embeddings, trained_on='all-but-holdout', resamples=50)
        >>> record: LosoSummaryRecord = sweep.summary.to_dict()
        >>> record['folds'], len(record['per_fold']), record['denominator']
        (2, 2, 4)
    """

    folds: int
    dataset: str
    gallery: GallerySpecRecord
    positives: Positives
    per_fold: list[FoldBasisRecord]
    denominator: int
    spreads: list[SpreadRecord]
    top1_significant: int
    top1_above_chance: int


class LosoFoldRecord(TypedDict):
    """One fold of a sweep: its held-out subject and its scorecard.

    Attributes:
        subject (str): The held-out subject.
        scorecard (ScorecardRecord): The fold's scorecard.

    Example:
        >>> record: LosoFoldRecord = {'subject': 'A', 'scorecard': {'metrics': [], 'per_query': {
        ...     'rows': [], 'rank_percentile': [], 'reciprocal': [], 'ks': [], 'hit_at': []}}}
        >>> record['subject']
        'A'
    """

    subject: str
    scorecard: ScorecardRecord


class LosoRecord(TypedDict):
    """A leave-one-subject-out sweep, as `Loso.to_dict` returns it.

    Attributes:
        folds (list[LosoFoldRecord]): Each fold's subject and scorecard, in subject order.
        summary (LosoSummaryRecord): The folds summarised.

    Example:
        >>> import numpy
        >>> from thought_embeddings import verdict
        >>> readings = verdict.Readings.from_names(subject=['A', 'A', 'B', 'B'], stimulus=[1, 2] * 2, length=[3, 4] * 2)
        >>> embeddings = verdict.Embeddings(numpy.eye(2, dtype=numpy.float32)[[0, 1, 0, 1]], readings, name='toy')
        >>> record: LosoRecord = verdict.loso(embeddings, trained_on='all-but-holdout', resamples=50).to_dict()
        >>> [fold['subject'] for fold in record['folds']], record['summary']['folds']
        (['A', 'B'], 2)
    """

    folds: list[LosoFoldRecord]
    summary: LosoSummaryRecord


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

GALLERIES: Final = tuple(_native.GALLERIES)
"""The galleries `score` takes."""

METRICS: Final = tuple(_native.METRICS)
"""The metrics a scorecard holds, in order."""

__all__ = [
    'GALLERIES',
    'METRICS',
    'BandedGalleryRecord',
    'Basis',
    'BasisRecord',
    'DeclaredModelRecord',
    'Embeddings',
    'EnrollmentFitRecord',
    'FeaturesFloorRecord',
    'FeaturesToTextFloorRecord',
    'FitBasisRecord',
    'FitKind',
    'FloorOutcome',
    'FloorOutcomeRecord',
    'FloorSpecRecord',
    'FloorSweep',
    'FoldBasisRecord',
    'FoldFloors',
    'Gallery',
    'GallerySpecRecord',
    'Interval',
    'IntervalRecord',
    'LengthFloorRecord',
    'Loso',
    'LosoFoldRecord',
    'LosoRecord',
    'LosoSummary',
    'LosoSummaryRecord',
    'Metric',
    'MetricName',
    'MetricNameRecord',
    'MetricRecord',
    'ModelFitKind',
    'ModelFitRecord',
    'NoFitRecord',
    'PerQueryRecord',
    'Positives',
    'Queries',
    'QueriesRecord',
    'RankMetricRecord',
    'Readings',
    'Scorecard',
    'ScorecardRecord',
    'SignatureFloorRecord',
    'Spread',
    'SpreadRecord',
    'Summary',
    'SummaryRecord',
    'TopMetricRecord',
    'TrainSplitFitRecord',
    'UnbandedGalleryRecord',
    'UndeclaredModelRecord',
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
