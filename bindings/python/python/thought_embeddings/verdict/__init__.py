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

from typing import Final, Literal, NotRequired, TypedDict

from .._native import verdict as _native

FitKind = _native.FitKind
Gallery = _native.Gallery
ModelFitKind = _native.ModelFitKind
PresentationOrder = _native.PresentationOrder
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
        outside_vocabulary (NotRequired[int]): The labelled queries of a vocabulary gallery whose word is not among
            its words, never scored; absent when none was.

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
    outside_vocabulary: NotRequired[int]


class ResampledUnitsRecord(TypedDict):
    """The clusters a bootstrap drew whole, as `ResampledRecord['units']` holds them.

    Attributes:
        clusters (int): The unit stimuli (sentences) a resample draws from.

    Example:
        >>> record: ResampledUnitsRecord = {'clusters': 40}
        >>> record['clusters']
        40
    """

    clusters: int


class ResampledRecord(TypedDict):
    """What every interval's bootstrap drew when it drew sentences whole, as `Basis.to_dict` returns it.

    Attributes:
        units (ResampledUnitsRecord): The clusters: the queries of one sentence drawn together.

    Example:
        >>> record: ResampledRecord = {'units': {'clusters': 40}}
        >>> record['units']['clusters']
        40
    """

    units: ResampledUnitsRecord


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
    """A gallery narrowed to the candidates in the query's length bin, as a basis stores it.

    Lengths are cut into fixed bins of `2 tol + 1` words (the exact length at `tol` 0), not a window centred on the
    query.

    Attributes:
        kind (Literal['cross_reader_length_band', 'text_length_band']): Which gallery is narrowed.
        tol (int): The bins' half-width: each bin holds `2 tol + 1` lengths.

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


class UnrecordedPresentationRecord(TypedDict):
    """The source records no presentation order for a reader gallery's queries.

    Attributes:
        order (Literal['unrecorded']): The tag.

    Example:
        >>> record: UnrecordedPresentationRecord = {'order': 'unrecorded'}
        >>> record['order']
        'unrecorded'
    """

    order: Literal['unrecorded']


class LockedPresentationRecord(TypedDict):
    """Every scored query meets a positive, and no other candidate, at its own presentation place.

    Presentation position alone then ranks a positive first, so the number cannot tell stimulus-locked from
    position-locked information.

    Attributes:
        order (Literal['stimulus_and_position_locked']): The tag.
        queries (int): The scored queries.

    Example:
        >>> record: LockedPresentationRecord = {'order': 'stimulus_and_position_locked', 'queries': 12}
        >>> record['queries']
        12
    """

    order: Literal['stimulus_and_position_locked']
    queries: int


class PartialPresentationRecord(TypedDict):
    """Some scored queries, perhaps none, meet a positive and no other candidate at their own presentation place.

    Attributes:
        order (Literal['partial']): The tag.
        locked (int): The position-locked queries.
        queries (int): The scored queries.

    Example:
        >>> record: PartialPresentationRecord = {'order': 'partial', 'locked': 3, 'queries': 12}
        >>> record['locked'] / record['queries']
        0.25
    """

    order: Literal['partial']
    locked: int
    queries: int


type PresentationRecord = UnrecordedPresentationRecord | LockedPresentationRecord | PartialPresentationRecord
"""What a reader gallery's presentation order lets its number mean: its `order` (a `PresentationOrder`) and counts.

Example:
    >>> record: PresentationRecord = {'order': 'stimulus_and_position_locked', 'queries': 12}
    >>> record['order']
    'stimulus_and_position_locked'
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
        presentation (NotRequired[PresentationRecord]): What the presentation order lets the number mean; absent on
            a text gallery.
        resampled (NotRequired[ResampledRecord]): The sentences every interval drew whole, under a split over
            stimuli; absent when queries were drawn one by one.

    Example:
        >>> import numpy
        >>> from thought_embeddings import verdict
        >>> readings = verdict.Readings.from_names(subject=['A', 'A', 'B', 'B'], stimulus=[1, 2] * 2, length=[3, 4] * 2)
        >>> embeddings = verdict.Embeddings(numpy.eye(2, dtype=numpy.float32)[[0, 1, 0, 1]], readings, name='toy')
        >>> card = verdict.score(embeddings, trained_on='undeclared', holdout='A', resamples=50)
        >>> record: BasisRecord = card.top1.basis.to_dict()
        >>> record['gallery'], record['positives'], record['model']
        ({'kind': 'cross_reader'}, 'other_readers', {'kind': 'undeclared'})
        >>> record.get('presentation')
        {'order': 'unrecorded'}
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
    presentation: NotRequired[PresentationRecord]
    resampled: NotRequired[ResampledRecord]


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


class PositionFloorRecord(TypedDict):
    """The presentation-position floor: 1 when a candidate was presented at the query's own task and position, else 0.

    When every subject saw the stimuli in one order it finds every positive; a score that does not clear it may be
    position-locked rather than stimulus-locked.

    Attributes:
        floor (Literal['position']): The tag.

    Example:
        >>> record: PositionFloorRecord = {'floor': 'position'}
        >>> record['floor']
        'position'
    """

    floor: Literal['position']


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


type FloorSpecRecord = (
    LengthFloorRecord | PositionFloorRecord | SignatureFloorRecord | FeaturesFloorRecord | FeaturesToTextFloorRecord
)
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
    """The name of a metric of the first positive's rank: its reciprocal (`mrr`), its percentile, or its bits bound.

    Attributes:
        metric (Literal['mrr', 'rank_percentile', 'bits_lower_bound']): Which metric.

    Example:
        >>> record: RankMetricRecord = {'metric': 'mrr'}
        >>> record['metric']
        'mrr'
    """

    metric: Literal['mrr', 'rank_percentile', 'bits_lower_bound']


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


class BitsBasisRecord(TypedDict):
    """What a bits bound depends on: its clusters, their one model, the gallery of `N`, the cuts and `alpha`.

    Attributes:
        clusters (int): The number of clusters, `C`.
        key (Literal['subject', 'recording']): What a cluster is.
        model (str): The model that scored every cluster.
        n (int): The gallery size, the same for every query.
        gallery_key (NotRequired[str]): The gallery's key, when the bound came from a scorecard.
        cuts (list[int]): The cuts of the CDF, the powers of 4 below `n`.
        alpha (float): The miss probability.
        queries (int): The scored queries over every cluster.
        estimand (str): What the cluster form bounds, in words.

    Example:
        >>> record: BitsBasisRecord = {
        ...     'clusters': 6, 'key': 'subject', 'model': 'trained on S7, S8', 'n': 64, 'cuts': [1, 4, 16],
        ...     'alpha': 0.05, 'queries': 120, 'estimand': 'cluster-equal-weighted rank law of clusters like these'
        ... }
        >>> record['cuts'][-1] < record['n']
        True
    """

    clusters: int
    key: Literal['subject', 'recording']
    model: str
    n: int
    gallery_key: NotRequired[str]
    cuts: list[int]
    alpha: float
    queries: int
    estimand: str


class BitsFormRecord(TypedDict):
    """One form of a bits bound: its bits, its plug-in value, and the CDF and its lower bounds at the cuts.

    Attributes:
        lower (float | None): The lower confidence bound on `log2 N - H(R)`, in bits.
        point (float | None): The plug-in value of the same functional, with no slack.
        cdf (list[float]): The mean CDF at each cut.
        lows (list[float]): The lower bound on it at each cut.
        units (int): The independent units behind it: clusters, or queries for the pooled form.

    Example:
        >>> record: BitsFormRecord = {'lower': 0.4, 'point': 1.2, 'cdf': [0.3, 0.6], 'lows': [0.1, 0.4], 'units': 6}
        >>> record['lower'] <= record['point']
        True
    """

    lower: float | None
    point: float | None
    cdf: list[float]
    lows: list[float]
    units: int


type BitsRefusalKind = Literal[
    'not_computed', 'no_queries', 'malformed', 'model_undeclared', 'models_differ', 'gallery_varies', 'too_few_clusters'
]
"""Why a scorecard claims no bits bound.

Example:
    >>> kind: BitsRefusalKind = 'models_differ'
    >>> kind
    'models_differ'
"""


class BitsRefusalRecord(TypedDict):
    """Why one bits bound was not computed: its kind and what was found.

    Attributes:
        kind (BitsRefusalKind): Why.
        detail (str): What was found.

    Example:
        >>> record: BitsRefusalRecord = {'kind': 'gallery_varies', 'detail': 'N from 4 to 6'}
        >>> record['kind']
        'gallery_varies'
    """

    kind: BitsRefusalKind
    detail: str


class BitsFloorRecord(TypedDict):
    """A floor's bits bound on the same clusters, cuts and `alpha`, or why it has none: listed, never dropped.

    Attributes:
        floor (FloorSpecRecord): The floor.
        lower (float | None): Its cluster form's lower bound; None when refused.
        point (float | None): Its plug-in value; None when refused.
        refused (NotRequired[BitsRefusalRecord]): Why the floor has no bound on the scorecard's basis; absent when it
            has one.

    Example:
        >>> record: BitsFloorRecord = {'floor': {'floor': 'length', 'tol': 0}, 'lower': 0.0, 'point': 0.2}
        >>> 'refused' in record
        False
        >>> refused: BitsFloorRecord = {
        ...     'floor': {'floor': 'position'}, 'lower': None, 'point': None,
        ...     'refused': {'kind': 'gallery_varies', 'detail': 'N from 4 to 6'},
        ... }
        >>> refused['refused']['kind']
        'gallery_varies'
    """

    floor: FloorSpecRecord
    lower: float | None
    point: float | None
    refused: NotRequired[BitsRefusalRecord]


class BitsBoundRecord(TypedDict):
    """A computed bits bound: the cluster form it claims, the pooled form beside it, its chance level and floors.

    Attributes:
        status (Literal['bound']): The tag.
        name (MetricNameRecord): `{'metric': 'bits_lower_bound'}`.
        basis (BitsBasisRecord): What it depends on.
        cluster (BitsFormRecord): The cluster form: the claim.
        pooled (BitsFormRecord): The pooled form, every query a unit: another estimand.
        pooled_label (str): The pooled form's label.
        chance (float | None): The plug-in value of the queries' chance hits; None when unknown.
        floors (list[BitsFloorRecord]): The floors' bounds on the same clusters.

    Example:
        >>> form: BitsFormRecord = {'lower': 0.4, 'point': 1.2, 'cdf': [0.5], 'lows': [0.2], 'units': 2}
        >>> basis: BitsBasisRecord = {
        ...     'clusters': 2, 'key': 'subject', 'model': 'm', 'n': 4, 'cuts': [1], 'alpha': 0.05, 'queries': 8,
        ...     'estimand': 'clusters like these',
        ... }
        >>> record: BitsBoundRecord = {
        ...     'status': 'bound', 'name': {'metric': 'bits_lower_bound'}, 'basis': basis, 'cluster': form,
        ...     'pooled': form, 'pooled_label': 'query-weighted', 'chance': 0.0, 'floors': [],
        ... }
        >>> record['cluster']['lower']
        0.4
    """

    status: Literal['bound']
    name: MetricNameRecord
    basis: BitsBasisRecord
    cluster: BitsFormRecord
    pooled: BitsFormRecord
    pooled_label: str
    chance: float | None
    floors: list[BitsFloorRecord]


class BitsRefusedRecord(TypedDict):
    """Why a scorecard claims no bits bound: one subject, an undeclared model, models that differ, a varying `N`.

    Attributes:
        status (Literal['refused']): The tag.
        kind (BitsRefusalKind): Why.
        detail (str): What was found.

    Example:
        >>> record: BitsRefusedRecord = {'status': 'refused', 'kind': 'too_few_clusters', 'detail': '1 cluster'}
        >>> record['kind']
        'too_few_clusters'
    """

    status: Literal['refused']
    kind: BitsRefusalKind
    detail: str


type BitsRecord = BitsBoundRecord | BitsRefusedRecord
"""A scorecard's bits bound, or the refusal that says why there is none.

Example:
    >>> record: BitsRecord = {'status': 'refused', 'kind': 'model_undeclared', 'detail': 'undeclared'}
    >>> record['status']
    'refused'
"""


class ScorecardRecord(TypedDict):
    """One scoring's metrics with their floors, and the per-query values, as `Scorecard.to_dict` returns it.

    Attributes:
        metrics (list[MetricRecord]): Top-1, top-5, top-10, MRR and rank percentile, in that order.
        per_query (PerQueryRecord): The values behind them.
        bits (BitsRecord): The bits bound over the scored subjects, or why there is none.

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
    bits: BitsRecord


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
    'LockedPresentationRecord',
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
    'PartialPresentationRecord',
    'PerQueryRecord',
    'PositionFloorRecord',
    'Positives',
    'PresentationOrder',
    'PresentationRecord',
    'Queries',
    'QueriesRecord',
    'RankMetricRecord',
    'Readings',
    'ResampledRecord',
    'ResampledUnitsRecord',
    'Scorecard',
    'ScorecardRecord',
    'BitsBasisRecord',
    'BitsBoundRecord',
    'BitsFloorRecord',
    'BitsFormRecord',
    'BitsRecord',
    'BitsRefusalKind',
    'BitsRefusalRecord',
    'BitsRefusedRecord',
    'SignatureFloorRecord',
    'Spread',
    'SpreadRecord',
    'Summary',
    'SummaryRecord',
    'TopMetricRecord',
    'TrainSplitFitRecord',
    'UnbandedGalleryRecord',
    'UndeclaredModelRecord',
    'UnrecordedPresentationRecord',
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
