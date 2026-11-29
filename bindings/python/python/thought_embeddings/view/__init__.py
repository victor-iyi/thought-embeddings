"""Views over THE-IR for any dataset: epochs, NaN runs, masks, splits, frames, fitted transforms and packed batches.

Everything is computed in Rust, once per spec on all cores, stored, and mapped after. Every table is a read-only NumPy
array over the mapped artifact or the Rust buffer, without a copy. The classes mirror the Rust crate `the-view`:

- `View(store, dataset, tasks=None)`: one dataset, optionally narrowed to some tasks; every view is made from it.
- `View.epochs`, `View.nan`, `View.masks`, `View.splits`: the index views.
- `View.frame`: the epochs read one way (kept channels, reference, rate); `Frame.fold` puts it in one fold of a split.
- `Frame.fit`: a z-score or a Euclidean alignment fitted in the frame, typed by it and by its `basis`.
- `Frame.pack`: chosen epochs gathered into a `Batch`, unpadded, ready for a model; `Batches` walks a frame's epochs
  in steps of a size (optionally shuffled) and refills one batch each step.
- `Frame.band_power`: every epoch's mean envelope per channel and frequency band, as a `BandPower`.
- `View.prepare`: epochs, NaN runs, masks, a split, a frame and a fit (or every fold's frame and fit, with `folds=`) in
  one call, as a `Prepared`; `Frame.folds` does the folds alone, as `FoldFrame`s.
- `Epochs.samples_many` and `View.texts`: the samples and the words of many epochs in one call.

`synthetic` builds small made-up datasets into a store, so all of it can be tried without data.

Example:
    >>> import tempfile
    >>> from the import Store, view
    >>> store = Store(tempfile.mkdtemp())
    >>> _ = view.synthetic(store, 'trial_cohort', 'trials')
    >>> trials = view.View(store, 'trials')
    >>> epochs = trials.epochs('trial', trials.stream('neural'))
    >>> masks = trials.masks(epochs, 'trial')
    >>> splits = trials.splits('loso', 'trial')
    >>> frame = trials.frame(epochs, reference='average').fold(masks, splits, 0)
    >>> batch = frame.pack(frame.role('train')[:8], frame.fit('zscore'))
    >>> batch.samples.shape[1], len(batch)
    (64, 8)
"""

from typing import Final, Literal, TypedDict, cast

from .._native import ir as _native_ir
from .._native import view as _native
from .batches import Batches

Containment = _native.Containment
Measure = _native.Measure
Per = _native.Per
Policy = _native.Policy
Protocol = _native.Protocol
Role = _native.Role
SyntheticKind = _native.SyntheticKind
Transform = _native.Transform

StreamKind = _native_ir.StreamKind

Anchor = _native_ir.EventKind

EventKind = _native_ir.EventKind

# The records below are what the views' `spec`, `report`, `reports`, `folds` and `recordings` return: the dict each
# Rust record serialises to, keys sorted. An enum with data crosses as `{variant: {field: value}}`, one without as its
# name.


class StreamSummaryRecord(TypedDict):
    """One stream of a recording, as a dataset index lists it.

    Attributes:
        name (str): The stream's name.
        kind (StreamKind): What it records.
        rate_hz (float): Its sample rate in Hz.
        channels (int): Its channels.
        rows (int): Its samples per channel.

    Example:
        >>> record: StreamSummaryRecord = {'name': 'eeg', 'kind': 'neural', 'rate_hz': 1e3, 'channels': 64, 'rows': 9}
        >>> record['kind']
        'neural'
    """

    name: str
    kind: StreamKind
    rate_hz: float
    channels: int
    rows: int


class RecordingIdRecord(TypedDict):
    """Who recorded what: a recording's identity in its dataset.

    Attributes:
        dataset (str): The dataset's id.
        subject (str): The subject's id.
        session (str | None): The session, where the dataset has sessions.
        task (str): The task's id.
        run (str | None): The run, where the dataset has runs.
        aggregate (bool): Whether the recording aggregates several (an average over subjects, say).

    Example:
        >>> record: RecordingIdRecord = {
        ...     'dataset': 'trials', 'subject': 'P01', 'session': None, 'task': 'cued', 'run': None, 'aggregate': False
        ... }
        >>> record['subject']
        'P01'
    """

    dataset: str
    subject: str
    session: str | None
    task: str
    run: str | None
    aggregate: bool


class RecordingEntryRecord(TypedDict):
    """One recording of a dataset index, as `View.recordings` lists it.

    Attributes:
        key (str): The recording artifact's key, as 64 hex digits.
        id (RecordingIdRecord): Who recorded what.
        streams (list[StreamSummaryRecord]): Its streams.
        events (dict[str, int]): Its event count per event kind's name.

    Example:
        >>> import tempfile
        >>> from thought_embeddings import Store, view
        >>> store = Store(tempfile.mkdtemp())
        >>> _ = view.synthetic(store, 'trial_cohort', 'trials')
        >>> record: RecordingEntryRecord = view.View(store, 'trials').recordings[0]
        >>> record['id']['subject'], record['events'], record['streams'][0]['kind']
        ('P01', {'trial': 12}, 'neural')
    """

    key: str
    id: RecordingIdRecord
    streams: list[StreamSummaryRecord]
    # Keyed by event kind name, but only the kinds the recording has: a total map would claim kinds it lacks.
    events: dict[str, int]


class OnsetWindowSpan(TypedDict):
    """A window around each anchor's onset, in nanoseconds.

    Attributes:
        start_ns (int): Where the window starts, relative to the onset.
        end_ns (int): Where it ends, relative to the onset.

    Example:
        >>> span: OnsetWindowSpan = {'start_ns': -100_000_000, 'end_ns': 500_000_000}
        >>> (span['end_ns'] - span['start_ns']) // 1_000_000
        600
    """

    start_ns: int
    end_ns: int


class OnsetWindowRecord(TypedDict):
    """An epoch window set around each anchor's onset, as an epoch spec stores it.

    Attributes:
        onset (OnsetWindowSpan): The window.

    Example:
        >>> record: OnsetWindowRecord = {'onset': {'start_ns': 0, 'end_ns': 500_000_000}}
        >>> record['onset']['end_ns']
        500000000
    """

    onset: OnsetWindowSpan


type EpochWindowRecord = Literal['extent'] | OnsetWindowRecord
"""An epoch spec's window: `'extent'` (the anchor's own extent) or a window around its onset.

Example:
    >>> window: EpochWindowRecord = 'extent'
    >>> window
    'extent'
"""


class EpochSpecRecord(TypedDict):
    """What epochs were made from, as `Epochs.spec` returns it.

    Attributes:
        anchor (EventKind): The event kind each epoch is anchored on.
        stream (str): The stream's name.
        window (EpochWindowRecord): The anchor's extent, or a window around its onset.
        policy (Policy): Which of the anchors sharing a parent make epochs.
        containment (Containment): Whether anchors outside their ancestors' extent were excluded or kept.

    Example:
        >>> import tempfile
        >>> from thought_embeddings import Store, view
        >>> store = Store(tempfile.mkdtemp())
        >>> _ = view.synthetic(store, 'trial_cohort', 'trials')
        >>> trials = view.View(store, 'trials')
        >>> record: EpochSpecRecord = trials.epochs('trial', trials.stream('neural')).spec
        >>> record['anchor'], record['window'], record['policy']
        ('trial', 'extent', 'all')
    """

    anchor: EventKind
    stream: str
    window: EpochWindowRecord
    policy: Policy
    containment: Containment


class EpochReportRecord(TypedDict):
    """What building one recording's epochs kept and refused, as `Epochs.reports` lists it.

    Attributes:
        has_stream (bool): Whether the recording has the stream.
        anchors (int): The anchor events.
        anchors_with_samples (int): The anchors whose extent holds samples.
        groups (int): The groups of anchors sharing a parent.
        epochs (int): The epochs made.
        segments (int): The segments the epochs are made of.
        rows (int): The sample rows the epochs span.
        refused_window (int): The anchors whose window falls outside the recording.
        outside (int): The anchors outside their ancestors' extent.
        unchecked (int): The anchors with no ancestor to check containment against.

    Example:
        >>> import tempfile
        >>> from thought_embeddings import Store, view
        >>> store = Store(tempfile.mkdtemp())
        >>> _ = view.synthetic(store, 'trial_cohort', 'trials')
        >>> trials = view.View(store, 'trials')
        >>> record: EpochReportRecord = trials.epochs('trial', trials.stream('neural')).reports[0]
        >>> record['anchors'], record['epochs']
        (12, 11)
    """

    has_stream: bool
    anchors: int
    anchors_with_samples: int
    groups: int
    epochs: int
    segments: int
    rows: int
    refused_window: int
    outside: int
    unchecked: int


class NanReportRecord(TypedDict):
    """Where one recording's stream is NaN, counted, as `Nan.reports` lists it.

    Attributes:
        has_stream (bool): Whether the recording has the stream.
        elements (int): The stream's elements (samples times channels).
        nan (int): The elements that are NaN.
        runs (int): The NaN runs.

    Example:
        >>> import tempfile
        >>> from thought_embeddings import Store, view
        >>> store = Store(tempfile.mkdtemp())
        >>> _ = view.synthetic(store, 'trial_cohort', 'trials')
        >>> trials = view.View(store, 'trials')
        >>> record: NanReportRecord = trials.nan(trials.stream('neural')).reports[0]
        >>> record['has_stream'], record['nan']
        (True, 0)
    """

    has_stream: bool
    elements: int
    nan: int
    runs: int


class MaskReportRecord(TypedDict):
    """One recording's unit counts behind its masks, as `Masks.reports` lists it.

    Attributes:
        units (int): The unit events.
        fixated (int | None): The units fixated, or None for a dataset without gaze.
        with_samples (int): The units with epochs holding samples.
        epochs_with_nan (int): The epochs with any NaN.
        epochs_all_nan (int): The epochs that are NaN throughout.
        nan (int): The NaN elements over the epochs.
        elements (int): The elements over the epochs.

    Example:
        >>> import tempfile
        >>> from thought_embeddings import Store, view
        >>> store = Store(tempfile.mkdtemp())
        >>> _ = view.synthetic(store, 'trial_cohort', 'trials')
        >>> trials = view.View(store, 'trials')
        >>> record: MaskReportRecord = trials.masks(trials.epochs('trial', trials.stream('neural')), 'trial').reports[0]
        >>> record['units'], record['fixated']
        (12, None)
    """

    units: int
    fixated: int | None
    with_samples: int
    epochs_with_nan: int
    epochs_all_nan: int
    nan: int
    elements: int


class ProtocolPercent(TypedDict):
    """The share of stimuli a protocol holds out or calibrates on.

    Attributes:
        percent (int): The share, 1 to 99.

    Example:
        >>> share: ProtocolPercent = {'percent': 20}
        >>> share['percent']
        20
    """

    percent: int


class LosoStimulusProtocolRecord(TypedDict):
    """Leave one subject out on held-out stimuli, as a split spec stores it.

    Attributes:
        loso_stimulus (ProtocolPercent): The share of stimuli held out.

    Example:
        >>> record: LosoStimulusProtocolRecord = {'loso_stimulus': {'percent': 20}}
        >>> record['loso_stimulus']['percent']
        20
    """

    loso_stimulus: ProtocolPercent


class EnrollmentProtocolRecord(TypedDict):
    """Calibrate on some of the held-out subject's stimuli and test on the rest, as a split spec stores it.

    Attributes:
        enrollment (ProtocolPercent): The share of stimuli calibrated on.

    Example:
        >>> record: EnrollmentProtocolRecord = {'enrollment': {'percent': 20}}
        >>> record['enrollment']['percent']
        20
    """

    enrollment: ProtocolPercent


type SplitProtocolRecord = Literal['loso', 'transfer_task'] | LosoStimulusProtocolRecord | EnrollmentProtocolRecord
"""A split spec's protocol: its name, or for the protocols with a share, `{name: {'percent': P}}`.

Example:
    >>> protocol: SplitProtocolRecord = {'loso_stimulus': {'percent': 20}}
    >>> list(protocol)
    ['loso_stimulus']
"""


class SplitSpecRecord(TypedDict):
    """What a split was made from, as `Splits.spec` returns it.

    Attributes:
        protocol (SplitProtocolRecord): How subjects, stimuli or tasks are held out.
        unit (EventKind): The unit event kind a fold assigns roles to.
        seed (int): The seed of every choice the protocol makes.

    Example:
        >>> import tempfile
        >>> from thought_embeddings import Store, view
        >>> store = Store(tempfile.mkdtemp())
        >>> _ = view.synthetic(store, 'trial_cohort', 'trials')
        >>> record: SplitSpecRecord = view.View(store, 'trials').splits('loso_stimulus', 'trial').spec
        >>> record['protocol'], record['unit']
        ({'loso_stimulus': {'percent': 20}}, 'trial')
    """

    protocol: SplitProtocolRecord
    unit: EventKind
    seed: int


class OverlapRecord(TypedDict):
    """How one evaluated task's test stimuli relate to what trained and validated, in a transfer split.

    Attributes:
        exact (int): Distinct test stimuli, by content id, also among the training and validation stimuli.
        normalized (int): Distinct canonical texts of test stimuli also among theirs.
        near (int): Test stimuli with a near-duplicate among theirs, and no canonical match.
        novel (bool): Whether the test stimuli are never seen: another task, and all three counts 0.

    Example:
        >>> record: OverlapRecord = {'exact': 0, 'normalized': 0, 'near': 0, 'novel': True}
        >>> record['novel']
        True
    """

    exact: int
    normalized: int
    near: int
    novel: bool


class FoldRecord(TypedDict):
    """One fold of a split, as `Splits.folds` lists it and `splits[fold]` returns it.

    Attributes:
        held_out (str): The held-out subject.
        task (str | None): The training task, for `transfer_task`; else None.
        validation (list[str]): The training subjects that validate.
        train (list[str]): The subjects that train.
        units (list[int]): Units per role, in `ROLES` order.
        stimuli (list[int]): Distinct stimuli per role, in `ROLES` order.
        excluded (dict[str, int]): Units in no role, by reason.
        near_duplicates (int): Distinct stimuli left out as twins of the fold's chosen ones.
        overlap (dict[str, OverlapRecord]): For `transfer_task`, per task the test units come from.

    Example:
        >>> import tempfile
        >>> from thought_embeddings import Store, view
        >>> store = Store(tempfile.mkdtemp())
        >>> _ = view.synthetic(store, 'trial_cohort', 'trials')
        >>> record: FoldRecord = view.View(store, 'trials').splits('loso', 'trial')[0]
        >>> record['held_out'], record['units'], record['task']
        ('P01', [22, 22, 11, 0], None)
    """

    held_out: str
    task: str | None
    validation: list[str]
    train: list[str]
    units: list[int]
    stimuli: list[int]
    # Reasons and tasks are the data's own words (a reason names what is missing), not a fixed set.
    excluded: dict[str, int]
    overlap: dict[str, OverlapRecord]
    near_duplicates: int


class SkippedFoldRecord(TypedDict):
    """A fold the protocol asks for that could not be built, as `Splits.skipped` lists it.

    Attributes:
        held_out (str): The held-out subject.
        task (str | None): The training task, for `transfer_task`; else None.
        reason (str): Why the fold could not be built.

    Example:
        >>> record: SkippedFoldRecord = {'held_out': 'P01', 'task': None, 'reason': 'no training subject left'}
        >>> record['held_out']
        'P01'
    """

    held_out: str
    task: str | None
    reason: str


class EuclideanShrinkage(TypedDict):
    """The parameter of a Euclidean alignment.

    Attributes:
        shrinkage (float): How far the covariance is pulled toward its mean eigenvalue, 0 to 1.

    Example:
        >>> parameters: EuclideanShrinkage = {'shrinkage': 0.1}
        >>> parameters['shrinkage']
        0.1
    """

    shrinkage: float


class EuclideanTransformRecord(TypedDict):
    """A Euclidean alignment, as a fit spec stores it.

    Attributes:
        euclidean (EuclideanShrinkage): Its shrinkage.

    Example:
        >>> record: EuclideanTransformRecord = {'euclidean': {'shrinkage': 0.1}}
        >>> record['euclidean']['shrinkage']
        0.1
    """

    euclidean: EuclideanShrinkage


# The spec spells the transform as the library stores it (`z_score`), not as `Frame.fit` takes it (`zscore`).
type FitTransformRecord = Literal['z_score'] | EuclideanTransformRecord
"""A fit spec's transform: `'z_score'`, or `{'euclidean': {'shrinkage': S}}`.

Example:
    >>> transform: FitTransformRecord = 'z_score'
    >>> transform
    'z_score'
"""


class FitSpecRecord(TypedDict):
    """What a fit was asked for: the transform, the roles it sees and whether it pools subjects.

    Attributes:
        transform (FitTransformRecord): The transform.
        roles (list[Role]): The roles whose epochs it sees, in `ROLES` order.
        per (Per): Pooled over subjects, or one fit per subject.

    Example:
        >>> record: FitSpecRecord = {'transform': 'z_score', 'roles': ['train'], 'per': 'pool'}
        >>> record['roles']
        ['train']
    """

    transform: FitTransformRecord
    roles: list[Role]
    per: Per


class FitGroupRecord(TypedDict):
    """What one group of a fit saw: a subject's epochs, or every subject's when pooled.

    Attributes:
        subject (str | None): The group's subject, or None for the pooled group.
        epochs (int): The epochs it saw.
        rows (int): The sample rows it saw.
        skipped (int): The epochs it skipped (NaN throughout).

    Example:
        >>> record: FitGroupRecord = {'subject': None, 'epochs': 55, 'rows': 35000, 'skipped': 0}
        >>> record['subject'] is None
        True
    """

    subject: str | None
    epochs: int
    rows: int
    skipped: int


class FitReportRecord(TypedDict):
    """A fit's report, as `Fitted.report` returns it.

    Attributes:
        fit (FitSpecRecord): What was fitted.
        basis (Literal['train_split', 'enrollment', 'unsplit']): What it saw, as `Fitted.basis` says.
        frame (str): The frame's key, as 64 hex digits.
        channels (list[str]): The frame's kept channels.
        rate_hz (float): The frame's rate in Hz.
        groups (list[FitGroupRecord]): What each group saw.

    Example:
        >>> import tempfile
        >>> from thought_embeddings import Store, view
        >>> store = Store(tempfile.mkdtemp())
        >>> _ = view.synthetic(store, 'trial_cohort', 'trials')
        >>> trials = view.View(store, 'trials')
        >>> frame = trials.frame(trials.epochs('trial', trials.stream('neural')), reference='average')
        >>> record: FitReportRecord = frame.fit('zscore').report
        >>> record['fit'], record['basis']
        ({'per': 'pool', 'roles': ['train'], 'transform': 'z_score'}, 'unsplit')
    """

    fit: FitSpecRecord
    basis: Literal['train_split', 'enrollment', 'unsplit']
    frame: str
    channels: list[str]
    rate_hz: float
    groups: list[FitGroupRecord]


class BandRecord(TypedDict):
    """One frequency band.

    Attributes:
        name (str): The band's name.
        low_hz (float): Its lower edge in Hz.
        high_hz (float): Its upper edge in Hz.

    Example:
        >>> record: BandRecord = {'name': 'alpha', 'low_hz': 8.0, 'high_hz': 13.0}
        >>> record['high_hz'] - record['low_hz']
        5.0
    """

    name: str
    low_hz: float
    high_hz: float


class BandsRecord(TypedDict):
    """The bands a band power was measured in, and how.

    Attributes:
        bands (list[BandRecord]): The bands, in order.
        measure (Measure): The envelope averaged, or its square.
        transition_hz (float): How far outside each edge the gain falls to zero, in Hz.

    Example:
        >>> record: BandsRecord = {'bands': [{'name': 'alpha', 'low_hz': 8.0, 'high_hz': 13.0}], 'measure': 'power',
        ...                        'transition_hz': 1.0}
        >>> record['measure']
        'power'
    """

    bands: list[BandRecord]
    measure: Measure
    transition_hz: float


class BandReportRecord(TypedDict):
    """What a band power holds besides its values, as `BandPower.report` returns it.

    Attributes:
        bands (BandsRecord): The bands and the measure.
        channels (list[str]): The frame's kept channels.
        rate_hz (float): The frame's rate in Hz.
        epochs (int): The epochs measured.
        missing (int): The epochs left NaN, for want of samples.

    Example:
        >>> import tempfile
        >>> from thought_embeddings import Store, view
        >>> store = Store(tempfile.mkdtemp())
        >>> _ = view.synthetic(store, 'trial_cohort', 'trials')
        >>> trials = view.View(store, 'trials')
        >>> frame = trials.frame(trials.epochs('trial', trials.stream('neural')), reference='average')
        >>> record: BandReportRecord = frame.band_power().report
        >>> [band['name'] for band in record['bands']['bands']], record['missing']
        (['delta', 'theta', 'alpha', 'beta', 'gamma'], 0)
    """

    bands: BandsRecord
    channels: list[str]
    rate_hz: float
    epochs: int
    missing: int


View = _native.View
"""One dataset in a store, narrowed to the recordings a study uses: every view is made from it."""

Epochs = _native.Epochs
"""One dataset's epochs: which rows of a stream each anchor event contributes."""

Nan = _native.Nan
"""Where a stream's samples are NaN, as runs per recording and part."""

Masks = _native.Masks
"""Per unit whether it was fixated and has epochs, per epoch its NaN, and the join between units and epochs."""

Splits = _native.Splits
"""Each fold's held-out subject, validators and members per role."""

Frame = _native.Frame
"""A view's epochs read one way, optionally inside one fold: what fits are made in and batches packed from."""

Fitted = _native.Fitted
"""A fitted transform, applied by `Frame.pack` in the frame it was fitted in only."""

BandPower = _native.BandPower
"""Each epoch's mean envelope per channel and band, from `Frame.band_power`."""

Batch = _native.Batch
"""Epochs packed for a model: rows end to end, unpadded, with offsets and what each epoch is."""

Prepared = _native.Prepared
"""Every view of a fold set-up from `View.prepare`: epochs, NaN runs, masks, split, frame, fit and folds."""

FoldFrame = _native.FoldFrame
"""A frame inside one fold of a split, with the fit made in it: what `Frame.folds` and `Prepared.folds` hold."""

PackAhead = _native.PackAhead
"""The thread behind `Batches(prefetch=)`, which packs steps ahead of the loop; not for direct use."""

ViewError = _native.ViewError
"""Raised by a view: a request it cannot meet, a capability or stream the dataset lacks, a fit from another frame."""

synthetic = _native.synthetic
"""Builds a small synthetic dataset into a store, for examples and tests."""

EPOCH_COLUMNS = _native.EPOCH_COLUMNS
"""Column names of `Epochs.table`."""

SEGMENT_COLUMNS = _native.SEGMENT_COLUMNS
"""Column names of `Epochs.segments`."""

RUN_COLUMNS = _native.RUN_COLUMNS
"""Column names of `Nan.runs`."""

MASK_UNIT_COLUMNS = _native.MASK_UNIT_COLUMNS
"""Column names of `Masks.units`."""

MASK_NAN_COLUMNS = _native.MASK_NAN_COLUMNS
"""Column names of `Masks.nan`."""

MASK_RUN_COLUMNS = _native.MASK_RUN_COLUMNS
"""Column names of `Masks.runs`."""

UNIT_ROW_COLUMNS = _native.UNIT_ROW_COLUMNS
"""Column names of `Splits.unit_rows`."""

UNIT_COLUMNS = _native.UNIT_COLUMNS
"""Column names of `Splits.unit_columns`."""

ROLES: Final = cast('tuple[Role, ...]', _native.ROLES)
"""The roles, by code: what `Batch.roles` holds an index of."""

UNSET = _native.UNSET
"""Marks an absent subject, unit, stimulus or recording in a batch."""

NO_ROLE = _native.NO_ROLE
"""Marks an epoch with no role in `Batch.roles`."""

__all__ = [
    'Anchor',
    'Containment',
    'Measure',
    'Per',
    'Policy',
    'Protocol',
    'StreamKind',
    'SyntheticKind',
    'Transform',
    'BandRecord',
    'BandReportRecord',
    'BandsRecord',
    'EnrollmentProtocolRecord',
    'EpochReportRecord',
    'EpochSpecRecord',
    'EpochWindowRecord',
    'EuclideanShrinkage',
    'EuclideanTransformRecord',
    'EventKind',
    'FitGroupRecord',
    'FitReportRecord',
    'FitSpecRecord',
    'FitTransformRecord',
    'FoldRecord',
    'LosoStimulusProtocolRecord',
    'MaskReportRecord',
    'NanReportRecord',
    'OnsetWindowRecord',
    'OnsetWindowSpan',
    'OverlapRecord',
    'ProtocolPercent',
    'RecordingEntryRecord',
    'RecordingIdRecord',
    'SkippedFoldRecord',
    'SplitProtocolRecord',
    'SplitSpecRecord',
    'StreamSummaryRecord',
    'EPOCH_COLUMNS',
    'MASK_NAN_COLUMNS',
    'MASK_RUN_COLUMNS',
    'MASK_UNIT_COLUMNS',
    'NO_ROLE',
    'ROLES',
    'Role',
    'RUN_COLUMNS',
    'SEGMENT_COLUMNS',
    'UNIT_COLUMNS',
    'UNIT_ROW_COLUMNS',
    'UNSET',
    'BandPower',
    'Batch',
    'Batches',
    'Epochs',
    'Fitted',
    'FoldFrame',
    'Frame',
    'Masks',
    'Nan',
    'PackAhead',
    'Prepared',
    'Splits',
    'View',
    'ViewError',
    'synthetic',
]
