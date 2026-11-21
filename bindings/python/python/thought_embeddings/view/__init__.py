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

from typing import Final, Literal, cast

from .._native import view as _native
from .batches import Batches

type Role = Literal['train', 'validation', 'test', 'calibration']
"""A role in a fold, as `Frame.role`, `Frame.fit` and `Splits.members` take it."""

type Anchor = Literal['sentence', 'word', 'fixation', 'word_onset', 'trial']
"""The event kind epochs are cut around, and the unit kind of masks and splits."""

type Policy = Literal['all', 'first', 'largest', 'concat']
"""Which of an anchor's segments an epoch keeps."""

type Containment = Literal['exclude', 'keep']
"""Whether epochs lying inside another anchor's are left out or kept."""

type Protocol = Literal['loso', 'loso_stimulus', 'transfer_task', 'enrollment']
"""How a split holds subjects, stimuli or tasks out."""

type Transform = Literal['zscore', 'euclidean']
"""What `Frame.fit` fits."""

type Per = Literal['pool', 'subject']
"""Whether a fit pools epochs or fits each subject separately."""

type StreamKind = Literal['neural', 'gaze', 'audio', 'auxiliary']
"""What a stream carries, as `View.stream` takes it."""

type Measure = Literal['amplitude', 'power']
"""What `Frame.band_power` averages: the envelope or its square."""

type SyntheticKind = Literal[
    'trials',
    'trial_cohort',
    'reading',
    'readers',
    'blocks',
    'dropouts',
    'cap_reading',
    'cap_readers',
    'cap_trial_cohort',
]
"""Which synthetic dataset `synthetic` builds; the `cap_` kinds are the positioned twins of `reading`, `readers` and
`trial_cohort`: the same recordings with channel positions, which a model needs."""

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
