"""Tests for the batch forms: one crossing for a fold set-up, packing ahead, batch opens, puts and summaries.

Every batch form is checked against the single calls it replaces, which stay the oracle; counts are exact.
"""

import asyncio
import contextlib
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Final, cast

import numpy as np
import pytest
from conftest import inside

import the
import thought_embeddings
from thought_embeddings import _native, ir, view
from thought_embeddings.view import batches

SRC: Final[Path] = Path(__file__).resolve().parents[2] / 'src'
"""The Rust sources of the binding, which the awaitable-names test reads."""

ROUNDS: Final[int] = 20
"""How often a lowest-index error is asked for again, since a wrong answer would depend on timing."""

COLUMNS: Final[tuple[str, ...]] = (
    'samples',
    'offsets',
    'valid',
    'epochs',
    'recordings',
    'subjects',
    'units',
    'stimuli',
    'texts',
    'roles',
)
"""The arrays of a `Batch` that a test copies out of each step."""

# The sites of `run_cancellable` (and of `run_body`, which calls it) by file and label, each with the `the.aio` names
# it is awaited as. A private call is listed with `None` and its reason.
CANCELLABLE: Final[dict[tuple[str, str], tuple[str, ...] | None]] = {
    ('compute/warming.rs', 'warm'): ('compute.warm',),
    ('dash/mod.rs', 'dash-serve'): ('dash.serve',),
    ('dash/mod.rs', 'dash-snapshot'): ('dash.snapshot',),
    ('ingest/engine.rs', 'build'): ('ingest.build',),
    ('ingest/engine.rs', 'fetch'): ('ingest.fetch',),
    ('ingest/engine.rs', 'verify'): ('ingest.verify',),
    ('ingest/index.rs', 'source-index'): ('ingest.source',),
    ('ir/mod.rs', 'dataset-index'): ('ir.dataset',),
    ('models/gate.rs', 'parity'): ('models.parity',),
    ('models/mod.rs', 'add-model'): ('models.add',),
    ('models/mod.rs', 'fetch'): ('models.fetch',),
    ('models/mod.rs', 'verify-model'): ('models.verify',),
    ('models/pinning.rs', 'pin'): ('models.pin',),
    # A scratch run for the tests of the training crates: no `cancel=`, no name, by design.
    ('nn/demo.rs', 'train-demo'): None,
    ('nn/embedded.rs', 'embed'): ('nn.embed',),
    ('obtain.rs', 'obtain'): ('obtain',),
    ('root.rs', 'demo-workspace'): ('demo_workspace',),
    ('runs/mod.rs', 'runs-summary'): ('runs.summary',),
    ('runs/run/mod.rs', 'read-run'): ('runs.read',),
    ('store/mod.rs', 'verify'): ('store.verify_many',),
    ('store/put.rs', 'put-many'): ('store.put_many',),
    ('text/handles/encoder.rs', 'encode'): ('text.encode_with',),
    ('text/handles/openers.rs', 'open-encoder'): ('text.open_encoder',),
    ('text/handles/openers.rs', 'open-tokenizer'): ('text.open_tokenizer',),
    ('text/handles/tokenizer.rs', 'tokenize'): ('text.tokenize_with',),
    ('text/oneshot.rs', 'encode'): ('text.encode',),
    ('text/oneshot.rs', 'tokenize'): ('text.tokenize',),
    ('text/stored.rs', 'pieces'): ('text.pieces',),
    ('text/stored.rs', 'targets'): ('text.targets',),
    ('text/table.rs', 'pieces'): ('text.piece_table',),
    ('train/plans.rs', 'train-plan'): ('train.plan',),
    ('verdict/plans.rs', 'plan-summaries'): ('verdict.plan_summaries',),
    ('verdict/readings.rs', 'readings'): ('verdict.readings',),
    ('verdict/run/mod.rs', 'floors'): ('verdict.floors',),
    ('verdict/run/mod.rs', 'loso'): ('verdict.loso',),
    ('verdict/run/mod.rs', 'score'): ('verdict.score',),
    ('verdict/run/over.rs', 'floors-over'): ('verdict.floors_over',),
    ('view/build.rs', 'view'): (
        'view.epochs',
        'view.nan',
        'view.masks',
        'view.splits',
        'view.frame',
        'view.prepare',
    ),
    ('view/frame/jobs.rs', 'view'): ('view.fold', 'view.folds', 'view.fit', 'view.band_power'),
    ('weights/mod.rs', 'export'): ('weights.export',),
}


@pytest.fixture(scope='module')
def cohort_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The folder the module's stores live in.

    Args:
        tmp_path_factory (pytest.TempPathFactory): pytest's session-wide scratch directories.

    Returns:
        Path: A new folder.
    """
    return tmp_path_factory.mktemp('batch')


def cohort(root: Path, name: str, kind: view.SyntheticKind = 'trial_cohort') -> thought_embeddings.Store:
    """A fresh store holding a synthetic dataset under the id `data`.

    Args:
        root (Path): A folder to make the store in.
        name (str): The store's folder name.
        kind (view.SyntheticKind): Which synthetic dataset.

    Returns:
        thought_embeddings.Store: The store.
    """
    store = thought_embeddings.Store(root / name)
    view.synthetic(store, kind, 'data')

    return store


@pytest.fixture
def trials(tmp_path: Path) -> view.View:
    """The trial cohort in a store of its own.

    Args:
        tmp_path (Path): pytest's per-test scratch directory.

    Returns:
        view.View: The view.
    """
    return view.View(cohort(tmp_path, 'trials'), 'data')


def serial(
    trials: view.View, *, fold: int | None = None, transform: view.Transform | None = None, per: view.Per | None = None
) -> tuple[view.Epochs, view.Nan, view.Masks, view.Splits, view.Frame, view.Fitted | None]:
    """The single calls a prepare replaces, one after another.

    Args:
        trials (view.View): The view.
        fold (int | None): The fold to put the frame in.
        transform (view.Transform | None): The transform to fit in the frame.
        per (view.Per | None): Whether the fit pools or is per subject.

    Returns:
        tuple[view.Epochs, view.Nan, view.Masks, view.Splits, view.Frame, view.Fitted | None]: The views and the fit.
    """
    epochs = trials.epochs('trial', 'eeg')
    nan = trials.nan('eeg')
    masks = trials.masks(epochs, 'trial')
    splits = trials.splits('loso', 'trial')
    frame = trials.frame(epochs)

    if fold is not None:
        frame = frame.fold(masks, splits, fold)

    return epochs, nan, masks, splits, frame, frame.fit(transform, per=per) if transform else None


@pytest.mark.parametrize(('fold', 'transform', 'per'), [(0, 'zscore', None), (None, 'euclidean', 'subject')])
def test_prepare_equals_the_single_calls(
    tmp_path: Path, fold: int | None, transform: view.Transform, per: view.Per | None
) -> None:
    """In a fresh store a prepare makes every artifact, frame and fit the serial calls make, with the same outcomes."""
    one = view.View(cohort(tmp_path, 'one'), 'data')
    two = view.View(cohort(tmp_path, 'two'), 'data')

    epochs, nan, masks, splits, frame, fitted = serial(one, fold=fold, transform=transform, per=per)
    prepared = two.prepare('trial', 'eeg', unit='trial', fold=fold, transform=transform, per=per)

    for table, expected in (
        (prepared.epochs, epochs),
        (prepared.nan, nan),
        (prepared.masks, masks),
        (prepared.splits, splits),
    ):
        assert (table.key, table.outcome) == (expected.key, expected.outcome)

    assert prepared.frame.id == frame.id
    assert prepared.fitted is not None and fitted is not None
    assert (prepared.fitted.key, prepared.fitted.outcome, prepared.fitted.frame) == (
        fitted.key,
        fitted.outcome,
        fitted.frame,
    )
    assert prepared.folds == ()


def test_prepare_with_folds_equals_the_serial_folds(tmp_path: Path) -> None:
    """`folds='all'` gives the base frame and each fold's frame and fit, as one fold at a time does."""
    one = view.View(cohort(tmp_path, 'one'), 'data')
    two = view.View(cohort(tmp_path, 'two'), 'data')

    _, _, masks, splits, frame, _ = serial(one)
    expected = [frame.fold(masks, splits, index) for index in range(len(splits.folds))]
    fits = [each.fit('euclidean', per='subject') for each in expected]
    folded = two.prepare('trial', 'eeg', unit='trial', folds='all', transform='euclidean', per='subject')

    assert folded.fitted is None and folded.frame.id == frame.id
    assert [entry.fold for entry in folded.folds] == list(range(len(splits.folds)))
    assert [entry.frame.id for entry in folded.folds] == [each.id for each in expected]
    assert [(entry.fitted.key, entry.fitted.outcome) for entry in folded.folds if entry.fitted] == [
        (fit.key, fit.outcome) for fit in fits
    ]


def test_prepare_refuses_a_fold_and_folds_before_any_work(trials: view.View) -> None:
    """Both `fold` and `folds` is a `ValueError`, and nothing was built."""
    before = trials.epochs('trial', 'eeg').outcome

    with pytest.raises(ValueError, match='fold or folds'):
        trials.prepare('trial', 'eeg', unit='trial', fold=0, folds='all')

    assert before == 'created'
    assert trials.epochs('trial', 'eeg').outcome == 'hit'


def test_folds_equal_fold_then_fit_one_by_one(tmp_path: Path) -> None:
    """`Frame.folds` gives each fold's frame and fit as `fold` then `fit` do, in two fresh stores."""
    one = view.View(cohort(tmp_path, 'one'), 'data')
    two = view.View(cohort(tmp_path, 'two'), 'data')

    _, _, masks, splits, frame, _ = serial(one)
    expected = [frame.fold(masks, splits, index) for index in range(len(splits.folds))]
    expected_fits = [each.fit('zscore') for each in expected]

    _, _, masks_two, splits_two, frame_two, _ = serial(two)
    folded = frame_two.folds(masks_two, splits_two, 'all', transform='zscore')

    assert [entry.frame.id for entry in folded] == [each.id for each in expected]
    assert [(entry.fitted.key, entry.fitted.outcome, entry.fitted.frame) for entry in folded if entry.fitted] == [
        (fit.key, fit.outcome, fit.frame) for fit in expected_fits
    ]
    assert all(entry.frame.fold_index == entry.fold for entry in folded)

    # No transform: no fit.
    assert [entry.fitted for entry in frame_two.folds(masks_two, splits_two, [0, 1])] == [None, None]


def test_folds_keep_the_order_given(trials: view.View) -> None:
    """The folds come back in the order asked, not the order of the split."""
    _, _, masks, splits, frame, _ = serial(trials)

    folded = frame.folds(masks, splits, [2, 0, 1], transform='zscore')

    assert [entry.fold for entry in folded] == [2, 0, 1]
    assert [entry.frame.fold_index for entry in folded] == [2, 0, 1]


def test_folds_report_the_lowest_failing_fold(trials: view.View) -> None:
    """With bad folds at positions 1 and 3, the error is the one of position 1, every time."""
    _, _, masks, splits, frame, _ = serial(trials)

    for _ in range(ROUNDS):
        with pytest.raises(view.ViewError, match=r'\b97\b'):
            frame.folds(masks, splits, [0, 97, 1, 98])


def test_a_warm_prepare_builds_nothing(trials: view.View) -> None:
    """A second prepare finds every artifact and every fit."""
    cold = trials.prepare('trial', 'eeg', unit='trial', folds='all', transform='zscore')
    warm = trials.prepare('trial', 'eeg', unit='trial', folds='all', transform='zscore')

    assert [cold.epochs.outcome, cold.nan.outcome, cold.masks.outcome, cold.splits.outcome] == ['created'] * 4
    assert [warm.epochs.outcome, warm.nan.outcome, warm.masks.outcome, warm.splits.outcome] == ['hit'] * 4
    # Two folds can train on the same epochs, and a fit is keyed on its inputs: one of the five finds the other's.
    assert 'created' in {entry.fitted.outcome for entry in cold.folds if entry.fitted}
    assert all(entry.fitted and entry.fitted.outcome == 'hit' for entry in warm.folds)


def crossings(call: Callable[[], object]) -> int:
    """How many calls into the native module a call makes, counted by the interpreter's profile hook.

    Args:
        call (Callable[[], object]): The call.

    Returns:
        int: The `c_call` events whose callee belongs to the native module.
    """
    count = 0

    def hook(frame: FrameType, event: str, argument: object) -> None:
        nonlocal count

        if event != 'c_call':
            return

        owner = getattr(argument, '__self__', None)
        module = getattr(argument, '__module__', None) or type(owner).__module__

        if module.startswith('thought_embeddings'):
            count += 1

    sys.setprofile(hook)

    try:
        call()
    finally:
        sys.setprofile(None)

    return count


def test_prepare_with_folds_crosses_into_native_once(trials: view.View) -> None:
    """A whole fold set-up is one call into the native module, however many folds there are."""
    assert crossings(lambda: trials.prepare('trial', 'eeg', unit='trial', folds='all', transform='zscore')) == 1

    # The serial form crosses for each of its calls: the count sees them.
    def one_by_one() -> None:
        _, _, masks, splits, frame, _ = serial(trials)

        for index in range(len(splits.folds)):
            frame.fold(masks, splits, index).fit('zscore')

    assert crossings(one_by_one) > 7


@dataclass(frozen=True, slots=True)
class Pass:
    """The arrays of every step of one pass over a frame, each copied out when its step was used."""

    steps: tuple[dict[str, np.ndarray], ...]


def copy_pass(steps: Iterator[view.Batch]) -> Pass:
    """Walks an iterator of batches, copying every column of each step before the next is asked for.

    Args:
        steps (Iterator[view.Batch]): The batches.

    Returns:
        Pass: The copies.
    """
    return Pass(tuple({name: np.array(getattr(batch, name)) for name in COLUMNS} for batch in steps))


def same(first: Pass, second: Pass) -> bool:
    """Whether two passes hold equal arrays in every step.

    Args:
        first (Pass): One pass.
        second (Pass): Another.

    Returns:
        bool: True when every column of every step is equal.
    """
    return len(first.steps) == len(second.steps) and all(
        all(np.array_equal(left[name], right[name]) for name in COLUMNS)
        for left, right in zip(first.steps, second.steps, strict=True)
    )


@pytest.fixture
def frame(trials: view.View) -> view.Frame:
    """The trial cohort's average-referenced frame in its first fold.

    Args:
        trials (view.View): The view.

    Returns:
        view.Frame: The frame.
    """
    epochs = trials.epochs('trial', 'eeg')

    return trials.frame(epochs, reference='average').fold(
        trials.masks(epochs, 'trial'), trials.splits('loso', 'trial'), 0
    )


def test_prefetch_yields_the_same_batches(frame: view.Frame) -> None:
    """Prefetch 0, 1 and 2 give equal batches in every step, shuffled or not, over two passes."""
    fit = frame.fit('zscore')

    for shuffle in (False, True):
        passes = {}

        for prefetch in (0, 1, 2):
            steps = view.Batches(
                frame, frame.all, fit, size=8, shuffle=shuffle, seed=3, drop_last=False, prefetch=prefetch
            )
            passes[prefetch] = (copy_pass(iter(steps)), copy_pass(iter(steps)))

        assert len(passes[0][0].steps) == len(view.Batches(frame, frame.all, size=8))

        for prefetch in (1, 2):
            assert same(passes[0][0], passes[prefetch][0]), f'first pass, prefetch {prefetch}, shuffle {shuffle}'
            assert same(passes[0][1], passes[prefetch][1]), f'second pass, prefetch {prefetch}, shuffle {shuffle}'

        if shuffle:
            assert not same(passes[0][0], passes[0][1]), 'a second pass is ordered anew'


def test_the_default_packs_one_step_ahead(frame: view.Frame) -> None:
    """Without a `prefetch` the batches are the ones prefetch 0 gives."""
    assert same(
        copy_pass(iter(view.Batches(frame, frame.all, size=5))),
        copy_pass(iter(view.Batches(frame, frame.all, size=5, prefetch=0))),
    )


def test_held_arrays_keep_their_values_while_packing_ahead(frame: view.Frame) -> None:
    """An array kept from a step is never overwritten by the steps packed after it."""
    expected = copy_pass(iter(view.Batches(frame, frame.all, size=4, prefetch=0)))

    for prefetch in (1, 2):
        kept = [
            (batch.samples, batch.epochs, batch.texts)
            for batch in view.Batches(frame, frame.all, size=4, prefetch=prefetch)
        ]

        assert len(kept) == len(expected.steps)

        for (samples, epochs, texts), step in zip(kept, expected.steps, strict=True):
            np.testing.assert_array_equal(samples, step['samples'])
            np.testing.assert_array_equal(epochs, step['epochs'])
            np.testing.assert_array_equal(texts, step['texts'])


def test_prefetch_out_of_range_is_refused(frame: view.Frame) -> None:
    """Only 0, 1 and 2 are prefetches: the ring holds three buffers."""
    for bad in (-1, 3, 10):
        with pytest.raises(ValueError, match='prefetch'):
            view.Batches(frame, frame.all, size=4, prefetch=bad)


def test_a_pack_error_surfaces_at_its_step(frame: view.Frame) -> None:
    """A bad row in step 2 raises when step 2 is asked for, after steps 0 and 1 were yielded."""
    rows = frame.all[:12].copy()
    rows[2 * 4 + 1] = 4_000_000_000

    for prefetch in (0, 1, 2):
        seen = []
        steps = iter(view.Batches(frame, rows, size=4, prefetch=prefetch))

        with pytest.raises(view.ViewError):
            for batch in steps:
                seen.append(len(batch))

        assert seen == [4, 4], f'prefetch {prefetch}'


def test_closing_the_iterator_stops_packing(frame: view.Frame, monkeypatch: pytest.MonkeyPatch) -> None:
    """Closing a started iterator stops and joins the pack thread, and so does dropping a native one."""
    made: list[object] = []
    native = _native.view
    original = native.PackAhead

    def recording(  # noqa: PLR0913, PLR0917
        frame: view.Frame,
        order: object,
        size: int,
        drop_last: bool,  # noqa: FBT001
        fit: view.Fitted | None,
        batch: view.Batch,
        prefetch: int,
    ) -> object:
        made.append(original(frame, order, size, drop_last, fit, batch, prefetch))

        return made[-1]

    monkeypatch.setattr(batches._native, 'PackAhead', recording)  # noqa: SLF001

    iterator = iter(view.Batches(frame, frame.all, size=2, prefetch=2))
    next(iterator)

    [ahead] = made

    assert cast('_native.view.PackAhead', ahead).running
    cast('Iterator[view.Batch]', iterator).close()  # type: ignore[attr-defined]
    assert not cast('_native.view.PackAhead', ahead).running
    assert 'the-pack-ahead' not in {thread.name for thread in threading.enumerate()}

    # The native object itself: closed by hand, and joined by its own drop.
    direct = native.PackAhead(frame, frame.all, 2, False, None, native.Batch(), 1)
    next(direct)
    direct.close()
    assert not direct.running


def test_samples_many_equals_samples_concatenated(tmp_path: Path) -> None:
    """`samples_many` gives each epoch's segments end to end, a `concat` view included, with `len + 1` offsets."""
    store = thought_embeddings.Store(tmp_path / 'store')
    view.synthetic(store, 'reading', 'data')
    reading = view.View(store, 'data')

    for policy in ('all', 'concat'):
        epochs = reading.epochs('fixation', 'eeg', policy=policy)
        rows = np.array([cast('int', epochs.row(index)) for index in range(len(epochs))], dtype=np.uint32)
        samples, offsets = epochs.samples_many(rows)
        expected = [np.concatenate(epochs.samples(int(row))) for row in rows]

        assert offsets.shape == (len(rows) + 1,) and offsets[0] == 0
        np.testing.assert_array_equal(offsets, np.cumsum([0, *[len(each) for each in expected]]))
        assert samples.dtype == np.float32 and samples.shape[1] == expected[0].shape[1]

        for at, each in enumerate(expected):
            np.testing.assert_array_equal(samples[offsets[at] : offsets[at + 1]], each)

    # The rest reads the `concat` view, which the store hands back from the loop's last pass.
    epochs = reading.epochs('fixation', 'eeg', policy='concat')
    rows = np.array([cast('int', epochs.row(index)) for index in range(len(epochs))], dtype=np.uint32)

    assert max(len(epochs.samples(int(row))) for row in rows) > 1, 'a concat epoch has segments'

    # Other index types, a copy not a view, and no rows.
    shuffled = rows[::-1]
    again, _ = epochs.samples_many(shuffled.astype(np.int64))

    assert again.flags['OWNDATA'] or again.base is not None
    assert epochs.samples_many([])[1].tolist() == [0]

    with pytest.raises(IndexError):
        epochs.samples_many([0, 4_000_000])


def test_texts_equals_text_per_id(trials: view.View, frame: view.Frame) -> None:
    """`texts` answers each id as `text` does, `None` where the dataset has no text."""
    ids = np.concatenate([frame.pack(frame.all[:6]).texts, np.array([123456789], dtype=np.uint64)])

    assert trials.texts(ids) == [trials.text(int(each)) for each in ids]
    assert trials.texts(ids)[-1] is None
    assert trials.texts(ids)[0] is not None
    assert trials.texts([]) == []


def zuco_paths(zuco: ir.Dataset) -> list[Path]:
    """The recordings' directories.

    Args:
        zuco (ir.Dataset): The dataset.

    Returns:
        list[Path]: Each recording's root.
    """
    return [cast('Path', entry.root) for entry in zuco.recordings]


def test_open_recordings_equals_open_recording_in_order(zuco: ir.Dataset) -> None:
    """One call opens every recording, and each description is `open_recording`'s, in the order of the paths."""
    paths = zuco_paths(zuco)

    assert _native.ir.open_recordings(paths) == [_native.ir.open_recording(path) for path in paths]
    assert _native.ir.open_recordings(paths[::-1]) == [_native.ir.open_recording(path) for path in paths[::-1]]
    assert _native.ir.open_recordings([]) == []


def test_open_recordings_reports_the_lowest_failing_index(zuco: ir.Dataset, tmp_path: Path) -> None:
    """With bad paths at 1 and 3 the error names the one at 1, every time."""
    good = zuco_paths(zuco)
    bad = [tmp_path / 'first-bad', tmp_path / 'second-bad']
    paths = [good[0], bad[0], good[1], bad[1]]

    for _ in range(ROUNDS):
        with pytest.raises(thought_embeddings.ir.IrError) as error:
            _native.ir.open_recordings(paths)

        assert 'first-bad' in str(error.value)
        assert 'second-bad' not in str(error.value)


def test_open_all_returns_the_held_recordings(zuco: ir.Dataset) -> None:
    """`open_all()[i]` is `recording(i)`, and a recording held before stays the same object."""
    held = zuco.recording(1)
    everything = zuco.open_all()

    assert len(everything) == len(zuco.recordings)
    assert everything[1] is held
    assert all(everything[index] is zuco.recording(index) for index in range(len(everything)))
    assert zuco.open_all() == everything or all(a is b for a, b in zip(zuco.open_all(), everything, strict=True))


def test_open_all_by_two_threads_opens_each_recording_once(zuco: ir.Dataset) -> None:
    """Two threads asking for every recording at once are handed the same objects."""
    results: list[tuple[ir.Recording, ...]] = []

    def ask() -> None:
        results.append(zuco.open_all())

    threads = [threading.Thread(target=ask) for _ in range(2)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    first, second = results

    assert all(a is b for a, b in zip(first, second, strict=True))


def test_status_many_equals_status_per_name(shared_demo: the.DemoWorkspace) -> None:
    """One registry lookup gives each model's state as `status` does, in the order asked, a repeated name included."""
    store = the.Store(shared_demo.store)

    with inside(shared_demo):
        names = [entry.name for entry in the.models.registry()]
        asked = [*names, *reversed(names), names[0]]

        assert the.models.status_many(store, asked) == tuple(the.models.status(store, name) for name in asked)
        assert the.models.status_many(store, []) == ()

        with pytest.raises(the.models.ModelError, match='no-such-model'):
            the.models.status_many(store, [names[0], 'no-such-model'])


def test_put_many_equals_put_bytes_in_order(tmp_path: Path) -> None:
    """Every buffer type gives the key `put_bytes` gives for its bytes, in order, with outcomes as serial puts."""
    many = the.Store(tmp_path / 'many')
    one = the.Store(tmp_path / 'one')
    array = np.arange(12, dtype=np.float32).reshape(3, 4)
    items: list[tuple[str, str, object, str]] = [
        ('demo.note', 'a.txt', b'one', '{}'),
        ('demo.note', 'b/c.txt', bytearray(b'two'), '{"n": 1}'),
        ('demo.note', 'd.txt', memoryview(b'three'), '{}'),
        ('demo.array', 'e.bin', array, '{}'),
        ('demo.array', 'f.bin', array[:2], '{}'),
    ]

    rows = many.put_many([item if item[3] != '{}' else item[:3] for item in items])  # type: ignore[misc]
    expected = [one.put_bytes(kind, name, bytes(cast('bytes', data)), params) for kind, name, data, params in items]

    assert rows == expected
    assert [outcome for _, outcome in rows] == ['created'] * 5
    assert [outcome for _, outcome in many.put_many(items)] == ['hit'] * 5  # type: ignore[arg-type]
    assert many.put_many([]) == []

    # A generator is an iterable.
    assert many.put_many(('demo.note', 'a.txt', b'one') for _ in range(1)) == [expected[0][0:1] + ('hit',)]


def test_a_repeated_item_is_published_once(tmp_path: Path) -> None:
    """A key that repeats in the list is published once; its later rows say `hit`, as serial puts would."""
    store = the.Store(tmp_path / 'store')
    items = [('demo.note', 'a.txt', b'x'), ('demo.note', 'a.txt', bytearray(b'x')), ('demo.note', 'a.txt', b'y')]

    rows = store.put_many(items)

    assert [outcome for _, outcome in rows] == ['created', 'hit', 'created']
    assert rows[0][0] == rows[1][0] != rows[2][0]
    assert len(store.keys()) == 2

    serial_store = the.Store(tmp_path / 'serial')

    assert rows == [serial_store.put_bytes(kind, name, bytes(cast('bytes', data))) for kind, name, data in items]


def test_a_bad_item_publishes_nothing(tmp_path: Path) -> None:
    """One bad item, a name, parameters or a buffer, refuses the whole call before anything is published."""
    store = the.Store(tmp_path / 'store')
    good = ('demo.note', 'a.txt', b'one')

    with pytest.raises(the.store.StoreError):
        store.put_many([good, ('demo.note', '../escape.txt', b'x')])

    with pytest.raises(the.store.StoreError):
        store.put_many([good, ('demo.note', 'b.txt', b'x', 'not json')])

    with pytest.raises(TypeError, match='C-contiguous'):
        store.put_many([good, ('demo.note', 'c.txt', np.arange(8, dtype=np.float32)[::2])])

    with pytest.raises(TypeError, match='kind, name, data'):
        store.put_many([good, ('demo.note', 'd.txt')])  # type: ignore[list-item]

    assert store.keys() == []


def test_a_fired_cancel_stops_put_many(tmp_path: Path) -> None:
    """A `Cancel` that has fired makes the call raise and publish nothing."""
    store = the.Store(tmp_path / 'store')
    cancel = the.Cancel()
    cancel.cancel()

    with pytest.raises(the.store.StoreError, match='cancel'):
        store.put_many([('demo.note', 'a.txt', b'one')], cancel=cancel)

    assert store.keys() == []
    assert store.put_many([('demo.note', 'a.txt', b'one')], cancel=the.Cancel())[0][1] == 'created'


def sweep(trials: view.View, store: the.Store, **kwargs: object) -> the.verdict.FloorSweep:
    """The floors of the trial cohort's folds.

    Args:
        trials (view.View): The view.
        store (the.Store): The store the floors are kept in.
        **kwargs (object): The `floors_over` options.

    Returns:
        the.verdict.FloorSweep: The sweep.
    """
    epochs, _, masks, splits, frame, _ = serial(trials)

    return the.verdict.floors_over(trials, frame, masks, splits, store=store, resamples=60, **kwargs)  # type: ignore[arg-type]


def test_floors_over_two_folds_equals_each_fold_alone(tmp_path: Path) -> None:
    """Two folds in one call give the cards, outcomes and readings that each fold alone gives in a store of its own."""
    stores = [cohort(tmp_path, name) for name in ('both', 'first', 'second')]
    both, first, second = (view.View(store, 'data') for store in stores)

    together = sweep(both, stores[0], folds=[0, 1])
    alone = [sweep(first, stores[1], folds=[0]), sweep(second, stores[2], folds=[1])]

    assert [fold.fold for fold in together.folds] == [0, 1]

    for fold, single in zip(together.folds, (alone[0].folds[0], alone[1].folds[0]), strict=True):
        assert (fold.fold, fold.held_out, fold.readings) == (single.fold, single.held_out, single.readings)
        assert fold.cards == single.cards
        assert fold.outcomes == single.outcomes
        assert (fold.hits, fold.made) == (single.hits, single.made)

    assert list(together.folds[0].cards) == ['length:0', 'length:1', 'length:2', 'position']


def test_a_second_floors_over_makes_nothing(tmp_path: Path) -> None:
    """The same sweep again finds every floor in the store: `made` is 0 and every outcome is `hit`."""
    store = cohort(tmp_path, 'store')
    trials = view.View(store, 'data')

    cold = sweep(trials, store)
    warm = sweep(trials, store)

    assert sum(fold.made for fold in cold.folds) == sum(len(fold.cards) for fold in cold.folds) > 0
    assert [fold.made for fold in warm.folds] == [0] * len(warm.folds)
    assert all(set(fold.outcomes) == {'hit'} and fold.hits == len(fold.cards) for fold in warm.folds)
    assert [fold.cards for fold in warm.folds] == [fold.cards for fold in cold.folds]


def test_floors_over_spreads_only_past_one_fold(tmp_path: Path) -> None:
    """One fold has no spread; two or more have one per floor."""
    store = cohort(tmp_path, 'store')
    trials = view.View(store, 'data')

    assert sweep(trials, store, folds=[0]).spreads == {}

    spread = sweep(trials, store, folds=[0, 1]).spreads

    assert list(spread) == ['length:0', 'length:1', 'length:2', 'position']
    assert all(summary.folds == 2 for summary in spread.values())


@dataclass(frozen=True, slots=True)
class Finished:
    """A demo workspace with one evaluated run of a one-fold plan.

    Attributes:
        demo: The workspace.
        store: Its store.
        plan: The plan.
    """

    demo: the.DemoWorkspace
    store: the.Store
    plan: the.train.Plan


# Trained once for the module on the CPU: the tests read the plan and change nothing it holds.
@pytest.fixture(scope='module')
def finished(tmp_path_factory: pytest.TempPathFactory) -> Finished:
    """One run of the demo experiment, trained and evaluated through the public calls.

    Args:
        tmp_path_factory (pytest.TempPathFactory): pytest's session-wide scratch directories.

    Returns:
        Finished: The workspace, its store and the plan.
    """
    demo = the.demo_workspace(tmp_path_factory.mktemp('plans'))
    store = the.Store(demo.store)

    with inside(demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[1])
        the.train.run(store, plan[0], device='flex')

    return Finished(demo=demo, store=store, plan=plan)


def test_plan_summaries_equal_summary_per_label(finished: Finished) -> None:
    """Each label's groups and `unscored` are what `runs.summary` gives for it alone, in the order given."""
    labels = ['text', 'no-such-gallery', 'text']

    summaries = the.verdict.plan_summaries(finished.store, finished.plan.key, labels=iter(labels))

    assert list(summaries) == ['text', 'no-such-gallery']

    for label, summary in summaries.items():
        alone = the.runs.summary(finished.store, finished.plan.key, label=label)

        assert list(summary) == list(alone)
        assert summary.unscored == alone.unscored
        assert all(str(summary[key]) == str(alone[key]) for key in alone)
        assert all(summary[key].subjects == alone[key].subjects for key in alone)

    assert summaries['no-such-gallery'].unscored[0]['kind'] == 'no_card'

    with pytest.raises(TypeError, match='labels'):
        the.verdict.plan_summaries(finished.store, finished.plan.key, labels='text')  # type: ignore[arg-type]


def test_plan_summaries_read_each_report_once(finished: Finished) -> None:
    """The reports read are the cells' own, once each, whether one label is asked for or five."""
    script = (
        'import logging, sys, thought_embeddings as the\n'
        'class Count(logging.Handler):\n'
        '    reads = 0\n'
        '    def emit(self, record):\n'
        '        Count.reads += "reading a plan cell" in record.getMessage()\n'
        'logging.getLogger("thought_embeddings").addHandler(Count())\n'
        'logging.getLogger("thought_embeddings").setLevel(logging.DEBUG)\n'
        'the.init_logging("DEBUG")\n'
        'store = the.Store(sys.argv[1])\n'
        'the.verdict.plan_summaries(store, sys.argv[2], labels=sys.argv[3:])\n'
        'print(Count.reads)\n'
    )
    environment = {name: value for name, value in os.environ.items() if name != 'THE_LOG'}

    def reads(labels: list[str]) -> int:
        result = subprocess.run(
            [sys.executable, '-c', script, str(finished.store.root), finished.plan.key, *labels],
            capture_output=True,
            text=True,
            check=True,
            env=environment,
            timeout=300,
        )

        return int(result.stdout.splitlines()[-1])

    one = reads(['text'])

    assert one == 1, 'the plan has one cell with a report'
    assert reads(['text', 'a', 'b', 'c', 'd']) == one


def awaited_names() -> list[tuple[str, str]]:
    """Every `run_cancellable` or `run_body` call of the binding's sources with a literal label.

    Returns:
        list[tuple[str, str]]: The file, relative to the sources, and the label of each call.
    """
    sites = []

    for path in sorted(SRC.rglob('*.rs')):
        text = path.read_text()

        for match in re.finditer(r'(?:run_cancellable|run_body)\(\s*(?:py\s*,\s*)?"([^"]*)"', text):
            sites.append((path.relative_to(SRC).as_posix(), match.group(1)))

    return sites


def named(dotted: str) -> object:
    """The `the.aio` function a dotted name stands for.

    Args:
        dotted (str): `area.name`, or `name` for the top level.

    Returns:
        object: The function; an `AttributeError` when `the.aio` has none.
    """
    area, _, name = dotted.rpartition('.')
    owner = getattr(the.aio, area) if area else the.aio

    return getattr(owner, name)


def test_every_cancellable_call_has_an_aio_name() -> None:
    """Every call that runs on a cancellable worker is awaitable from `the.aio`, or private with its reason."""
    missing = []

    for site in awaited_names():
        if site not in CANCELLABLE:
            missing.append(f'{site[0]}: "{site[1]}" has no entry in the table')
            continue

        for dotted in CANCELLABLE[site] or ():
            try:
                named(dotted)
            except AttributeError:
                missing.append(f'{site[0]}: "{site[1]}" should be awaited as the.aio.{dotted}, which does not exist')

    found = set(awaited_names())
    stale = [site for site in CANCELLABLE if site not in found]

    assert not missing, '\n'.join(missing)
    assert not stale, f'table entries without a call: {stale}'
    assert len(CANCELLABLE) == len(found)


def test_every_cancel_keyword_has_its_start_twin() -> None:
    """The calls of this stage each have a keyword-only `cancel` and a `start_` twin of the same signature."""
    pairs = [
        (view.View, ('epochs', 'nan', 'masks', 'splits', 'frame', 'prepare')),
        (view.Frame, ('fold', 'folds', 'fit', 'band_power')),
        (the.store.Store, ('put_many', 'verify_many')),
    ]

    for owner, names in pairs:
        for name in names:
            call, start = getattr(owner, name), getattr(owner, f'start_{name}')

            assert call.__text_signature__ == start.__text_signature__, name

    for module, names in ((_native.verdict, ('score', 'loso', 'floors', 'floors_over', 'plan_summaries')),):
        for name in names:
            assert getattr(module, name).__text_signature__ == getattr(module, f'start_{name}').__text_signature__, name


def test_awaited_forms_equal_the_sync_forms(tmp_path: Path) -> None:
    """`the.aio` forms of `View.prepare`, `Store.put_many` and `floors_over` give what the sync calls give."""
    sync_store, async_store = cohort(tmp_path, 'sync'), cohort(tmp_path, 'async')
    sync_view, async_view = view.View(sync_store, 'data'), view.View(async_store, 'data')

    prepared = sync_view.prepare('trial', 'eeg', unit='trial', folds='all', transform='zscore')
    awaited = asyncio.run(
        the.aio.view.prepare(async_view, 'trial', 'eeg', unit='trial', folds='all', transform='zscore')
    )

    assert [(each.fold, each.frame.id, each.fitted.key if each.fitted else None) for each in awaited.folds] == [
        (each.fold, each.frame.id, each.fitted.key if each.fitted else None) for each in prepared.folds
    ]
    assert awaited.epochs.key == prepared.epochs.key

    items = [('demo.note', 'a.txt', b'one'), ('demo.note', 'b.txt', bytearray(b'two'))]

    assert asyncio.run(the.aio.store.put_many(the.Store(tmp_path / 'put-async'), items)) == the.Store(
        tmp_path / 'put-sync'
    ).put_many(items)

    swept = sweep(sync_view, sync_store)
    epochs, _, masks, splits, frame, _ = serial(async_view)
    waited = asyncio.run(the.aio.verdict.floors_over(async_view, frame, masks, splits, store=async_store, resamples=60))

    assert [fold.cards for fold in waited.folds] == [fold.cards for fold in swept.folds]
    assert waited.spreads.keys() == swept.spreads.keys()


def test_a_shared_cancel_is_not_fired_by_one_await(tmp_path: Path) -> None:
    """Two awaited puts on one `Cancel`: cancelling one task never fires the shared flag, and the other completes."""
    store = the.Store(tmp_path / 'store')
    shared = the.Cancel()
    items = [('demo.note', f'{index}.txt', bytes([index]) * 4096) for index in range(32)]

    async def both() -> object:
        first = asyncio.create_task(the.aio.store.put_many(store, items, cancel=shared))
        second = asyncio.create_task(the.aio.store.put_many(store, items, cancel=shared))
        first.cancel()

        with contextlib.suppress(asyncio.CancelledError):
            await first

        return await second

    rows = cast('list[tuple[str, str]]', asyncio.run(both()))

    assert len(rows) == len(items)
    assert not shared.cancelled
