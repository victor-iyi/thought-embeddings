"""Tests for `thought_embeddings.view`: the Rust views from Python, against the NumPy IR reader and SciPy."""

import ctypes
import json
import os
import subprocess
import sys
import typing
from math import ceil
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pytest
from scipy.signal import resample_poly
from test_verdict import mismatches

import thought_embeddings
from thought_embeddings import _native, ir, view


@pytest.fixture(scope='module')
def cohort_store(tmp_path_factory: pytest.TempPathFactory) -> thought_embeddings.Store:
    """A store holding the synthetic five-subject trial cohort under `trials`, built once for the module.

    The cohort is cued trials with class labels, one continuous 64-channel EEG span at 1 kHz per subject, no gaze.

    Args:
        tmp_path_factory (pytest.TempPathFactory): pytest's session-wide scratch directories.

    Returns:
        thought_embeddings.Store: The store.
    """
    store = thought_embeddings.Store(tmp_path_factory.mktemp('trials') / 'store')
    view.synthetic(store, 'trial_cohort', 'trials')
    view.synthetic(store, 'reading', 'reading')

    return store


@pytest.fixture
def trials(cohort_store: thought_embeddings.Store) -> view.View:
    """The trial cohort's view, every recording selected.

    Args:
        cohort_store (thought_embeddings.Store): The store holding the cohort.

    Returns:
        view.View: The view.
    """
    return view.View(cohort_store, 'trials')


@pytest.fixture
def dataset(cohort_store: thought_embeddings.Store) -> ir.Dataset:
    """The trial cohort as the NumPy IR reader sees it: the independent side of each comparison.

    Args:
        cohort_store (thought_embeddings.Store): The store holding the cohort.

    Returns:
        ir.Dataset: The dataset.
    """
    found = ir.dataset(cohort_store, 'trials')

    assert found is not None

    return found


def folded(trials: view.View, reference: str = 'native', rate: float | None = None) -> view.Frame:
    """The trial epochs read as asked, in fold 0 of a leave-one-subject-out split over trials.

    Args:
        trials (view.View): The trial cohort's view.
        reference (str): The frame's reference.
        rate (float | None): The frame's rate, or None for the recordings' own.

    Returns:
        view.Frame: The frame in fold 0.
    """
    epochs = trials.epochs('trial', trials.stream('neural'))
    masks = trials.masks(epochs, 'trial')
    splits = trials.splits('loso', 'trial')

    return trials.frame(epochs, reference=reference, rate=rate).fold(masks, splits, 0)


def test_a_view_is_built_once_and_its_tables_are_read_only_arrays_without_a_copy(trials: view.View) -> None:
    """Epochs are built on the first call and found on the second; their tables are views of the mapped artifact."""
    first = trials.epochs('trial', 'eeg', policy='first')
    again = trials.epochs('trial', 'eeg', policy='first')

    assert (first.outcome, again.outcome, first.key) == ('created', 'hit', again.key)
    assert first.spec['policy'] == 'first'

    table = first.table

    assert table.dtype == np.int64 and table.shape == (len(first), len(view.EPOCH_COLUMNS))
    assert not table.flags.writeable
    assert np.shares_memory(table, first.table), 'both arrays read the one mapped file'

    with pytest.raises(ValueError, match='read-only'):
        table[0, 0] = 1


class _PyBuffer(ctypes.Structure):
    """CPython's `Py_buffer`, as `PyObject_GetBuffer` fills it."""

    _fields_: typing.ClassVar = [
        ('buf', ctypes.c_void_p),
        ('obj', ctypes.c_void_p),
        ('len', ctypes.c_ssize_t),
        ('itemsize', ctypes.c_ssize_t),
        ('readonly', ctypes.c_int),
        ('ndim', ctypes.c_int),
        ('format', ctypes.c_char_p),
        ('shape', ctypes.POINTER(ctypes.c_ssize_t)),
        ('strides', ctypes.POINTER(ctypes.c_ssize_t)),
        ('suboffsets', ctypes.POINTER(ctypes.c_ssize_t)),
        ('internal', ctypes.c_void_p),
    ]


PYBUF_ND: Final[int] = 0x0008
"""A request for the shape without the format: what a contiguous read-only consumer asks for."""

PYBUF_STRIDES: Final[int] = 0x0010 | PYBUF_ND
"""A request for the shape and the strides without the format."""


def test_a_buffer_asked_for_its_shape_without_its_format_keeps_its_item_size(trials: view.View) -> None:
    """Shape times item size is the length whatever the consumer asks for, as CPython's buffer contract says."""
    table = trials.epochs('trial', 'eeg').table
    exporter = table.base.obj if isinstance(table.base, memoryview) else table.base

    assert type(exporter).__name__ == '_Buffer'

    get, release = ctypes.pythonapi.PyObject_GetBuffer, ctypes.pythonapi.PyBuffer_Release
    get.argtypes = [ctypes.py_object, ctypes.POINTER(_PyBuffer), ctypes.c_int]
    release.argtypes = [ctypes.POINTER(_PyBuffer)]

    for flags in (PYBUF_ND, PYBUF_STRIDES):
        filled = _PyBuffer()

        assert get(exporter, ctypes.byref(filled), flags) == 0

        try:
            shape = [filled.shape[at] for at in range(filled.ndim)]

            assert filled.format is None, 'no format was asked for'
            assert shape == list(table.shape)
            assert filled.itemsize == table.itemsize == 8
            assert filled.len == int(np.prod(shape)) * filled.itemsize
        finally:
            release(ctypes.byref(filled))


# Run in a fresh process, which can ask for the store's TRACE events: a build logs one as the store hashes the files it
# made, before they are published.
CTRL_C_DURING_VIEW_BUILDS = """
import _thread, json, logging, threading, time
import thought_embeddings
from thought_embeddings import view

store = thought_embeddings.Store({store})
view.synthetic(store, 'trial_cohort', 'trials')
chosen = view.View(store, 'trials')
caller = threading.get_ident()
seen = {{'off_thread': [], 'finished': 0}}


class InterruptOn(logging.Handler):
    def __init__(self):
        super().__init__()
        self.pressed = False

    def emit(self, record):
        message = record.getMessage()

        if message.startswith('hashing a stored file') and not self.pressed:
            self.pressed = True
            seen['off_thread'].append(record.thread != caller)
            # Ctrl-C now, then hold the build so the interrupt lands before it has published anything.
            _thread.interrupt_main()
            time.sleep({hold})
        elif 'already finished' in message:
            seen['finished'] += 1


thought_embeddings.init_logging('TRACE')
logger = logging.getLogger('thought_embeddings')
logger.setLevel(1)


def interrupted(build):
    handler = InterruptOn()
    logger.addHandler(handler)

    try:
        build()
        outcome = 'returned'
    except KeyboardInterrupt:
        outcome = 'interrupted'
    finally:
        logger.removeHandler(handler)

    return outcome


outcomes, again = [], []
outcomes.append(interrupted(lambda: chosen.epochs('trial', 'eeg')))
epochs = chosen.epochs('trial', 'eeg')
again.append(epochs.outcome)
frame = chosen.frame(epochs)
outcomes.append(interrupted(lambda: frame.fit('zscore')))
again.append(frame.fit('zscore').outcome)
outcomes.append(interrupted(lambda: frame.band_power()))
again.append(frame.band_power().outcome)
print(json.dumps({{'outcomes': outcomes, 'again': again, **seen}}))
"""
"""A script that presses Ctrl-C as each of three view builds publishes, and reports what happened, as one line."""


def test_ctrl_c_stops_a_view_build_and_the_view_builds_again_after(tmp_path: Path) -> None:
    """Epochs, a fit and band power each run off the calling thread, so Ctrl-C reaches them and the view goes on."""
    script = CTRL_C_DURING_VIEW_BUILDS.format(store=repr(str(tmp_path / 'store')), hold=1.0)
    environment = os.environ | {'THE_LOG': 'warn,the_store::reads=trace,the_py=info'}

    done = subprocess.run(
        [sys.executable, '-c', script], capture_output=True, text=True, check=False, env=environment, timeout=300
    )

    assert done.returncode == 0, done.stderr

    report = json.loads(done.stdout.splitlines()[-1])

    assert report['outcomes'] == ['interrupted', 'interrupted', 'interrupted'], 'Ctrl-C reached each call'
    assert report['off_thread'] == [True, True, True], 'each build ran on a thread other than its caller'
    # The interrupt lands as the store publishes, after the last point a build looks at its token: each build had
    # finished, so its work stands and is found again, and the view goes on building.
    assert report['finished'] == 3, 'each build is reported as already finished'
    assert report['again'] == ['hit', 'hit', 'hit']


def test_an_epochs_samples_are_the_rows_its_segments_name(trials: view.View, dataset: ir.Dataset) -> None:
    """Each segment's samples are the rows of the part its row of the segments table names, as NumPy maps them."""
    epochs = trials.epochs('trial', 'eeg')

    for index in (0, 11, len(epochs) - 1):
        row = epochs.row(index)

        assert row is not None

        recording, _, first, count, rows = epochs.table[row]
        samples = epochs.samples(row)

        assert len(samples) == count == 1
        assert samples[0].shape == (rows, 64)

        _, _, part, start, length = epochs.segments[first]
        mapped = dataset.recording(int(recording)).part('eeg', int(part))

        np.testing.assert_array_equal(samples[0], mapped[start : start + length])


def test_a_fold_gives_every_epoch_one_role_and_packs_each_one_whole(trials: view.View) -> None:
    """The roles partition the fold's epochs, and a packed epoch is its samples, end to end, unpadded."""
    frame = folded(trials)
    roles = {name: frame.role(name) for name in view.ROLES}

    assert sum(len(rows) for rows in roles.values()) == len(frame.all)
    assert not set(roles['train'].tolist()) & set(roles['test'].tolist())

    epochs = trials.epochs('trial', 'eeg')
    batch = frame.pack(roles['test'])

    assert len(batch) == len(roles['test']) and batch.basis is None
    assert batch.offsets[-1] == batch.samples.shape[0] == frame.lengths[roles['test']].sum()
    assert set(batch.roles.tolist()) == {view.ROLES.index('test')}

    for i, row in enumerate(roles['test'][:3]):
        np.testing.assert_array_equal(batch.samples[batch.offsets[i] : batch.offsets[i + 1]], epochs.samples(row)[0])

    subjects = {frame.subjects[s] for s in batch.subjects.tolist()}
    held_out = trials.splits('loso', 'trial').folds[0]['held_out']

    assert subjects == {held_out}
    assert trials.text(int(batch.texts[0])) in {'alpha', 'beta', 'gamma', 'delta'}


def test_a_zscore_fits_the_training_samples_as_numpy_does(trials: view.View) -> None:
    """The fit's means and scales are NumPy's over the training rows; packed through it they are standardised."""
    frame = folded(trials)
    fit = frame.fit('zscore')
    train = frame.role('train')

    assert (fit.basis, fit.outcome, fit.frame) == ('train_split', 'created', frame.id)

    raw = frame.pack(train).samples.astype(np.float64)

    np.testing.assert_allclose(fit.shift(), raw.mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(fit.matrix(), 1 / raw.std(axis=0), rtol=1e-6)

    standard = frame.pack(train, fit).samples.astype(np.float64)

    np.testing.assert_allclose(standard.mean(axis=0), 0, atol=1e-3)
    np.testing.assert_allclose(standard.std(axis=0), 1, atol=1e-3)
    assert frame.fit('zscore').outcome == 'hit'


def test_a_fit_is_refused_in_another_fold(trials: view.View) -> None:
    """A fit carries its frame: packing with it in another fold raises."""
    epochs = trials.epochs('trial', 'eeg')
    masks = trials.masks(epochs, 'trial')
    splits = trials.splits('loso', 'trial')
    first = trials.frame(epochs).fold(masks, splits, 0)
    second = trials.frame(epochs).fold(masks, splits, 1)

    with pytest.raises(view.ViewError, match='made in frame'):
        second.pack(second.role('train')[:4], first.fit('zscore'))


def test_alignment_per_subject_sees_the_held_out_subject_and_whitens(trials: view.View) -> None:
    """Euclidean alignment fits every subject on its own epochs (enrollment) and leaves identity-like covariance."""
    frame = folded(trials, reference='average')
    fit = frame.fit('euclidean')

    assert fit.basis == 'enrollment' and len(fit.groups) == len(frame.subjects)
    assert fit.matrix(0).shape == (64, 64)

    batch = frame.pack(frame.role('test'), fit)
    covariance = np.zeros((64, 64))

    for i in range(len(batch)):
        epoch = batch.samples[batch.offsets[i] : batch.offsets[i + 1]].astype(np.float64)
        covariance += epoch.T @ epoch / len(epoch)

    covariance /= len(batch)

    # The synthetic samples span one direction once the average is removed, so whitening leaves a projector.
    np.testing.assert_allclose(covariance @ covariance, covariance, atol=1e-4)
    assert np.trace(covariance) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize(
    ('dataset', 'rate', 'up', 'down'),
    [
        ('trials', 250, 1, 4),
        ('trials', 400, 2, 5),
        ('trials', 1500, 3, 2),
        ('reading', 200, 2, 5),
        ('reading', 750, 3, 2),
    ],
)
def test_resampling_matches_scipy_resample_poly_over_each_span(
    cohort_store: thought_embeddings.Store, dataset: str, rate: int, up: int, down: int
) -> None:
    """Every epoch at the new rate is what SciPy's `resample_poly` makes of its span, from its first row on.

    An epoch's first row is the first whose instant falls in it, and its row count follows from its length alone; on
    these fixtures that is the slice between the instants of its two ends. `trials` is one continuous span per
    recording; `reading` has a span per sentence, starting part-way into its part, with fixation epochs inside.
    """
    chosen = view.View(cohort_store, dataset)
    epochs = chosen.epochs('trial' if dataset == 'trials' else 'fixation', 'eeg')
    frame = chosen.frame(epochs, rate=rate)
    reader = ir.dataset(cohort_store, dataset)

    assert reader is not None and frame.rate_hz == rate

    batch = frame.pack(frame.all)
    resampled: dict[tuple[int, int], np.ndarray] = {}

    for i, row in enumerate(frame.all):
        recording, _, first, count, _ = epochs.table[row]
        pieces = []

        for _, span, _, start, length in epochs.segments[first : first + count]:
            key = (int(recording), int(span))

            if key not in resampled:
                whole = reader.recording(key[0]).span('eeg', key[1]).astype(np.float64)
                resampled[key] = resample_poly(whole, up, down, axis=0)

            offset = int(start - reader.recording(key[0]).spans('eeg')[key[1]][1])
            pieces.append(resampled[key][ceil(offset * up / down) : ceil((offset + length) * up / down)])

        expected = np.concatenate(pieces)
        packed = batch.samples[batch.offsets[i] : batch.offsets[i + 1]]

        np.testing.assert_allclose(packed, expected, rtol=1e-6, atol=1e-6 * max(np.abs(expected).max(), 1.0))


# Native, the synthetic samples span two directions whose eigenvalues are about 1e9 apart, so both solvers lose
# digits on the small one: entries agree to a share of the largest. The common average leaves one well-conditioned
# direction, checked tightly.
@pytest.mark.parametrize(('reference', 'tolerance'), [('native', 1e-3), ('average', 1e-5)])
def test_alignment_matches_a_numpy_inverse_square_root_of_the_mean_epoch_covariance(
    trials: view.View, reference: str, tolerance: float
) -> None:
    """Each subject's matrix is NumPy's `mean(X^T X / T)^(-1/2)` over its epochs, small directions dropped."""
    frame = folded(trials, reference=reference)
    fit = frame.fit('euclidean')
    rows = np.sort(np.concatenate([frame.role(name) for name in view.ROLES]))
    raw = frame.pack(rows)

    for subject in range(len(frame.subjects)):
        covariance = np.zeros((64, 64))
        selected = np.flatnonzero(raw.subjects == subject)

        for i in selected:
            epoch = raw.samples[raw.offsets[i] : raw.offsets[i + 1]].astype(np.float64)
            covariance += epoch.T @ epoch / len(epoch)

        values, vectors = np.linalg.eigh(covariance / len(selected))
        weights = np.where(values > values.max() * 1e-12, 1 / np.sqrt(np.clip(values, 1e-300, None)), 0)
        expected = (vectors * weights) @ vectors.T
        group = int(np.flatnonzero(fit.groups == subject)[0])

        np.testing.assert_allclose(fit.matrix(group), expected, rtol=0, atol=tolerance * np.abs(expected).max())


def test_a_reused_batch_keeps_its_buffers_even_while_the_last_steps_arrays_are_held(trials: view.View) -> None:
    """Packing into `out` refills a buffer no array holds, so a loop keeping the last step's arrays allocates none."""
    frame = folded(trials)
    train = frame.role('train')
    batch = frame.pack(train[:6])
    addresses = {batch.samples.ctypes.data}

    for step in range(1, 7):
        kept = batch.samples
        before = kept.copy()

        # Fewer rows than the first step, so no buffer needs to grow.
        assert frame.pack(train[step : step + 3], out=batch) is batch

        np.testing.assert_array_equal(kept, before)
        assert not np.shares_memory(kept, batch.samples)
        addresses.add(batch.samples.ctypes.data)

    assert len(addresses) <= 3, 'the batch cycles through at most three buffers'


def test_rows_are_taken_as_a_uint32_or_int64_array_or_any_ints(trials: view.View) -> None:
    """Rows from a frame's own arrays, from NumPy's default integers and from a list of ints pack the same."""
    frame = folded(trials)
    rows = frame.role('validation')[:5]
    packed = frame.pack(rows).samples

    np.testing.assert_array_equal(frame.pack(rows.astype(np.int64)).samples, packed)
    np.testing.assert_array_equal(frame.pack(rows.tolist()).samples, packed)

    with pytest.raises(OverflowError):
        frame.pack(np.array([-1], dtype=np.int64))


def test_requests_that_cannot_be_met_raise_with_the_choices(
    trials: view.View, cohort_store: thought_embeddings.Store
) -> None:
    """Closed names are checked in Python; a view's own refusals raise `ViewError`."""
    with pytest.raises(ValueError, match='choose one of'):
        trials.epochs('trial', 'eeg', policy='most')  # pyright: ignore[reportArgumentType]

    with pytest.raises(view.ViewError, match='no gaze stream'):
        trials.stream('gaze')

    with pytest.raises(view.ViewError, match='not among the kept'):
        trials.frame(trials.epochs('trial', 'eeg'), reference='Cz')

    with pytest.raises(ValueError, match='shrinkage'):
        trials.frame(trials.epochs('trial', 'eeg')).fit('zscore', shrinkage=0.5)

    with pytest.raises(view.ViewError, match='is not built'):
        view.View(cohort_store, 'nothing')


def fft_len(n: int, tail: int) -> int:
    """The smallest length of the form `2^a 3^b 5^c` at or above `2 n` and `n + tail`, as the Rust kernel pads to.

    Args:
        n (int): The run's rows.
        tail (int): The rows the filter's tail needs.

    Returns:
        int: The transform's length.
    """
    length = max(2 * n, n + tail, 2)

    while True:
        rest = length

        for factor in (2, 3, 5):
            while rest % factor == 0:
                rest //= factor

        if rest == 1:
            return length

        length += 1


def envelope(span: np.ndarray, rate: float, low: float, high: float, transition: float) -> np.ndarray:
    """One band's analytic envelope of a whole run, by NumPy: demeaned, padded FFT, raised-cosine band-pass, Hilbert.

    Args:
        span (np.ndarray): `(rows, channels)` samples.
        rate (float): The sampling rate, in Hz.
        low (float): The band's lowest frequency.
        high (float): The band's highest frequency.
        transition (float): How far outside each edge the gain falls to zero, in Hz.

    Returns:
        np.ndarray: `(rows, channels)` envelope.
    """
    rows = len(span)
    length = fft_len(rows, ceil(4 * rate / transition))
    hz = np.arange(length // 2 + 1) * rate / length
    past = np.where(hz < low, low - hz, np.where(hz > high, hz - high, 0.0))
    gain = np.where(past == 0, 1.0, np.where(past < transition, 0.5 * (1 + np.cos(np.pi * past / transition)), 0.0))
    centred = span.astype(np.float64) - span.astype(np.float64).mean(axis=0)
    spectrum = np.fft.rfft(centred, n=length, axis=0) * gain[:, None]
    spectrum[1 : (length + 1) // 2] *= 2
    analytic = np.zeros((length, span.shape[1]), dtype=np.complex128)
    analytic[: length // 2 + 1] = spectrum

    return np.abs(np.fft.ifft(analytic, axis=0)[:rows])


@pytest.mark.parametrize(
    ('dataset', 'measure', 'reference', 'rate'),
    [
        ('trials', 'amplitude', 'native', None),
        ('trials', 'amplitude', 'average', 250),
        ('reading', 'amplitude', 'native', None),
        ('reading', 'power', 'average', None),
    ],
)
def test_band_power_matches_a_numpy_hilbert_envelope_of_each_whole_span(
    cohort_store: thought_embeddings.Store,
    dataset: str,
    measure: Literal['amplitude', 'power'],
    reference: str,
    rate: int | None,
) -> None:
    """Each epoch's value is the mean over its rows of its span's band-passed analytic envelope, as NumPy finds it.

    The span is read as the frame reads it: re-referenced to the common average, or resampled with SciPy, when asked.
    """
    chosen = view.View(cohort_store, dataset)
    epochs = chosen.epochs('trial' if dataset == 'trials' else 'fixation', 'eeg')
    frame = chosen.frame(epochs, reference=reference, rate=rate)
    bands = [('theta', 4.0, 8.0), ('alpha', 8.0, 13.0), ('beta', 13.0, 30.0)]
    power = frame.band_power(bands, measure=measure, transition=1.0)
    reader = ir.dataset(cohort_store, dataset)

    assert reader is not None and power.bands == ['theta', 'alpha', 'beta']
    assert power.values.shape == (len(frame.all), len(frame.channels), 3)
    np.testing.assert_array_equal(power.rows, frame.all)

    eeg = reader.recording(0).streams[reader.recording(0).stream_index('eeg')]
    native = float(eeg.rate_hz) if rate else frame.rate_hz
    up, down = (rate, int(native)) if rate else (1, 1)
    step = np.gcd(up, down)
    up, down = up // step, down // step
    envelopes: dict[tuple[int, int, int], np.ndarray] = {}

    for i, row in enumerate(frame.all):
        recording, _, first, count, _ = epochs.table[row]
        total = np.zeros((len(frame.channels), 3))
        rows = 0

        for _, span, _, start, length in epochs.segments[first : first + count]:
            offset = int(start - reader.recording(int(recording)).spans('eeg')[span][1])
            begin, end = ceil(offset * up / down), ceil((offset + int(length)) * up / down)

            for b, (_, low, high) in enumerate(bands):
                key = (int(recording), int(span), b)

                if key not in envelopes:
                    samples = reader.recording(int(recording)).span('eeg', int(span)).astype(np.float64)

                    # Narrowed to f32 where the frame stores f32: the resampled artifact, and each re-referenced row.
                    if rate:
                        samples = resample_poly(samples, up, down, axis=0).astype(np.float32).astype(np.float64)

                    if reference == 'average':
                        samples = (samples - samples.mean(axis=1, keepdims=True)).astype(np.float32).astype(np.float64)

                    envelopes[key] = envelope(samples, frame.rate_hz, low, high, 1.0)

                piece = envelopes[key][begin:end]
                total[:, b] += (piece**2 if measure == 'power' else piece).sum(axis=0)

            rows += end - begin

        expected = total / rows

        np.testing.assert_allclose(power.values[i], expected, rtol=1e-4, atol=1e-5 * np.abs(expected).max())

    picked = power.take(frame.all[[2, 0]])

    np.testing.assert_array_equal(picked[0], power.of(int(frame.all[2])))
    np.testing.assert_array_equal(picked[1], power.values[0])


# The positioned twin of each plain fixture, with the anchor whose epochs both read.
TWINS = [
    ('reading', 'cap_reading', 'fixation'),
    ('readers', 'cap_readers', 'sentence'),
    ('trial_cohort', 'cap_trial_cohort', 'trial'),
]


def test_the_synthetic_kinds_are_the_nine_the_native_code_lists_in_one_order() -> None:
    """`SyntheticKind` names the kinds the native `synthetic` takes, and a refused kind lists the same nine."""
    kinds = typing.get_args(view.SyntheticKind.__value__)

    assert len(kinds) == 9
    assert kinds[-3:] == ('cap_reading', 'cap_readers', 'cap_trial_cohort')

    with pytest.raises(ValueError, match='choose one of') as refused:
        view.synthetic(thought_embeddings.Store(), 'x', 'y')  # type: ignore[arg-type]

    assert str(refused.value).rsplit('choose one of ', 1)[1].split(', ') == list(kinds)


@pytest.mark.parametrize(('plain', 'positioned', 'anchor'), TWINS)
def test_a_positioned_kind_gives_its_frame_channel_positions_and_the_plain_twin_gives_none(
    tmp_path: Path, plain: str, positioned: str, anchor: str
) -> None:
    """Each `cap_` kind builds, its dataset has the positions capability and its channels have positions."""
    store = thought_embeddings.Store(tmp_path / 'store')

    assert len(view.synthetic(store, positioned, 'positioned')) == 64  # type: ignore[arg-type]
    view.synthetic(store, plain, 'plain')  # type: ignore[arg-type]

    for dataset, positions in (('positioned', True), ('plain', False)):
        index = _native.ir.dataset_index(store, dataset)
        found = ir.dataset(store, dataset)

        assert index is not None
        assert found is not None

        capabilities = index['capabilities']
        stream = next(stream for stream in found.recording(0).streams if stream.kind == 'neural')
        channels = typing.cast('list[dict[str, object]]', stream.montage['channels'])

        assert ('montage.positions' in capabilities) is positions, dataset
        assert (_native.ir.unmet(capabilities, ['montage.positions']) == []) is positions, dataset
        assert all((channel['position'] is not None) is positions for channel in channels), dataset
        assert (stream.montage['positions_source'] != 'none') is positions, dataset


@pytest.mark.parametrize(('plain', 'positioned', 'anchor'), TWINS)
def test_a_positioned_twin_has_the_same_recordings_sample_for_sample(
    tmp_path: Path, plain: str, positioned: str, anchor: str
) -> None:
    """The twin differs from the plain fixture by its montage alone: epochs and packed samples are equal."""
    store = thought_embeddings.Store(tmp_path / 'store')
    view.synthetic(store, positioned, 'positioned')  # type: ignore[arg-type]
    view.synthetic(store, plain, 'plain')  # type: ignore[arg-type]

    seen = []

    for dataset in ('positioned', 'plain'):
        reader = view.View(store, dataset)
        epochs = reader.epochs(anchor, reader.stream('neural'))  # type: ignore[arg-type]
        rows = np.arange(min(4, len(epochs)), dtype=np.uint32)

        seen.append((np.asarray(epochs.table), np.asarray(reader.frame(epochs).pack(rows).samples)))

    assert seen[0][0].shape[0] > 0
    assert np.array_equal(seen[0][0], seen[1][0])
    assert np.array_equal(seen[0][1], seen[1][1])


def test_every_report_and_spec_dict_has_exactly_the_keys_and_types_its_typeddict_declares(trials: view.View) -> None:
    """Each view's `spec`, `report`, `reports`, `folds` and `recordings` is the `TypedDict` the stubs name."""
    epochs = trials.epochs('trial', trials.stream('neural'))
    windowed = trials.epochs('trial', trials.stream('neural'), window=(0, 200_000_000))
    masks = trials.masks(epochs, 'trial')
    splits = trials.splits('loso', 'trial')
    frame = trials.frame(epochs, reference='average')

    records: list[tuple[object, object]] = [
        (trials.recordings[0], view.RecordingEntryRecord),
        (epochs.spec, view.EpochSpecRecord),
        (windowed.spec, view.EpochSpecRecord),
        (epochs.reports[0], view.EpochReportRecord),
        (trials.nan(trials.stream('neural')).reports[0], view.NanReportRecord),
        (masks.reports[0], view.MaskReportRecord),
        (splits.spec, view.SplitSpecRecord),
        (trials.splits('loso_stimulus', 'trial').spec, view.SplitSpecRecord),
        (splits[0], view.FoldRecord),
        (frame.fit('zscore').report, view.FitReportRecord),
        (frame.fit('euclidean', shrinkage=0.1).report, view.FitReportRecord),
        (frame.band_power().report, view.BandReportRecord),
    ]
    records += [(fold, view.FoldRecord) for fold in splits.folds]
    records += [(skipped, view.SkippedFoldRecord) for skipped in splits.skipped]

    # Five subjects in three groups: every group leaves at least three subjects outside it, so none is skipped.
    groups = trials.splits('hold_out_groups', 'trial', groups=3)
    records += [(groups.spec, view.SplitSpecRecord)]
    records += [(fold, view.FoldRecord) for fold in groups.folds]
    assert groups.spec['protocol'] == {'hold_out_groups': {'groups': 3}}
    assert sorted(subject for fold in groups.folds for subject in fold.get('group', [])) == sorted(
        fold['held_out'] for fold in splits.folds
    )

    for value, record in records:
        assert mismatches(value, record) == [], record

    assert windowed.spec['window'] == {'onset': {'end_ns': 200_000_000, 'start_ns': 0}}


@pytest.mark.parametrize(
    ('call', 'choices'),
    [
        (lambda trials: trials.epochs('turn', 'eeg'), 'choose one of'),
        (lambda trials: trials.epochs('trial', 'eeg', containment='drop'), 'choose one of exclude, keep'),
        (
            lambda trials: trials.splits('kfold', 'trial'),
            'choose one of loso, loso_stimulus, transfer_task, enrollment, hold_out_groups',
        ),
        (lambda trials: trials.masks(trials.epochs('trial', 'eeg'), 'turn'), 'choose one of'),
        (lambda trials: trials.frame(trials.epochs('trial', 'eeg')).fit('pca'), 'choose one of zscore, euclidean'),
        (
            lambda trials: trials.frame(trials.epochs('trial', 'eeg')).fit('zscore', per='group'),
            'choose one of pool, subject',
        ),
        (
            lambda trials: trials.frame(trials.epochs('trial', 'eeg')).fit('zscore', roles=['train', 'dev']),
            'choose one of train, validation, test, calibration',
        ),
        (
            lambda trials: trials.frame(trials.epochs('trial', 'eeg')).band_power(measure='rms'),
            'choose one of amplitude, power',
        ),
        (lambda trials: trials.prepare('trial', 'eeg', unit='trial', protocol='kfold'), 'choose one of loso'),
    ],
)
def test_every_closed_set_argument_refuses_a_name_it_lacks_listing_the_allowed_ones(
    trials: view.View, call: typing.Callable[[view.View], object], choices: str
) -> None:
    """A closed set is read as its type where it crosses: an unknown name is a `ValueError` naming every choice."""
    with pytest.raises(ValueError, match=choices):
        call(trials)
