"""Tests for `thought_embeddings.data.zuco` through `thought_embeddings.data.zuco1`, and the engine under it.

They run on the committed two-file corpus, whose every sample is a known formula of its position.
"""

import _thread
import dataclasses
import logging
import shutil
import sys
import time
from pathlib import Path
from types import MappingProxyType
from typing import Final

import numpy as np
import pytest
from conftest import CORPUS

import thought_embeddings
from thought_embeddings import _native
from thought_embeddings.data.zuco import (
    ET_KINDS,
    SEGMENT_COLUMNS,
    SEGMENT_KINDS,
    Corpus,
    L2File,
    SampleCounts,
)
from thought_embeddings.data.zuco1 import corpus, parse
from thought_embeddings.ingest import BuildRecord, IngestError, probe

# File number `f` of the fixture formula, by subject.
FILE_NUMBER: Final[dict[str, int]] = {'ZAA': 0, 'ZAB': 1}
"""The fixture formula's file number `f` for each subject."""


def formula(f: int, sentence: int, rows: range, sign: float = 1.0) -> np.ndarray:
    """The fixture's EEG rows, computed in float32 step by step exactly as the Rust writer did.

    Args:
        f (int): The file number.
        sentence (int): The sentence index.
        rows (range): The time rows `t`.
        sign (float): -1 for rows a word owns, which the fixture stores negated.

    Returns:
        np.ndarray: A `(len(rows), 105)` float32 array of `sign * (1000 f + 100 s + t + c / 1000)`.
    """
    base = np.float32(1000 * f) + np.float32(100 * sentence) + np.arange(rows.start, rows.stop, dtype=np.float32)
    channels = np.arange(105, dtype=np.float32) / np.float32(1000)

    return np.float32(sign) * (base[:, None] + channels[None, :])


@pytest.fixture
def index(store: thought_embeddings.Store) -> Corpus:
    """The fixture corpus parsed into a fresh store.

    Args:
        store (thought_embeddings.Store): An empty store.

    Returns:
        Corpus: The pinned index.
    """
    return parse(store, CORPUS, jobs=2)


def test_parse_indexes_every_results_file(index: Corpus) -> None:
    """Both fixture files are listed by name with their subject, task and counts."""
    assert [file.name for file in index] == ['resultsZAA_NR.mat', 'resultsZAB_SR.mat']
    assert [(file.subject, file.task) for file in index] == [('ZAA', 'NR'), ('ZAB', 'SR')]
    assert (index.dataset, index.index.native) == ('zuco1', 'zuco1.l2')
    assert len(index.key) == 64

    for file in index:
        assert (file.sentences, file.sentences_with_raw, file.words) == (3, 2, 4)
        assert file.samples == SampleCounts(eeg_rows=11, eeg_own_rows=3, et_rows=12, segment_rows=12, eeg_prefix_rows=4)
        # 5 of 12 segment rows are slices; the own segment's 3 and the prefix slice's 4 (its head too) are stored.
        assert file.samples.dedup_fraction == pytest.approx(5 / 12)
        assert dict(file.segments.eeg) == {'absent': 1, 'slice': 2, 'prefix_slice': 1, 'own': 1, 'other': 1}
        assert dict(file.segments.et) == {'absent': 0, 'samples': 5, 'other': 1}
        assert dict(file.segments.alignment) == {'+1': 1, '0': 2, 'none': 1}
        assert dict(file.segments.shifted_sentences) == {'+1': (0,)}
        assert file.parity.state == 'unchecked'
        assert set(file.groups) == {'samples/', 'index/', 'fields/'}
        assert file.root.is_dir()

    assert [file.eeg_offset for file in index] == [0, 11]
    assert not index.all_pass


def test_a_second_parse_is_a_hit_with_the_same_index(store: thought_embeddings.Store, index: Corpus) -> None:
    """Parsing an unchanged corpus again produces nothing and returns the same pinned index."""
    artifacts = store.status().artifacts

    again = parse(store, CORPUS)

    assert again == index
    assert store.status().artifacts == artifacts
    assert corpus(store) == index
    assert ('source.zuco1', index.key) in store.pins()


def test_a_store_without_a_parse_has_no_corpus(store: thought_embeddings.Store) -> None:
    """`corpus` answers None rather than raising when nothing was parsed."""
    assert corpus(store) is None


def test_segment_counts_list_every_kind(index: Corpus) -> None:
    """Every EEG and eye-tracking kind is a key of the counts, 0 when the file has none, so lookups never raise."""
    for file in index:
        assert tuple(file.segments.eeg) == SEGMENT_KINDS
        assert tuple(file.segments.et) == ET_KINDS
        assert file.segments.et['absent'] == 0


def test_a_parsed_corpus_is_unverified_and_the_gate_refuses_it(index: Corpus) -> None:
    """A parse pins the index unverified, and `require_verified` names how many files are unchecked."""
    assert not index.verified
    assert not index.all_pass

    with pytest.raises(IngestError, match='not verified: 2 unchecked, 0 failed'):
        index.require_verified()


def test_a_verified_index_passes_the_gate(index: Corpus) -> None:
    """An index flagged verified whose every unit passed parity goes through `require_verified`."""
    source = index.index
    passed = dataclasses.replace(source.units[0].parity, state='pass')
    units = tuple(dataclasses.replace(unit, parity=passed) for unit in source)
    verified = dataclasses.replace(source, verified=True, units=units)

    verified.require_verified()
    dataclasses.replace(index, index=verified).require_verified()

    with pytest.raises(IngestError, match='2 unchecked'):
        dataclasses.replace(verified, units=source.units).require_verified()

    # The gate is Rust's: a parity state it does not know is refused at its boundary, never read as a pass.
    odd = dataclasses.replace(source.units[0].parity, state='passed')

    with pytest.raises(ValueError, match="unknown parity state 'passed'; choose one of unchecked, pass, fail"):
        dataclasses.replace(verified, units=(dataclasses.replace(source.units[0], parity=odd),)).require_verified()


def test_a_corrupt_pinned_index_is_an_ingest_error_not_absence(store: thought_embeddings.Store, index: Corpus) -> None:
    """A pinned index that fails verification is an `IngestError`, never "not parsed"; a parse heals it."""
    path = store.path(index.key, 'source.json')

    assert path is not None

    path.chmod(0o644)
    text = path.read_bytes()
    path.write_bytes(text[:-1] + (b'x' if text[-1:] != b'x' else b'y'))

    with pytest.raises(IngestError, match='pinned index'):
        corpus(store)

    assert parse(store, CORPUS) == index
    assert corpus(store) == index


def test_the_index_records_hashes_the_store_can_check(store: thought_embeddings.Store, index: Corpus) -> None:
    """Each file's source hash is the store's fingerprint of it, and each group hash is the store's group hash."""
    for file in index:
        assert store.fingerprint(CORPUS / file.name) == file.source_blake3

        for prefix, key in file.groups.items():
            assert store.group_hash(file.l2, prefix) == key


@pytest.mark.parametrize('subject', ['ZAA', 'ZAB'])
def test_sentence_eeg_is_a_read_only_view_of_the_recorded_samples(index: Corpus, subject: str) -> None:
    """Sentence EEG equals the formula bit for bit, is a view into the mapped column, and cannot be written."""
    file = index.file(subject, 'NR' if subject == 'ZAA' else 'SR')
    f = FILE_NUMBER[subject]
    eeg = file.eeg()

    assert isinstance(eeg, np.memmap)
    assert (eeg.shape, eeg.dtype, eeg.flags.writeable) == ((11, 105), np.float32, False)

    first, second, empty = file.sentence_eeg(0), file.sentence_eeg(1), file.sentence_eeg(2)

    np.testing.assert_array_equal(first, formula(f, 0, range(6)))
    np.testing.assert_array_equal(second, formula(f, 1, range(5)))
    assert empty.shape == (0, 105)
    assert np.shares_memory(first, eeg)
    np.testing.assert_array_equal(file.sentence_eeg(-2), second)

    with pytest.raises(ValueError, match='read-only'):
        first[0, 0] = 0.0


def test_one_sentence_or_segment_is_a_plain_array_over_the_one_map(index: Corpus) -> None:
    """The per-row readers hand out plain `ndarray` views of the mapped columns; the column readers stay memory maps."""
    file = index.file('ZAA', 'NR')
    columns = {'eeg': file.eeg(), 'own': file.eeg_own(), 'prefix': file.eeg_prefix(), 'et': file.et()}

    assert all(type(column) is np.memmap for column in columns.values())

    cut = {
        'eeg': [file.sentence_eeg(0), file.segment_eeg(0)],
        'own': [file.segment_eeg(5)],
        'prefix': [file.segment_eeg(4)],
        'et': [file.segment_et(0)],
    }

    for name, pieces in cut.items():
        for piece in pieces:
            assert type(piece) is np.ndarray, 'a `memmap` slice would run Python code for every segment'
            assert np.shares_memory(piece, columns[name]), 'still a view: nothing is copied'
            assert piece.flags.writeable is False

    assert file.eeg() is columns['eeg'], 'the column is mapped once'


def test_segments_resolve_each_storage_kind(index: Corpus) -> None:
    """Every kind is a view: a slice of a sentence buffer, an own segment of `eeg_own`, a prefix slice of its column."""
    file = index.file('ZAA', 'NR')
    kinds = ['slice', 'other', 'slice', 'absent', 'prefix_slice', 'own']

    assert [file.segment_kind(j) for j in range(6)] == kinds

    sliced = file.segment_eeg(0)

    assert sliced is not None
    np.testing.assert_array_equal(sliced, formula(0, 0, range(1, 4)))
    assert np.shares_memory(sliced, file.eeg())

    assert file.segment_eeg(1) is None, 'a NaN placeholder is not a 105 x T segment'

    # Sentence 0's slot whose rows are in sentence 1's buffer: the neighbouring sentence's rows, still a view.
    shifted = file.segment_eeg(2)

    assert shifted is not None
    np.testing.assert_array_equal(shifted, formula(0, 1, range(2)))
    assert np.shares_memory(shifted, file.sentence_eeg(1))

    assert file.segment_eeg(3) is None, 'a slot with eye tracking but no EEG is absent'

    prefix = file.segment_eeg(4)

    assert prefix is not None

    expected = np.concatenate((formula(0, 1, range(3, 5)), formula(0, 1, range(50, 52), sign=-1.0)))

    np.testing.assert_array_equal(prefix, expected)
    assert np.shares_memory(prefix, file.eeg_prefix()) and not np.shares_memory(prefix, file.eeg_own())
    assert prefix.shape[0] == file.samples.eeg_prefix_rows, 'the file has one prefix slice, stored whole'
    np.testing.assert_array_equal(prefix[:2], file.sentence_eeg(1)[-2:], 'its head repeats the end of its buffer')

    own = file.segment_eeg(5)

    assert own is not None
    np.testing.assert_array_equal(own, formula(0, 1, range(60, 63), sign=-1.0))
    assert np.shares_memory(own, file.eeg_own())


def test_eye_tracking_segments_are_views(index: Corpus) -> None:
    """Each fixation's eye tracking is a `(T, 4)` view holding `10 s + t + c / 10`."""
    file = index.file('ZAB', 'SR')

    first = file.segment_et(0)

    assert first is not None

    rows = np.arange(3, dtype=np.float32)[:, None] + np.arange(4, dtype=np.float32)[None, :] / np.float32(10)

    np.testing.assert_array_equal(first, rows)
    assert np.shares_memory(first, file.et())
    assert file.segment_et(2) is None, 'a NaN placeholder is not 4 x T eye tracking'

    absent = file.segment_et(3)

    assert absent is not None and absent.shape == (2, 4), 'an EEG-less slot still has its eye tracking'

    segments = [file.segment_et(j) for j in range(6)]

    assert sum(segment.shape[0] for segment in segments if segment is not None) == file.samples.et_rows


def test_a_slot_out_of_range_raises_index_error(index: Corpus) -> None:
    """Sentence and segment indices are checked like any sequence index."""
    file = index.files[0]

    with pytest.raises(IndexError):
        file.sentence_eeg(3)

    with pytest.raises(IndexError):
        file.segment_eeg(6)

    with pytest.raises(IndexError):
        file.segment_et(6)

    with pytest.raises(KeyError, match='ZZZ'):
        index.file('ZZZ', 'NR')

    # A known subject with a task it was not recorded on: the task must match too, not only the subject.
    with pytest.raises(KeyError, match="no SR file for subject 'ZAA'"):
        index.file('ZAA', 'SR')

    assert (index.file('ZAB', 'SR').subject, index.file('ZAB', 'SR').task) == ('ZAB', 'SR')
    assert all(index.file(file.subject, file.task) is file for file in index), 'every file is found by its identity'


def test_files_are_frozen_and_hashable(index: Corpus) -> None:
    """An `L2File` cannot be changed, and equal files (same source and L2) hash alike."""
    file = index.files[0]

    with pytest.raises(dataclasses.FrozenInstanceError):
        file.name = 'other'  # type: ignore[misc]

    copy = dataclasses.replace(file)

    assert copy == file and copy is not file
    assert {file: 1}[copy] == 1
    assert isinstance(file, L2File)


def test_probe_lists_the_schema_of_any_mat_file() -> None:
    """`probe` returns the variable tree as plain data; a file that is not MAT v5 raises `IngestError`."""
    schema = probe(CORPUS / 'resultsZAA_NR.mat')
    variable = schema['variables'][0]

    assert (variable['name'], variable['class'], variable['dims']) == ('sentenceData', 'struct', '1x3')

    patterns = {path['pattern'] for path in variable['paths']}

    assert {'sentenceData.rawData', 'sentenceData.word.rawEEG{}'} <= patterns

    with pytest.raises(IngestError):
        probe(Path(__file__))


def test_a_corpus_without_results_files_is_an_ingest_error(
    store: thought_embeddings.Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder holding no results file, given or found as `zuco1` in `$THE_DATA`, makes `parse` raise `IngestError`."""
    with pytest.raises(IngestError, match='no zuco1 source files'):
        parse(store, tmp_path)

    (tmp_path / 'zuco1').mkdir()
    monkeypatch.setenv('THE_DATA', str(tmp_path))

    with pytest.raises(IngestError, match='no zuco1 source files'):
        parse(store)


def test_the_data_names_the_default_corpus(
    store: thought_embeddings.Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`$THE_DATA/zuco1` stands in for the source folder, as it does for `the ingest build`."""
    (tmp_path / 'zuco1').symlink_to(CORPUS, target_is_directory=True)
    monkeypatch.setenv('THE_DATA', str(tmp_path))

    assert len(parse(store)) == 2


# The waiting thread checks for signals every 150 ms; holding the worker this long gives it three chances.
HOLD_SECONDS: Final[float] = 0.45
"""How long the stalled parse holds its worker, in seconds."""


class InterruptOn(logging.Handler):
    """Presses Ctrl-C when the parse logs `message`, then holds the worker so the interrupt lands at that point."""

    def __init__(self, message: str) -> None:
        """Interrupts on the first event whose message starts with `message`.

        Args:
            message (str): The start of the forwarded event's message.
        """
        super().__init__()
        self.message = message

    def emit(self, record: logging.LogRecord) -> None:
        """Interrupts the main thread on the matching event.

        Args:
            record (logging.LogRecord): A forwarded event.
        """
        if record.getMessage().startswith(self.message):
            _thread.interrupt_main()
            time.sleep(HOLD_SECONDS)


def parse_interrupted_on(store: thought_embeddings.Store, source: Path, message: str) -> None:
    """Parses `source`, pressing Ctrl-C when the parse logs `message`, and checks that `KeyboardInterrupt` is raised.

    Args:
        store (thought_embeddings.Store): The store to parse into.
        source (Path): The corpus folder.
        message (str): The start of the event that triggers the interrupt.
    """
    logger = logging.getLogger('thought_embeddings.ingest.engine')
    handler = InterruptOn(message)
    logger.addHandler(handler)
    previous = logger.level
    logger.setLevel(logging.INFO)

    try:
        started = time.monotonic()

        with pytest.raises(KeyboardInterrupt):
            parse(store, source, jobs=1)

        assert time.monotonic() - started < 5.0
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)


def test_ctrl_c_cancels_the_parse_and_a_rerun_finishes(
    forwarded_logging: None, store: thought_embeddings.Store, tmp_path: Path
) -> None:
    """KeyboardInterrupt cancels the parse, publishes no index and leaves no staging; a rerun parses every file."""
    source = tmp_path / 'corpus'
    shutil.copytree(CORPUS, source)
    parse_interrupted_on(store, source, 'building')

    assert corpus(store) is None

    status = store.status()

    assert (status.stale_staging, status.pins) == (0, 0)
    assert store.sweep_staging() == 0

    index = parse(store, source)

    assert len(index) == 2


def test_ctrl_c_after_the_parse_finished_keeps_the_index_and_says_so(
    forwarded_logging: None, store: thought_embeddings.Store, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An interrupt that lands once the index is pinned still raises, and an INFO event says the parse had finished."""
    source = tmp_path / 'corpus'
    shutil.copytree(CORPUS, source)

    with caplog.at_level(logging.INFO, logger='thought_embeddings'):
        parse_interrupted_on(store, source, 'dataset built')

    finished = [record for record in caplog.records if 'already finished' in record.getMessage()]

    assert finished and finished[0].name.startswith('thought_embeddings.')

    index = corpus(store)

    assert index is not None and len(index) == 2


@pytest.mark.parametrize(
    ('counts', 'expected'),
    [
        (SampleCounts(eeg_rows=0, eeg_own_rows=0, et_rows=0, segment_rows=0), 0.0),
        (SampleCounts(eeg_rows=10, eeg_own_rows=0, et_rows=0, segment_rows=8), 1.0),
        (SampleCounts(eeg_rows=10, eeg_own_rows=8, et_rows=0, segment_rows=8), 0.0),
        (SampleCounts(eeg_rows=10, eeg_own_rows=2, et_rows=0, segment_rows=8, eeg_prefix_rows=4), 0.25),
    ],
)
def test_dedup_fraction_counts_own_and_prefix_rows_as_stored(counts: SampleCounts, expected: float) -> None:
    """The fraction is 1 - stored / segment rows, where own and whole prefix rows are stored; 0 with no segment rows."""
    assert counts.dedup_fraction == pytest.approx(expected)


def test_a_unit_that_is_not_a_parsed_results_file_is_refused(index: Corpus) -> None:
    """A unit without an L2 artifact, a task, or exactly one source file cannot become an `L2File`."""
    unit = index.index.units[0]

    assert L2File._from_unit(unit, 0) == index.files[0]

    for broken in (
        dataclasses.replace(unit, root=None),
        dataclasses.replace(unit, native=None),
        dataclasses.replace(unit, task=None),
        dataclasses.replace(unit, sources=unit.sources * 2),
        # A unit of a dataset with no native parse has no L2 counts either: it is refused, not a `KeyError`.
        dataclasses.replace(unit, root=None, native=None, summary=MappingProxyType({})),
    ):
        with pytest.raises(ValueError, match='is not a parsed ZuCo results file'):
            L2File._from_unit(broken, 0)


def test_the_parse_report_agrees_with_the_index_counts(index: Corpus) -> None:
    """`report()` reads the file's `report.json`; its sentence count is the index's, and `path` names that file."""
    for file in index:
        assert file.path('report.json') == file.root / 'report.json'

        report = file.report()

        assert report['sentences'] == file.sentences
        assert isinstance(report, dict) and len(report) > 1


def test_each_column_is_mapped_once_per_file(index: Corpus) -> None:
    """Every reader serves the same read-only map on every call rather than mapping the column again."""
    file = index.files[0]

    for reader in (file.eeg, file.eeg_own, file.eeg_prefix, file.et, file.sentence_table, file.segment_table):
        first = reader()

        assert reader() is first
        assert first.flags.writeable is False


def test_indices_may_be_numpy_integers(index: Corpus) -> None:
    """Any `SupportsIndex` selects a sentence or slot, so indices read from a NumPy table work unconverted."""
    file = index.file('ZAA', 'NR')

    np.testing.assert_array_equal(file.sentence_eeg(np.int64(1)), file.sentence_eeg(1))
    assert file.segment_kind(np.uint8(4)) == 'prefix_slice'

    segment = file.segment_et(np.int32(0))

    assert segment is not None and segment.shape == (3, 4)

    with pytest.raises(TypeError):
        file.sentence_eeg(1.0)  # type: ignore[arg-type]


def test_segment_kinds_match_the_index_counts(index: Corpus) -> None:
    """Counting the segment table's kinds gives the per-kind counts the index records, for EEG and eye tracking."""
    for file in index:
        table = file.segment_table()

        assert len(table) == file.segments.slots

        eeg = [SEGMENT_KINDS[code] for code in table[:, SEGMENT_COLUMNS.index('kind')]]
        et = [ET_KINDS[code] for code in table[:, SEGMENT_COLUMNS.index('et_kind')]]

        assert {kind: eeg.count(kind) for kind in SEGMENT_KINDS} == dict(file.segments.eeg)
        assert {kind: et.count(kind) for kind in ET_KINDS} == dict(file.segments.et)

        stored = sum(
            0 if (segment := file.segment_eeg(j)) is None else len(segment) for j in range(file.segments.slots)
        )

        assert stored == file.samples.segment_rows


def test_a_parse_returns_the_corpus_it_pinned_without_reading_the_pin_back(
    store: thought_embeddings.Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The corpus a parse returns comes from the build itself, and equals what a later read through the pin gives."""

    def refuse(*_: object) -> None:
        pytest.fail('the index was read back through its pin')

    with monkeypatch.context() as patched:
        patched.setattr(_native.ingest, 'source_index', refuse)
        patched.setattr(_native.ir, 'dataset_index', refuse)
        first = parse(store, CORPUS, jobs=1)
        again = parse(store, CORPUS, jobs=1)

    assert first == again == corpus(store)
    assert first.index == thought_embeddings.ingest.source(store, 'zuco1')
    assert all(file.root.is_dir() for file in first)


def test_parse_forwards_its_jobs_to_the_build(store: thought_embeddings.Store, monkeypatch: pytest.MonkeyPatch) -> None:
    """`parse(..., jobs=n)` builds ZuCo 1.0 from the given folder with exactly `n` jobs, asking for the source index."""
    module = sys.modules['thought_embeddings.data.zuco']
    real = module._ingest.build
    calls: list[tuple[tuple[object, ...], dict[str, bool]]] = []

    def recording(*arguments: object, **flags: bool) -> object:
        calls.append((arguments[1:], flags))

        return real(*arguments, **flags)

    monkeypatch.setattr(module._ingest, 'build', recording)

    assert len(parse(store, CORPUS, jobs=2)) == 2
    assert calls == [(('zuco1', CORPUS, 2), {'source_index': True})]


def test_a_parse_warns_when_the_lowered_data_lacks_an_expected_capability(
    store: thought_embeddings.Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`parse` passes on the build's warning about a capability the registry expects, pointing at its own caller."""
    module = sys.modules['thought_embeddings.data.zuco']
    real = module._ingest.build

    def with_unmet(*arguments: object, **flags: bool) -> BuildRecord:
        return real(*arguments, **flags) | {'unmet': ['neural.trial']}

    monkeypatch.setattr(module._ingest, 'build', with_unmet)

    with pytest.warns(UserWarning, match=r"expects zuco1 to have \['neural.trial'\]") as caught:
        thought_embeddings.data.zuco.parse(store, 'zuco1', CORPUS, jobs=1)

    assert [warning.filename for warning in caught] == [__file__]


def test_the_per_dataset_parse_points_its_warning_at_its_own_caller(
    store: thought_embeddings.Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through `zuco1.parse`, one frame deeper in the package, the warning still names the caller's file."""
    module = sys.modules['thought_embeddings.data.zuco']
    real = module._ingest.build

    def with_unmet(*arguments: object, **flags: bool) -> BuildRecord:
        return real(*arguments, **flags) | {'unmet': ['neural.trial']}

    monkeypatch.setattr(module._ingest, 'build', with_unmet)

    with pytest.warns(UserWarning, match=r"expects zuco1 to have \['neural.trial'\]") as caught:
        parse(store, CORPUS, jobs=1)

    assert [warning.filename for warning in caught] == [__file__], 'not the package file that wraps the parse'
