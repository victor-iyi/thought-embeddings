"""Tests for `zte.ingest` on the committed two-file corpus, whose every sample is a known formula of its position."""

import _thread
import dataclasses
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import CORPUS

import zte
from zte.ingest import IngestedFile, IngestError, corpus, parse, probe

# File number `f` of the fixture formula, by subject.
FILE_NUMBER = {'ZAA': 0, 'ZAB': 1}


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
def index(store: zte.Store) -> zte.ingest.CorpusIndex:
    """The fixture corpus parsed into a fresh store.

    Args:
        store (zte.Store): An empty store.

    Returns:
        zte.ingest.CorpusIndex: The pinned index.

    """
    return parse(store, CORPUS, jobs=2)


def test_parse_indexes_every_results_file(index: zte.ingest.CorpusIndex) -> None:
    """Both fixture files are listed by name with their subject, task and counts."""
    assert [file.name for file in index] == ['resultsZAA_NR.mat', 'resultsZAB_SR.mat']
    assert [(file.subject, file.task) for file in index] == [('ZAA', 'NR'), ('ZAB', 'SR')]
    assert index.layout == 1
    assert len(index.key) == 64
    for file in index:
        assert (file.sentences, file.sentences_with_raw, file.words) == (3, 2, 4)
        assert file.samples == zte.ingest.SampleCounts(eeg_rows=11, eeg_own_rows=5, et_rows=12, segment_rows=12)
        assert file.samples.dedup_fraction == pytest.approx(7 / 12)  # 7 of 12 segment rows are slices
        assert dict(file.segments.eeg) == {'absent': 1, 'slice': 2, 'prefix_slice': 1, 'own': 1, 'other': 1}
        assert dict(file.segments.et) == {'absent': 0, 'samples': 5, 'other': 1}
        assert dict(file.segments.alignment) == {'+1': 1, '0': 2, 'none': 1}
        assert dict(file.segments.shifted_sentences) == {'+1': (0,)}
        assert file.parity.state == 'unchecked'
        assert set(file.groups) == {'samples/', 'index/', 'fields/'}
        assert file.root.is_dir()
    assert [file.eeg_offset for file in index] == [0, 11]
    assert not index.all_pass


def test_a_second_parse_is_a_hit_with_the_same_index(store: zte.Store, index: zte.ingest.CorpusIndex) -> None:
    """Parsing an unchanged corpus again produces nothing and returns the same pinned index."""
    artifacts = store.status().artifacts
    again = parse(store, CORPUS)
    assert again == index
    assert store.status().artifacts == artifacts
    assert corpus(store) == index
    assert ('corpus', index.key) in store.pins()


def test_a_store_without_a_parse_has_no_corpus(store: zte.Store) -> None:
    """`corpus` answers None rather than raising when nothing was parsed."""
    assert corpus(store) is None


def test_segment_counts_list_every_kind(index: zte.ingest.CorpusIndex) -> None:
    """Every EEG and eye-tracking kind is a key of the counts, 0 when the file has none, so lookups never raise."""
    for file in index:
        assert tuple(file.segments.eeg) == zte.ingest.SEGMENT_KINDS
        assert tuple(file.segments.et) == zte.ingest.ET_KINDS
        assert file.segments.et['absent'] == 0


def test_a_parsed_corpus_is_unverified_and_the_gate_refuses_it(index: zte.ingest.CorpusIndex) -> None:
    """A parse pins the index unverified, and `require_verified` names how many files are unchecked."""
    assert not index.verified
    assert not index.all_pass

    with pytest.raises(IngestError, match='not verified: 2 unchecked, 0 failed'):
        index.require_verified()


def test_a_verified_index_passes_the_gate(index: zte.ingest.CorpusIndex) -> None:
    """An index flagged verified whose every file passed parity goes through `require_verified`."""
    passed = dataclasses.replace(index.files[0].parity, state='pass')
    files = tuple(dataclasses.replace(file, parity=passed) for file in index)
    verified = dataclasses.replace(index, verified=True, files=files)

    verified.require_verified()
    with pytest.raises(IngestError, match='2 unchecked'):
        dataclasses.replace(verified, files=index.files).require_verified()

    # The gate is Rust's: a parity state it does not know is refused, never read as a pass.
    odd = dataclasses.replace(index.files[0].parity, state='passed')
    with pytest.raises(IngestError, match='unknown parity state'):
        dataclasses.replace(verified, files=(dataclasses.replace(index.files[0], parity=odd),)).require_verified()


def test_a_corrupt_pinned_index_is_an_ingest_error_not_absence(store: zte.Store, index: zte.ingest.CorpusIndex) -> None:
    """A pinned index that fails verification raises `IngestError` rather than reading as never parsed; a parse heals it."""
    path = store.path(index.key, 'corpus.json')
    assert path is not None
    path.chmod(0o644)
    text = path.read_bytes()
    path.write_bytes(text[:-1] + (b'x' if text[-1:] != b'x' else b'y'))

    with pytest.raises(IngestError, match='pinned corpus index'):
        corpus(store)

    assert parse(store, CORPUS) == index
    assert corpus(store) == index


def test_the_index_records_hashes_the_store_can_check(store: zte.Store, index: zte.ingest.CorpusIndex) -> None:
    """Each file's source hash is the store's fingerprint of it, and each group hash is the store's group hash."""
    for file in index:
        assert store.fingerprint(CORPUS / file.name) == file.source_blake3
        for prefix, key in file.groups.items():
            assert store.group_hash(file.l2, prefix) == key


@pytest.mark.parametrize('subject', ['ZAA', 'ZAB'])
def test_sentence_eeg_is_a_read_only_view_of_the_recorded_samples(index: zte.ingest.CorpusIndex, subject: str) -> None:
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


def test_segments_resolve_each_storage_kind(index: zte.ingest.CorpusIndex) -> None:
    """A slice and an own segment are views; a prefix slice is a copy joining its buffer's tail and its own rows."""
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
    assert not np.shares_memory(prefix, file.eeg()) and not np.shares_memory(prefix, file.eeg_own())

    own = file.segment_eeg(5)
    assert own is not None
    np.testing.assert_array_equal(own, formula(0, 1, range(60, 63), sign=-1.0))
    assert np.shares_memory(own, file.eeg_own())


def test_eye_tracking_segments_are_views(index: zte.ingest.CorpusIndex) -> None:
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


def test_a_slot_out_of_range_raises_index_error(index: zte.ingest.CorpusIndex) -> None:
    """Sentence and segment indices are checked like any sequence index."""
    file = index.files[0]
    with pytest.raises(IndexError):
        file.sentence_eeg(3)
    with pytest.raises(IndexError):
        file.segment_eeg(6)
    with pytest.raises(KeyError, match='ZZZ'):
        index.file('ZZZ', 'NR')


def test_files_are_frozen_and_hashable(index: zte.ingest.CorpusIndex) -> None:
    """An `IngestedFile` cannot be changed, and equal files (same source and L2) hash alike."""
    file = index.files[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        file.name = 'other'  # type: ignore[misc]
    copy = dataclasses.replace(file)
    assert copy == file and copy is not file
    assert {file: 1}[copy] == 1
    assert isinstance(file, IngestedFile)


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
    store: zte.Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder holding no results file, given or named by `$ZTE_CORPUS`, makes `parse` raise `IngestError`."""
    with pytest.raises(IngestError, match='no ZuCo results files'):
        parse(store, tmp_path)
    monkeypatch.setenv('ZTE_CORPUS', str(tmp_path))
    with pytest.raises(IngestError, match='no ZuCo results files'):
        parse(store)


def test_zte_corpus_names_the_default_corpus(store: zte.Store, monkeypatch: pytest.MonkeyPatch) -> None:
    """`$ZTE_CORPUS` stands in for `corpus`, as it does for `zte-rs ingest parse`."""
    monkeypatch.setenv('ZTE_CORPUS', str(CORPUS))
    assert len(parse(store)) == 2


# The waiting thread checks for signals every 150 ms; holding the worker this long gives it three chances.
HOLD_SECONDS = 0.45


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


def parse_interrupted_on(store: zte.Store, source: Path, message: str) -> None:
    """Parses `source`, pressing Ctrl-C when the parse logs `message`, and checks that `KeyboardInterrupt` is raised.

    Args:
        store (zte.Store): The store to parse into.
        source (Path): The corpus folder.
        message (str): The start of the event that triggers the interrupt.

    """
    logger = logging.getLogger('zte.ingest.pipeline')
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
    forwarded_logging: None, store: zte.Store, tmp_path: Path
) -> None:
    """KeyboardInterrupt cancels the parse, publishes no index and leaves no staging; a rerun parses every file."""
    source = tmp_path / 'corpus'
    shutil.copytree(CORPUS, source)
    parse_interrupted_on(store, source, 'ingesting the corpus')

    assert corpus(store) is None
    status = store.status()
    assert (status.stale_staging, status.pins) == (0, 0)
    assert store.sweep_staging() == 0

    index = parse(store, source)
    assert len(index) == 2


def test_ctrl_c_after_the_parse_finished_keeps_the_index_and_says_so(
    forwarded_logging: None, store: zte.Store, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An interrupt that lands once the index is pinned still raises, and an INFO event says the parse had finished."""
    source = tmp_path / 'corpus'
    shutil.copytree(CORPUS, source)
    with caplog.at_level(logging.INFO, logger='zte'):
        parse_interrupted_on(store, source, 'corpus parsed')

    finished = [record for record in caplog.records if 'already finished' in record.getMessage()]
    assert finished and finished[0].name.startswith('zte.')
    index = corpus(store)
    assert index is not None and len(index) == 2
