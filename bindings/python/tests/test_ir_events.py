"""Tests for reading one event of a recording, and for what a recording and a dataset keep so nothing is done twice.

Event rows of the fixture's first recording, for the literal expectations below: 0 is the sentence 'The cat', its words
are rows 1 ('The') and 6 ('cat'), and rows 2 to 5 are the fixations on 'The'; fixation 9 is stored in two EEG extents.
"""

import gc
import sys
import threading
import time
import typing
import weakref
from pathlib import Path

import numpy as np
import pytest

import thought_embeddings
from thought_embeddings import _native, ir
from thought_embeddings.ir.layout import _group_rows


def all_recordings(dataset: ir.Dataset) -> list[ir.Recording]:
    """Opens every recording of a dataset.

    Args:
        dataset (ir.Dataset): The dataset.

    Returns:
        list[ir.Recording]: Its recordings, in index order.
    """
    return [dataset.recording(index) for index in range(len(dataset.recordings))]


@pytest.mark.parametrize('kind', ir.EVENT_KINDS)
def test_one_events_epoch_is_what_epochs_yields_for_it(zuco: ir.Dataset, kind: ir.EventKind) -> None:
    """`epoch(event, stream)` equals the samples `epochs` yields for that event, and is None for every other event."""
    code = ir.EVENT_KINDS.index(kind)

    for recording in all_recordings(zuco):
        of_kind = np.flatnonzero(recording.events()[:, ir.EVENT_COLUMNS.index('kind')] == code).tolist()

        for stream in recording.streams:
            yielded = dict(recording.epochs(kind, stream.name))

            for event in of_kind:
                samples = recording.epoch(event, stream.name)

                if event in yielded:
                    assert samples is not None
                    np.testing.assert_array_equal(samples, yielded[event])
                else:
                    assert samples is None, f'event {event} has no extent in {stream.name}'


def test_an_event_in_several_extents_reads_end_to_end_in_table_order(zuco: ir.Dataset) -> None:
    """A fixation stored in two places comes back whole, its extents joined in the order the table lists them."""
    recording = zuco.recording(0)
    extents = recording.extents()
    mine = [row for row in extents if row[0] == 9 and row[1] == recording.stream_index('eeg')]

    assert len(mine) == 2, 'the fixture stores fixation 9 in two EEG extents'

    samples = recording.epoch(9, 'eeg')

    assert samples is not None and samples.shape == (4, 105)
    np.testing.assert_array_equal(samples, np.concatenate([recording.extent(row) for row in mine]))
    assert not np.shares_memory(samples, recording.part('eeg', 0)), 'joined extents are a copy'


def test_an_epoch_of_an_event_or_stream_the_recording_lacks_is_refused(zuco: ir.Dataset) -> None:
    """An event row outside the table is an `IndexError`, a negative one included; an unknown stream a `KeyError`."""
    recording = zuco.recording(0)
    events = len(recording.events())

    for event in (-1, events):
        for read in (lambda row: recording.epoch(row, 'eeg'), recording.children, recording.text):
            with pytest.raises(IndexError, match=f'no event {event}; it has {events} events'):
                read(event)

    with pytest.raises(KeyError, match="no stream 'meg'"):
        recording.epoch(0, 'meg')


def test_children_are_the_events_naming_their_parent_in_event_order(zuco: ir.Dataset) -> None:
    """`children(event)` is every row whose `parent` is the event, ascending; an event nothing names has none."""
    first = zuco.recording(0)

    assert first.children(0) == [1, 6], "the first sentence's words"
    assert first.children(1) == [2, 3, 4, 5], "the first word's fixations"
    assert first.children(2) == [], 'a fixation is a leaf'

    for recording in all_recordings(zuco):
        parents = recording.events()[:, ir.EVENT_COLUMNS.index('parent')].tolist()

        for event in range(len(parents)):
            assert recording.children(event) == [row for row, parent in enumerate(parents) if parent == event]


def test_text_is_the_word_of_an_event_that_names_one_and_its_text_otherwise(zuco: ir.Dataset) -> None:
    """A sentence presents its text; a word, and a fixation on it, the word: the id read from the event text table."""
    texts = zuco.texts()
    first = zuco.recording(0)

    assert [texts[first.text(event)] for event in (0, 1, 2, 6)] == [
        ('sentence', 'The cat'),
        ('word', 'The'),
        ('word', 'The'),
        ('word', 'cat'),
    ]

    for recording in all_recordings(zuco):
        for event, (text, word) in enumerate(recording.event_texts().tolist()):
            assert recording.text(event) == (text if word == ir.NO_TEXT else word)


def test_text_of_an_event_that_presents_nothing_is_no_text(zuco: ir.Dataset) -> None:
    """An event with neither a text nor a word answers `NO_TEXT`, the mark the table itself uses."""
    recording = zuco.recording(0)
    nothing = np.full(recording.event_texts().shape, ir.NO_TEXT, dtype=np.uint64)

    # The fixture has no such event, so the table the reader slices is stood in for.
    recording._views[_native.ir.EVENT_TEXTS_PATH] = nothing

    assert recording.text(0) == ir.NO_TEXT


@pytest.mark.parametrize('seed', range(8))
def test_grouped_rows_are_the_rows_naming_each_key_in_table_order(seed: int) -> None:
    """For any column of row references, each key's group is exactly the rows naming it, in table order."""
    random = np.random.default_rng(seed)
    groups = int(random.integers(1, 12))
    keys = random.integers(-1, groups, size=int(random.integers(0, 60)))

    order, starts = _group_rows(keys, groups)

    assert len(starts) == groups + 1

    for key in range(groups):
        assert order[starts[key] : starts[key + 1]].tolist() == np.flatnonzero(keys == key).tolist()


def test_the_tables_are_grouped_once_however_many_events_are_read(
    zuco: ir.Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reading every event's children and samples sorts each of the two tables once, not once per event."""
    module = sys.modules['thought_embeddings.ir.recording']
    sorts: list[int] = []

    def counting(keys: np.ndarray, groups: int) -> tuple[np.ndarray, np.ndarray]:
        sorts.append(len(keys))

        return _group_rows(keys, groups)

    monkeypatch.setattr(module, '_group_rows', counting)
    recording = zuco.recording(0)

    for event in range(len(recording.events())):
        recording.children(event)
        recording.epoch(event, 'eeg')
        recording.epoch(event, 'gaze')

    assert sorted(sorts) == sorted([len(recording.events()), len(recording.extents())])


def test_cut_samples_are_plain_arrays_over_the_one_map(zuco: ir.Dataset) -> None:
    """Every sample reader hands out a plain `ndarray` view of the mapped part; `part` itself stays the memory map."""
    recording = zuco.recording(0)
    part = recording.part('eeg', 0)

    assert type(part) is np.memmap

    cut = [
        recording.span('eeg', 0),
        recording.extent(recording.extents()[0]),
        recording.epoch(0, 'eeg'),
        next(samples for _, samples in recording.epochs('sentence', 'eeg')),
    ]

    for samples in cut:
        assert type(samples) is np.ndarray, 'a `memmap` slice would run Python code for every epoch'
        assert np.shares_memory(samples, part), 'still a view: nothing is copied'
        assert samples.flags.writeable is False

    assert recording.part('eeg', 0) is part, 'the file is mapped once'


def test_a_recording_is_opened_once_while_a_caller_holds_it(zuco: ir.Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    """Asking for a recording again returns the one still held; once it is dropped, the dataset keeps nothing alive."""
    real = ir.Recording.open
    opened: list[Path] = []

    def counting(path: Path) -> ir.Recording:
        opened.append(path)

        return real(path)

    monkeypatch.setattr(ir.Recording, 'open', staticmethod(counting))

    first = zuco.recording(0)

    assert zuco.recording(0) is first
    assert zuco.recording(-len(zuco.recordings)) is first, 'a negative index names the same recording'
    assert len(opened) == 1

    other = zuco.recording(1)

    assert other is not first and len(opened) == 2

    held = weakref.ref(first)
    del first
    gc.collect()

    assert held() is None, 'the dataset holds its recordings weakly'
    assert zuco.recording(0).subject == 'ZAA'
    assert len(opened) == 3, 'a recording nobody holds any more is opened afresh'


def test_threads_asking_for_one_recording_all_get_the_same_object(
    zuco: ir.Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Threads racing to open one recording open it once and share that object, so it is checked and mapped once."""
    real = ir.Recording.open
    opened: list[Path] = []

    def slow(path: Path) -> ir.Recording:
        opened.append(path)
        # Long enough that every other thread asks while this open is still running.
        time.sleep(0.2)

        return real(path)

    monkeypatch.setattr(ir.Recording, 'open', staticmethod(slow))
    gc.collect()

    barrier = threading.Barrier(8)
    results: list[ir.Recording] = []
    lock = threading.Lock()

    def ask() -> None:
        barrier.wait()
        recording = zuco.recording(0)

        with lock:
            results.append(recording)

    threads = [threading.Thread(target=ask) for _ in range(8)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    assert len(results) == 8
    assert all(recording is results[0] for recording in results)
    assert len(opened) == 1, 'the threads that asked while it was opening waited for it'


def test_texts_are_decoded_from_the_map_without_copying_the_column(
    zuco_store: thought_embeddings.Store, zuco: ir.Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The text column is read in place: decoding never asks for the whole column as one `bytes` object."""
    expected = dict(zuco.texts())

    assert expected

    class InPlaceOnly(np.ndarray):
        """A mapped column that refuses to be copied into a `bytes` object."""

        def __bytes__(self) -> bytes:
            """Fails the test: the caller asked for a copy of every byte."""
            raise AssertionError('the text column was copied whole')

    module = sys.modules['thought_embeddings.ir.dataset']
    real = module._map

    def guarded(path: Path) -> np.ndarray:
        column = real(path)

        return column.view(InPlaceOnly) if path.name == Path(_native.ir.TEXT_BYTES_PATH).name else column

    monkeypatch.setattr(module, '_map', guarded)
    fresh = ir.dataset(zuco_store, 'zuco1')

    assert fresh is not None

    assert dict(fresh.texts()) == expected


def test_stream_kinds_are_one_closed_set_in_rust_python_and_the_type(zuco: ir.Dataset) -> None:
    """`STREAM_KINDS` is the native list, the `StreamKind` literal names the same kinds, and every stream has one."""
    assert ir.STREAM_KINDS == tuple(_native.ir.STREAM_KINDS) == ('neural', 'gaze', 'audio', 'auxiliary')
    assert typing.get_args(ir.StreamKind.__value__) == ir.STREAM_KINDS

    kinds = {stream.kind for recording in all_recordings(zuco) for stream in recording.streams}

    assert kinds == {'neural', 'gaze'}
    assert kinds <= set(ir.STREAM_KINDS)
