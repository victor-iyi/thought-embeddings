"""Tests for `thought_embeddings.ir` on the committed two-file corpus: every epoch equals the L2 reader's samples.

The corpus is built once for the session (`zuco_store`); each test reads it through its own `Dataset` (`zuco`).
"""

import dataclasses
import json
import sys
import threading
import time
import typing
from pathlib import Path

import numpy as np
import pytest
from conftest import CORPUS, all_recordings

import thought_embeddings
from thought_embeddings import ir
from thought_embeddings.data.zuco1 import parse


def test_a_store_without_a_build_has_no_dataset(store: thought_embeddings.Store) -> None:
    """Reading a dataset that was never built is None, not an error."""
    assert ir.dataset(store, 'zuco1') is None


def test_the_build_lowers_every_file_with_its_card_and_capabilities(zuco: ir.Dataset) -> None:
    """Two files become two recordings of two subjects; the card and the computed capabilities say what they are."""
    assert zuco.id == 'zuco1'
    assert zuco.card['modality'] == 'eeg' and zuco.card['paradigm'] == 'natural_reading'
    assert zuco.card['access'] == 'open'
    assert [(r.subject, r.task) for r in zuco.recordings] == [('ZAA', 'NR'), ('ZAB', 'SR')]
    assert zuco.subjects == ('ZAA', 'ZAB')
    assert not zuco.verified, 'nothing was checked against the parity oracle'

    for capability in ('text.sentence', 'text.word', 'neural.sentence', 'neural.fixation', 'montage.positions'):
        assert capability in zuco.capabilities

    assert zuco.capabilities <= set(ir.CAPABILITIES)
    assert zuco.missing(['neural.word_onset|neural.fixation', 'neural.trial']) == ['neural.trial']


def test_a_second_build_does_nothing_and_returns_the_same_dataset(
    zuco_store: thought_embeddings.Store, zuco: ir.Dataset
) -> None:
    """Every stage is a store artifact, so rebuilding an unchanged corpus is all hits with the same key."""
    artifacts = zuco_store.status().artifacts

    again = thought_embeddings.ingest.build(zuco_store, 'zuco1', CORPUS, jobs=1)

    assert again.key == zuco.key
    assert again == zuco, 'the dataset a build hands back is the one read through the pin'
    assert zuco_store.status().artifacts == artifacts


def test_streams_carry_their_montage_rate_and_form(zuco: ir.Dataset) -> None:
    """The EEG stream has ZuCo's 105 positioned channels at 500 Hz; the recording says its signal is segmented."""
    recording = zuco.recording(0)
    eeg = recording.streams[recording.stream_index('eeg')]

    assert (eeg.kind, eeg.rate_hz, len(eeg.channels)) == ('neural', 500.0, 105)
    assert str(eeg.montage['reference']).startswith('common average')
    assert eeg.montage['provenance'] == 'template'
    assert (eeg.channels[0], eeg.channels[-1]) == ('E2', 'Cz')
    assert recording.meta['form'] == 'segmented'
    assert recording.part('eeg', 0).flags.writeable is False

    with pytest.raises(KeyError, match='no stream'):
        recording.stream_index('meg')


@pytest.mark.parametrize('position', [0, 1])
def test_sentence_and_fixation_epochs_equal_the_l2_samples(
    zuco_store: thought_embeddings.Store, zuco: ir.Dataset, position: int
) -> None:
    """Every IR epoch is bit for bit the sample the independent L2 reader returns for the same sentence or slot."""
    recording = zuco.recording(position)
    file = parse(zuco_store, CORPUS, jobs=1).file(recording.subject, recording.task)  # type: ignore[arg-type]
    events = recording.events()
    sentence_code = ir.EVENT_KINDS.index('sentence')

    sentences = [(row, samples) for row, samples in recording.epochs('sentence', 'eeg')]

    assert sentences, 'the fixture has sentences with EEG'

    for row, samples in sentences:
        assert events[row, 0] == sentence_code
        np.testing.assert_array_equal(samples, file.sentence_eeg(int(events[row, 3])))

    slots = file.segment_table()
    expected = [file.segment_eeg(j) for j in range(len(slots))]
    expected = [samples for samples in expected if samples is not None]
    fixations = [samples for _, samples in recording.epochs('fixation', 'eeg')]

    assert len(fixations) == len(expected)

    for got, want in zip(fixations, expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_fixations_are_timed_by_the_eye_tracker_and_texts_decode(zuco: ir.Dataset) -> None:
    """Fixation events carry the eye-tracker timing code, and every event text resolves in the dataset's texts."""
    recording = zuco.recording(0)
    events = recording.events()
    fixation = events[:, 0] == ir.EVENT_KINDS.index('fixation')

    assert set(events[fixation, 4].tolist()) == {ir.TIMINGS.index('eye_tracker')}
    assert set(events[:, 5].tolist()) == {ir.ROLES.index('sole')}

    texts = zuco.texts()

    for text, word in recording.event_texts():
        assert int(text) == ir.NO_TEXT or int(text) in texts
        assert int(word) == ir.NO_TEXT or texts[int(word)][0] == 'word'


def test_content_ids_are_the_rust_ids_and_ignore_whitespace() -> None:
    """Python and Rust agree on content ids; whitespace never makes two stimuli out of one."""
    assert ir.content_id('sentence', 'The cat sat.') == ir.content_id('sentence', '  The cat\n sat. ')
    assert ir.content_id('sentence', 'The cat sat.') != ir.content_id('word', 'The cat sat.')
    assert ir.normalize(' a \t b ') == 'a b'

    with pytest.raises(ValueError, match='unknown level'):
        ir.content_id('paragraph', 'x')  # pyright: ignore[reportArgumentType] -- the refusal is what is tested


def test_a_directory_that_is_not_ir_raises_ir_error(tmp_path: Path) -> None:
    """Opening anything that is not a valid recording or dataset is an `IrError`, never a crash."""
    with pytest.raises(ir.IrError):
        ir.Recording.open(tmp_path)

    with pytest.raises(ir.IrError):
        ir.Dataset.open(tmp_path)


def test_a_dataset_opened_without_a_store_cannot_resolve_recordings(zuco: ir.Dataset) -> None:
    """A bare dataset directory has no store, so its recordings stay unresolved instead of being guessed."""
    bare = ir.Dataset.open(zuco.root)

    assert bare.recordings[0].root is None

    with pytest.raises(ValueError, match='without a store'):
        bare.recording(0)


def test_a_shifted_fixation_slot_is_noted_in_the_provenance(zuco: ir.Dataset) -> None:
    """The fixture's slot stored in the next sentence's buffer is stated in the recording's notes, not hidden."""
    recording = next(zuco.recording(i) for i, r in enumerate(zuco.recordings) if r.subject == 'ZAA')
    notes = recording.meta['provenance']['notes']

    assert any('neighbouring sentence' in str(note) for note in notes), notes


def test_epochs_reuse_one_map_per_file(zuco: ir.Dataset) -> None:
    """Every epoch of a recording is a view into the same mapped part, never a fresh map."""
    recording = zuco.recording(0)
    parts = {id(samples.base) for _, samples in recording.epochs('sentence', 'eeg')}

    assert len(parts) == 1


def test_every_extent_lies_inside_its_span(zuco: ir.Dataset) -> None:
    """An extent's rows are a sub-range of its span: `extent(row)` is that slice of `span(...)`, sharing its memory."""
    for recording in all_recordings(zuco):
        extents = recording.extents()

        assert len(extents) > 0

        for row in extents:
            event, stream_index, span, onset, duration = (int(value) for value in row)
            stream = recording.streams[stream_index].name
            samples = recording.span(stream, span)

            assert 0 <= onset and 0 < duration and onset + duration <= len(samples), (event, stream)

            got = recording.extent(row)

            np.testing.assert_array_equal(got, samples[onset : onset + duration])
            assert np.shares_memory(got, samples)


@pytest.mark.parametrize('kind', ir.EVENT_KINDS)
def test_epochs_are_the_extents_of_their_kind_in_event_order(zuco: ir.Dataset, kind: ir.EventKind) -> None:
    """`epochs` yields each event of the kind once, in event order: one extent as a view, several laid end to end."""
    for recording in all_recordings(zuco):
        for stream in recording.streams:
            rows = recording.extents_of(kind, stream.name)
            epochs = list(recording.epochs(kind, stream.name))

            assert rows[:, 0].tolist() == sorted(rows[:, 0].tolist())
            assert [event for event, _ in epochs] == sorted(set(rows[:, 0].tolist()))

            for event, samples in epochs:
                pieces = [recording.extent(row) for row in rows if row[0] == event]

                np.testing.assert_array_equal(samples, np.concatenate(pieces))

                if len(pieces) == 1:
                    assert np.shares_memory(samples, pieces[0]), 'a single extent is a view, not a copy'


def test_epochs_reach_every_part_of_a_multi_part_stream(zuco: ir.Dataset) -> None:
    """A stream stored in several parts yields epochs from each part, every one a view of its own part's map."""
    recording = zuco.recording(0)
    eeg = recording.streams[recording.stream_index('eeg')]

    assert len(eeg.parts) > 1, 'the fixture splits EEG into parts'

    spans = recording.spans('eeg')

    bases = {}

    for event, samples in recording.epochs('fixation', 'eeg'):
        rows = [r for r in recording.extents_of('fixation', 'eeg') if r[0] == event]

        if len(rows) > 1:
            continue  # stored in two places: joined, a copy

        part = int(spans[rows[0][2], 0])

        assert np.shares_memory(samples, recording.part('eeg', part))

        bases[part] = samples

    assert len(bases) > 1


def test_extents_of_an_unknown_kind_or_stream_is_refused(zuco: ir.Dataset) -> None:
    """A kind outside `EVENT_KINDS` is a `ValueError`, a stream the recording lacks a `KeyError`, before any epoch."""
    recording = zuco.recording(0)

    with pytest.raises(ValueError, match="unknown event kind 'paragraph'; the kinds are sentence, word"):
        recording.extents_of('paragraph', 'eeg')  # pyright: ignore[reportArgumentType] -- the refusal is what is tested

    with pytest.raises(KeyError, match="no stream 'meg'"):
        next(recording.epochs('fixation', 'meg'))

    with pytest.raises(KeyError, match="no stream 'meg'"):
        recording.spans('meg')


def test_span_reads_the_rows_its_table_names_and_checks_its_index(zuco: ir.Dataset) -> None:
    """`span` is the `rows` rows from `start` of its `part`; negative indices count from the end; others raise."""
    recording = zuco.recording(0)
    table = recording.spans('eeg')

    for index, (part, start, rows, _) in enumerate(table.tolist()):
        got = recording.span('eeg', index)

        assert got.shape == (rows, 105)
        np.testing.assert_array_equal(got, recording.part('eeg', part)[start : start + rows])

    np.testing.assert_array_equal(recording.span('eeg', -1), recording.span('eeg', len(table) - 1))

    with pytest.raises(IndexError):
        recording.span('eeg', len(table))

    with pytest.raises(FileNotFoundError):
        recording.part('eeg', len(recording.streams[0].parts))


def test_features_have_one_row_per_event_and_are_none_without_feature_names(zuco: ir.Dataset) -> None:
    """The feature table is `(events, features)`; a recording that declares no features has none to read."""
    recording = zuco.recording(0)
    features = recording.features()

    assert features is not None
    assert features.shape == (len(recording.events()), len(recording.feature_names))
    assert features.flags.writeable is False

    word = recording.events()[:, 0] == ir.EVENT_KINDS.index('word')

    assert np.isnan(features[~word]).all(), 'only words carry eye-tracking features in ZuCo'
    assert dataclasses.replace(recording, feature_names=()).features() is None


def test_every_text_is_stored_under_its_own_content_id(zuco: ir.Dataset) -> None:
    """Texts are identified by content: each text's id is `content_id(level, text)`, and the text is normalised."""
    texts = zuco.texts()

    assert texts

    for text_id, (level, text) in texts.items():
        assert level in ir.LEVELS
        assert ir.normalize(text) == text
        assert ir.content_id(level, text) == text_id


def test_texts_are_decoded_once_per_dataset(zuco: ir.Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    """The second `texts()` call serves the decoded mapping without reading the text tables again."""
    first = dict(zuco.texts())
    module = sys.modules['thought_embeddings.ir.dataset']  # the package attribute of that name is the function
    monkeypatch.setattr(module, '_map', lambda _: pytest.fail('the text tables were read again'))

    assert dict(zuco.texts()) == first

    with pytest.raises(TypeError):
        zuco.texts()[0] = ('word', 'x')  # type: ignore[index]


def test_a_dataset_equals_itself_after_its_texts_are_decoded(
    zuco_store: thought_embeddings.Store, zuco: ir.Dataset
) -> None:
    """Decoded texts held for reuse are not part of a dataset's identity, nor are a recording's memory maps."""
    zuco.texts()
    again = ir.dataset(zuco_store, 'zuco1')

    assert again == zuco

    recording = zuco.recording(0)
    list(recording.epochs('sentence', 'eeg'))

    assert ir.Recording.open(recording.root) == recording


def test_the_card_serialises_with_sorted_keys_and_round_trips(zuco: ir.Dataset) -> None:
    """`card_json` is stable text (sorted keys) that decodes back to the card."""
    text = ir.card_json(zuco)
    decoded = json.loads(text)

    assert decoded == dict(zuco.card)
    assert list(decoded) == sorted(decoded)
    assert ir.card_json(ir.Dataset.open(zuco.root)) == text

    shuffled = dataclasses.replace(zuco, card=typing.cast('ir.CardRecord', {'zeta': 1, 'id': 'zuco1', 'alpha': [2, 1]}))

    assert ir.card_json(shuffled) == '{\n  "alpha": [\n    2,\n    1\n  ],\n  "id": "zuco1",\n  "zeta": 1\n}'


def test_missing_reports_unmet_requirements_in_order(zuco: ir.Dataset) -> None:
    """Nothing required means nothing missing; an `a|b` entry is unmet only when every option is."""
    assert zuco.missing([]) == []
    assert zuco.missing(list(zuco.capabilities)) == []
    assert zuco.missing(['neural.trial|neural.fixation', 'neural.fixation|neural.trial']) == [], 'one option suffices'

    assert zuco.missing(['neural.trial|neural.word_onset', 'text.word', 'audio.stream']) == [
        'neural.trial|neural.word_onset',
        'audio.stream',
    ]


def test_missing_reads_a_requirement_as_the_rust_crates_do(zuco: ir.Dataset) -> None:
    """Spaces around a name are ignored, and an entry naming something that is no capability never passes."""
    assert 'text.word' in zuco.capabilities and 'neural.trial' not in zuco.capabilities

    assert zuco.missing(['text.word | text.label', ' neural.trial|text.word ']) == [], 'spaces do not change a name'
    assert zuco.missing(['text.word|text.wrod']) == ['text.word|text.wrod'], 'a mistyped option fails its entry'
    assert zuco.missing(['', 'text.word|']) == ['', 'text.word|'], 'an empty entry or option is no capability'
    assert zuco.missing(('text.word', 'neural.trial')) == ['neural.trial']  # type: ignore[arg-type]


def test_a_recording_index_out_of_range_is_an_index_error(zuco: ir.Dataset) -> None:
    """`recording(i)` indexes like a sequence: negative from the end, past the end an `IndexError`."""
    assert zuco.recording(-1).subject == zuco.recordings[-1].subject

    with pytest.raises(IndexError):
        zuco.recording(len(zuco.recordings))


def test_index_entries_count_the_events_each_recording_holds(zuco: ir.Dataset) -> None:
    """Each index entry's per-kind event counts are the counts in that recording's event table."""
    for entry, recording in zip(zuco.recordings, all_recordings(zuco), strict=True):
        kinds = recording.events()[:, 0].tolist()
        counted = {kind: kinds.count(code) for code, kind in enumerate(ir.EVENT_KINDS) if code in kinds}

        assert {kind: n for kind, n in entry.events.items() if n} == counted
        assert (entry.subject, entry.task, entry.root) == (recording.subject, recording.task, recording.root)


def test_stream_rows_and_spans_count_the_span_table(zuco: ir.Dataset) -> None:
    """`Stream.rows` is the sample rows its spans cover and `Stream.spans` the number of spans, for every stream."""
    for recording in all_recordings(zuco):
        for stream in recording.streams:
            spans = recording.spans(stream.name)

            assert stream.spans == len(spans)
            assert stream.rows == int(spans[:, ir.SPAN_COLUMNS.index('rows')].sum())
            assert stream.parts == tuple(len(recording.part(stream.name, i)) for i in range(len(stream.parts)))


def _identity(session: str | None, run: str | None) -> ir.RecordingIdRecord:
    """A native recording identity with the given session and run.

    Args:
        session (str | None): The session.
        run (str | None): The run.

    Returns:
        ir.RecordingIdRecord: The identity record.
    """
    return {'dataset': 'demo', 'subject': 'S01', 'session': session, 'task': 'listen', 'run': run, 'aggregate': False}


def test_session_and_run_are_read_from_their_own_fields() -> None:
    """A source with sessions and runs keeps each in its own attribute, in the index and in the opened recording."""
    stream = {
        'name': 'eeg',
        'kind': 'neural',
        'rate_hz': 250.0,
        'rate_source': 'declared',
        'montage': {'name': 'demo', 'channels': [{'name': 'Cz'}, {'name': 'Pz'}]},
        'parts': [3, 4],
        'rows': 7,
        'spans': 2,
    }

    # Only the keys the reader reads: the rest of a description plays no part here.
    recording = ir.Recording._from(
        typing.cast(
            'ir.RecordingRecord',
            {
                'id': _identity('ses-1', 'run-2'),
                'root': '/nowhere/recording',
                'streams': [stream],
                'features': [{'name': 'FFD'}],
            },
        )
    )

    assert (recording.session, recording.run, recording.task) == ('ses-1', 'run-2', 'listen')

    (eeg,) = recording.streams

    assert (eeg.channels, eeg.parts, eeg.rows, eeg.spans, eeg.rate_hz) == (('Cz', 'Pz'), (3, 4), 7, 2, 250.0)
    assert recording.feature_names == ('FFD',)

    dataset = ir.Dataset._from(
        typing.cast(
            'ir.DatasetIndexRecord',
            {
                'root': '/nowhere/dataset',
                'key': None,
                'card': {'id': 'demo'},
                'verified': False,
                'verification': 'no independent reader',
                'capabilities': ['neural.trial'],
                'subjects': ['S01'],
                'tasks': ['listen'],
                'recordings': [
                    {'key': 'k1', 'id': _identity('ses-1', 'run-2'), 'root': None, 'events': {'trial': 4}},
                    {'key': 'k2', 'id': _identity(None, None), 'root': '/nowhere/r2', 'events': {}},
                ],
            },
        )
    )

    first, second = dataset.recordings

    assert (first.session, first.run, first.root, dict(first.events)) == ('ses-1', 'run-2', None, {'trial': 4})
    assert (second.session, second.run, second.root) == (None, None, Path('/nowhere/r2'))


def test_an_extent_row_with_a_negative_stream_or_span_is_refused(zuco: ir.Dataset) -> None:
    """Table codes are never negative: -1 raises `IndexError` instead of reading the last stream or span."""
    recording = zuco.recording(0)
    row = recording.extents()[0].copy()

    for column in ('stream', 'span'):
        bad = row.copy()
        bad[ir.EXTENT_COLUMNS.index(column)] = -1

        with pytest.raises(IndexError, match='a row names both by a code from 0'):
            recording.extent(bad)

    beyond = row.copy()
    beyond[ir.EXTENT_COLUMNS.index('stream')] = len(recording.streams)

    with pytest.raises(IndexError):
        recording.extent(beyond)


def test_datasets_recordings_and_streams_hash_like_they_compare(
    zuco_store: thought_embeddings.Store, zuco: ir.Dataset
) -> None:
    """Equal objects hash equal, so they work as dict keys and set members, decoded texts and memory maps aside."""
    again = ir.dataset(zuco_store, 'zuco1')

    assert again is not None

    zuco.texts()

    assert hash(again) == hash(zuco) and len({zuco, again}) == 1

    recording = zuco.recording(0)
    list(recording.epochs('sentence', 'eeg'))
    reopened = ir.Recording.open(recording.root)

    assert hash(reopened) == hash(recording) and {recording: 1}[reopened] == 1
    assert len(set(recording.streams)) == len(recording.streams)
    assert len(set(zuco.recordings)) == len(zuco.recordings)
    assert hash(zuco.recordings[0]) == hash(again.recordings[0])


def _slow_map(monkeypatch: pytest.MonkeyPatch, delay: float) -> list[str]:
    """Replaces the module's `_map` with one that records each file it maps and waits `delay` seconds first.

    Args:
        monkeypatch (pytest.MonkeyPatch): The test's monkeypatch.
        delay (float): Seconds to wait before mapping, to widen any race.

    Returns:
        list[str]: The names of the files mapped so far, appended to as they are.
    """
    module = sys.modules['thought_embeddings.ir.dataset']
    real = module._map
    mapped: list[str] = []

    def slow(path: Path) -> np.ndarray:
        mapped.append(path.name)
        time.sleep(delay)

        return real(path)

    monkeypatch.setattr(module, '_map', slow)

    return mapped


def test_concurrent_first_calls_to_texts_decode_once_and_all_get_the_whole_mapping(
    zuco_store: thought_embeddings.Store, zuco: ir.Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Threads racing on the first `texts()` never see a partial mapping: one decodes, every one gets the same one."""
    expected = dict(zuco.texts())
    fresh = ir.dataset(zuco_store, 'zuco1')

    assert fresh is not None

    mapped = _slow_map(monkeypatch, 0.05)
    barrier = threading.Barrier(8)
    results: list[object] = []

    def call() -> None:
        barrier.wait()
        results.append(fresh.texts())

    threads = [threading.Thread(target=call) for _ in range(8)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    assert len(results) == 8
    assert all(result is results[0] for result in results), 'every caller gets the one published mapping'
    assert dict(results[0]) == expected  # type: ignore[call-overload]
    assert len(mapped) == 2, f'the two text tables are mapped once, not once per thread: {mapped}'


def test_a_dataset_without_texts_is_decoded_once_too(zuco: ir.Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty text table is a decoded result, not "not decoded yet": the second call reads nothing."""
    module = sys.modules['thought_embeddings.ir.dataset']
    calls: list[Path] = []

    def empty(path: Path) -> np.ndarray:
        calls.append(path)

        return np.empty((0, 4), dtype=np.int64) if len(calls) == 1 else np.empty(0, dtype=np.uint8)

    monkeypatch.setattr(module, '_map', empty)

    assert dict(zuco.texts()) == {}
    assert dict(zuco.texts()) == {}
    assert len(calls) == 2, 'the units and bytes tables were mapped once each'


def keys(record: type) -> frozenset[str]:
    """Every key a `TypedDict` declares, required or not.

    Args:
        record (type): The `TypedDict`.

    Returns:
        frozenset[str]: Its keys.
    """
    return frozenset(getattr(record, '__required_keys__') | getattr(record, '__optional_keys__'))


def matches(record: object, typed: type) -> bool:
    """Whether a record holds every required key of its `TypedDict` and no key it does not declare.

    Args:
        record (object): A record the native module returned.
        typed (type): The `TypedDict` that names it.

    Returns:
        bool: Whether the keys match.
    """
    found = set(typing.cast('dict[str, object]', record))

    return getattr(typed, '__required_keys__') <= found <= keys(typed)


def test_the_ir_records_have_exactly_their_typed_keys(zuco_store: thought_embeddings.Store, zuco: ir.Dataset) -> None:
    """A dataset index read through the store and from its folder, and each recording, match their `TypedDict`s."""
    located = thought_embeddings._native.ir.dataset_index(zuco_store, 'zuco1')
    bare = thought_embeddings._native.ir.open_dataset(zuco.root)

    assert located is not None and 'key' in located and 'key' not in bare

    for index in (located, bare):
        assert matches(index, ir.DatasetIndexRecord) and matches(index['card'], ir.CardRecord)
        assert all(matches(entry, ir.RecordingEntryRecord) for entry in index['recordings'])
        assert all(matches(entry['id'], ir.RecordingIdRecord) for entry in index['recordings'])
        assert all(matches(s, ir.StreamSummaryRecord) for entry in index['recordings'] for s in entry['streams'])

    roots = [entry.root for entry in zuco.recordings if entry.root is not None]

    for record in thought_embeddings._native.ir.open_recordings(roots):
        assert matches(record, ir.RecordingRecord) and matches(record['counts'], ir.CountsRecord)
        assert matches(record['provenance'], ir.ProvenanceRecord) and matches(record['id'], ir.RecordingIdRecord)
        assert all(matches(feature, ir.FeatureRecord) for feature in record['features'])

        for stream in record['streams']:
            assert matches(stream, ir.StreamRecord) and matches(stream['montage'], ir.MontageRecord)
            assert all(matches(channel, ir.ChannelRecord) for channel in stream['montage']['channels'])


def sorted_everywhere(node: object) -> bool:
    """Whether every dict in a record lists its keys in ascending order, as JSON objects are stored.

    Args:
        node (object): A record, or a part of one.

    Returns:
        bool: Whether the keys are sorted at every level.
    """
    if isinstance(node, dict):
        record = typing.cast('dict[str, object]', node)

        return list(record) == sorted(record) and all(sorted_everywhere(item) for item in record.values())

    if isinstance(node, list):
        return all(sorted_everywhere(item) for item in typing.cast('list[object]', node))

    return True


def test_each_ir_record_is_its_json_file_with_its_directories_and_sorted_keys(
    zuco_store: thought_embeddings.Store, zuco: ir.Dataset
) -> None:
    """Each `ir` record is its artifact's JSON file with its directories (and key) beside it, keys sorted throughout."""
    native = thought_embeddings._native.ir
    index = json.loads((zuco.root / 'dataset.json').read_text())
    roots = [str(entry.root) for entry in zuco.recordings]
    located = native.dataset_index(zuco_store, 'zuco1')
    rooted = [entry | {'root': root} for entry, root in zip(index['recordings'], roots, strict=True)]

    assert native.open_dataset(zuco.root) == index | {'root': str(zuco.root)}
    assert located == index | {'key': zuco.key, 'recordings': rooted, 'root': str(zuco.root)}

    records = native.open_recordings(roots)

    assert records == [native.open_recording(root) for root in roots]
    assert records == [json.loads((Path(root) / 'recording.json').read_text()) | {'root': root} for root in roots]
    assert all(sorted_everywhere(record) for record in (located, native.open_dataset(zuco.root), *records))


def test_the_montage_values_lie_in_their_closed_sets(zuco: ir.Dataset) -> None:
    """Every channel kind, unit, status, frame and provenance the fixture holds is a value of its `Literal`."""
    for entry in all_recordings(zuco):
        for stream in entry.streams:
            montage = stream.montage

            assert montage['frame'] is None or montage['frame'] in typing.get_args(ir.Frame.__value__)
            assert montage['provenance'] is None or montage['provenance'] in typing.get_args(
                ir.PositionsProvenance.__value__
            )

            for channel in montage['channels']:
                assert channel['kind'] in typing.get_args(ir.ChannelKind.__value__)
                assert channel['unit'] in typing.get_args(ir.ChannelUnit.__value__)
                assert channel['status'] in typing.get_args(ir.ChannelStatus.__value__)


def test_a_capability_outside_the_closed_set_is_refused_naming_them() -> None:
    """`unmet` reads each capability at the boundary, so a name that is none of them is a `ValueError` listing them."""
    with pytest.raises(ValueError, match='choose one of text.'):
        thought_embeddings._native.ir.unmet([typing.cast('ir.Capability', 'text.nothing')], ['text.word'])
