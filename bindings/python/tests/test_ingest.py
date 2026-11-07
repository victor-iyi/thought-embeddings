"""Tests for `thought_embeddings.ingest`: the dataset-agnostic engine, on the committed two-file ZuCo-shaped corpus."""

import dataclasses
import json
import shutil
import sys
from pathlib import Path

import pytest
from conftest import CORPUS, PARITY

import thought_embeddings
from thought_embeddings.data import zuco1
from thought_embeddings.ingest import (
    DATASETS,
    FetchedFile,
    IngestError,
    Parity,
    SourceIndex,
    Unit,
    build,
    fetch,
    source,
    verify,
)


def test_every_implemented_dataset_is_listed() -> None:
    """`DATASETS` names the datasets with an adapter, as `the datasets` marks them."""
    assert 'zuco1' in DATASETS


def test_build_returns_the_dataset_and_pins_both_indexes(store: thought_embeddings.Store) -> None:
    """A build pins the source and dataset indexes; a second build does no work and returns the same dataset."""
    dataset = build(store, 'zuco1', CORPUS, jobs=2)
    assert len(dataset.recordings) == 2
    index = source(store, 'zuco1')
    assert index is not None
    assert (index.dataset, index.native, len(index)) == ('zuco1', 'zuco1.l2', 2)
    assert not index.verified
    pins = dict(store.pins())
    assert pins['source.zuco1'] == index.key
    assert pins['dataset.zuco1'] == dataset.key

    artifacts = store.status().artifacts
    again = build(store, 'zuco1', CORPUS)
    assert again.key == dataset.key
    assert store.status().artifacts == artifacts


def test_each_source_is_hashed_in_the_pass_that_parsed_it(store: thought_embeddings.Store) -> None:
    """The build records each source file's BLAKE3, and it is the store's fingerprint of that file."""
    build(store, 'zuco1', CORPUS)
    index = source(store, 'zuco1')
    assert index is not None
    for unit in index:
        (file,) = unit.sources
        assert store.fingerprint(CORPUS / file.path) == file.blake3
        assert file.bytes == (CORPUS / file.path).stat().st_size
        assert unit.root is not None and unit.root.is_dir()
        assert unit.digest is None, 'a build never computes a digest'


def test_a_store_without_a_build_has_no_source_index(store: thought_embeddings.Store) -> None:
    """`source` answers None rather than raising when nothing was built."""
    assert source(store, 'zuco1') is None


def test_an_unknown_dataset_is_an_ingest_error_naming_the_implemented_ones(store: thought_embeddings.Store) -> None:
    """A dataset id with no adapter raises `IngestError` before anything is read."""
    with pytest.raises(IngestError, match='implemented: zuco1'):
        build(store, 'zuco9', CORPUS)


def test_verify_refuses_a_missing_reference_folder(store: thought_embeddings.Store, tmp_path: Path) -> None:
    """A mistyped reference folder must not read as success; an unbuilt dataset cannot be verified."""
    with pytest.raises(IngestError, match='no source index'):
        verify(store, 'zuco1', tmp_path)
    build(store, 'zuco1', CORPUS)
    with pytest.raises(IngestError, match='not a directory'):
        verify(store, 'zuco1', tmp_path / 'no-such-dir')


def test_verify_fails_like_the_cli_on_missing_references_or_a_failed_unit(
    store: thought_embeddings.Store, tmp_path: Path
) -> None:
    """A partial reference folder is refused unless `allow_missing`, and a failed unit always is; both are recorded."""
    build(store, 'zuco1', CORPUS)
    references = tmp_path / 'references'
    references.mkdir()
    (references / 'resultsZAA_NR.json').write_text('{}')  # a digest with no patterns: it cannot match

    with pytest.raises(IngestError, match='1 of 2 units have no reference digest: resultsZAB_SR.mat') as both:
        verify(store, 'zuco1', references)
    assert 'parity failed for resultsZAA_NR.mat' in str(both.value), 'a missing reference must not hide a failed unit'
    with pytest.raises(IngestError, match='parity failed for resultsZAA_NR.mat'):
        verify(store, 'zuco1', references, allow_missing=True)

    index = source(store, 'zuco1')
    assert index is not None
    assert [unit.parity.state for unit in index] == ['fail', 'unchecked']
    assert not index.verified


@pytest.fixture
def references(tmp_path: Path) -> Path:
    """A writable copy of the scipy reader's digests of the fixture corpus.

    Args:
        tmp_path (Path): pytest's per-test scratch directory.

    Returns:
        Path: The reference folder.
    """
    return Path(shutil.copytree(PARITY, tmp_path / 'references'))


def test_verify_against_the_independent_reader_passes_and_publishes_a_verified_index(
    store: thought_embeddings.Store, references: Path
) -> None:
    """The Rust parse matches the scipy reader on every pattern; the republished index, corpus and dataset say so."""
    build(store, 'zuco1', CORPUS, jobs=1)

    index = verify(store, 'zuco1', references, jobs=2)

    assert index.verified and index.all_pass
    index.require_verified()
    assert [(unit.parity.state, unit.parity.mismatched) for unit in index] == [('pass', 0), ('pass', 0)]
    assert all(unit.parity.patterns > 0 and unit.parity.key is not None for unit in index)
    assert all(unit.digest is not None for unit in index), 'verify records the digest it compared'
    assert source(store, 'zuco1') == index
    assert dict(store.pins())['source.zuco1'] == index.key
    corpus = zuco1.corpus(store)
    assert corpus is not None and corpus.verified
    assert [file.digest for file in corpus] == [unit.digest for unit in index]
    corpus.require_verified()
    dataset = thought_embeddings.ir.dataset(store, 'zuco1')
    assert dataset is not None and dataset.verified


def test_a_second_verify_reuses_every_digest_and_republishes_the_same_index(
    store: thought_embeddings.Store, references: Path
) -> None:
    """Digests are store artifacts: verifying an unchanged corpus again computes nothing and keeps the index key."""
    build(store, 'zuco1', CORPUS, jobs=1)
    first = verify(store, 'zuco1', references)
    artifacts = store.status().artifacts

    again = verify(store, 'zuco1', references)

    assert again.key == first.key
    assert store.status().artifacts == artifacts


def test_one_mismatched_pattern_fails_its_unit_and_only_its_unit(
    store: thought_embeddings.Store, references: Path
) -> None:
    """A reference digest differing in one pattern fails that unit with one mismatch; the other unit still passes."""
    build(store, 'zuco1', CORPUS, jobs=1)
    digest_path = references / 'resultsZAB_SR.json'
    digest = json.loads(digest_path.read_text())
    digest['sentenceData.rawData']['blake3'] = '0' * 64
    digest_path.write_text(json.dumps(digest))

    with pytest.raises(IngestError, match='parity failed for resultsZAB_SR.mat'):
        verify(store, 'zuco1', references)

    index = source(store, 'zuco1')
    assert index is not None and not index.verified
    assert [(unit.parity.state, unit.parity.mismatched) for unit in index] == [('pass', 0), ('fail', 1)]
    with pytest.raises(IngestError, match='1 failed'):
        index.require_verified()


def test_a_reference_computed_from_another_source_is_refused(store: thought_embeddings.Store, references: Path) -> None:
    """A digest whose sidecar names other source bytes cannot vouch for the indexed file, so nothing is checked."""
    build(store, 'zuco1', CORPUS, jobs=1)
    sidecar = references / 'resultsZAA_NR.source.json'
    record = json.loads(sidecar.read_text())
    record['source_blake3'] = '0' * 64
    sidecar.write_text(json.dumps(record))

    with pytest.raises(IngestError, match='was computed from source 0{64}, but the indexed source is'):
        verify(store, 'zuco1', references)

    index = source(store, 'zuco1')
    assert index is not None
    assert [unit.parity.state for unit in index] == ['unchecked', 'unchecked']


def test_the_source_index_describes_each_unit_and_finds_it_by_name(store: thought_embeddings.Store) -> None:
    """Units are sorted by name, carry their source sizes, and `unit` finds one or raises `KeyError` naming it."""
    build(store, 'zuco1', CORPUS, jobs=1)
    index = source(store, 'zuco1')
    assert index is not None

    assert [unit.name for unit in index] == sorted(unit.name for unit in index.units)
    assert len(index) == len(index.units) == 2
    unit = index.unit('resultsZAB_SR.mat')
    assert (unit.subject, unit.session, unit.task) == ('ZAB', None, 'SR')
    assert unit.source_bytes == (CORPUS / 'resultsZAB_SR.mat').stat().st_size
    assert set(unit.bytes) == set(unit.groups) == {'samples/', 'index/', 'fields/'}
    assert all(size > 0 for size in unit.bytes.values())
    with pytest.raises(KeyError, match="no unit 'resultsZZZ_NR.mat' in the zuco1 source index"):
        index.unit('resultsZZZ_NR.mat')


def test_a_unit_without_a_native_parse_reads_with_empty_defaults() -> None:
    """A dataset with no native parse records no root, groups, summary or parity details; they read as empty."""
    record = {
        'name': 'sub-01_task-listen',
        'subject': '01',
        'sources': [
            {'path': 'sub-01/eeg.edf', 'blake3': 'ab' * 32, 'bytes': 10},
            {'path': 'sub-01/events.tsv', 'blake3': 'cd' * 32, 'bytes': 5},
        ],
        'parity': {'state': 'unchecked'},
    }

    unit = Unit._from_record(record)

    assert (unit.session, unit.task, unit.native, unit.root, unit.digest) == (None, None, None, None, None)
    assert (dict(unit.groups), dict(unit.bytes), dict(unit.summary)) == ({}, {}, {})
    assert unit.parity == Parity(state='unchecked')
    assert unit.source_bytes == 15
    assert [file.path for file in unit.sources] == ['sub-01/eeg.edf', 'sub-01/events.tsv']


def test_an_unverified_empty_index_is_refused_and_a_verified_one_passes() -> None:
    """With no units the gate rests on the `verified` flag alone, as in Rust; `all_pass` is vacuously true."""
    empty = SourceIndex(key='0' * 64, dataset='demo', native=None, verified=False, units=())

    assert empty.all_pass
    with pytest.raises(IngestError, match='not verified'):
        empty.require_verified()
    dataclasses.replace(empty, verified=True).require_verified()


def test_fetch_of_a_dataset_without_an_adapter_fails_before_any_download(store: thought_embeddings.Store) -> None:
    """`fetch` refuses an unknown dataset id with `IngestError`, naming the implemented ones, without the network."""
    with pytest.raises(IngestError, match='implemented: zuco1'):
        fetch(store, 'zuco9')


def test_fetch_returns_one_typed_file_per_native_record(
    store: thought_embeddings.Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The native fetch summary becomes `FetchedFile`s in its order, sizes as ints and outcomes as given."""
    calls: list[tuple[object, ...]] = []

    def native_fetch(*args: object) -> dict[str, object]:
        calls.append(args)
        return {
            'files': [
                {'path': 'a.mat', 'bytes': 3, 'outcome': 'present'},
                {'path': 'b.mat', 'bytes': 7, 'outcome': 'resumed'},
            ]
        }

    monkeypatch.setattr(sys.modules['thought_embeddings.ingest.source']._native, 'fetch', native_fetch)

    files = fetch(store, 'zuco1', '/data/zuco1', jobs=3)

    assert files == (FetchedFile('a.mat', 3, 'present'), FetchedFile('b.mat', 7, 'resumed'))
    assert calls == [(store, 'zuco1', '/data/zuco1', 3)]


def test_a_build_warns_when_the_lowered_data_lacks_an_expected_capability(
    store: thought_embeddings.Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A capability the registry expects but the lowering does not give is a warning naming it, not silence."""
    module = sys.modules['thought_embeddings.ingest.build']
    native_build = module._native.build

    def with_unmet(*args: object) -> dict[str, object]:
        return native_build(*args) | {'unmet': ['neural.trial']}

    monkeypatch.setattr(module._native, 'build', with_unmet)

    with pytest.warns(UserWarning, match=r"expects zuco1 to have \['neural.trial'\]"):
        dataset = build(store, 'zuco1', CORPUS, jobs=1)
    assert dataset.id == 'zuco1'


def test_a_build_whose_pin_cannot_be_read_back_is_an_ir_error(
    store: thought_embeddings.Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the dataset pin is gone right after the build, `build` raises `IrError` rather than returning None."""
    monkeypatch.setattr(sys.modules['thought_embeddings.ingest.build'], 'dataset', lambda *_: None)

    with pytest.raises(thought_embeddings.ir.IrError, match='no dataset.zuco1 pin'):
        build(store, 'zuco1', CORPUS, jobs=1)


def test_a_verify_whose_pin_cannot_be_read_back_is_an_ingest_error(
    store: thought_embeddings.Store, references: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the source pin is gone right after the verify, `verify` raises `IngestError` rather than returning None."""
    build(store, 'zuco1', CORPUS, jobs=1)
    monkeypatch.setattr(sys.modules['thought_embeddings.ingest.source'], 'source', lambda *_: None)

    with pytest.raises(IngestError, match='no source.zuco1 pin'):
        verify(store, 'zuco1', references)


def test_build_forwards_jobs_and_fetch_to_the_engine(
    store: thought_embeddings.Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`build(..., jobs=n, fetch=True)` hands the engine exactly the dataset, folder, `n` and `fetch=True`."""
    module = sys.modules['thought_embeddings.ingest.build']  # the package attribute of that name is the function
    real = module._native.build
    calls: list[tuple[object, ...]] = []

    def recording(*arguments: object) -> object:
        calls.append(arguments[1:])
        store, dataset_id, source, jobs, _ = arguments

        return real(store, dataset_id, source, jobs, False)  # the recorded `fetch` is checked; the network is not used

    monkeypatch.setattr(module._native, 'build', recording)

    build(store, 'zuco1', CORPUS, jobs=3, fetch=True)
    build(store, 'zuco1', CORPUS)

    assert calls == [('zuco1', CORPUS, 3, True), ('zuco1', CORPUS, None, False)]


def test_the_dataset_agnostic_engine_names_no_default_dataset(store: thought_embeddings.Store) -> None:
    """`build`, `source`, `fetch` and `verify` need a dataset id: a forgotten one is an error, never ZuCo by default."""
    for function in (build, source, fetch, verify):
        with pytest.raises(TypeError, match='dataset_id'):
            function(store)  # type: ignore[call-arg]
