"""Tests for the native ingest and IR bindings: the records they return and the errors they map, on the fixture."""

import logging
import os
import re
import shutil
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from conftest import CORPUS, RefusingProxy

import thought_embeddings
from thought_embeddings import _native

ingest = _native.ingest
ir = _native.ir

# The native records are JSON trees, typed `dict[str, object]`; the tests index deep into them, so they read them
# through this one alias rather than narrowing every level.
type Tree = Any
"""A native record as the tests read it."""


def tree(record: object) -> Tree:
    """The record, typed for indexing.

    Args:
        record (object): A record the native module returned.

    Returns:
        Tree: The same object.
    """
    return record


REGISTRY = Path(__file__).resolve().parents[3] / 'datasets' / 'registry.toml'
"""The dataset registry, read here independently of the Rust parser."""


def numbers(record: object, path: str = '') -> Iterator[tuple[str, object]]:
    """Every number in a record tree, with its path, booleans excluded.

    Args:
        record (object): A record as the native module returns it: dicts, lists and scalars.
        path (str): The path of `record` itself.

    Yields:
        tuple[str, object]: The path of each number and the number.
    """
    if isinstance(record, dict):
        for name, value in record.items():
            yield from numbers(value, f'{path}.{name}')
    elif isinstance(record, list):
        for index, value in enumerate(record):
            yield from numbers(value, f'{path}[{index}]')
    elif isinstance(record, int | float) and not isinstance(record, bool):
        yield path, record


def remove_artifact(root: str | os.PathLike[str]) -> None:
    """Deletes a published artifact's directory, making its read-only entries writable first.

    Args:
        root (str | os.PathLike[str]): The artifact directory.
    """
    for folder, _, files in os.walk(root):
        os.chmod(folder, 0o755)
        for name in files:
            os.chmod(os.path.join(folder, name), 0o644)
    shutil.rmtree(root)


@pytest.fixture
def built(store: thought_embeddings.Store) -> dict[str, object]:
    """The fixture corpus built once into an empty store, as the native call reports it.

    Args:
        store (thought_embeddings.Store): An empty store.

    Returns:
        dict[str, object]: The build summary.
    """
    return ingest.build(store, 'zuco1', CORPUS, jobs=1)


def test_a_build_reports_what_it_did_and_a_rerun_does_nothing(store: thought_embeddings.Store) -> None:
    """The summary counts the units this call parsed and lowered; a rerun parses and lowers none and says so."""
    first = ingest.build(store, 'zuco1', CORPUS)

    assert (first['dataset'], first['parsed'], first['lowered'], first['nothing_done']) == ('zuco1', 2, 2, False)
    pins = dict(store.pins())
    assert first['key'] == pins['dataset.zuco1'] and first['source'] == pins['source.zuco1']
    assert set(first['capabilities']) <= set(ir.CAPABILITIES)  # type: ignore[arg-type]
    assert first['unmet'] == [], 'the fixture gives every capability the registry expects of ZuCo 1.0'

    again = ingest.build(store, 'zuco1', CORPUS)
    assert (again['parsed'], again['lowered'], again['nothing_done']) == (0, 0, True)
    assert again['key'] == first['key']


def test_the_source_index_names_each_units_native_artifact(
    store: thought_embeddings.Store, built: dict[str, object]
) -> None:
    """`source_index` adds the index key and each unit's native artifact directory to the record."""
    index = ingest.source_index(store, 'zuco1')

    assert index is not None
    assert index['key'] == built['source']
    units = index['units']
    assert isinstance(units, list) and len(units) == 2
    for unit in units:
        assert Path(unit['root']).is_dir()


def test_a_unit_whose_native_artifact_is_gone_is_an_ingest_error(
    store: thought_embeddings.Store, built: dict[str, object]
) -> None:
    """A source index that names an artifact the store no longer has is an error telling the caller to rebuild."""
    index = ingest.source_index(store, 'zuco1')
    assert index is not None
    unit = index['units'][0]  # type: ignore[index]
    remove_artifact(unit['root'])

    with pytest.raises(ingest.IngestError, match='is not in the store; build the dataset again'):
        ingest.source_index(store, 'zuco1')


def test_the_dataset_index_resolves_every_recording_in_the_store(
    store: thought_embeddings.Store, built: dict[str, object]
) -> None:
    """`dataset_index` carries the pinned key and each recording's directory, and each opens as a valid recording."""
    index = tree(ir.dataset_index(store, 'zuco1'))

    assert index is not None
    assert index['key'] == built['key']
    assert tree(ir.open_dataset(index['root']))['card']['id'] == 'zuco1'
    for entry in index['recordings']:
        meta = ir.open_recording(entry['root'])
        assert meta['root'] == entry['root']
        assert meta['id'] == entry['id']
    assert [entry['id']['subject'] for entry in index['recordings']] == ['ZAA', 'ZAB']


def test_a_dataset_whose_recording_is_gone_is_an_ir_error(
    store: thought_embeddings.Store, built: dict[str, object]
) -> None:
    """A pinned dataset index naming a recording the store lost raises `IrError`, never a partial index."""
    index = tree(ir.dataset_index(store, 'zuco1'))
    assert index is not None
    remove_artifact(index['recordings'][1]['root'])

    with pytest.raises(ir.IrError, match='is not in the store'):
        ir.dataset_index(store, 'zuco1')


def test_the_dataset_index_of_an_unbuilt_or_unknown_dataset(store: thought_embeddings.Store) -> None:
    """Nothing built is None; an id with no adapter is an `IngestError`, checked before the store is read."""
    assert ir.dataset_index(store, 'zuco1') is None
    assert ingest.source_index(store, 'zuco1') is None

    with pytest.raises(ingest.IngestError, match='implemented: zuco1'):
        ir.dataset_index(store, 'zuco9')
    with pytest.raises(ingest.IngestError, match='implemented: zuco1'):
        ingest.source_index(store, 'zuco9')


def test_fetch_and_build_check_the_dataset_and_source_before_any_download(
    store: thought_embeddings.Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unknown id, or a relative `THE_DATA` when no source is given, fails before anything is fetched."""
    with pytest.raises(ingest.IngestError, match='implemented: zuco1'):
        ingest.fetch(store, 'zuco9', tmp_path)

    monkeypatch.setenv('THE_DATA', 'relative/data')
    with pytest.raises(ingest.IngestError, match='THE_DATA'):
        ingest.fetch(store, 'zuco1')
    with pytest.raises(ingest.IngestError, match='THE_DATA'):
        ingest.build(store, 'zuco1', fetch=True)
    assert store.status().artifacts == 0


def test_verify_reads_the_parity_when_no_folder_is_given(
    store: thought_embeddings.Store, built: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without `references`, the folder is `$THE_PARITY/<id>`; a missing one is named in the error, not passed."""
    monkeypatch.setenv('THE_PARITY', str(tmp_path / 'parity'))

    with pytest.raises(ingest.IngestError, match=re.escape(str(tmp_path / 'parity' / 'zuco1'))):
        ingest.verify(store, 'zuco1')


@pytest.mark.parametrize(
    ('verified', 'files', 'refusal'),
    [
        (False, [('a.mat', 'pass')], 'not verified: 0 unchecked, 0 failed'),
        (True, [('a.mat', 'pass'), ('b.mat', 'unchecked')], 'not verified: 1 unchecked, 0 failed'),
        (True, [('a.mat', 'fail')], 'failed: a.mat'),
        (True, [('a.mat', 'maybe')], 'unknown parity state "maybe"'),
    ],
)
def test_the_source_gate_refuses_anything_short_of_verified_and_all_passed(
    verified: bool, files: list[tuple[str, str]], refusal: str
) -> None:
    """The gate passes only a verified index whose units all passed; an unknown state is refused, not ignored."""
    with pytest.raises(ingest.IngestError, match=refusal):
        ingest.require_verified(verified, files)


def test_the_source_gate_passes_a_verified_index() -> None:
    """A verified index whose units all passed goes through, including one with no units."""
    assert ingest.require_verified(True, [('a.mat', 'pass'), ('b.mat', 'pass')]) is None
    assert ingest.require_verified(True, []) is None


def test_probe_of_a_file_that_is_not_mat_is_an_ingest_error(tmp_path: Path) -> None:
    """A text file, an empty file and a missing file are each refused with an `IngestError`."""
    text = tmp_path / 'notes.mat'
    text.write_text('not a MAT file, just text long enough to fill a header ' * 4)
    empty = tmp_path / 'empty.mat'
    empty.write_bytes(b'')

    for path in (text, empty, tmp_path / 'missing.mat'):
        with pytest.raises(ingest.IngestError):
            ingest.probe(path)


def test_content_ids_are_distinct_per_level_and_never_zero() -> None:
    """One text at the six levels gets six ids, each a non-zero unsigned 64-bit integer."""
    ids = [ir.content_id(level, 'The cat sat.') for level in ir.LEVELS]  # type: ignore[arg-type]

    assert len(set(ids)) == len(ir.LEVELS) == 6
    assert all(0 < value < 2**64 for value in ids)


def test_normalize_collapses_whitespace_and_keeps_everything_else() -> None:
    """Runs of any whitespace become one space and the ends are trimmed; case and punctuation stay."""
    assert ir.normalize('\t The  CAT\n\nsat! ') == 'The CAT sat!'
    assert ir.normalize('   ') == ''


def test_layout_name_tables_follow_the_rust_enumerations() -> None:
    """The kind and level tables are generated from the Rust enums, so each has one entry per code, in order."""
    assert ir.EVENT_KINDS[:3] == ['sentence', 'word', 'fixation']
    assert ir.LEVELS == ['passage', 'sentence', 'word', 'label', 'character', 'phoneme']
    assert ir.TIMINGS[0] == 'unknown' and len(ir.TIMINGS) == 8
    assert ir.ROLES[0] == 'sole'
    assert len(set(ir.CAPABILITIES)) == len(ir.CAPABILITIES) == 14
    assert _native.zuco.SEGMENT_KINDS == ['absent', 'slice', 'prefix_slice', 'own', 'other']
    assert _native.zuco.ET_KINDS == ['absent', 'samples', 'other']


def test_integers_cross_as_int_and_only_real_valued_fields_as_float(
    store: thought_embeddings.Store, built: dict[str, object]
) -> None:
    """Counts, sizes and versions arrive as `int`, never as floats that compare equal; only rates and positions are float."""
    assert type(built['parsed']) is int and type(built['lowered']) is int

    index = ingest.source_index(store, 'zuco1')
    dataset = tree(ir.dataset_index(store, 'zuco1'))
    assert index is not None and dataset is not None
    meta = ir.open_recording(dataset['recordings'][0]['root'])
    found = [*numbers(index), *numbers(dataset), *numbers(meta)]

    real = {'rate_hz', 'position'}
    floats = {path.rsplit('.', 1)[-1].split('[', 1)[0] for path, value in found if type(value) is float}
    assert floats == real, floats
    ints = [path for path, value in found if path.rsplit('.', 1)[-1].split('[', 1)[0] not in real]
    assert len(ints) > 50
    assert all(type(value) is int for path, value in found if path in ints)


def test_unmet_names_each_registry_capability_the_build_did_not_give(
    store: thought_embeddings.Store, tmp_path: Path
) -> None:
    """One subject's one task cannot give `subjects.multi` or `tasks.multi`; `unmet` lists exactly what is missing."""
    source = tmp_path / 'one-file'
    shutil.copytree(CORPUS, source, ignore=lambda folder, names: [name for name in names if 'ZAB' in name])

    summary = ingest.build(store, 'zuco1', source, jobs=1)

    entries = tomllib.loads(REGISTRY.read_text())['dataset']
    expected = next(entry for entry in entries if entry['id'] == 'zuco1')['capabilities']
    missing = [name for name in expected if name not in summary['capabilities']]  # type: ignore[operator]
    assert {'subjects.multi', 'tasks.multi'} <= set(missing)
    assert summary['unmet'] == missing


def test_zero_jobs_reach_the_engine_as_one(
    forwarded_logging: None, store: thought_embeddings.Store, caplog: pytest.LogCaptureFixture
) -> None:
    """`jobs=0` is clamped by the binding: the engine's `building` event reports one job, not zero."""
    with caplog.at_level(logging.INFO, logger='thought_embeddings'):
        ingest.build(store, 'zuco1', CORPUS, jobs=0)

    start = next(record for record in caplog.records if record.getMessage().startswith('building'))
    assert start.the_fields['jobs'] == '1'  # type: ignore[attr-defined]


def test_build_with_fetch_resolves_a_source_folder_that_does_not_exist_yet(
    store: thought_embeddings.Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, proxy: RefusingProxy
) -> None:
    """In a workspace without `res/data/<id>`, a build refuses the missing folder; with `fetch` it downloads into it."""
    # A workspace of its own (found from the working directory first), so the real `res/data` is never consulted.
    workspace = tmp_path / 'workspace'
    (workspace / 'experiments').mkdir(parents=True)
    (workspace / 'experiments' / 'catalog.toml').write_text('')
    monkeypatch.chdir(workspace)
    monkeypatch.delenv('THE_DATA')

    with pytest.raises(ingest.IngestError, match='THE_DATA'):
        ingest.build(store, 'zuco1')
    assert proxy.requests == [], 'a build without fetch never goes to the network'

    with pytest.raises(ingest.IngestError, match='osf.io'):
        ingest.build(store, 'zuco1', fetch=True)
    assert proxy.requests and all('osf.io' in line for line in proxy.requests), proxy.requests
    assert store.status().artifacts == 0
