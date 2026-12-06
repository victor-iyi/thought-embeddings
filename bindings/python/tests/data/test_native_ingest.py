"""Tests for the native ingest and IR bindings: the records they return and the errors they map, on the fixture."""

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from conftest import CORPUS, PARITY, RefusingProxy

import thought_embeddings
from thought_embeddings import _native
from thought_embeddings.ingest import (
    BuildRecord,
    ParityRecord,
    Probe,
    SourceFileRecord,
    SourceIndexRecord,
    UnitRecord,
    VerifyRecord,
)
from thought_embeddings.ingest.schema import PathStats, VariableProbe

ingest = _native.ingest
ir = _native.ir

# The tests index deep into the native records, keys the build was asked for included, so they read them through
# this one alias rather than narrowing every level.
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


REGISTRY = Path(__file__).resolve().parents[4] / 'datasets' / 'registry.toml'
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


def remove_artifact(root: Path) -> None:
    """Deletes a published artifact's directory, making its read-only entries writable first.

    Args:
        root (Path): The artifact directory.
    """
    for path in [root, *root.rglob('*')]:
        path.chmod(0o755 if path.is_dir() else 0o644)

    shutil.rmtree(root)


@pytest.fixture
def built(store: thought_embeddings.Store) -> BuildRecord:
    """The fixture corpus built once into an empty store, as the native call reports it.

    Args:
        store (thought_embeddings.Store): An empty store.

    Returns:
        BuildRecord: The build summary.
    """
    return ingest.build(store, 'zuco1', CORPUS, jobs=1)


def test_a_build_reports_what_it_did_and_a_rerun_does_nothing(store: thought_embeddings.Store) -> None:
    """The summary counts the units this call parsed and lowered; a rerun parses and lowers none and says so."""
    first = ingest.build(store, 'zuco1', CORPUS)

    assert (first['dataset'], first['parsed'], first['lowered'], first['nothing_done']) == ('zuco1', 2, 2, False)
    assert first['raced'] == 0, 'no other run was building: nothing was done twice'

    pins = dict(store.pins())

    assert first['key'] == pins['dataset.zuco1'] and first['source'] == pins['source.zuco1']
    assert set(first['capabilities']) <= set(ir.CAPABILITIES)  # type: ignore[arg-type]
    assert first['unmet'] == [], 'the fixture gives every capability the registry expects of ZuCo 1.0'

    again = ingest.build(store, 'zuco1', CORPUS)

    assert (again['parsed'], again['lowered'], again['nothing_done']) == (0, 0, True)
    assert again['key'] == first['key']


def test_the_source_index_names_each_units_native_artifact(store: thought_embeddings.Store, built: BuildRecord) -> None:
    """`source_index` adds the index key and each unit's native artifact directory to the record."""
    index = ingest.source_index(store, 'zuco1')

    assert index is not None
    assert index['key'] == built['source']

    units = index['units']

    assert isinstance(units, list) and len(units) == 2

    for unit in units:
        root = unit['root']

        assert root is not None and Path(root).is_dir()


def test_a_unit_whose_native_artifact_is_gone_is_an_ingest_error(
    store: thought_embeddings.Store, built: BuildRecord
) -> None:
    """A source index that names an artifact the store no longer has is an error telling the caller to rebuild."""
    index = ingest.source_index(store, 'zuco1')

    assert index is not None

    root = index['units'][0]['root']

    assert root is not None

    remove_artifact(Path(root))

    with pytest.raises(ingest.IngestError, match='is not in the store; build the dataset again'):
        ingest.source_index(store, 'zuco1')


def test_the_dataset_index_resolves_every_recording_in_the_store(
    store: thought_embeddings.Store, built: BuildRecord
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


def test_a_dataset_whose_recording_is_gone_is_an_ir_error(store: thought_embeddings.Store, built: BuildRecord) -> None:
    """A pinned dataset index naming a recording the store lost raises `IrError`, never a partial index."""
    index = tree(ir.dataset_index(store, 'zuco1'))

    assert index is not None

    remove_artifact(Path(index['recordings'][1]['root']))

    with pytest.raises(ir.IrError, match='is not in the store'):
        ir.dataset_index(store, 'zuco1')


def test_the_first_recording_that_is_gone_is_the_one_named(store: thought_embeddings.Store, built: BuildRecord) -> None:
    """With several recordings lost, the error names the first in index order, whichever lookup finished first."""
    index = tree(ir.dataset_index(store, 'zuco1'))

    assert index is not None

    for entry in index['recordings']:
        remove_artifact(Path(entry['root']))

    with pytest.raises(ir.IrError, match=f'recording {index["recordings"][0]["key"]} is not in the store'):
        ir.dataset_index(store, 'zuco1')


def test_the_dataset_index_of_an_unbuilt_or_unknown_dataset(store: thought_embeddings.Store) -> None:
    """Nothing built is None; an id with neither a pin nor an adapter is an `IngestError`, never "not built"."""
    assert ir.dataset_index(store, 'zuco1') is None
    assert ingest.source_index(store, 'zuco1') is None

    with pytest.raises(ingest.IngestError, match='implemented: zuco1'):
        ir.dataset_index(store, 'zuco9')

    with pytest.raises(ingest.IngestError, match='implemented: zuco1'):
        ingest.source_index(store, 'zuco9')


def test_a_dataset_pinned_under_an_id_no_adapter_implements_is_read_by_its_pin(
    store: thought_embeddings.Store, built: BuildRecord
) -> None:
    """Reading THE-IR needs the pin, not an adapter: a dataset lowered by an adapter this build does not list reads."""
    store.pin('dataset.demo', str(built['key']))
    store.pin('source.demo', str(built['source']))

    dataset = tree(ir.dataset_index(store, 'demo'))
    source = tree(ingest.source_index(store, 'demo'))

    assert 'demo' not in ingest.DATASETS
    assert dataset['key'] == built['key'] and len(dataset['recordings']) == 2
    assert source['key'] == built['source'] and len(source['units']) == 2


def test_a_build_hands_back_the_indexes_it_pinned_only_when_asked(store: thought_embeddings.Store) -> None:
    """`dataset_index` and `source_index` add the two records to the summary, each equal to a read through its pin."""
    plain = ingest.build(store, 'zuco1', CORPUS, jobs=1)

    assert 'dataset_index' not in plain and 'source_index' not in plain

    asked = ingest.build(store, 'zuco1', CORPUS, jobs=1, dataset_index=True, source_index=True)

    assert asked.get('dataset_index') == ir.dataset_index(store, 'zuco1')
    assert asked.get('source_index') == ingest.source_index(store, 'zuco1')
    assert tree(asked.get('dataset_index'))['key'] == asked['key'] == plain['key']
    assert tree(asked.get('source_index'))['key'] == asked['source'] == plain['source']


def test_a_verify_hands_back_the_source_index_it_published(store: thought_embeddings.Store, built: BuildRecord) -> None:
    """The verify summary carries the republished source index, equal to a read through the moved pin."""
    record = ingest.verify(store, 'zuco1', PARITY, jobs=1)

    republished = tree(record['source_index'])

    assert record['verified'] is True
    assert republished['key'] == record['source'] != built['source'], 'the pin moved to the verified index'
    assert republished == ingest.source_index(store, 'zuco1')
    assert [unit['parity']['state'] for unit in republished['units']] == ['pass', 'pass']


# Run in a fresh process, which can ask for DEBUG events: the lookups log one before they read the store.
LOOKUPS_UNDER_CTRL_C = """
import _thread, json, logging, sys, threading, time
import thought_embeddings
from thought_embeddings import _native

store = thought_embeddings.Store({store})
_native.ingest.build(store, 'zuco1', {corpus}, jobs=1)
caller = threading.get_ident()
seen = {{'off_thread': [], 'finished': 0}}


class InterruptOn(logging.Handler):
    def emit(self, record):
        message = record.getMessage()

        if message.startswith('locating'):
            seen['off_thread'].append(record.thread != caller)
            # Ctrl-C now, then hold the lookup so the interrupt lands before it has read anything.
            _thread.interrupt_main()
            time.sleep({hold})
        elif 'already finished' in message:
            seen['finished'] += 1


thought_embeddings.init_logging('DEBUG')
logger = logging.getLogger('thought_embeddings')
logger.setLevel(logging.DEBUG)
handler = InterruptOn()
logger.addHandler(handler)
outcomes = []

for lookup in (_native.ir.dataset_index, _native.ingest.source_index):
    try:
        lookup(store, 'zuco1')
    except KeyboardInterrupt:
        outcomes.append('interrupted')
    else:
        outcomes.append('returned')

logger.removeHandler(handler)
after = [_native.ir.dataset_index(store, 'zuco1') is not None, _native.ingest.source_index(store, 'zuco1') is not None]
print(json.dumps({{'outcomes': outcomes, 'after': after, **seen}}))
"""
"""A script that presses Ctrl-C as each index lookup starts and reports what happened, as one JSON line."""


def test_ctrl_c_stops_an_index_lookup_that_runs_off_the_calling_thread(tmp_path: Path) -> None:
    """Both lookups run on a worker thread, so Ctrl-C reaches them: they stop before reading, and work again after."""
    script = LOOKUPS_UNDER_CTRL_C.format(store=repr(str(tmp_path / 'store')), corpus=repr(str(CORPUS)), hold=1.0)
    environment = {name: value for name, value in os.environ.items() if name != 'THE_LOG'}

    done = subprocess.run(
        [sys.executable, '-c', script], capture_output=True, text=True, check=False, env=environment, timeout=120
    )

    assert done.returncode == 0, done.stderr

    report = json.loads(done.stdout.splitlines()[-1])

    assert report['outcomes'] == ['interrupted', 'interrupted']
    assert report['off_thread'] == [True, True], 'each lookup logged from a thread other than its caller'
    assert report['finished'] == 0, 'a lookup that had read everything would be reported as already finished'
    assert report['after'] == [True, True], 'an interrupted lookup leaves the store as it was'


def test_the_indexes_read_the_same_on_one_thread_and_on_many(tmp_path: Path) -> None:
    """The recordings and units are located in parallel, yet the records do not depend on the number of threads."""
    script = (
        'import json, sys, thought_embeddings\n'
        'from thought_embeddings import _native\n'
        f'store = thought_embeddings.Store({str(tmp_path / "store")!r})\n'
        f"_native.ingest.build(store, 'zuco1', {str(CORPUS)!r}, jobs=1)\n"
        "records = [_native.ir.dataset_index(store, 'zuco1'), _native.ingest.source_index(store, 'zuco1')]\n"
        'print(json.dumps(records, sort_keys=True))\n'
    )

    printed = []

    for threads in ('1', '4'):
        environment = os.environ | {'RAYON_NUM_THREADS': threads}

        done = subprocess.run(
            [sys.executable, '-c', script], capture_output=True, text=True, check=False, env=environment, timeout=120
        )

        assert done.returncode == 0, done.stderr

        printed.append(done.stdout)

    assert printed[0] == printed[1]

    dataset, source = json.loads(printed[0])

    assert [Path(entry['root']).name for entry in dataset['recordings']] == [e['key'] for e in dataset['recordings']]
    assert [Path(unit['root']).name for unit in source['units']] == [unit['native'] for unit in source['units']]


type Entries = list[dict[str, str]]
"""Index entries as the records hold them: string fields by name."""


def test_a_store_with_a_remote_locates_every_artifact_it_fetched_into_its_own_folder(tmp_path: Path) -> None:
    """With a remote tier the lookups run one at a time, and each recording and unit is found in the local store."""
    remote = tmp_path / 'remote'
    remote.mkdir()
    first = thought_embeddings.Store(tmp_path / 'one', remote)
    second = thought_embeddings.Store(tmp_path / 'two', remote)

    built = _native.ingest.build(first, 'zuco1', CORPUS, 1, False, dataset_index=True, source_index=True)
    fetched = _native.ingest.build(second, 'zuco1', CORPUS, 1, False, dataset_index=True, source_index=True)

    assert fetched['key'] == built['key']

    recordings = cast(Entries, tree(fetched)['dataset_index']['recordings'])
    units = cast(Entries, tree(fetched)['source_index']['units'])
    expected = cast(Entries, tree(built)['dataset_index']['recordings'])

    assert [entry['key'] for entry in recordings] == [entry['key'] for entry in expected]
    assert all(Path(entry['root']).is_relative_to(tmp_path / 'two') for entry in recordings)
    assert all(Path(unit['root']).is_relative_to(tmp_path / 'two') for unit in units)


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
    store: thought_embeddings.Store, built: BuildRecord, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
        (True, [('a.mat', 'fail')], r'1 failed parity \(a\.mat\)'),
    ],
)
def test_the_source_gate_refuses_anything_short_of_verified_and_all_passed(
    verified: bool, files: list[tuple[str, ingest.ParityState]], refusal: str
) -> None:
    """The gate passes only a verified index whose units all passed."""
    with pytest.raises(ingest.IngestError, match=refusal):
        ingest.require_verified(verified, files)


def test_the_source_gate_refuses_a_state_outside_the_closed_set_naming_the_three() -> None:
    """An unknown parity state is a `ValueError` at the boundary that lists every state, never ignored."""
    with pytest.raises(ValueError, match='choose one of unchecked, pass, fail'):
        ingest.require_verified(True, [('a.mat', cast('ingest.ParityState', 'maybe'))])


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
    assert len(set(ir.CAPABILITIES)) == len(ir.CAPABILITIES) == 15
    assert 'channels.eog' in ir.CAPABILITIES
    assert _native.zuco.SEGMENT_KINDS == ['absent', 'slice', 'prefix_slice', 'own', 'other']
    assert _native.zuco.ET_KINDS == ['absent', 'samples', 'other']


def test_integers_cross_as_int_and_only_real_valued_fields_as_float(
    store: thought_embeddings.Store, built: BuildRecord
) -> None:
    """Counts, sizes and versions arrive as `int`, never as an equal float; only rates and positions are floats."""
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


def keys(record: type) -> frozenset[str]:
    """Every key a `TypedDict` declares, required or not.

    Args:
        record (type): The `TypedDict`.

    Returns:
        frozenset[str]: Its keys.
    """
    return frozenset(getattr(record, '__required_keys__') | getattr(record, '__optional_keys__'))


def has_its_keys(record: object, typed: type) -> bool:
    """Whether a record holds every required key of its `TypedDict` and no key it does not declare.

    Args:
        record (object): A record the native module returned.
        typed (type): The `TypedDict` that names it.

    Returns:
        bool: Whether the keys match.
    """
    found = set(tree(record))

    return getattr(typed, '__required_keys__') <= found <= keys(typed)


def test_the_engine_records_have_exactly_their_typed_keys(store: thought_embeddings.Store) -> None:
    """A build with both indexes, its source index, a verify and a probe each match their `TypedDict`, nested too."""
    built = ingest.build(store, 'zuco1', CORPUS, 1, False, dataset_index=True, source_index=True)

    assert has_its_keys(built, BuildRecord) and set(built) == keys(BuildRecord)

    index = ingest.source_index(store, 'zuco1')

    assert index is not None and has_its_keys(index, SourceIndexRecord)

    for unit in index['units']:
        assert has_its_keys(unit, UnitRecord) and has_its_keys(unit['parity'], ParityRecord)
        assert all(has_its_keys(file, SourceFileRecord) for file in unit['sources'])

    verified = ingest.verify(store, 'zuco1', PARITY)

    assert has_its_keys(verified, VerifyRecord)
    assert all(has_its_keys(unit['parity'], ParityRecord) for unit in verified['source_index']['units'])

    probed = ingest.probe(CORPUS / 'resultsZAA_NR.mat')

    assert has_its_keys(probed, Probe)
    assert all(has_its_keys(variable, VariableProbe) for variable in probed['variables'])
    assert all(has_its_keys(stats, PathStats) for variable in probed['variables'] for stats in variable['paths'])
