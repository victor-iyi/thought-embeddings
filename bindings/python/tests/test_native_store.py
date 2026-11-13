"""Tests for the native store bindings: reprs, error classes, argument checks and concurrent use from threads."""

import os
import shutil
import threading
import time
import warnings
from pathlib import Path

import pytest
from conftest import CORPUS

import thought_embeddings
from thought_embeddings import _native


def test_reprs_read_as_python_with_python_quoting(tmp_path: Path) -> None:
    """`repr` of a store, its status and a crate status spells values as Python does, even a root holding a quote."""
    root = tmp_path / "it's here"
    store = thought_embeddings.Store(root)
    store.put_bytes('test.note', 'note.txt', b'hello')

    assert repr(store) == f'Store({str(root)!r})'
    assert repr(store.status()) == f'StoreStatus(root={str(root)!r}, artifacts=1, bytes={store.status().bytes})'

    first = thought_embeddings.crates()[0]

    assert repr(first) == f'CrateStatus(name={first.name!r}, phase={first.phase}, built={first.built!r})'


@pytest.mark.parametrize(
    'error', [_native.store.StoreError, _native.ingest.IngestError, _native.ir.IrError], ids=lambda e: e.__name__
)
def test_native_errors_can_be_raised_from_python_with_their_message(error: type[Exception]) -> None:
    """Each native error class is an `Exception` Python code can raise itself, and `str` gives back its message."""
    with pytest.raises(error) as caught:
        raise error('the message')

    assert str(caught.value) == 'the message'
    assert isinstance(caught.value, Exception)


def test_params_that_are_not_json_are_refused_before_anything_is_written(tmp_path: Path) -> None:
    """`params_json` is parsed first: text that is not JSON raises `StoreError` and stores nothing."""
    store = thought_embeddings.Store(tmp_path / 'store')

    with pytest.raises(thought_embeddings.StoreError):
        store.put_bytes('test.note', 'note.txt', b'x', '{not json')

    assert store.status().artifacts == 0


def test_params_are_part_of_the_key(tmp_path: Path) -> None:
    """The same bytes under other parameters are another artifact; the same parameters, however spaced, are one."""
    store = thought_embeddings.Store(tmp_path / 'store')
    first, _ = store.put_bytes('test.note', 'note.txt', b'x', '{"n": 1}')

    assert store.put_bytes('test.note', 'note.txt', b'x', '{ "n" :1 }') == (first, 'hit')

    other, outcome = store.put_bytes('test.note', 'note.txt', b'x', '{"n": 2}')

    assert outcome == 'created' and other != first


def test_put_bytes_takes_only_bytes(tmp_path: Path) -> None:
    """A `bytearray` or `str` could change under the call, so only immutable `bytes` are accepted."""
    store = thought_embeddings.Store(tmp_path / 'store')

    for data in (bytearray(b'x'), 'x'):
        with pytest.raises(TypeError):
            store.put_bytes('test.note', 'note.txt', data)  # type: ignore[arg-type]


def test_empty_bytes_are_an_artifact_with_an_empty_file(tmp_path: Path) -> None:
    """Zero bytes still make an artifact, and its file reads back empty."""
    store = thought_embeddings.Store(tmp_path / 'store')
    key, outcome = store.put_bytes('test.empty', 'empty.bin', b'')

    path = store.path(key, 'empty.bin')

    assert outcome == 'created'
    assert path is not None and path.read_bytes() == b''
    assert store.verify(key, force=True) == 'hashed'


def test_a_remote_that_is_not_a_directory_is_refused(tmp_path: Path) -> None:
    """A mistyped remote tier fails at open, not silently at the first miss."""
    missing = tmp_path / 'no-such-remote'

    with pytest.raises(thought_embeddings.StoreError):
        thought_embeddings.Store(tmp_path / 'store', missing)

    assert thought_embeddings.Store(tmp_path / 'store').status().remote is None


def test_a_store_without_the_artifact_answers_none_and_refuses_a_bad_key(tmp_path: Path) -> None:
    """`path` of a well-formed key the store lacks is None; a malformed key is an error in every method."""
    store = thought_embeddings.Store(tmp_path / 'store')

    assert store.path('0' * 64, 'note.txt') is None

    for call in (
        lambda: store.path('xyz', 'note.txt'),
        lambda: store.group_hash('xyz', ''),
        lambda: store.verify('0' * 63),
        lambda: store.pin('kept', 'g' * 64),
    ):
        with pytest.raises(thought_embeddings.StoreError, match='not a valid key'):
            call()


def test_verify_of_a_key_the_store_lacks_is_an_error(tmp_path: Path) -> None:
    """Verification never reports success for an artifact that is not there."""
    store = thought_embeddings.Store(tmp_path / 'store')

    with pytest.raises(thought_embeddings.StoreError):
        store.verify('0' * 64)


def test_verify_many_answers_for_every_key_in_order_past_a_corrupt_or_missing_one(tmp_path: Path) -> None:
    """Each key gets its own row: a pass says how, a failure says why, and one failure hides no other row."""
    store = thought_embeddings.Store(tmp_path / 'store')
    good, _ = store.put_bytes('test.note', 'good.txt', b'good')
    bad, _ = store.put_bytes('test.note', 'bad.txt', b'bad')
    absent = '0' * 64

    tampered = store.path(bad, 'bad.txt')
    assert tampered is not None
    tampered.write_bytes(b'changed')

    rows = store.verify_many([bad, absent, good], force=True)

    assert [key for key, _, _ in rows] == [bad, absent, good]
    assert [how for _, how, _ in rows] == [None, None, 'hashed']
    assert rows[0][2] is not None and 'bad.txt' in rows[0][2], rows[0]
    assert rows[1][2] is not None and rows[2][2] is None
    assert store.status().quarantined == 1, 'the corrupt artifact was moved aside, as `verify` does'

    assert store.verify_many([good]) == [(good, 'stamped', None)]
    assert store.verify_many([]) == []


def test_verify_many_refuses_a_bad_key_before_verifying_anything(tmp_path: Path) -> None:
    """One malformed key fails the whole call, so a typo never reads as a partial result."""
    store = thought_embeddings.Store(tmp_path / 'store')
    bad, _ = store.put_bytes('test.note', 'bad.txt', b'bad')

    tampered = store.path(bad, 'bad.txt')
    assert tampered is not None
    tampered.write_bytes(b'changed')

    with pytest.raises(thought_embeddings.StoreError, match='not a valid key'):
        store.verify_many([bad, 'xyz'], force=True)

    assert store.status().quarantined == 0, 'nothing was verified'


def test_keys_list_every_artifact_oldest_first(tmp_path: Path) -> None:
    """`keys` names each published artifact once, in the order they were created."""
    store = thought_embeddings.Store(tmp_path / 'store')

    assert store.keys() == []

    created = []

    for n in range(3):
        created.append(store.put_bytes('test.note', 'note.txt', bytes([n]))[0])
        # Creation times are recorded in milliseconds; keep them distinct so the order is defined.
        time.sleep(0.005)

    assert store.keys() == created


def test_a_pin_moves_when_its_name_is_reused(tmp_path: Path) -> None:
    """Pinning an existing name to another key replaces it rather than adding a second pin."""
    store = thought_embeddings.Store(tmp_path / 'store')
    first, _ = store.put_bytes('test.note', 'note.txt', b'1')
    second, _ = store.put_bytes('test.note', 'note.txt', b'2')

    store.pin('latest', first)
    store.pin('latest', second)

    assert store.pins() == [('latest', second)]
    assert store.status().pins == 1


def test_a_group_hash_of_a_prefix_no_file_has_is_still_a_key(tmp_path: Path) -> None:
    """An empty group hashes to a stable key, distinct from a group with files."""
    store = thought_embeddings.Store(tmp_path / 'store')
    key, _ = store.put_bytes('test.note', 'samples/a.bin', b'a')

    empty = store.group_hash(key, 'nothing/')

    assert len(empty) == 64 and empty == store.group_hash(key, 'nothing/')
    assert empty != store.group_hash(key, 'samples/')


def test_threads_putting_the_same_bytes_produce_one_artifact(tmp_path: Path) -> None:
    """Concurrent identical puts from many threads agree on one key, and exactly one of them creates it."""
    store = thought_embeddings.Store(tmp_path / 'store')
    data = bytes(range(256)) * 4096
    barrier = threading.Barrier(8)
    results: list[tuple[str, str]] = []
    lock = threading.Lock()

    def put() -> None:
        barrier.wait()
        result = store.put_bytes('test.shared', 'blob.bin', data)

        with lock:
            results.append(result)

    threads = [threading.Thread(target=put) for _ in range(8)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    assert len({key for key, _ in results}) == 1

    outcomes = [outcome for _, outcome in results]

    assert outcomes.count('created') == 1, outcomes
    assert set(outcomes) <= {'created', 'hit', 'raced'}
    assert store.status().artifacts == 1


def test_status_names_the_attached_remote_tier(tmp_path: Path) -> None:
    """A store opened with a remote reports it as `dir:<path>`; one without reports None."""
    remote = tmp_path / 'remote'
    remote.mkdir()

    assert thought_embeddings.Store(tmp_path / 'store', remote).status().remote == f'dir:{remote}'
    assert thought_embeddings.Store(tmp_path / 'store').status().remote is None


def test_status_counts_unreadable_manifests_and_stale_staging_apart(tmp_path: Path) -> None:
    """A corrupt manifest counts as unreadable and an old staging folder as stale, each in its own field."""
    store = thought_embeddings.Store(tmp_path / 'store')
    kept, _ = store.put_bytes('test.note', 'note.txt', b'kept')
    broken, _ = store.put_bytes('test.note', 'note.txt', b'broken')
    note = store.path(broken, 'note.txt')

    assert note is not None

    manifest = note.parent / 'manifest.json'
    manifest.chmod(0o644)
    manifest.write_text('{')

    status = store.status()

    assert (status.artifacts, status.unreadable, status.stale_staging) == (1, 1, 0)

    stale = store.root / 'tmp' / 'left-behind'
    stale.mkdir()
    # Older than the store's one-day threshold for staging nobody holds.
    old = time.time() - 2 * 86_400
    os.utime(stale, (old, old))
    status = store.status()

    assert (status.unreadable, status.stale_staging) == (1, 1)
    assert store.path(kept, 'note.txt') is not None


def test_a_recording_table_that_cannot_be_mapped_is_a_store_error_not_an_ir_error(tmp_path: Path) -> None:
    """A truncated NPY table fails in the store's reader, and Python sees that as `StoreError`."""
    store = thought_embeddings.Store(tmp_path / 'store')
    _native.ingest.build(store, 'zuco1', CORPUS, jobs=1)
    index = _native.ir.dataset_index(store, 'zuco1')

    assert index is not None

    recordings = index['recordings']

    assert isinstance(recordings, list)

    root = recordings[0]['root']
    copy = tmp_path / 'recording'
    shutil.copytree(root, copy)
    events = copy / 'events.npy'
    events.chmod(0o644)
    events.write_bytes(events.read_bytes()[:10])

    with pytest.raises(thought_embeddings.StoreError) as caught:
        _native.ir.open_recording(copy)

    assert not isinstance(caught.value, _native.ir.IrError)
    assert _native.ir.open_recording(root)['root'] == root, 'the original still opens'


def test_an_artifact_names_its_kind_files_and_directory(tmp_path: Path) -> None:
    """`artifact(key)` is the verified artifact as an object: its key, kind, sorted files, directory and paths."""
    store = thought_embeddings.Store(tmp_path / 'store')
    key, _ = store.put_bytes('test.note', 'notes/a.txt', b'hello')

    artifact = store.artifact(key)

    assert isinstance(artifact, thought_embeddings.Artifact)
    assert (artifact.key, artifact.kind, artifact.files) == (key, 'test.note', ['notes/a.txt'])
    assert artifact.dir.is_dir() and artifact.dir.name == key
    assert artifact.path('notes/a.txt') == artifact.dir / 'notes' / 'a.txt' == store.path(key, 'notes/a.txt')
    assert artifact.path('notes/a.txt').read_bytes() == b'hello'
    assert repr(artifact) == f"Artifact(kind='test.note', key='{key[:8]}...')"


def test_an_artifact_the_store_lacks_is_none_and_a_bad_key_or_name_is_refused(tmp_path: Path) -> None:
    """An unknown key answers None; a malformed key, or a name that leaves the artifact, is a `StoreError`."""
    store = thought_embeddings.Store(tmp_path / 'store')
    key, _ = store.put_bytes('test.note', 'note.txt', b'x')

    assert store.artifact('0' * 64) is None

    with pytest.raises(thought_embeddings.StoreError, match='not a valid key'):
        store.artifact('xyz')

    artifact = store.artifact(key)

    assert artifact is not None

    for name in ('../escape.txt', '/etc/passwd'):
        with pytest.raises(thought_embeddings.StoreError):
            artifact.path(name)

    assert not artifact.path('absent.txt').exists(), 'a name it does not hold is a path that does not exist'


def test_an_artifact_is_verified_when_found_and_not_again_for_each_file(tmp_path: Path) -> None:
    """The object answers from the one check `artifact` made; `path` checks again on every call and quarantines."""
    store = thought_embeddings.Store(tmp_path / 'store')
    key, _ = store.put_bytes('test.note', 'note.txt', b'hello')
    artifact = store.artifact(key)

    assert artifact is not None

    note = artifact.path('note.txt')

    note.chmod(0o644)
    note.write_bytes(b'jello')

    assert artifact.path('note.txt') == note, 'no file is read to name a path'
    assert store.status().quarantined == 0
    assert store.artifact(key) is None, 'finding it again verifies it again'
    assert store.status().quarantined == 1


def test_a_group_hash_reads_the_manifest_and_no_file(tmp_path: Path) -> None:
    """The group hash is the manifest's: a file changed behind the store's back is neither read nor quarantined."""
    store = thought_embeddings.Store(tmp_path / 'store')
    key, _ = store.put_bytes('test.note', 'samples/a.bin', b'aaaa')
    published = store.group_hash(key, 'samples/')
    path = store.path(key, 'samples/a.bin')

    assert path is not None

    path.chmod(0o644)
    path.write_bytes(b'bbbb')

    assert store.group_hash(key, 'samples/') == published
    assert store.status().quarantined == 0, 'hashing a group verifies nothing'
    assert store.path(key, 'samples/a.bin') is None, 'reading the artifact is what verifies it'
    assert store.status().quarantined == 1


def test_a_group_hash_of_an_artifact_only_the_remote_holds_downloads_nothing(tmp_path: Path) -> None:
    """A machine that never fetched the artifact still gets its group hash, from the remote manifest alone."""
    remote = tmp_path / 'remote'
    remote.mkdir()
    first = thought_embeddings.Store(tmp_path / 'one', remote)
    key, _ = first.put_bytes('test.shared', 'samples/data.bin', bytes(4096))
    second = thought_embeddings.Store(tmp_path / 'two', remote)

    group = second.group_hash(key, 'samples/')

    assert group == first.group_hash(key, 'samples/')
    assert second.status().artifacts == 0, 'the artifact was not copied to answer'


def workspace_in(folder: Path) -> Path:
    """Makes `folder` look like a thought-embeddings workspace: it holds `experiments/catalog.toml`.

    Args:
        folder (Path): The folder to mark; created if needed.

    Returns:
        Path: The folder.
    """
    (folder / 'experiments').mkdir(parents=True)
    (folder / 'experiments' / 'catalog.toml').write_text('')

    return folder


def test_a_store_inside_a_workspace_but_outside_its_res_is_warned_about(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store opened beside the code, as a relative `res/store` typed from a sub-folder is, warns that it is stray."""
    workspace = workspace_in(tmp_path / 'workspace')
    package = workspace / 'bindings' / 'python'
    package.mkdir(parents=True)

    with pytest.warns(UserWarning, match='outside .*res: a store there is easy to lose track of'):
        thought_embeddings.Store(package / 'store')

    monkeypatch.chdir(package)

    with pytest.warns(UserWarning, match='is inside the workspace') as caught:
        stray = thought_embeddings.Store(Path('res') / 'store')

    assert stray.root == Path('res') / 'store', 'the store still opens where it was asked to'
    assert str(package / 'res' / 'store') in str(caught[0].message)
    assert caught[0].filename == __file__, 'the warning points at the code that opened the store'


def test_a_store_under_res_or_outside_any_workspace_opens_without_a_warning(tmp_path: Path) -> None:
    """The workspace's own `res/` is where stores belong; a folder outside every workspace is the caller's choice."""
    workspace = workspace_in(tmp_path / 'workspace')

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        thought_embeddings.Store(workspace / 'res' / 'store')
        thought_embeddings.Store(workspace / 'res' / 'tmp' / 'scratch' / 'store')
        thought_embeddings.Store(tmp_path / 'elsewhere' / 'store')
