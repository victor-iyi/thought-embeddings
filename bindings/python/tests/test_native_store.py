"""Tests for the native store bindings: reprs, error classes, argument checks and concurrent use from threads."""

import os
import shutil
import threading
import time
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
