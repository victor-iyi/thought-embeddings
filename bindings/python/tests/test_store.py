"""Tests for the Python API: the same promises the Rust store tests make, seen from Python."""

import json
from pathlib import Path

import pytest

import zte_rs


def test_put_bytes_creates_once_then_hits(tmp_path: Path) -> None:
    """A second identical recipe is served from the store, not produced again."""
    store = zte_rs.Store(tmp_path / 'store')
    key, outcome = store.put_bytes('test.note', 'note.txt', b'hello', json.dumps({'n': 1}))
    assert outcome == 'created'
    again, outcome = store.put_bytes('test.note', 'note.txt', b'hello', json.dumps({'n': 1}))
    assert (again, outcome) == (key, 'hit')
    path = store.path(key, 'note.txt')
    assert path is not None and path.read_bytes() == b'hello'


def test_put_bytes_addresses_its_content(tmp_path: Path) -> None:
    """Different bytes or a different name make a different artifact; the first is never served for the second."""
    store = zte_rs.Store(tmp_path / 'store')
    first, _ = store.put_bytes('test.note', 'note.txt', b'first')
    second, outcome = store.put_bytes('test.note', 'note.txt', b'second')
    assert outcome == 'created' and second != first
    path = store.path(second, 'note.txt')
    assert path is not None and path.read_bytes() == b'second'
    renamed, outcome = store.put_bytes('test.note', 'other.txt', b'first')
    assert outcome == 'created' and renamed != first


@pytest.mark.parametrize('name', ['../escape.txt', '/etc/passwd', '', 'manifest.json'])
def test_paths_cannot_leave_the_artifact(tmp_path: Path, name: str) -> None:
    """A name that is absolute, empty, the manifest, or climbs out with `..` is refused."""
    store = zte_rs.Store(tmp_path / 'store')
    with pytest.raises(zte_rs.StoreError):
        store.put_bytes('test.note', name, b'x')
    key, _ = store.put_bytes('test.note', 'note.txt', b'x')
    with pytest.raises(zte_rs.StoreError):
        store.path(key, name)


def test_verify_is_stamped_after_the_first_hash(tmp_path: Path) -> None:
    """Unchanged files are not re-hashed; a forced verification hashes them."""
    store = zte_rs.Store(tmp_path / 'store')
    key, _ = store.put_bytes('test.note', 'note.txt', b'hello')
    assert store.verify(key) == 'stamped'
    assert store.verify(key, force=True) == 'hashed'


def test_remote_tier_is_fetched_not_recomputed(tmp_path: Path) -> None:
    """A second machine sharing the remote tier fetches the artifact."""
    remote = tmp_path / 'remote'
    first = zte_rs.Store(tmp_path / 'one', remote)
    key, _ = first.put_bytes('test.shared', 'data.bin', b'\x00\x01')
    second = zte_rs.Store(tmp_path / 'two', remote)
    assert second.path(key, 'data.bin') is not None
    status = second.status()
    assert status['artifacts'] == 1
    assert isinstance(status['root'], Path)


def test_errors_are_store_errors(tmp_path: Path) -> None:
    """Bad keys and bad pin names raise `StoreError`."""
    store = zte_rs.Store(tmp_path / 'store')
    with pytest.raises(zte_rs.StoreError):
        store.verify('not-a-key')
    key, _ = store.put_bytes('test.note', 'note.txt', b'x')
    with pytest.raises(zte_rs.StoreError):
        store.pin('bad name', key)
    with pytest.raises(zte_rs.StoreError):
        store.pin('missing', '0' * 64)
    store.pin('kept', key)
    assert store.pins() == [('kept', key)]


def test_crates_report_phase_zero_built() -> None:
    """The status table names every crate; only the store is built in phase 0."""
    status = {crate['name']: crate for crate in zte_rs.crates()}
    assert status['zte-store']['built'] is True
    assert status['zte-scribe']['phase'] == 6
    assert zte_rs.__version__ == '0.1.0'
