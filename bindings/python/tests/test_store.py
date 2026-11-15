"""Tests for the Python API: the same promises the Rust store tests make, seen from Python."""

import json
import tomllib
from pathlib import Path

import pytest

import thought_embeddings


def test_put_bytes_creates_once_then_hits(tmp_path: Path) -> None:
    """A second identical recipe is served from the store, not produced again."""
    store = thought_embeddings.Store(tmp_path / 'store')

    key, outcome = store.put_bytes('test.note', 'note.txt', b'hello', json.dumps({'n': 1}))

    assert outcome == 'created'

    again, outcome = store.put_bytes('test.note', 'note.txt', b'hello', json.dumps({'n': 1}))

    assert (again, outcome) == (key, 'hit')

    path = store.path(key, 'note.txt')

    assert path is not None and path.read_bytes() == b'hello'


def test_put_bytes_addresses_its_content(tmp_path: Path) -> None:
    """Different bytes or a different name make a different artifact; the first is never served for the second."""
    store = thought_embeddings.Store(tmp_path / 'store')
    first, _ = store.put_bytes('test.note', 'note.txt', b'first')

    second, outcome = store.put_bytes('test.note', 'note.txt', b'second')

    assert outcome == 'created' and second != first

    path = store.path(second, 'note.txt')

    assert path is not None and path.read_bytes() == b'second'

    renamed, outcome = store.put_bytes('test.note', 'other.txt', b'first')

    assert outcome == 'created' and renamed != first


def test_one_path_spelled_two_ways_is_one_artifact(tmp_path: Path) -> None:
    """`a/./b.txt` and `a/b.txt` name the same file, so the same bytes under either are stored once."""
    store = thought_embeddings.Store(tmp_path / 'store')

    key, outcome = store.put_bytes('test.note', 'a/./b.txt', b'same')

    assert outcome == 'created'
    assert store.put_bytes('test.note', 'a/b.txt', b'same') == (key, 'hit')

    path = store.path(key, 'a/b.txt')

    assert path is not None and path.read_bytes() == b'same'


def test_put_bytes_reads_a_large_buffer_and_verifies(tmp_path: Path) -> None:
    """A multi-megabyte put is stored whole, its manifest matches its bytes, and a repeat is a hit."""
    store = thought_embeddings.Store(tmp_path / 'store')
    data = bytes(range(256)) * 16384

    key, outcome = store.put_bytes('test.blob', 'blob.bin', data)

    assert outcome == 'created'
    assert store.verify(key, force=True) == 'hashed'
    assert store.put_bytes('test.blob', 'blob.bin', data) == (key, 'hit')


def test_a_corrupt_artifact_is_quarantined_and_reported_absent(tmp_path: Path) -> None:
    """`path` answers None for an artifact that fails verification (it is quarantined), and a new put rebuilds it."""
    store = thought_embeddings.Store(tmp_path / 'store')
    key, _ = store.put_bytes('test.note', 'note.txt', b'hello')
    path = store.path(key, 'note.txt')

    assert path is not None

    path.chmod(0o644)
    path.write_bytes(b'jello')

    assert store.path(key, 'note.txt') is None
    assert store.status().quarantined == 1

    with pytest.raises(thought_embeddings.StoreError, match='no artifact'):
        store.group_hash(key, '')

    assert store.put_bytes('test.note', 'note.txt', b'hello') == (key, 'created')


@pytest.mark.parametrize('name', ['../escape.txt', '/etc/passwd', '', 'manifest.json'])
def test_paths_cannot_leave_the_artifact(tmp_path: Path, name: str) -> None:
    """A name that is absolute, empty, the manifest, or climbs out with `..` is refused."""
    store = thought_embeddings.Store(tmp_path / 'store')

    with pytest.raises(thought_embeddings.StoreError):
        store.put_bytes('test.note', name, b'x')

    key, _ = store.put_bytes('test.note', 'note.txt', b'x')

    with pytest.raises(thought_embeddings.StoreError):
        store.path(key, name)


def test_verify_is_stamped_after_the_first_hash(tmp_path: Path) -> None:
    """Unchanged files are not re-hashed; a forced verification hashes them."""
    store = thought_embeddings.Store(tmp_path / 'store')
    key, _ = store.put_bytes('test.note', 'note.txt', b'hello')

    assert store.verify(key) == 'stamped'
    assert store.verify(key, force=True) == 'hashed'


def test_remote_tier_is_fetched_not_recomputed(tmp_path: Path) -> None:
    """A second machine sharing the remote tier fetches the artifact."""
    remote = tmp_path / 'remote'
    remote.mkdir()
    first = thought_embeddings.Store(tmp_path / 'one', remote)
    key, _ = first.put_bytes('test.shared', 'data.bin', b'\x00\x01')
    second = thought_embeddings.Store(tmp_path / 'two', remote)

    assert second.path(key, 'data.bin') is not None

    status = second.status()

    assert status.artifacts == 1
    assert isinstance(status.root, Path)


def test_errors_are_store_errors(tmp_path: Path) -> None:
    """Bad keys and bad pin names raise `StoreError`."""
    store = thought_embeddings.Store(tmp_path / 'store')

    with pytest.raises(thought_embeddings.StoreError):
        store.verify('not-a-key')

    key, _ = store.put_bytes('test.note', 'note.txt', b'x')

    with pytest.raises(thought_embeddings.StoreError):
        store.pin('bad name', key)

    with pytest.raises(thought_embeddings.StoreError):
        store.pin('missing', '0' * 64)

    store.pin('kept', key)

    assert store.pins() == [('kept', key)]


@pytest.mark.parametrize('params', ['{"lr": NaN}', '{"lr": Infinity}', '{"lr": -Infinity}'])
def test_non_finite_params_are_refused(tmp_path: Path, params: str) -> None:
    """NaN and infinities never become part of a key: they are refused, not read as null."""
    store = thought_embeddings.Store(tmp_path / 'store')

    with pytest.raises(thought_embeddings.StoreError):
        store.put_bytes('test.note', 'note.txt', b'x', params)


def test_crates_report_phase_zero_built() -> None:
    """The status table names every crate with its phase; the store is built."""
    status = {crate.name: crate for crate in thought_embeddings.crates()}

    assert status['the-store'].built is True
    assert status['the-telepath'].phase == 6


def test_the_package_version_is_the_workspace_version() -> None:
    """`__version__` is the one version every crate inherits from the workspace manifest, whatever it is today."""
    manifest = Path(__file__).resolve().parents[3] / 'Cargo.toml'
    workspace = tomllib.loads(manifest.read_text(encoding='utf-8'))['workspace']

    assert thought_embeddings.__version__ == workspace['package']['version']


def test_the_store_names_the_default_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`THE_STORE` overrides the default, as it does for the command line."""
    monkeypatch.setenv('THE_STORE', str(tmp_path / 'elsewhere'))

    assert thought_embeddings.Store().status().root == tmp_path / 'elsewhere'


def test_without_the_store_the_default_is_the_workspaces_res_store_from_any_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `THE_STORE` unset, the store is `res/store` in this workspace, even from a folder outside it."""
    workspace = Path(__file__).resolve().parents[3]
    monkeypatch.delenv('THE_STORE', raising=False)

    # Outside the workspace neither the folder nor the interpreter (often a uv or Homebrew Python) is inside it; the
    # package's own anchor must find it.
    monkeypatch.chdir(tmp_path)

    assert (workspace / 'experiments' / 'catalog.toml').is_file()
    assert thought_embeddings.Store().status().root == workspace / 'res' / 'store'


def test_a_relative_the_store_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A relative `THE_STORE` would name a different store in every folder, so it is an error."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('THE_STORE', 'relative/store')

    with pytest.raises(thought_embeddings.StoreError, match='absolute'):
        thought_embeddings.Store()


def test_store_error_is_an_exception_with_its_message(tmp_path: Path) -> None:
    """`StoreError` is caught as any `Exception`, and its text is the store's message."""
    store = thought_embeddings.Store(tmp_path / 'store')

    # Deliberately broad: a plain `except Exception` must catch it.
    with pytest.raises(Exception) as caught:
        store.verify('not-a-key')

    assert isinstance(caught.value, thought_embeddings.StoreError)
    assert str(caught.value) == 'not a valid key: "not-a-key"'


def test_status_and_crates_are_typed_objects(tmp_path: Path) -> None:
    """`status()` and `crates()` return the classes the generated stub describes, not dictionaries."""
    status = thought_embeddings.Store(tmp_path / 'store').status()

    assert isinstance(status, thought_embeddings.StoreStatus)
    assert (status.artifacts, status.pins, status.remote) == (0, 0, None)
    assert all(isinstance(crate, thought_embeddings.CrateStatus) for crate in thought_embeddings.crates())


def test_root_is_the_directory_the_store_was_opened_at(tmp_path: Path) -> None:
    """`Store.root` names the directory given, the same one `status()` reports."""
    store = thought_embeddings.Store(tmp_path / 'store')

    assert store.root == tmp_path / 'store'
    assert store.status().root == store.root


def test_a_fingerprint_is_the_files_blake3_and_survives_a_new_store_object(tmp_path: Path) -> None:
    """`fingerprint` hashes a file outside the store; another `Store` on the same root reads the same answer."""
    source = tmp_path / 'source.bin'
    source.write_bytes(b'\x01' * 1000)

    first = thought_embeddings.Store(tmp_path / 'store').fingerprint(source)

    assert len(first) == 64
    assert thought_embeddings.Store(tmp_path / 'store').fingerprint(source) == first

    source.write_bytes(b'\x02' * 1000)

    assert thought_embeddings.Store(tmp_path / 'store').fingerprint(source) != first

    with pytest.raises(thought_embeddings.StoreError):
        thought_embeddings.Store(tmp_path / 'store').fingerprint(tmp_path / 'missing.bin')


def test_sweep_staging_on_a_clean_store_removes_nothing(tmp_path: Path) -> None:
    """With no interrupted producer there is nothing to sweep."""
    store = thought_embeddings.Store(tmp_path / 'store')
    store.put_bytes('test.note', 'note.txt', b'x')

    assert store.sweep_staging() == 0
    assert store.status().stale_staging == 0


def test_a_group_hash_follows_the_groups_files(tmp_path: Path) -> None:
    """The group hash of a prefix is a key; the same file under another artifact kind gives the same group hash."""
    store = thought_embeddings.Store(tmp_path / 'store')
    first, _ = store.put_bytes('test.one', 'samples/data.bin', b'same bytes')
    second, _ = store.put_bytes('test.two', 'samples/data.bin', b'same bytes')

    assert first != second
    assert store.group_hash(first, 'samples/') == store.group_hash(second, 'samples/')
    assert store.group_hash(first, 'samples/') != store.group_hash(first, 'other/')

    with pytest.raises(thought_embeddings.StoreError, match='no artifact'):
        store.group_hash('0' * 64, 'samples/')


def test_put_bytes_refuses_a_name_the_os_file_browser_writes(tmp_path: Path) -> None:
    """A file under `._*` or `.DS_Store` would never be hashed or copied, so the store refuses the name outright."""
    store = thought_embeddings.Store(tmp_path / 'store')

    for name in ('._notes', '.DS_Store', 'sub/Thumbs.db'):
        with pytest.raises(thought_embeddings.StoreError, match='OS file browser'):
            store.put_bytes('test.reserved', name, b'aaa')

    assert store.status().artifacts == 0
