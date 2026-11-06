"""Tests that the package, its subpackages and the native extension agree on what they export."""

import pickle
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import zte
import zte.ingest
import zte.store
from zte import zte as extension  # the one place that names the extension module

# Native names the Python layer wraps or reads internally rather than re-exporting.
WRAPPED = {
    'ingest': {
        'EEG_PATH',
        'EEG_OWN_PATH',
        'ET_PATH',
        'SENTENCES_PATH',
        'SEGMENTS_PATH',
        'LAYOUT_VERSION',
        'parse_index',
        'pinned_index',
        'require_verified',
    },
}


def test_every_name_in_every_all_exists() -> None:
    """Each package's `__all__` names only things the package actually has."""
    for package in (zte, zte.store, zte.ingest):
        missing = [name for name in package.__all__ if not hasattr(package, name)]
        assert not missing, (package.__name__, missing)


def test_the_top_level_re_exports_the_root_extension_and_the_store() -> None:
    """`from zte import ...` reaches every root export of the extension and every store export."""
    assert set(extension.__all__) <= set(zte.__all__)
    assert set(zte.store.__all__) <= set(zte.__all__)
    assert zte.Store is zte.store.Store is extension.store.Store
    assert zte.StoreError is zte.store.StoreError


@pytest.mark.parametrize('name', ['store', 'ingest'])
def test_each_subpackage_re_exports_its_native_module(name: str) -> None:
    """A subpackage exposes every export of its native submodule, apart from the few it wraps."""
    native = set(getattr(extension, name).__all__)
    public = set(getattr(zte, name).__all__)
    assert native - public == WRAPPED.get(name, set())


def test_classes_name_their_public_module() -> None:
    """Native classes report the subpackage users import them from, so reprs and tracebacks name a real path."""
    assert zte.Store.__module__ == 'zte.store'
    assert zte.StoreStatus.__module__ == 'zte.store'
    assert zte.ingest.IngestError.__module__ == 'zte.ingest'
    assert zte.CrateStatus.__module__ == 'zte'
    assert zte.ingest.IngestedFile.__module__ == 'zte.ingest.corpus'


def test_native_errors_pickle_by_their_public_path() -> None:
    """Pickle finds `StoreError` and `IngestError` where users import them from."""
    assert issubclass(zte.StoreError, Exception)
    assert issubclass(zte.ingest.IngestError, Exception)
    assert pickle.loads(pickle.dumps(zte.StoreError)) is zte.StoreError
    assert pickle.loads(pickle.dumps(zte.ingest.IngestError)) is zte.ingest.IngestError


def test_layout_constants_describe_the_l2_columns() -> None:
    """The column names and kinds the readers index by come from the Rust layout, in code order."""
    assert zte.ingest.EEG_CHANNELS == 105
    assert zte.ingest.ET_CHANNELS == 4
    assert zte.ingest.SEGMENT_KINDS == ('absent', 'slice', 'prefix_slice', 'own', 'other')
    assert zte.ingest.ET_KINDS == ('absent', 'samples', 'other')
    assert zte.ingest.SENTENCE_COLUMNS == ('eeg_start', 'rows', 'has_raw')
    assert len(zte.ingest.SEGMENT_COLUMNS) == 15


def test_importing_zte_does_not_import_numpy() -> None:
    """Store-only users never pay for NumPy: it is imported by the first array reader, not by `import zte`."""
    probe = 'import sys, zte, zte.ingest; print("numpy" in sys.modules)'
    result = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == 'False'


def test_the_rebuild_keys_cover_every_crate_the_extension_links() -> None:
    """uv rebuilds the extension when any crate the `zte` facade depends on changes, and not for zte-cli."""
    package = Path(__file__).resolve().parents[1]
    crates = package.parents[1] / 'crates'
    keys = {
        entry['file'] for entry in tomllib.loads((package / 'pyproject.toml').read_text())['tool']['uv']['cache-keys']
    }
    facade = tomllib.loads((crates / 'zte' / 'Cargo.toml').read_text())['dependencies']
    linked = ['zte', *(name for name in facade if name.startswith('zte-'))]

    for crate in linked:
        for source in ('Cargo.toml', 'build.rs', 'src/**/*.rs'):
            assert f'../../crates/{crate}/{source}' in keys, (crate, source)
    assert not any('zte-cli' in key or '/crates/*/' in key for key in keys)
