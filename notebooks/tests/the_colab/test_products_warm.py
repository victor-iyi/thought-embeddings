"""Warm archives on a real two-crate cargo workspace: unchanged crates reused, changed ones rebuilt, none stale."""

import os
import pathlib
import re
import shutil
import subprocess
import time

import pytest
from the_colab import workspace
from the_colab.products import warm

pytestmark = pytest.mark.slow

COMPILING = re.compile(r'^\s*Compiling (\S+) v', re.MULTILINE)
"""A crate cargo compiles."""

FILES = {
    'Cargo.toml': '[workspace]\nmembers = ["alpha", "beta"]\nresolver = "3"\n',
    'alpha/Cargo.toml': '[package]\nname = "alpha"\nversion = "0.1.0"\nedition = "2024"\n',
    'alpha/src/lib.rs': '//! A library.\n\n/// The value.\npub fn value() -> u32 {\n  1\n}\n',
    'beta/Cargo.toml': (
        '[package]\nname = "beta"\nversion = "0.1.0"\nedition = "2024"\n\n'
        '[dependencies]\nalpha = { path = "../alpha" }\n'
    ),
    'beta/src/main.rs': 'fn main() {\n  println!("{}", alpha::value() + 10);\n}\n',
}
"""A workspace where `beta` (a binary) depends on `alpha` (a library)."""


def _build(root: pathlib.Path, target: pathlib.Path) -> tuple[list[str], str]:
    """Build the workspace and run `beta`; return the crates compiled and what `beta` printed."""
    variables = {**os.environ, 'CARGO_TARGET_DIR': str(target), 'CARGO_TERM_COLOR': 'never'}
    built = subprocess.run(
        ['cargo', 'build', '--release', '--offline'],
        cwd=root,
        env=variables,
        capture_output=True,
        text=True,
        check=True,
    )
    ran = subprocess.run([target / 'release' / 'beta'], capture_output=True, text=True, check=True)

    return sorted(COMPILING.findall(built.stderr)), ran.stdout.strip()


def _fresh_clone(root: pathlib.Path) -> None:
    """Every source gets the time a new clone would give it: now."""
    now = time.time()
    for path in root.rglob('*'):
        if path.is_file() and 'target' not in path.parts:
            os.utime(path, (now, now))


@pytest.fixture
def archived(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, pathlib.Path]:
    """A workspace built once and archived with its manifest, its target then removed (a new VM)."""
    root = tmp_path / 'ws'
    for name, text in FILES.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding='utf-8')

    target = tmp_path / 'target'
    compiled, printed = _build(root, target)
    assert (compiled, printed) == (['alpha', 'beta'], '11')

    family = tmp_path / 'builds' / 'warm' / 'the-test'
    warm.save(target, family, workspace.digests(root, FILES), scratch=tmp_path / 'scratch')
    shutil.rmtree(target)
    time.sleep(1.1)
    _fresh_clone(root)

    return root, target, family, tmp_path / 'scratch'


def test_a_changed_crate_is_rebuilt_and_an_unchanged_one_reused(archived: tuple[pathlib.Path, ...]) -> None:
    """Edit only `beta`: after the restore cargo compiles `beta` alone and the binary prints the new value."""
    root, target, family, scratch = archived
    (root / 'beta/src/main.rs').write_text('fn main() {\n  println!("{}", alpha::value() + 20);\n}\n')

    newest = warm.newest(family)
    assert newest is not None

    restored = warm.restore(newest, target, root, workspace.digests(root, FILES), scratch=scratch)
    compiled, printed = _build(root, target)

    assert (restored.unchanged, restored.changed) == (len(FILES) - 1, 1)
    assert compiled == ['beta']
    assert printed == '21'


def test_a_changed_file_with_an_old_time_is_still_rebuilt(archived: tuple[pathlib.Path, ...]) -> None:
    """A dependency edited with a time older than the archive is set to now, so it and its dependant rebuild."""
    root, target, family, scratch = archived
    library = root / 'alpha/src/lib.rs'
    library.write_text('//! A library.\n\n/// The value.\npub fn value() -> u32 {\n  5\n}\n', encoding='utf-8')
    os.utime(library, (warm.OLD_TIME, warm.OLD_TIME))

    newest = warm.newest(family)
    assert newest is not None

    warm.restore(newest, target, root, workspace.digests(root, FILES), scratch=scratch)
    compiled, printed = _build(root, target)

    assert compiled == ['alpha', 'beta']
    assert printed == '15'


def test_nothing_changed_compiles_nothing(archived: tuple[pathlib.Path, ...]) -> None:
    """With every source unchanged the restored target is fresh: zero crates compile."""
    root, target, family, scratch = archived

    newest = warm.newest(family)
    assert newest is not None

    warm.restore(newest, target, root, workspace.digests(root, FILES), scratch=scratch)
    compiled, printed = _build(root, target)

    assert compiled == []
    assert printed == '11'


def test_without_the_time_restore_fresh_clone_times_rebuild_everything(archived: tuple[pathlib.Path, ...]) -> None:
    """The control: unpacking alone leaves new-clone times, and cargo recompiles both crates."""
    root, target, family, scratch = archived
    target.mkdir()
    newest = warm.newest(family)
    assert newest is not None
    local, _ = warm.store.fetch(newest / f'target.{warm.codec().suffix}', scratch)
    warm._unpack(local, target, warm.codec().suffix)  # noqa: SLF001 - the unpack step alone is the control

    compiled, _ = _build(root, target)

    assert compiled == ['alpha', 'beta']


def test_only_the_newest_archives_are_kept(tmp_path: pathlib.Path) -> None:
    """Saving a third archive removes the oldest; a restore refuses a non-empty target."""
    target = tmp_path / 'target'
    (target / 'release').mkdir(parents=True)
    (target / 'release' / 'marker').write_text('built\n', encoding='utf-8')
    family = tmp_path / 'family'

    saved = [warm.save(target, family, {}, scratch=tmp_path / 'scratch') for _ in range(3)]

    assert sorted(path.name for path in family.iterdir()) == sorted(path.name for path in saved[1:])
    with pytest.raises(warm.WarmError, match='not empty'):
        warm.restore(saved[-1], target, tmp_path, {}, scratch=tmp_path / 'scratch')


def test_python_gzip_round_trips_when_no_compressor_is_installed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without zstd or pigz the archive is Python's gzip, and a restore keeps every file's archived time."""
    monkeypatch.setattr(warm.shutil, 'which', lambda name: None)
    target = tmp_path / 'target'
    (target / 'release').mkdir(parents=True)
    marker = target / 'release' / 'marker'
    marker.write_text('built\n', encoding='utf-8')
    os.utime(marker, (1_700_000_000, 1_700_000_000))
    family = tmp_path / 'family'

    saved = warm.save(target, family, {}, scratch=tmp_path / 'scratch')
    restored = tmp_path / 'restored'
    warm.restore(saved, restored, tmp_path, {}, scratch=tmp_path / 'scratch')

    assert (saved / 'target.tar.gz').is_file()
    assert (restored / 'release' / 'marker').read_text(encoding='utf-8') == 'built\n'
    assert int((restored / 'release' / 'marker').stat().st_mtime) == 1_700_000_000
