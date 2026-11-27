"""Build steps and warm archives around them: stopping a whole build, the pinned installer, when to save, restoring."""

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import time
import zipfile

import pytest
from the_colab.products import build, warm


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True

    return False


@pytest.mark.skipif(sys.platform == 'win32', reason='process groups')
def test_a_build_past_its_time_limit_stops_with_everything_it_started(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build step (uv, maturin, cargo, rustc): a grandchild holding the pipe dies with it; the cell returns."""
    monkeypatch.setattr(build, 'BUILD_TIMEOUT_SECONDS', 1)
    monkeypatch.setattr(build, 'STOP_WAIT_SECONDS', 0.5)
    pid_file = tmp_path / 'grandchild'
    script = f'echo "   Compiling a v1"; sleep 300 & echo $! > {pid_file}; wait'
    began = time.monotonic()

    with pytest.raises(build.BuildError, match='ran past 1 s'):
        build.stream(['sh', '-c', script], dict(os.environ), tmp_path, 'wheel', None)

    grandchild = int(pid_file.read_text(encoding='utf-8'))
    deadline = time.monotonic() + 5
    while not _gone(grandchild) and time.monotonic() < deadline:
        time.sleep(0.05)

    assert time.monotonic() - began < 10
    assert _gone(grandchild)


def test_a_failed_step_names_its_exit_and_tail(tmp_path: pathlib.Path) -> None:
    """A failing step raises with its output's tail; a command that cannot start is a build error too."""
    with pytest.raises(build.BuildError, match=r'binary failed \(exit 3\)[\s\S]*boom'):
        build.stream(['sh', '-c', 'echo boom; exit 3'], dict(os.environ), tmp_path, 'binary', None)

    with pytest.raises(build.BuildError, match='could not start'):
        build.stream([str(tmp_path / 'missing')], dict(os.environ), tmp_path, 'binary', None)


def test_a_wheel_whose_library_was_rewritten_while_it_was_packed_is_refused_before_publishing(
    tmp_path: pathlib.Path,
) -> None:
    """A member that does not read back whole (its bytes changed after its CRC was written) stops the build."""
    wheel = tmp_path / 'pkg-0.1.0-cp314-cp314-any.whl'
    payload = b'library bytes ' * 64
    with zipfile.ZipFile(wheel, 'w', compression=zipfile.ZIP_STORED) as archive:
        archive.writestr('pkg/_native.so', payload)

    build.check_wheel(wheel)

    data = wheel.read_bytes()
    wheel.write_bytes(data.replace(payload, payload.replace(b'library', b'LIBRARY'), 1))

    with pytest.raises(build.BuildError, match=r'corrupt wheel \(pkg/_native.so'):
        build.check_wheel(wheel)

    wheel.write_bytes(b'not a zip')

    with pytest.raises(build.BuildError, match='unreadable wheel'):
        build.check_wheel(wheel)


def test_the_rustup_installer_is_refused_unless_it_matches_its_pinned_digest(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed installer is never run; a host without a pinned digest is told to install rustup by hand."""
    ran: list[list[str]] = []
    monkeypatch.setattr(build.runtime, 'tool', lambda name: None)
    monkeypatch.setattr(build.runtime, 'triple', lambda: 'x86_64-unknown-linux-gnu')
    monkeypatch.setattr(build, '_download', lambda url: b'not the installer')
    monkeypatch.setattr(build.subprocess, 'run', lambda argv, **options: ran.append(argv))

    with pytest.raises(build.BuildError, match='does not match its pinned SHA-256'):
        build.ensure_rust(tmp_path, install=True)

    monkeypatch.setattr(build.runtime, 'triple', lambda: 'riscv64gc-unknown-linux-gnu')
    with pytest.raises(build.BuildError, match='by hand'):
        build.ensure_rust(tmp_path, install=True)

    assert ran == []


def test_the_pinned_installer_is_run_with_the_pinned_toolchain(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bytes whose digest is pinned are what runs, with the channel `rust-toolchain.toml` names."""
    installer = b'#!/bin/sh\nexit 0\n'
    ran: list[list[str]] = []
    (tmp_path / 'rust-toolchain.toml').write_text('[toolchain]\nchannel = "1.99.1"\n', encoding='utf-8')
    monkeypatch.setattr(build.runtime, 'tool', lambda name: None)
    monkeypatch.setattr(build.runtime, 'triple', lambda: 'x86_64-unknown-linux-gnu')
    monkeypatch.setitem(build.RUSTUP_SHA256, 'x86_64-unknown-linux-gnu', hashlib.sha256(installer).hexdigest())
    monkeypatch.setattr(build, '_download', lambda url: installer)

    def run(argv: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        ran.append(argv)

        return subprocess.CompletedProcess(argv, 0, '', '')

    monkeypatch.setattr(build.subprocess, 'run', run)

    build.ensure_rust(tmp_path, install=True)

    assert ran[0][1:] == ['-y', '--profile', 'minimal', '--default-toolchain', '1.99.1', '--no-modify-path']


def _target(folder: pathlib.Path) -> pathlib.Path:
    (folder / 'release' / '.fingerprint' / 'unit-1').mkdir(parents=True)
    (folder / 'release' / '.fingerprint' / 'unit-1' / 'lib').write_text('1', encoding='utf-8')

    return folder


def test_a_build_that_compiled_nothing_writes_no_archive(tmp_path: pathlib.Path) -> None:
    """Zero crates: nothing written. A first archive needs one crate; a later one `WARM_MIN_COMPILED`."""
    target = _target(tmp_path / 'target')
    family = tmp_path / 'family'

    nothing = build.save_warm(family, target, {}, compiled=0)
    first = build.save_warm(family, target, {}, compiled=1)
    small = build.save_warm(family, target, {}, compiled=build.WARM_MIN_COMPILED - 1)
    large = build.save_warm(family, target, {}, compiled=build.WARM_MIN_COMPILED)

    assert (nothing, first, small, large) == (False, True, False, True)
    assert len(list(family.iterdir())) == 2


def test_a_failed_archive_save_is_one_line_and_never_an_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A full Drive while saving: the products are already published, so setup goes on."""

    def full(*arguments: object, **options: object) -> None:
        raise OSError(28, 'No space left on device')

    monkeypatch.setattr(warm, 'save', full)

    saved = build.save_warm(tmp_path / 'family', _target(tmp_path / 'target'), {}, compiled=500)

    assert not saved
    assert 'warm archive not saved: [Errno 28] No space left on device' in capsys.readouterr().out


@pytest.mark.parametrize('failure', [OSError(28, 'No space left on device'), KeyboardInterrupt()])
def test_a_restore_that_fails_while_unpacking_leaves_no_half_target(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, failure: BaseException
) -> None:
    """Fingerprints first, outputs later: a failure part-way removes everything, so the next setup restores again."""
    source = _target(tmp_path / 'source')
    family = tmp_path / 'family'
    warm.save(source, family, {}, scratch=tmp_path / 'scratch')
    archive = warm.newest(family)
    assert archive is not None

    def broken(local: pathlib.Path, folder: pathlib.Path, suffix: str) -> None:
        (folder / 'release' / '.fingerprint').mkdir(parents=True)
        raise failure

    monkeypatch.setattr(warm, '_unpack', broken)
    target = tmp_path / 'target'

    with pytest.raises(type(failure)):
        warm.restore(archive, target, tmp_path, {}, scratch=tmp_path / 'scratch')

    assert not target.exists()
    assert not list(tmp_path.glob('target.partial-*'))
    assert not list(archive.glob(f'{warm.READING}*'))


def test_any_restore_failure_means_a_cold_build(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A read error, a bad manifest or a vanished archive: one line, an empty target, the build goes on."""
    (tmp_path / 'family' / '20260101T000000.000000000').mkdir(parents=True)
    (tmp_path / 'family' / '20260101T000000.000000000' / 'manifest.json').write_text('{not json', encoding='utf-8')

    build.restore_warm(tmp_path / 'family', tmp_path / 'target', tmp_path, {})

    assert 'warm archive not used' in capsys.readouterr().out
    assert not (tmp_path / 'target').exists()


def test_an_archive_being_read_is_not_pruned(tmp_path: pathlib.Path) -> None:
    """A restore elsewhere marks the archive it reads; a prune past `KEEP` leaves that one."""
    target = _target(tmp_path / 'target')
    family = tmp_path / 'family'
    first = warm.save(target, family, {}, scratch=tmp_path / 'scratch', keep=5)
    (first / f'{warm.READING}other-vm').touch()
    for _ in range(2):
        warm.save(target, family, {}, scratch=tmp_path / 'scratch', keep=5)

    removed = warm.prune(family, keep=1)

    assert first.exists()
    assert len(removed) == 1


def test_a_source_one_restore_found_changed_is_never_set_old_by_another(tmp_path: pathlib.Path) -> None:
    """Two targets share the sources: the second restore must not hide a change the first one's outputs lack."""
    root = tmp_path / 'ws'
    root.mkdir()
    (root / 'a.rs').write_text('new', encoding='utf-8')
    manifest = {'a.rs': hashlib.sha256(b'new').hexdigest()}
    archives = {}
    for name, files in (('the', {'a.rs': 'old digest'}), ('other', manifest)):
        family = tmp_path / 'families' / name
        warm.save(_target(tmp_path / f'source-{name}'), family, files, scratch=tmp_path / 'scratch')
        archives[name] = warm.newest(family)

    targets = tmp_path / 'targets'
    warm.restore(archives['the'], targets / 'the', root, manifest, scratch=tmp_path / 'scratch')  # type: ignore[arg-type]
    after_first = (root / 'a.rs').stat().st_mtime
    warm.restore(archives['other'], targets / 'other', root, manifest, scratch=tmp_path / 'scratch')  # type: ignore[arg-type]

    assert after_first > warm.OLD_TIME
    assert (root / 'a.rs').stat().st_mtime >= after_first
    assert json.loads((targets / warm.CHANGED).read_text(encoding='utf-8')) == ['a.rs']


def _member(name: str, mode: int = 0o644, kind: bytes = tarfile.REGTYPE) -> tarfile.TarInfo:
    member = tarfile.TarInfo(name)
    member.mode, member.type = mode, kind

    return member


def test_the_products_archive_leaves_out_only_the_dep_info_beside_the_final_artifacts() -> None:
    """A `.d` file directly in `release/` is skipped; the artifacts, the folders and everything deeper stay."""
    kept = [
        _member('./release', kind=tarfile.DIRTYPE),
        _member('./release/the', 0o755),
        _member('./release/deps', kind=tarfile.DIRTYPE),
        _member('./release/deps/the-1.d'),
        _member('./release/deps/libpolars-1.rlib'),
        _member('./release/build/ring-3/build-script-build', 0o755),
        _member('./release/.fingerprint/polars-1/lib-polars'),
        _member('./release/notes.d', kind=tarfile.DIRTYPE),
    ]

    assert build.skip_dep_info(_member('./release/the.d'))
    assert not any(build.skip_dep_info(member) for member in kept)


def test_a_skipped_member_is_not_in_the_archive(tmp_path: pathlib.Path) -> None:
    """The filter reaches the tar stream: a skipped file is absent after a round trip."""
    target = _target(tmp_path / 'target')
    (target / 'release' / 'the.d').write_text('the: src/main.rs\n', encoding='utf-8')
    family = tmp_path / 'family'

    saved = warm.save(target, family, {}, scratch=tmp_path / 'scratch', skip=build.skip_dep_info)
    packed = (saved / f'target.{warm.codec().suffix}').read_bytes()
    restored = tmp_path / 'restored'
    warm.restore(saved, restored, tmp_path, {}, scratch=tmp_path / 'scratch')

    assert len(packed) > 0
    assert (restored / 'release' / '.fingerprint' / 'unit-1' / 'lib').is_file()
    assert not (restored / 'release' / 'the.d').exists()


@pytest.mark.parametrize('name', ['first_run', 'a_bin'])
def test_a_hard_link_to_a_skipped_file_is_left_out_too_and_the_archive_restores(
    tmp_path: pathlib.Path, name: str
) -> None:
    """Cargo hard-links each bin into `release/`; the archive drops both names, before or after `deps/` in the walk."""
    target = _target(tmp_path / 'target')
    (target / 'release' / 'deps').mkdir()
    built = target / 'release' / 'deps' / f'{name}_0123456789ab-9f2c'
    built.write_bytes(b'\x7fELF')
    built.chmod(0o755)
    os.link(built, target / 'release' / f'{name}-0123456789ab')
    family = tmp_path / 'family'

    def skip(member: tarfile.TarInfo) -> bool:
        """Whichever of the two names the walk stores as a file; the other one is stored as a link to it."""
        return member.isfile() and member.name.rpartition('/')[2].startswith(name)

    saved = warm.save(target, family, {}, scratch=tmp_path / 'scratch', skip=skip)
    restored = tmp_path / 'restored'
    warm.restore(saved, restored, tmp_path, {}, scratch=tmp_path / 'scratch')

    assert (restored / 'release' / '.fingerprint' / 'unit-1' / 'lib').is_file()
    assert not (restored / 'release' / f'{name}-0123456789ab').exists()
    assert not (restored / 'release' / 'deps' / built.name).exists()
