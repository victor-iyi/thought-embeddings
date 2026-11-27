"""Drive: refused off Colab, the root named before access is asked, an existing tier required, one-line errors."""

import pathlib
import sys
import types

import pytest
from the_colab import drive


def test_mount_is_refused_off_colab(monkeypatch: pytest.MonkeyPatch) -> None:
    """Off Colab nothing is mounted; the message names the local alternatives."""
    monkeypatch.setattr(drive.runtime, 'on_colab', lambda: False)

    with pytest.raises(drive.DriveError, match='drive=False'):
        drive.mount()


def test_flush_is_a_no_op_off_colab(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ending a session off Colab flushes nothing and says so."""
    monkeypatch.setattr(drive.runtime, 'on_colab', lambda: False)

    assert drive.flush_and_unmount() is False


def test_the_drive_root_is_relative_to_the_mount(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """A relative root sits under the mount point; an absolute one is used as given."""
    (tmp_path / 'MyDrive' / 'res' / 'store').mkdir(parents=True)
    monkeypatch.setattr(drive, 'MOUNT', tmp_path)

    assert drive.resolve_root('MyDrive/res') == tmp_path / 'MyDrive' / 'res'
    assert drive.resolve_root(str(tmp_path / 'MyDrive' / 'res')) == tmp_path / 'MyDrive' / 'res'


def test_the_drive_root_falls_back_to_its_variable(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """With no argument the root comes from `THE_DRIVE_ROOT`; with neither the message says how to name it."""
    (tmp_path / 'res' / 'store').mkdir(parents=True)
    monkeypatch.setattr(drive, 'MOUNT', tmp_path)
    monkeypatch.setenv(drive.ROOT_ENV, 'res')

    assert drive.resolve_root('') == tmp_path / 'res'

    monkeypatch.delenv(drive.ROOT_ENV)
    with pytest.raises(drive.DriveError, match='drive_root='):
        drive.resolve_root('')


def test_a_missing_drive_root_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """A mistyped root is not created: no stray folders on the owner's Drive."""
    monkeypatch.setattr(drive, 'MOUNT', tmp_path)

    with pytest.raises(drive.DriveError, match='does not exist'):
        drive.resolve_root('MyDrive/typo')

    assert not (tmp_path / 'MyDrive').exists()


def test_a_root_one_level_off_is_refused_before_anything_is_created(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """`MyDrive` instead of the folder holding store/: no new empty tier, no stray folders, one line saying why."""
    (tmp_path / 'MyDrive' / 'te' / 'res' / 'store').mkdir(parents=True)
    monkeypatch.setattr(drive, 'MOUNT', tmp_path)

    with pytest.raises(drive.DriveError, match='holds no store/'):
        drive.resolve_root('MyDrive')

    assert sorted(path.name for path in (tmp_path / 'MyDrive').iterdir()) == ['te']


def test_layout_makes_only_the_missing_notebook_folders(tmp_path: pathlib.Path) -> None:
    """An existing tier is kept; the notebooks' builds and results folders are created and named."""
    (tmp_path / 'store' / 'objects').mkdir(parents=True)

    found = drive.layout(tmp_path)

    assert found.store == tmp_path / 'store'
    assert (tmp_path / 'store' / 'objects').is_dir()
    assert found.created == ('notebooks/builds', 'notebooks/results')
    assert all(folder.is_dir() for folder in (found.builds, found.results))
    assert drive.layout(tmp_path).created == ()
    assert isinstance(found.free(), int)


@pytest.fixture
def colab(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> types.SimpleNamespace:
    """A fake Colab: Google's drive module records mounts; the mount point is a temporary folder."""
    calls = types.SimpleNamespace(mounted=[], fail=None)

    def mount(point: str) -> None:
        if calls.fail is not None:
            raise calls.fail
        calls.mounted.append(point)

    google = types.ModuleType('google.colab.drive')
    google.mount = mount  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'google.colab.drive', google)
    monkeypatch.setattr(drive.runtime, 'on_colab', lambda: True)
    monkeypatch.setattr(drive, 'MOUNT', tmp_path / 'drive')
    monkeypatch.setattr(drive, '_secret', lambda name: '')
    monkeypatch.delenv(drive.ROOT_ENV, raising=False)

    return calls


def test_no_drive_root_stops_before_access_is_asked(colab: types.SimpleNamespace) -> None:
    """Without a root named anywhere the user is not shown the Drive consent prompt only to be stopped after it."""
    with pytest.raises(drive.DriveError, match='No drive root'):
        drive.attach('')

    assert colab.mounted == []


def test_a_refused_grant_is_one_line(colab: types.SimpleNamespace) -> None:
    """Google's mount raises a plain error when access is declined; setup shows one line naming drive=False."""
    colab.fail = ValueError('mount failed')

    with pytest.raises(drive.DriveError, match=r'Drive could not be mounted \(mount failed\).*drive=False'):
        drive.attach('MyDrive/res')


def test_empty_folders_left_at_the_mount_point_are_cleared_and_files_refused(colab: types.SimpleNamespace) -> None:
    """A write after unmounting leaves folders on the VM's disk; empty ones go, a file stops with its name."""
    (drive.MOUNT / 'MyDrive' / 'te' / 'results').mkdir(parents=True)

    drive.mount()
    assert colab.mounted == [str(drive.MOUNT)]
    assert list(drive.MOUNT.iterdir()) == []

    (drive.MOUNT / 'MyDrive').mkdir()
    (drive.MOUNT / 'MyDrive' / 'bundle.json').write_text('{}', encoding='utf-8')
    with pytest.raises(drive.DriveError, match='MyDrive/bundle.json'):
        drive.mount()


def test_a_failed_unmount_is_a_drive_error(colab: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Google's flush raises a plain ValueError; ending the session reports it in one line instead."""

    def failing() -> None:
        raise ValueError('flush_and_unmount failed')

    sys.modules['google.colab.drive'].flush_and_unmount = failing  # type: ignore[attr-defined]
    monkeypatch.setattr(drive.os.path, 'ismount', lambda path: True)

    with pytest.raises(drive.DriveError, match='flush_and_unmount failed'):
        drive.flush_and_unmount()
