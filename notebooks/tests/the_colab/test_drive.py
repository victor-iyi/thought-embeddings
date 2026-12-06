"""Drive: refused off Colab, a named root must hold a tier, an unnamed one is found or made, one-line errors."""

import os
import pathlib
import sys
import types

import pytest
from the_colab import drive


@pytest.fixture(autouse=True)
def _no_root_named(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test sees a root named by the machine, and one a test's discovery remembers is gone after it."""
    monkeypatch.delenv(drive.ROOT_ENV, raising=False)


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
    """With no argument the root comes from `THE_DRIVE_ROOT`."""
    (tmp_path / 'res' / 'store').mkdir(parents=True)
    monkeypatch.setattr(drive, 'MOUNT', tmp_path)
    monkeypatch.setenv(drive.ROOT_ENV, 'res')

    assert drive.resolve_root('') == tmp_path / 'res'


def test_an_unnamed_root_is_found_one_folder_deep(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """Named nowhere, the root is the one `MyDrive/<folder>/thought-embeddings/res` holding store/; nothing is made."""
    (tmp_path / 'MyDrive' / 'Projects' / 'thought-embeddings' / 'res' / 'store').mkdir(parents=True)
    (tmp_path / 'MyDrive' / 'other' / 'thought-embeddings' / 'res').mkdir(parents=True)
    monkeypatch.setattr(drive, 'MOUNT', tmp_path)
    monkeypatch.delenv(drive.ROOT_ENV, raising=False)

    assert drive.resolve_root('') == tmp_path / 'MyDrive' / 'Projects' / 'thought-embeddings' / 'res'
    assert not (tmp_path / drive.DEFAULT_ROOT).exists()


def test_a_root_under_my_drive_with_a_space_is_found(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """The Drive app's `My Drive` spelling is read as well as Colab's `MyDrive`."""
    (tmp_path / 'My Drive' / 'Sharables' / 'thought-embeddings' / 'res' / 'data').mkdir(parents=True)
    monkeypatch.setattr(drive, 'MOUNT', tmp_path)

    assert drive.resolve_root('') == tmp_path / 'My Drive' / 'Sharables' / 'thought-embeddings' / 'res'


def test_one_root_reached_by_both_top_names_is_found_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Where `My Drive` links to `MyDrive`, the one root is not refused as two."""
    (tmp_path / 'MyDrive' / 'Sharables' / 'thought-embeddings' / 'res' / 'store').mkdir(parents=True)
    (tmp_path / 'My Drive').symlink_to(tmp_path / 'MyDrive')
    monkeypatch.setattr(drive, 'MOUNT', tmp_path)

    assert drive.resolve_root('').resolve() == (tmp_path / drive.DEFAULT_ROOT).resolve()


def test_with_no_root_anywhere_the_default_is_made(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """A first runtime on a Drive with no root makes the default root with its store; the next finds it."""
    (tmp_path / 'MyDrive').mkdir()
    monkeypatch.setattr(drive, 'MOUNT', tmp_path)
    monkeypatch.delenv(drive.ROOT_ENV, raising=False)

    made = drive.resolve_root('')

    assert made == tmp_path / drive.DEFAULT_ROOT
    assert (made / 'store').is_dir()
    assert drive.resolve_root('') == made


def test_two_found_roots_are_refused_by_name(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """Two roots holding a store: neither is guessed; the message names both and the secret that picks one."""
    for folder in ('a', 'b'):
        (tmp_path / 'MyDrive' / folder / 'thought-embeddings' / 'res' / 'store').mkdir(parents=True)

    monkeypatch.setattr(drive, 'MOUNT', tmp_path)
    monkeypatch.delenv(drive.ROOT_ENV, raising=False)

    with pytest.raises(drive.DriveError, match=f'MyDrive/a/.*MyDrive/b/.*{drive.ROOT_ENV}'):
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
    assert found.created == ('data', 'notebooks/builds', 'notebooks/results')
    assert all(folder.is_dir() for folder in (found.data, found.builds, found.results))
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


def test_no_drive_root_mounts_once_and_uses_the_default(colab: types.SimpleNamespace) -> None:
    """Named nowhere: Drive is mounted once, and the default root is made with its tier, data and notebook folders."""
    found = drive.attach('')

    assert colab.mounted == [str(drive.MOUNT)]
    assert found.root == drive.MOUNT / drive.DEFAULT_ROOT
    assert all(folder.is_dir() for folder in (found.store, found.data, found.builds, found.results))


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


def test_a_root_holding_only_data_is_found_and_given_a_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Datasets already on Drive, no store yet: that root is used, not a second empty one, and it is remembered."""
    root = tmp_path / 'MyDrive' / 'Projects' / 'thought-embeddings' / 'res'
    (root / 'data' / 'zuco1').mkdir(parents=True)
    monkeypatch.setattr(drive, 'MOUNT', tmp_path)

    assert drive.resolve_root('') == root
    assert (root / 'store').is_dir()
    assert not (tmp_path / drive.DEFAULT_ROOT).exists()
    assert os.environ[drive.ROOT_ENV] == str(root), 'a second setup in this runtime searches nothing'
