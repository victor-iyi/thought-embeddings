"""Google Drive on Colab: mount, the drive root shaped like the owner's `res/` (store, data, parity, notebooks).

Off Colab every function here is a no-op or refuses: Drive is only ever mounted inside a Colab runtime.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import os
import pathlib
import shutil
from dataclasses import dataclass
from typing import Final

from the_colab import runtime

log = logging.getLogger('the_colab')

MOUNT: Final = pathlib.Path('/content/drive')
"""Where Colab mounts Drive."""

ROOT_ENV: Final = 'THE_DRIVE_ROOT'
"""The secret or environment variable naming the drive root, relative to `MOUNT` (or absolute)."""

NOTEBOOK_FOLDERS: Final = ('builds', 'results')
"""The folders under `<drive root>/notebooks/` that the notebooks write."""


class DriveError(Exception):
    """Drive could not be used; the message says what to do."""


@dataclass(frozen=True, slots=True)
class Layout:
    """The drive root and its parts: the tier the owner already has, the data, and the notebooks' own folders."""

    root: pathlib.Path
    store: pathlib.Path
    data: pathlib.Path
    parity: pathlib.Path
    builds: pathlib.Path
    results: pathlib.Path
    created: tuple[str, ...]

    def free(self) -> int | None:
        """Free bytes Drive reports through the mount (what the quota leaves), or `None` when it cannot say."""
        return free_bytes(self.root)


def _secret(name: str) -> str:
    """A Colab secret, or '' when it is missing or access was refused."""
    try:
        userdata = importlib.import_module('google.colab.userdata')
        value = userdata.get(name)
    except Exception:  # noqa: BLE001 - a missing secret, a refused grant and no Colab all mean "not set"
        return ''

    return value or ''


def _clear_mount_point() -> None:
    """Remove the empty folders a write while Drive was unmounted left at `MOUNT`; Colab mounts only on an empty one.

    Raises:
        DriveError: When files are there, naming the first few.
    """
    if not MOUNT.is_dir():
        return

    # Deepest first, so a folder emptied of its empty folders goes too; the mount point itself stays.
    for folder, _, _ in sorted(os.walk(MOUNT), key=lambda entry: len(entry[0]), reverse=True):
        if pathlib.Path(folder) != MOUNT:
            with contextlib.suppress(OSError):
                os.rmdir(folder)

    if any(MOUNT.iterdir()):
        found = sorted(str(path.relative_to(MOUNT)) for path in MOUNT.rglob('*') if not path.is_dir())
        raise DriveError(
            f'{MOUNT} holds files written while Drive was not mounted ({", ".join(found[:3])}): '
            'move them away, or pass drive=False'
        )


def mount() -> pathlib.Path:
    """Mount Drive at `MOUNT` (once per runtime) and return the mount point.

    Raises:
        DriveError: Off Colab, when the mount point holds files, or when the mount fails (a refused grant).
    """
    if not runtime.on_colab():
        raise DriveError('Drive is mounted only on Colab; pass drive=False or tier=<folder> here')

    if not os.path.ismount(MOUNT):
        _clear_mount_point()
        try:
            importlib.import_module('google.colab.drive').mount(str(MOUNT))
        except Exception as error:  # noqa: BLE001 - Google's mount raises plain exceptions for a refused grant
            raise DriveError(
                f'Drive could not be mounted ({str(error).splitlines()[0] if str(error) else type(error).__name__}): '
                'allow access when asked, or pass drive=False'
            ) from error

    return MOUNT


def root_name(drive_root: str) -> str:
    """The drive root as named: `drive_root`, else the `THE_DRIVE_ROOT` environment variable or secret.

    Raises:
        DriveError: When none names it.
    """
    named = drive_root or os.environ.get(ROOT_ENV, '') or _secret(ROOT_ENV)
    if not named:
        raise DriveError(
            "No drive root: pass drive_root='MyDrive/<folder>/thought-embeddings/res' (the folder holding store/), "
            f'set the {ROOT_ENV} secret, or pass drive=False'
        )

    return named


def resolve_root(drive_root: str) -> pathlib.Path:
    """The drive root under `MOUNT` (or absolute); it must already hold the tier's `store/`.

    Raises:
        DriveError: When no root is named, the named folder does not exist, or it holds no `store/`.
    """
    named = root_name(drive_root)
    root = pathlib.Path(named) if os.path.isabs(named) else MOUNT / named
    if not root.is_dir():
        raise DriveError(f'{root} does not exist on Drive; check drive_root (it is relative to {MOUNT})')

    if not (root / 'store').is_dir():
        raise DriveError(
            f'{root} holds no store/: drive_root must be the folder that holds it '
            '(make an empty store/ there to start a new tier on purpose)'
        )

    return root


def layout(root: pathlib.Path) -> Layout:
    """The folders under the drive root, creating the notebooks' own ones that are missing (`created` names them)."""
    created = []
    for folder in (root / 'notebooks' / name for name in NOTEBOOK_FOLDERS):
        if not folder.is_dir():
            folder.mkdir(parents=True, exist_ok=True)
            created.append(str(folder.relative_to(root)))

    notebooks = root / 'notebooks'

    return Layout(
        root=root,
        store=root / 'store',
        data=root / 'data',
        parity=root / 'parity',
        builds=notebooks / 'builds',
        results=notebooks / 'results',
        created=tuple(created),
    )


def attach(drive_root: str) -> Layout:
    """Mount Drive and return the layout of the drive root; the root is named before anyone is asked for access.

    Raises:
        DriveError: Off Colab, when the drive root is not named, missing or holds no tier, or Drive fails.
    """
    root_name(drive_root)
    mount()
    try:
        found = layout(resolve_root(drive_root))
    except OSError as error:
        raise DriveError(f'Drive could not be read: {error}') from error

    if found.created:
        log.info('created on Drive: %s', ', '.join(found.created))

    return found


def free_bytes(path: pathlib.Path) -> int | None:
    """Free bytes under `path`, or `None` when the file system will not say."""
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return None


def flush_and_unmount() -> bool:
    """Write everything still cached to Drive and unmount it; `False` when Drive is not mounted (or off Colab).

    Raises:
        DriveError: When Google's flush or unmount fails.
    """
    if not runtime.on_colab() or not os.path.ismount(MOUNT):
        return False

    try:
        importlib.import_module('google.colab.drive').flush_and_unmount()
    except Exception as error:  # noqa: BLE001 - Google's unmount raises a plain ValueError
        raise DriveError(f'Drive could not be flushed and unmounted: {error}') from error

    return True
