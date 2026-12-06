"""Google Drive on Colab: mount, then the drive root (named or found), shaped like `res/`: store, data, parity.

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

MOUNT: Final[pathlib.Path] = pathlib.Path('/gdrive')
"""Where Colab mounts Drive."""

ROOT_ENV: Final[str] = 'THE_DRIVE_ROOT'
"""The secret or environment variable naming the drive root, relative to `MOUNT` (or absolute)."""

NOTEBOOK_FOLDERS: Final[tuple[str, ...]] = ('builds', 'results')
"""The folders under `<drive root>/notebooks/` that the notebooks write."""

# The owner's shared folder, the same `res/` a Mac reaches through its Drive app.
DEFAULT_ROOT: Final[str] = 'MyDrive/Sharables/thought-embeddings/res'
"""The drive root made on first use when none is named and none is found."""

# Colab names the top folder `MyDrive`; the Drive app and older mounts say `My Drive`, so both are read.
DRIVE_TOPS: Final[tuple[str, ...]] = ('MyDrive', 'My Drive')
"""The names a Drive's top folder goes by under `MOUNT`."""

# One listing of the top folder finds a root one folder deep (`MyDrive/<folder>/thought-embeddings/res`); a deeper
# search would walk Drive through its slow mount on every setup.
SEARCH: Final[tuple[str, ...]] = tuple(
    pattern for top in DRIVE_TOPS for pattern in (f'{top}/thought-embeddings/res', f'{top}/*/thought-embeddings/res')
)
"""Where an unnamed drive root is looked for, relative to `MOUNT`."""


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
    """The drive root as named: `drive_root`, else the `THE_DRIVE_ROOT` environment variable or secret, else ''."""
    return drive_root or os.environ.get(ROOT_ENV, '') or _secret(ROOT_ENV)


def _default_root() -> pathlib.Path:
    """`DEFAULT_ROOT` under the top folder this Drive has, `MyDrive` when it has neither."""
    top = next((name for name in DRIVE_TOPS if (MOUNT / name).is_dir()), DRIVE_TOPS[0])

    return MOUNT / top / DEFAULT_ROOT.split('/', 1)[1]


def discover() -> pathlib.Path:
    """The one folder of `SEARCH` that holds `store/` or `data/`; with none, `DEFAULT_ROOT`, made with `store/`.

    The answer is kept in `THE_DRIVE_ROOT` for the rest of the runtime, so a second setup does not search again.

    Raises:
        DriveError: When several are found, naming them, or the default cannot be made.
    """
    # Keyed by the resolved path: where both top names exist, one is a link to the other.
    found = sorted(
        {
            path.resolve(): path
            for pattern in SEARCH
            for path in MOUNT.glob(pattern)
            if (path / 'store').is_dir() or (path / 'data').is_dir()
        }.values()
    )
    if len(found) > 1:
        named = ', '.join(str(path.relative_to(MOUNT)) for path in found)
        raise DriveError(f'several drive roots hold a store/ or data/ ({named}): name one with the {ROOT_ENV} secret')

    root = found[0] if found else _default_root()
    try:
        made = not (root / 'store').is_dir()
        (root / 'store').mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise DriveError(f'{root / "store"} could not be made on Drive: {error}') from error

    if made:
        print(f'made a new tier on Drive: {root / "store"}', flush=True)

    os.environ[ROOT_ENV] = str(root)

    return root


def resolve_root(drive_root: str) -> pathlib.Path:
    """The drive root: a named one under `MOUNT` (or absolute), which must already hold `store/`; else `discover()`.

    Raises:
        DriveError: When the named folder does not exist or holds no `store/`, or discovery fails.
    """
    named = root_name(drive_root)
    if not named:
        return discover()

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
    """The drive root's folders, making `data/` and the notebooks' own ones when missing (`created` names them)."""
    created = []
    # `data/` too: `the ingest fetch` then downloads into Drive, once for every later runtime.
    for folder in (root / 'data', *(root / 'notebooks' / name for name in NOTEBOOK_FOLDERS)):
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
    """Mount Drive and return the layout of the drive root, named or found (see `resolve_root`).

    Raises:
        DriveError: Off Colab, when a named root is missing or holds no tier, when discovery fails, or Drive fails.
    """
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
