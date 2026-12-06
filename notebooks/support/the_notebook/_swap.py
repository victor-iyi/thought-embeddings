"""Putting a results bundle in place: refusing a folder that is not the plan's bundle, swapping or syncing it in."""

import contextlib
import hashlib
import json
import os
import shutil
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Final

from . import session
from .frames import _bundle

if TYPE_CHECKING:
    from .plans import Printer

PUBLISH_TRIES: Final[int] = 5
"""Times the final rename is tried while other exporters of the same plan put their bundles in place."""

MANIFEST: Final[str] = 'manifest.json'
"""The bundle's manifest, written last."""

CONTENTS: Final[str] = 'contents'
"""The manifest field listing every other file of the bundle with its bytes and SHA-256."""

COPIERS: Final[int] = 4
"""Files hashed or copied at once; both wait on the disk or the Drive mount, not the interpreter."""


def write_json(path: Path, value: object) -> None:
    """Writes JSON with sorted keys, so a bundle's bytes do not depend on dict order."""
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + '\n', encoding='utf-8')


def read_json(path: Path) -> object:
    """A JSON file, or None when it is missing or does not parse."""
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError, json.JSONDecodeError:
        return None


def previous(dest: Path, plan: str, tag: str, out: Printer) -> Mapping[str, object] | None:
    """The manifest of the bundle `dest` holds; stops when `dest` holds anything else, restores an interrupted swap.

    Raises:
        Stop: `dest` exists and is not this plan's bundle.
    """
    # A swap cut between its two renames left the old bundle set aside: put it back before anything else.
    if not dest.exists():
        aside = [path for path in dest.parent.glob(f'{dest.name}.old-*') if _plan_of(path) == plan]
        if aside:
            max(aside, key=lambda path: path.stat().st_mtime).rename(dest)
            out(f'restored {dest.name} from an export that stopped while replacing it')

    # This session's own unfinished copies, whole or per file; another session's may still be in flight.
    mine = f'.partial-{tag.rsplit("-", 1)[0]}-*'
    for stale in dest.parent.glob(f'{dest.name}{mine}'):
        shutil.rmtree(stale, ignore_errors=True)

    if not dest.exists():
        return None

    if dest.is_dir():
        for stale in dest.rglob(f'*{mine}'):
            stale.unlink(missing_ok=True)

    if dest.is_dir() and not any(dest.iterdir()):
        return None

    manifest = read_json(dest / 'manifest.json')
    if (
        not isinstance(manifest, Mapping)
        or manifest.get('schema') != _bundle.BUNDLE_SCHEMA
        or manifest.get('plan') != plan
    ):
        session.stop(f'{dest.name} is not a bundle of plan {plan[:12]}: dest is the bundle folder, not its parent.')

    return manifest


def _plan_of(folder: Path) -> object:
    """The plan key a bundle folder's manifest names, or None."""
    manifest = read_json(folder / 'manifest.json')

    return (
        manifest.get('plan')
        if isinstance(manifest, Mapping) and manifest.get('schema') == _bundle.BUNDLE_SCHEMA
        else None
    )


def _digest(path: Path) -> str:
    """A file's SHA-256, read in chunks."""
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def contents(folder: Path) -> dict[str, dict[str, int | str]]:
    """Every file of a staged bundle but its manifest, by POSIX path: its bytes and SHA-256."""
    files = sorted(path for path in folder.rglob('*') if path.is_file() and path != folder / MANIFEST)
    with ThreadPoolExecutor(max_workers=COPIERS) as pool:
        digests = list(pool.map(_digest, files))

    return {
        path.relative_to(folder).as_posix(): {'bytes': path.stat().st_size, 'sha256': digest}
        for path, digest in zip(files, digests, strict=True)
    }


def _listed(manifest: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    """The files a manifest lists under `contents`; empty for a bundle written before it listed them."""
    listed = manifest.get(CONTENTS)
    if not isinstance(listed, Mapping):
        return {}

    return {str(path): record for path, record in listed.items() if isinstance(record, Mapping)}


def missing(folder: Path, manifest: Mapping[str, object]) -> list[str]:
    """The files the manifest lists that are absent from `folder` or not of their recorded size."""
    found: list[str] = []

    for path, record in _listed(manifest).items():
        try:
            if (folder / path).stat().st_size != _bytes(record):
                found.append(path)
        except FileNotFoundError:
            found.append(path)

    return found


def unchanged(staging: Path, held: Mapping[str, object], dest: Path) -> bool:
    """Whether the staged manifest is the held one but for its time, and `dest` holds every file it lists."""
    staged = read_json(staging / MANIFEST)
    if not isinstance(staged, Mapping) or not _listed(held):
        return False

    def timeless(manifest: Mapping[str, object]) -> dict[str, object]:
        """The manifest without its export time."""
        return {name: value for name, value in manifest.items() if name != 'created_unix'}

    return timeless(staged) == timeless(held) and not missing(dest, held)


def _replace(source: Path, target: Path, tag: str) -> None:
    """Copies `source` beside `target`, then renames it over `target`, so a reader sees one file or the other."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f'{target.name}.partial-{tag}')
    shutil.copyfile(source, partial)
    os.replace(partial, target)


def sync(staging: Path, dest: Path, tag: str, held: Mapping[str, object]) -> tuple[int, int]:
    """Writes into `dest` only the files that differ from what `held` lists, the manifest last; returns files, bytes.

    Note:
        A file is replaced by a rename, so a reader never sees half of one. Until the manifest lands a reader may
        see new files beside the old manifest; `load` refuses that, as the sizes it lists no longer match. A file the
        old manifest lists and the new one does not is removed after the manifest.
    """
    staged = read_json(staging / MANIFEST)
    new = _listed(staged) if isinstance(staged, Mapping) else {}
    old = _listed(held)
    stale = set(missing(dest, held))
    changed = [path for path, record in new.items() if old.get(path) != record or path in stale]

    with ThreadPoolExecutor(max_workers=COPIERS) as pool:
        list(pool.map(lambda path: _replace(staging / path, dest / path, tag), changed))

    _replace(staging / MANIFEST, dest / MANIFEST, tag)

    for path in sorted(old.keys() - new.keys()):
        (dest / path).unlink(missing_ok=True)
        for parent in (dest / path).parents:
            if parent == dest or not parent.is_dir() or any(parent.iterdir()):
                break

            parent.rmdir()

    return len(changed), sum(_bytes(new[path]) for path in changed)


def _bytes(record: Mapping[str, object]) -> int:
    """A listed file's recorded size; 0 when it records none."""
    value = record.get('bytes')

    return value if isinstance(value, int) else 0


def publish(staging: Path, dest: Path, tag: str) -> None:
    """Copies the staged bundle beside `dest` in one pass, then swaps it in by renames; the old one goes last.

    Raises:
        Stop: Other exporters kept replacing `dest` for every try.
    """
    partial = dest.with_name(f'{dest.name}.partial-{tag}')
    shutil.rmtree(partial, ignore_errors=True)
    shutil.copytree(staging, partial)

    for attempt in range(PUBLISH_TRIES):
        with contextlib.suppress(FileNotFoundError):
            dest.rename(dest.with_name(f'{dest.name}.old-{tag}-{attempt}'))

        try:
            partial.rename(dest)
        except OSError:
            # Another exporter of the plan put its bundle in place between the two renames: set that one aside too.
            continue

        break
    else:
        session.stop(f'{dest.name} was replaced by other exporters {PUBLISH_TRIES} times: export again.')

    for old in dest.parent.glob(f'{dest.name}.old-{tag}-*'):
        shutil.rmtree(old, ignore_errors=True)
