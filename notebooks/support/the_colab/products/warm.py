"""Warm archives of a cargo target folder, restored so cargo rebuilds exactly the crates whose sources changed.

Note:
    Each archive carries the workspace manifest it was built from. On restore every file whose content still matches is
    set to a fixed old time and every other file to now, so a changed file is always newer than the archived build
    (rebuilt) and an unchanged one always older (reused); a stale crate cannot be served.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import tarfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import IO, Final

from the_colab import runtime, workspace
from the_colab.products import store

OLD_TIME: Final = 1_577_836_800
"""The time unchanged sources are set to (2020-01-01 UTC): older than any archived build."""

KEEP: Final = 2
"""Archives kept per family; older ones are removed after a new one is published."""

SCHEMA: Final = 'the.notebooks.warm/1'
"""The schema of an archive's `manifest.json`."""

ARCHIVE_TIMEOUT_SECONDS: Final = 3600
"""Longest packing or unpacking one archive may take."""

READING: Final = '.reading-'
"""The prefix of the marker a restore leaves in the archive folder it reads, so a prune elsewhere skips it."""

CHANGED: Final = '.warm-changed.json'
"""Beside the target folders: every source any restore on this machine found changed, kept at its new time."""

type Skip = Callable[[tarfile.TarInfo], bool]
"""Whether a member (its name a posix path relative to the target, './' first) stays out of an archive."""


class WarmError(Exception):
    """An archive could not be written or restored; the message says why."""


@dataclass(frozen=True, slots=True)
class Codec:
    """How an archive is compressed: an external program when one is installed, else Python's gzip."""

    suffix: str
    pack: tuple[str, ...]


def codec() -> Codec:
    """The fastest compressor here: zstd, then pigz (on the Colab image), then gzip."""
    if shutil.which('zstd'):
        return Codec('tar.zst', ('zstd', '-q', '-T0', '-3', '-c'))

    if shutil.which('pigz'):
        return Codec('tar.gz', ('pigz', '-c', '-3'))

    return Codec('tar.gz', ())


def _decoder(suffix: str) -> tuple[str, ...]:
    """The command that decompresses an archive with this suffix to stdout, or `()` for Python's own gzip."""
    if suffix == 'tar.zst':
        if not shutil.which('zstd'):
            raise WarmError('this archive is zstd-compressed and no zstd program is installed')

        return ('zstd', '-q', '-d', '-c')

    return ('pigz', '-d', '-c') if shutil.which('pigz') else ()


@dataclass(frozen=True, slots=True)
class Restored:
    """What a restore did to the workspace's file times."""

    archive: pathlib.Path
    unchanged: int
    changed: int


# Cargo hard-links each final artifact into `release/`, and tar writes the second name of a file as a link to the
# first. A link whose file was left out cannot be extracted, which fails the whole restore, so it goes too.
def _filter(skip: Skip | None) -> Callable[[tarfile.TarInfo], tarfile.TarInfo | None]:
    """A `tarfile.add` filter that leaves out the members `skip` names, and every hard link to one of them."""
    skipped: set[str] = set()

    def keep(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if skip is None:
            return member

        if skip(member) or (member.islnk() and member.linkname in skipped):
            skipped.add(member.name)

            return None

        return member

    return keep


def _pack(target: pathlib.Path, destination: pathlib.Path, chosen: Codec, skip: Skip | None = None) -> None:
    """Write `target`'s contents, less what `skip` names, as a compressed tar at `destination`."""
    if not chosen.pack:
        with tarfile.open(destination, 'w:gz', compresslevel=3) as archive:
            archive.add(target, arcname='.', filter=_filter(skip))

        return

    with destination.open('wb') as sink:
        process = subprocess.Popen(chosen.pack, stdin=subprocess.PIPE, stdout=sink)
        stdin: IO[bytes] = process.stdin  # type: ignore[assignment]
        try:
            with tarfile.open(fileobj=stdin, mode='w|') as archive:
                archive.add(target, arcname='.', filter=_filter(skip))
        finally:
            stdin.close()
            code = process.wait(timeout=ARCHIVE_TIMEOUT_SECONDS)

    if code != 0:
        raise WarmError(f'{chosen.pack[0]} exited with {code} while packing {target}')


def _unpack(source: pathlib.Path, target: pathlib.Path, suffix: str) -> None:
    """Extract an archive into `target`, keeping every file's archived time."""
    decoder = _decoder(suffix)
    if not decoder:
        with tarfile.open(source, 'r:gz') as archive:
            archive.extractall(target, filter='data')

        return

    with source.open('rb') as feed:
        process = subprocess.Popen(decoder, stdin=feed, stdout=subprocess.PIPE)
        stdout: IO[bytes] = process.stdout  # type: ignore[assignment]
        try:
            with tarfile.open(fileobj=stdout, mode='r|') as archive:
                archive.extractall(target, filter='data')
        finally:
            stdout.close()
            code = process.wait(timeout=ARCHIVE_TIMEOUT_SECONDS)

    if code != 0:
        raise WarmError(f'{decoder[0]} exited with {code} while unpacking {source}')


def newest(family: pathlib.Path) -> pathlib.Path | None:
    """The newest complete archive folder of a family, or `None`."""
    if not family.is_dir():
        return None

    complete = [
        folder
        for folder in family.iterdir()
        if folder.is_dir() and not folder.name.startswith('.') and (folder / 'manifest.json').is_file()
    ]

    return max(complete, key=lambda folder: folder.name) if complete else None


def _size(target: pathlib.Path) -> int:
    """The bytes the files under `target` hold."""
    return sum(entry.stat().st_size for entry in target.rglob('*') if entry.is_file() and not entry.is_symlink())


def save(  # noqa: PLR0913 - the archive's inputs, then keyword-only settings
    target: pathlib.Path,
    family: pathlib.Path,
    manifest: dict[str, str],
    *,
    scratch: pathlib.Path,
    keep: int = KEEP,
    skip: Skip | None = None,
) -> pathlib.Path:
    """Archive a target folder into a new folder of `family` with its manifest; keep the newest `keep` archives.

    Note:
        The target's size is printed before packing; the archive is packed on local disk, then published (bytes
        printed first) under a temporary folder name that is renamed when complete, so a reader never meets half one.
    """
    chosen = codec()
    scratch.mkdir(parents=True, exist_ok=True)
    print(f'packing a warm archive of {target} ({runtime.size(_size(target))} before compression)', flush=True)
    packed = scratch / f'target.{uuid.uuid4().hex[:12]}.{chosen.suffix}'
    try:
        _pack(target, packed, chosen, skip)
        # Nanoseconds in the name, so archives made within one second still sort by age.
        made = time.time_ns()
        stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime(made // 10**9)) + f'.{made % 10**9:09d}'
        building = family / f'.{stamp}.tmp'
        building.mkdir(parents=True, exist_ok=True)
        store.publish(packed, building, name=f'target.{chosen.suffix}')
        meta = {'schema': SCHEMA, 'created_unix': time.time(), 'codec': chosen.suffix, 'files': manifest}
        (building / 'manifest.json').write_text(json.dumps(meta, sort_keys=True), encoding='utf-8')
        building.rename(family / stamp)
    finally:
        packed.unlink(missing_ok=True)

    prune(family, keep=keep)

    return family / stamp


def _in_use(folder: pathlib.Path) -> bool:
    """Whether a restore started reading this archive folder recently enough that it may still be reading it."""
    cutoff = time.time() - 2 * ARCHIVE_TIMEOUT_SECONDS
    try:
        return any(marker.stat().st_mtime > cutoff for marker in folder.glob(f'{READING}*'))
    except OSError:
        return True


def prune(family: pathlib.Path, *, keep: int = KEEP) -> list[pathlib.Path]:
    """Remove all but the newest `keep` archive folders of a family, never one being read; return what was removed."""
    complete = sorted(
        (folder for folder in family.iterdir() if folder.is_dir() and not folder.name.startswith('.')),
        key=lambda folder: folder.name,
    )
    removed = [folder for folder in complete[: max(len(complete) - keep, 0)] if not _in_use(folder)]
    for folder in removed:
        shutil.rmtree(folder, ignore_errors=True)

    return removed


def restore(
    archive: pathlib.Path,
    target: pathlib.Path,
    root: pathlib.Path,
    manifest: dict[str, str],
    *,
    scratch: pathlib.Path,
) -> Restored:
    """Unpack an archive folder into an empty `target` and set the workspace's file times from the two manifests.

    Note:
        The archive is unpacked into a sibling `<target>.partial-<id>` that is renamed to `target` only when complete;
        any failure or interrupt removes it, so a later setup never builds on half a target.

    Raises:
        WarmError: When `target` is not empty, or the archive is incomplete or fails its checksum.
    """
    if target.exists() and any(target.iterdir()):
        raise WarmError(f'{target} is not empty; a warm archive is restored only into an empty target folder')

    for leftover in target.parent.glob(f'{target.name}.partial-*'):
        shutil.rmtree(leftover, ignore_errors=True)

    token = uuid.uuid4().hex[:12]
    marker = archive / f'{READING}{token}'
    partial = target.with_name(f'{target.name}.partial-{token}')
    local: pathlib.Path | None = None
    try:
        marker.touch()
        meta = json.loads((archive / 'manifest.json').read_text(encoding='utf-8'))
        suffix = str(meta.get('codec', 'tar.gz'))
        published = archive / f'target.{suffix}'
        if not published.is_file():
            raise WarmError(f'{archive} has no target.{suffix}')

        try:
            local, _ = store.fetch(published, scratch)
        except store.ProductError as error:
            raise WarmError(str(error)) from error

        print(f'restoring {runtime.size(local.stat().st_size)} warm archive {archive.name}', flush=True)
        partial.mkdir(parents=True)
        _unpack(local, partial, suffix)
        done = _set_times(archive, root, manifest, meta.get('files', {}), target.parent / CHANGED)
        if target.exists():
            target.rmdir()

        partial.rename(target)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    finally:
        marker.unlink(missing_ok=True)
        if local is not None and local.parent == scratch:
            local.unlink(missing_ok=True)

    return done


# Two targets share the workspace's sources. A file one restore marked changed (newer than that target's outputs)
# must never be set back to the old time by a later restore of the other target, or the first would serve a stale
# crate; so the files every restore found changed are recorded and stay at their new time.
def _set_times(
    archive: pathlib.Path, root: pathlib.Path, manifest: dict[str, str], archived: dict[str, str], ledger: pathlib.Path
) -> Restored:
    """Set every unchanged source to `OLD_TIME` and every changed one (here or in an earlier restore) to now."""
    try:
        recorded = set(json.loads(ledger.read_text(encoding='utf-8')))
    except (OSError, ValueError, TypeError):
        recorded = set()

    changed_names = {name for name, digest in manifest.items() if archived.get(name) != digest} | (
        recorded & manifest.keys()
    )
    workspace.write_atomic(ledger, json.dumps(sorted(changed_names | recorded)))
    now = time.time()
    for name in manifest:
        stamp = now if name in changed_names else OLD_TIME
        os.utime(root / name, (stamp, stamp))

    return Restored(archive, len(manifest) - len(changed_names), len(changed_names))
