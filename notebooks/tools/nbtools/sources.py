"""The workspace's source: the helper crate's lock derived from the root lock, and the source bundle for Colab."""

import gzip
import io
import json
import os
import pathlib
import shutil
import subprocess
import tarfile
from dataclasses import dataclass
from types import ModuleType
from typing import Final

from .locks import HELPER_DIR, ROOT_LOCK, comparer
from .support import SupportUnavailable, import_support, support

CARGO_TIMEOUT_SECONDS: Final = 900
"""Longest `cargo metadata` may take when it has to fetch the extra packages."""


class SourceError(Exception):
    """A source command could not finish; the message says what to do."""


@dataclass(frozen=True, slots=True)
class BundleResult:
    """What `bundle_source` wrote."""

    path: pathlib.Path
    files: int
    bytes: int
    archive_bytes: int
    tree_id: str


def derive_lock(root: pathlib.Path, *, fresh: bool = False) -> list[str]:
    """Resolve the helper crate's lock beside it and replace the lock only when cargo succeeded and both checks pass.

    Note:
        The resolution starts from the helper's own lock while that passes, so the packages only the helper has
        (polars, plotly) keep their versions; otherwise, or with `fresh`, it starts from the root lock.
    """
    helper = root / HELPER_DIR
    manifest = helper / 'Cargo.toml'
    top = root / ROOT_LOCK
    current = helper / 'Cargo.lock'
    if not manifest.is_file():
        raise SourceError(f'{manifest.relative_to(root).as_posix()} does not exist; there is no helper crate to lock')

    if not top.is_file():
        raise SourceError('the workspace has no root Cargo.lock to derive from')

    if shutil.which('cargo') is None:
        raise SourceError('cargo is not on the path')

    compare = comparer(root)
    keep = not fresh and current.is_file() and not compare(current).mismatches

    # A sibling at the same depth, so the manifest's relative paths still reach the workspace's crates.
    scratch = helper.with_name(f'.{helper.name}.lock')
    shutil.rmtree(scratch, ignore_errors=True)
    try:
        shutil.copytree(helper, scratch, ignore=shutil.ignore_patterns('target', 'Cargo.lock'))
        shutil.copyfile(current if keep else top, scratch / 'Cargo.lock')
        _settle(scratch / 'Cargo.toml', root)
        found = compare(scratch / 'Cargo.lock')
        if found.mismatches:
            listed = '\n'.join(f'mismatch: {line}' for line in found.mismatches)
            raise SourceError(
                f'{len(found.mismatches)} mismatch(es) with the root lock; the helper lock is unchanged:\n{listed}'
            )

        os.replace(scratch / 'Cargo.lock', current)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    seed = 'its own lock' if keep else 'the root lock'

    return [
        f'wrote {current.relative_to(root).as_posix()}, resolved from {seed}',
        'mismatch check: 0 found',
        *(f'note: {line}' for line in found.notes),
    ]


def _settle(manifest: pathlib.Path, root: pathlib.Path) -> None:
    """Let `cargo metadata` resolve `manifest`, writing only what its lock lacks.

    Raises:
        SourceError: Cargo could not resolve the manifest.
    """
    done = subprocess.run(
        ['cargo', 'metadata', '--manifest-path', str(manifest), '--format-version', '1'],
        capture_output=True,
        text=True,
        timeout=CARGO_TIMEOUT_SECONDS,
        check=False,
        cwd=root,
    )
    if done.returncode != 0:
        tail = '\n'.join(done.stderr.strip().splitlines()[-5:])
        raise SourceError(f'cargo metadata failed; the helper lock is unchanged:\n{tail}')


def _host_workspace(root: pathlib.Path) -> ModuleType:
    """The host package's `workspace` module: the one definition of what a bundle holds and how it is keyed.

    Raises:
        SourceError: The host package cannot be imported from this workspace.
    """
    with support(root):
        try:
            return import_support('the_colab.workspace')
        except SupportUnavailable as error:
            raise SourceError(f'the host package cannot list the workspace: {error}') from error


def bundle_source(root: pathlib.Path, output: pathlib.Path) -> BundleResult:
    """Write the source bundle: every non-ignored file plus `MANIFEST.json`, with no `.git` and no `res/`.

    Raises:
        SourceError: The workspace cannot be listed (no git and no bundle manifest, or no host package).
    """
    output = output.resolve()
    host = _host_workspace(root)
    # Only the bundle itself is left out, when it is written inside the workspace.
    try:
        manifest = {name: digest for name, digest in host.manifest(root).items() if (root / name).resolve() != output}
        tree = host.tree_id(manifest)
        name = host.MANIFEST_NAME
    except Exception as error:  # noqa: BLE001 - the host module's own error type is not importable here
        raise SourceError(f'the workspace could not be listed: {error}') from error

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f'.{output.name}.tmp')
    total = _write_archive(root, manifest, name, temporary)
    temporary.replace(output)

    return BundleResult(output, len(manifest), total, output.stat().st_size, tree)


def _write_archive(root: pathlib.Path, manifest: dict[str, str], name: str, destination: pathlib.Path) -> int:
    """Write the gzip tar of `manifest`'s files and the manifest itself; return the uncompressed bytes of the files."""
    payload = json.dumps(manifest, indent=1, sort_keys=True).encode() + b'\n'
    total = 0
    with destination.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as packed:
        with tarfile.open(fileobj=packed, mode='w') as archive:
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode = len(payload), 0o644
            archive.addfile(entry, io.BytesIO(payload))

            for member in sorted(manifest):
                path = root / member
                info = tarfile.TarInfo(member)
                info.size = path.stat().st_size
                info.mode = 0o755 if os.access(path, os.X_OK) else 0o644
                with path.open('rb') as handle:
                    archive.addfile(info, handle)

                total += info.size

    return total
