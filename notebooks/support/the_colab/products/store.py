"""Published products in a builds folder: one folder per product, made complete under a temporary name and renamed once.

Note:
    A product folder holds the file and its SHA-256 sidecar; two writers of one key race only for the folder's name,
    so a file can never sit beside another writer's checksum. A product folder is trusted as code: whoever can write
    it chooses what the session runs, and the sidecar guards only against a truncated or corrupted copy.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import pathlib
import shutil
import time
import uuid
import zipfile
import zlib
from typing import Final

from the_colab import runtime, workspace

SIDECAR: Final = '.sha256'
"""The suffix of the file beside every product that holds its SHA-256."""

SHA256_HEX: Final = 64
"""Hex digits of a SHA-256."""

CHUNK: Final = 1 << 22
"""Bytes copied (and hashed) per read."""

# Far longer than any publish or archive save takes, so a sweep never removes another VM's write in progress.
STALE_SECONDS: Final = 24 * 3600
"""Age past which a temporary file or folder left in a builds folder is removed."""


class ProductError(Exception):
    """A product could not be published, found or verified; the message says which and why."""


def sidecar(path: pathlib.Path) -> pathlib.Path:
    """The checksum file beside a product."""
    return path.with_name(path.name + SIDECAR)


def _copy(source: pathlib.Path, destination: pathlib.Path) -> str:
    """Copy `source` to `destination`, hashing on the way; return the SHA-256 of what was written."""
    digest = hashlib.sha256()
    with source.open('rb') as reader, destination.open('wb') as writer:
        while block := reader.read(CHUNK):
            digest.update(block)
            writer.write(block)

        writer.flush()
        os.fsync(writer.fileno())

    # A file system mounted through FUSE (Drive) may refuse a mode change; the bytes are what matter.
    with contextlib.suppress(OSError):
        shutil.copymode(source, destination)

    return digest.hexdigest()


def publish(source: pathlib.Path, folder: pathlib.Path, *, name: str | None = None) -> pathlib.Path:
    """Copy a file into `folder` under a temporary name, then rename it; its sidecar is renamed last.

    Note:
        Only for a folder no other writer uses (a product or archive folder still under its temporary name). The byte
        count is printed before anything is written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / (name or source.name)
    print(f'writing {runtime.size(source.stat().st_size)} to {final}', flush=True)
    token = uuid.uuid4().hex[:12]
    temporary = folder / f'.{final.name}.{token}.tmp'
    checksum = folder / f'.{final.name}{SIDECAR}.{token}.tmp'
    try:
        hexdigest = _copy(source, temporary)
        checksum.write_text(f'{hexdigest}  {final.name}\n', encoding='utf-8')
        temporary.replace(final)
        checksum.replace(sidecar(final))
    finally:
        for leftover in (temporary, checksum):
            leftover.unlink(missing_ok=True)

    return final


def publish_product(source: pathlib.Path, key_folder: pathlib.Path, product: str) -> pathlib.Path:
    """Publish `source` as `product` ('wheel' or 'binary') of a key: a whole folder renamed once, the first writer wins.

    Raises:
        ProductError: When the folder cannot be written, or another writer's folder holds no product.
    """
    final = key_folder / product
    building = key_folder / f'.{product}.{uuid.uuid4().hex[:12]}.tmp'
    try:
        publish(source, building)
        try:
            building.rename(final)
        except OSError:
            published = find(key_folder, product)
            if published is None or whole(published):
                # Another writer published this key first: its complete folder is used, ours is dropped.
                print(f'{final} was published by another session; using it', flush=True)
            else:
                # A wheel packed while another build rewrote its library: kept aside, never used, replaced by ours.
                aside = key_folder / f'.{product}.broken-{uuid.uuid4().hex[:12]}'
                final.rename(aside)
                building.rename(final)
                print(f'{published} does not read as a wheel; set aside as {aside.name}, replaced', flush=True)
    except OSError as error:
        raise ProductError(f'could not publish {source.name} to {final}: {error}') from error
    finally:
        shutil.rmtree(building, ignore_errors=True)

    found = find(key_folder, product)
    if found is None:
        raise ProductError(f'{final} holds no complete {product}')

    return found


def whole(path: pathlib.Path) -> bool:
    """Whether a wheel's every member reads back with its CRC; a binary, or a file that is no archive, is not judged.

    Note:
        Its checksum guards only the copy. A wheel packed while another build in the same target rewrote the library
        has a checksum that matches and a member that does not read, and the installer refuses it.
    """
    if path.suffix != '.whl' or not zipfile.is_zipfile(path):
        return True

    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None
    except (OSError, zipfile.BadZipFile, zlib.error):
        return False


def recorded(path: pathlib.Path) -> str | None:
    """The SHA-256 a product's sidecar records, or `None` when there is no readable sidecar."""
    try:
        text = sidecar(path).read_text(encoding='utf-8').split()
    except OSError:
        return None

    return text[0] if text and len(text[0]) == SHA256_HEX else None


def find(key_folder: pathlib.Path, product: str) -> pathlib.Path | None:
    """The published file for `product` ('wheel' or 'binary') of a key, only when its sidecar exists."""
    folder = key_folder / product
    if not folder.is_dir():
        return None

    if product == 'wheel':
        wheels = sorted(path for path in folder.glob('*.whl') if not path.name.startswith('.'))
        candidates = [path for path in wheels if sidecar(path).is_file()]

        return candidates[-1] if candidates else None

    binary = folder / 'the'

    return binary if binary.is_file() and sidecar(binary).is_file() else None


def fetch(published: pathlib.Path, staging: pathlib.Path) -> tuple[pathlib.Path, str]:
    """A verified local copy of a published product in `staging` and its hash; a copy already there is reused.

    Raises:
        ProductError: When the sidecar is missing, the copy's SHA-256 differs from it, or it cannot be read.
    """
    expected = recorded(published)
    if expected is None:
        raise ProductError(f'{published} has no readable {SIDECAR} sidecar')

    try:
        staging.mkdir(parents=True, exist_ok=True)
        local = staging / published.name
        same = local.resolve() == published.resolve()
        # A copy an earlier session of this VM verified is not read from the builds folder (Drive) again.
        actual = workspace.sha256(local) if local.is_file() else ''
        if actual != expected and not same:
            temporary = staging / f'.{published.name}.{uuid.uuid4().hex[:12]}.tmp'
            try:
                actual = _copy(published, temporary)
                temporary.replace(local)
            finally:
                temporary.unlink(missing_ok=True)
    except OSError as error:
        raise ProductError(f'could not read {published}: {error}') from error

    if actual != expected:
        if not same:
            local.unlink(missing_ok=True)

        raise ProductError(f'{published} does not match its checksum (expected {expected[:12]}, got {actual[:12]})')

    if not whole(local):
        if not same:
            local.unlink(missing_ok=True)

        raise ProductError(f'{published} does not read as a wheel: a member is broken, so it is built again')

    return local, actual


def _bytes(path: pathlib.Path) -> int:
    """The bytes a file or folder holds."""
    if not path.is_dir():
        return path.stat().st_size

    return sum(item.stat().st_size for item in path.rglob('*') if item.is_file())


def sweep(folder: pathlib.Path, *, older_than: float = STALE_SECONDS) -> int:
    """Remove the temporary files and folders (`.*.tmp`) a lost writer left, two levels down; return bytes freed."""
    if not folder.is_dir():
        return 0

    cutoff = time.time() - older_than
    freed = 0
    for pattern in ('.*.tmp', '*/.*.tmp', '*/*/.*.tmp'):
        for leftover in folder.glob(pattern):
            try:
                if leftover.stat().st_mtime > cutoff:
                    continue

                size = _bytes(leftover)
                if leftover.is_dir():
                    shutil.rmtree(leftover)
                else:
                    leftover.unlink()
            except OSError:
                continue

            freed += size

    return freed
