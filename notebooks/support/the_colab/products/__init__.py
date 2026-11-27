"""Build products (the wheel, the `the` binary): keyed, looked up before building, published once, verified on use.

Note:
    Lookup order: the session's own builds folder (on Drive when it is attached) -> a build. The key covers every
    input a build can read (the tree id outside `notebooks/`) and every setting that changes the machine code
    (features, profile, cudarc's CUDA version, glibc, target triple, the pinned rustc, the pinned maturin). An own
    builds folder keeps the `KEEP_KEYS` keys used last.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Final, Protocol

from the_colab import runtime
from the_colab.products import build, store, warm
from the_colab.products.build import (
    MATURIN_VERSION,
    PROFILE_ENV,
    PROFILE_NAME,
    BuildError,
    CargoBuilder,
    Job,
    ensure_rust,
    restore_warm,
    save_warm,
)
from the_colab.products.store import ProductError

__all__ = [
    'PROFILE_ENV',
    'PROFILE_NAME',
    'BuildError',
    'Builder',
    'CargoBuilder',
    'Job',
    'Key',
    'ProductError',
    'Products',
    'Request',
    'build',
    'ensure',
    'ensure_rust',
    'family',
    'key',
    'prune_keys',
    'restore_warm',
    'save_warm',
    'store',
    'warm',
]

KEY_LENGTH: Final = 32
"""Hex digits of a key's id (the folder name under a builds folder)."""

KEEP_KEYS: Final = 3
"""Keys an own builds folder keeps: the ones used last."""

# A key used this recently may belong to a session still running (a Colab VM lives at most 12 hours), so it is kept
# even past `KEEP_KEYS`: removing it could take the binary or the package from under that session.
RECENT_SECONDS: Final = 12 * 3600
"""Age of a key's last use under which it is never removed."""

USED: Final = 'used'
"""The file in a key folder whose time says when a session last used the key."""


@dataclass(frozen=True, slots=True)
class Key:
    """Everything a product's bytes depend on."""

    tree: str
    features: tuple[str, ...]
    profile: str
    cuda: str
    glibc: str
    triple: str
    rustc: str
    maturin: str = MATURIN_VERSION

    @property
    def id(self) -> str:
        """The key as a folder name: a SHA-256 prefix over every field."""
        payload = json.dumps(asdict(self), sort_keys=True).encode()

        return hashlib.sha256(payload).hexdigest()[:KEY_LENGTH]


def key(
    tree: str, features: tuple[str, ...], facts: runtime.Facts, channel: str | None, *, cuda: runtime.Cuda | None
) -> Key:
    """The key of products built from `tree` with `features` on this runtime.

    Note:
        The CUDA version enters only a CUDA build, so a CPU or Metal product is not re-keyed by a toolkit it never read.
    """
    return Key(
        tree=tree,
        features=tuple(sorted(features)),
        profile=PROFILE_NAME,
        cuda=cuda.code if cuda is not None and 'cuda' in features else 'none',
        glibc=facts.glibc or 'none',
        triple=facts.triple,
        rustc=channel or 'unpinned',
    )


def family(name: str, product_key: Key, root: pathlib.Path) -> str:
    """A warm-archive family: one target folder per product family, absolute workspace path and build settings."""
    settings = {**asdict(product_key), 'tree': None, 'family': name, 'root': str(root)}
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]

    return f'{name}-{digest}'


@dataclass(frozen=True, slots=True)
class Request:
    """What a session asks of the products."""

    root: pathlib.Path
    key: Key
    names: frozenset[str]
    python: pathlib.Path
    own: pathlib.Path
    staging: pathlib.Path
    target: pathlib.Path
    cuda: runtime.Cuda | None
    install_rust: bool
    warm: bool
    manifest: Mapping[str, str] = field(default_factory=dict)
    registry: pathlib.Path | None = None


@dataclass(frozen=True, slots=True)
class Products:
    """Where each product is on local disk, its SHA-256, and where it came from ('own' or 'built')."""

    paths: dict[str, pathlib.Path]
    digests: dict[str, str]
    sources: dict[str, str]

    @property
    def wheel(self) -> pathlib.Path | None:
        """The wheel, when asked for."""
        return self.paths.get('wheel')

    @property
    def binary(self) -> pathlib.Path | None:
        """The `the` binary, when asked for."""
        return self.paths.get('binary')


class Builder(Protocol):
    """Builds products; `CargoBuilder` is the real one."""

    def build(self, job: Job, names: frozenset[str], done: Callable[[str, pathlib.Path], None]) -> None:
        """Build the products in `names`, calling `done(name, path)` as soon as each one exists."""
        ...


def _look(request: Request) -> tuple[dict[str, pathlib.Path], dict[str, str], dict[str, str]]:
    """Every product found and verified in the own folder."""
    paths: dict[str, pathlib.Path] = {}
    digests: dict[str, str] = {}
    sources: dict[str, str] = {}
    for name in sorted(request.names):
        published = store.find(request.own / request.key.id, name)
        if published is None:
            continue

        try:
            paths[name], digests[name] = store.fetch(published, request.staging)
        except ProductError as error:
            print(f'not using {published}: {error}', flush=True)
            continue

        sources[name] = 'own'

    return paths, digests, sources


def ensure(request: Request, builder: Builder | None = None) -> Products:
    """Find each asked product (the own folder) or build it, publishing what is built at once.

    Raises:
        BuildError: When a build step fails.
        ProductError: When the own folder cannot be written.
    """
    own = request.own / request.key.id
    paths, digests, sources = _look(request)
    missing = frozenset(request.names - paths.keys())
    if missing:
        # Each build writes into a folder of its own: two sessions building one key share the staging folder, and
        # maturin rewriting a wheel there while the other copies it would publish a corrupt archive.
        out = request.staging / f'.out.{uuid.uuid4().hex[:12]}'
        job = Job(
            root=request.root,
            features=request.key.features,
            python=request.python,
            target=request.target,
            out=out,
            cuda=request.cuda,
            install_rust=request.install_rust,
            family=request.own / 'warm' / family('the', request.key, request.root) if request.warm else None,
            manifest=request.manifest,
            registry=request.registry,
        )
        try:
            own.mkdir(parents=True, exist_ok=True)
            (own / 'key.json').write_text(json.dumps(asdict(request.key), indent=1, sort_keys=True), encoding='utf-8')
        except OSError as error:
            raise ProductError(f'could not write {own}: {error}') from error

        # Each product is published the moment it exists (a VM lost mid-build keeps the finished one), then read back
        # through the same check any later session makes.
        def publish(name: str, path: pathlib.Path) -> None:
            # Renamed whole into staging, so a reader there sees one complete build or the other, never a mix.
            staged = path.replace(request.staging / path.name)
            published = store.publish_product(staged, own, name)
            paths[name], digests[name] = store.fetch(published, request.staging)
            sources[name] = 'built'

        try:
            (builder or CargoBuilder()).build(job, missing, publish)
        finally:
            shutil.rmtree(out, ignore_errors=True)

        if missing - paths.keys():
            raise BuildError(f'the build finished without {", ".join(sorted(missing - paths.keys()))}')

    if 'binary' in paths:
        paths['binary'].chmod(0o755)

    if sources:
        _mark_used(own)

    return Products(paths, digests, sources)


def _mark_used(own: pathlib.Path) -> None:
    """Record that a session uses this key now (a failure only weakens retention)."""
    try:
        (own / USED).write_text(f'{time.time():.0f}\n', encoding='utf-8')
    except OSError:
        return


def _last_used(folder: pathlib.Path) -> float:
    """When a key folder was last used: its `used` file, else the folder itself."""
    for path in (folder / USED, folder):
        try:
            return path.stat().st_mtime
        except OSError:
            continue

    return 0.0


def prune_keys(own: pathlib.Path, current: str, *, keep: int = KEEP_KEYS) -> int:
    """Remove key folders past the `keep` used last, never `current` or one used within `RECENT_SECONDS`; bytes freed.

    Note:
        Only folders named like a key are considered; `warm/` and anything else under `own` is left alone.
    """
    if not own.is_dir():
        return 0

    keys = [
        folder
        for folder in own.iterdir()
        if folder.is_dir() and len(folder.name) == KEY_LENGTH and all(c in '0123456789abcdef' for c in folder.name)
    ]
    keys.sort(key=_last_used, reverse=True)
    cutoff = time.time() - RECENT_SECONDS
    freed = 0
    for folder in keys[keep:]:
        if folder.name == current or _last_used(folder) > cutoff:
            continue

        size = sum(item.stat().st_size for item in folder.rglob('*') if item.is_file() and not item.is_symlink())
        shutil.rmtree(folder, ignore_errors=True)
        freed += size

    return freed
