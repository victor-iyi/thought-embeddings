"""The repository workspace and the session's working workspace: where they are, and what their tree hashes to."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import tomllib
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Final, Literal

MARKER: Final = pathlib.PurePosixPath('experiments/catalog.toml')
"""The file that marks a workspace root (with `SUPPORT`)."""

SUPPORT: Final = pathlib.PurePosixPath('notebooks/support')
"""The folder the notebooks' support packages live in."""

MANIFEST_NAME: Final = 'MANIFEST.json'
"""The file at the root of a source bundle that maps every path to its SHA-256."""

EXCLUDED_ROOTS: Final = ('res/', '.git/')
"""Paths a manifest never holds: the workspace's scratch and the repository's own history."""

# Everything a build can read is keyed: the crates, the bindings, the documents and the registry they compile in, the
# locks a build script reads. The wheel and the binary read nothing under `notebooks/`.
KEYED_OUTSIDE: Final = 'notebooks/'
"""Everything outside this folder is what a product key covers."""

GIT: Final = ('git', '--no-optional-locks')
"""Every git query: a read never refreshes or locks the repository's index."""

HASH_WORKERS: Final = 8
"""Files hashed at once."""

GIT_TIMEOUT_SECONDS: Final = 60
"""Longest a `git` query may take."""

SCRATCH: Final = pathlib.PurePosixPath('res/notebooks')
"""The notebooks' scratch folder under a workspace root."""

type Kind = Literal['clone', 'demo', 'overlay', 'fixture']
"""What a working workspace is: the repository itself, or a generated one under the scratch folder."""


class WorkspaceError(Exception):
    """A workspace could not be found or read; the message says what to do."""


@dataclass(frozen=True, slots=True)
class Working:
    """The session's working workspace: every process stands in it.

    Note:
        For a generated workspace `path` is where it is expected; the child that creates it reports the real path.
    """

    kind: Kind
    name: str
    path: pathlib.Path

    @property
    def spec(self) -> str:
        """The value `the_notebook.workspaces.ensure` takes: 'demo', 'overlay:<name>' or 'fixture:<name>'."""
        return self.kind if self.kind in ('clone', 'demo') else f'{self.kind}:{self.name}'

    @property
    def fixture(self) -> bool:
        """Whether outputs made here carry the fixture mark (a demo or fixture workspace)."""
        return self.kind in ('demo', 'fixture')

    @property
    def generated(self) -> bool:
        """Whether a child creates this workspace (anything but the clone)."""
        return self.kind != 'clone'


def is_root(folder: pathlib.Path) -> bool:
    """Whether `folder` holds both the catalogue marker and the notebooks' support folder."""
    return (folder / MARKER).is_file() and (folder / SUPPORT).is_dir()


def find_root(start: pathlib.Path | None = None) -> pathlib.Path | None:
    """The repository workspace: `THE_NB_ROOT` when it is one, else the nearest root at or above `start` (the cwd)."""
    recorded = os.environ.get('THE_NB_ROOT', '')
    if recorded and is_root(pathlib.Path(recorded)):
        return pathlib.Path(recorded).resolve()

    here = (start or pathlib.Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if is_root(folder):
            return folder

    return None


def working(root: pathlib.Path, spec: str) -> Working:
    """Parse a `setup(workspace=...)` value into the working workspace it names.

    Raises:
        WorkspaceError: When `spec` is not 'clone', 'demo', 'overlay:<name>' or 'fixture:<name>'.
    """
    kind, _, name = spec.partition(':')
    scratch = root / SCRATCH
    if spec in ('clone', 'demo'):
        path = root if spec == 'clone' else scratch / 'demo'

        return Working(spec, spec, path)  # type: ignore[arg-type]

    if kind in ('overlay', 'fixture') and name and '/' not in name and name not in ('.', '..'):
        folder = 'overlays' if kind == 'overlay' else 'fixtures'

        return Working(kind, name, scratch / folder / name)  # type: ignore[arg-type]

    raise WorkspaceError(f"workspace={spec!r} is not one of 'clone', 'demo', 'overlay:<name>', 'fixture:<name>'")


def _listed(root: pathlib.Path) -> list[str]:
    """Every file the manifest covers, as posix paths: git's view when there is one, else the bundle's manifest."""
    if (root / '.git').exists():
        done = subprocess.run(
            [*GIT, 'ls-files', '-co', '--exclude-standard', '-z'],
            capture_output=True,
            check=False,
            cwd=root,
            timeout=GIT_TIMEOUT_SECONDS,
        )
        if done.returncode != 0:
            raise WorkspaceError(f'git ls-files failed in {root}: {done.stderr.decode(errors="replace").strip()}')

        names: Iterable[str] = done.stdout.decode().split('\0')
    elif (root / MANIFEST_NAME).is_file():
        names = json.loads((root / MANIFEST_NAME).read_text(encoding='utf-8'))
    else:
        raise WorkspaceError(f'{root} has neither a .git folder nor a {MANIFEST_NAME}; its tree cannot be listed')

    return sorted(
        name
        for name in set(names)
        if name and name != MANIFEST_NAME and not name.startswith(EXCLUDED_ROOTS) and _regular(root / name)
    )


def _regular(path: pathlib.Path) -> bool:
    """Whether `path` is a regular file (a symlink or a deleted tracked file is not)."""
    return path.is_file() and not path.is_symlink()


def sha256(path: pathlib.Path) -> str:
    """The SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(1 << 22):
            digest.update(block)

    return digest.hexdigest()


def write_atomic(path: pathlib.Path, text: str) -> None:
    """Write a text file through a temporary sibling and a rename, so a reader never meets half a file."""
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def digests(root: pathlib.Path, names: Iterable[str]) -> dict[str, str]:
    """Posix path -> SHA-256 for `names` under `root`, hashed in parallel."""
    ordered = sorted(names)
    with ThreadPoolExecutor(max_workers=HASH_WORKERS) as pool:
        hashed = list(pool.map(lambda name: sha256(root / name), ordered))

    return dict(zip(ordered, hashed, strict=True))


# The content as it is now, never git's blob ids: a dirty tree, a source bundle and a clean clone of the same files all
# hash alike, and a modified or untracked file is covered.
def manifest(root: pathlib.Path) -> dict[str, str]:
    """Posix relative path -> SHA-256 of every non-ignored file (tracked or not) of the workspace at `root`.

    Raises:
        WorkspaceError: When the tree cannot be listed (no `.git` and no source-bundle manifest).
    """
    return digests(root, _listed(root))


def keyed(name: str) -> bool:
    """Whether a posix relative path is covered by the products' key."""
    return not name.startswith(KEYED_OUTSIDE)


def tree_id(manifest: dict[str, str]) -> str:
    """The SHA-256 hex over (path, content hash) of every keyed file in `manifest`, in path order."""
    digest = hashlib.sha256()
    for name in sorted(manifest):
        if keyed(name):
            digest.update(f'{name}\0{manifest[name]}\n'.encode())

    return digest.hexdigest()


def commit(root: pathlib.Path) -> str | None:
    """The checked-out commit, with '+dirty' when the tree differs from it; `None` without git."""
    if not (root / '.git').exists():
        return None

    try:
        head = subprocess.run(
            [*GIT, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False, cwd=root, timeout=30
        )
        status = subprocess.run(
            [*GIT, 'status', '--porcelain', '--untracked-files=no'],
            capture_output=True,
            text=True,
            check=False,
            cwd=root,
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    if head.returncode != 0:
        return None

    return head.stdout.strip() + ('+dirty' if status.stdout.strip() else '')


def closure(root: pathlib.Path) -> str | None:
    """The `the` facade's closure hash from `closures.lock`, or `None` when the file or entry is missing."""
    try:
        locked = tomllib.loads((root / 'closures.lock').read_text(encoding='utf-8'))
    except (OSError, tomllib.TOMLDecodeError):
        return None

    entry = locked.get('closure', {}).get('the', {})

    return entry.get('hash') if isinstance(entry, dict) else None


def toolchain(root: pathlib.Path) -> str | None:
    """The Rust channel `rust-toolchain.toml` pins, or `None` without one."""
    try:
        pinned = tomllib.loads((root / 'rust-toolchain.toml').read_text(encoding='utf-8'))
    except (OSError, tomllib.TOMLDecodeError):
        return None

    channel = pinned.get('toolchain', {}).get('channel')

    return channel if isinstance(channel, str) else None


def scratch(root: pathlib.Path, *parts: str) -> pathlib.Path:
    """A folder under the workspace's notebooks scratch (`res/notebooks/...`), created when missing."""
    folder = root.joinpath(SCRATCH, *parts)
    folder.mkdir(parents=True, exist_ok=True)

    return folder
