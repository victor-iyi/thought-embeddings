"""The helper lock's checks against the root lock: the semver-line rule and the closure check over the facade's."""

import pathlib
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

HELPER_DIR: Final = pathlib.PurePosixPath('notebooks/rust/the-notebook')
"""The helper crate, relative to the workspace root."""

HELPER_LOCK: Final = HELPER_DIR / 'Cargo.lock'
"""The helper crate's lock, relative to the workspace root."""

ROOT_LOCK: Final = 'Cargo.lock'
"""The workspace's own lock, at its root; the closure record sits beside it."""

CLOSURES: Final[str] = 'closures.lock'
"""The file beside the root lock that lists the facade's closure (written by the repository's own tooling)."""

FACADE: Final[str] = 'the'
"""The closure that store keys embed: the facade crate's."""

CRATES_IO: Final[str] = 'registry+https://github.com/rust-lang/crates.io-index'
"""The source most packages come from, left out when a package is named."""


class LockCheckUnavailable(Exception):  # noqa: N818 - a status to report, not a failure to raise upward
    """The lock checks cannot run; the message says why."""


type Package = tuple[str, str]
"""A locked package: (name, version)."""


@dataclass(frozen=True, order=True, slots=True)
class Id:
    """The package an edge lands on: name, version and source (`None` for a path package)."""

    name: str
    version: str
    source: str | None

    def __str__(self) -> str:
        """`name version`, with the source when it is not crates.io."""
        where = f' from {self.source}' if self.source not in (None, CRATES_IO) else ''

        return f'{self.name} {self.version}{where}'


@dataclass(frozen=True, slots=True)
class Locked:
    """One `[[package]]` table: where it comes from, its checksum and the packages its edges land on."""

    source: str | None
    checksum: str | None
    edges: frozenset[Id]


@dataclass(frozen=True, slots=True)
class Comparison:
    """What another lock does to the root lock: lines that refuse the build, and notes printed once."""

    mismatches: tuple[str, ...]
    notes: tuple[str, ...]


def packages(lock: pathlib.Path) -> dict[Package, Locked]:
    """Every package of `lock`, each dependency edge resolved to the package it lands on in that lock."""
    with lock.open('rb') as file:
        tables = tomllib.load(file).get('package', [])

    by_name: dict[str, list[Id]] = {}
    for table in tables:
        by_name.setdefault(table['name'], []).append(Id(table['name'], table['version'], table.get('source')))

    found: dict[Package, Locked] = {}
    for table in tables:
        edges = frozenset(_edge(text, by_name) for text in table.get('dependencies', []))
        found[table['name'], table['version']] = Locked(table.get('source'), table.get('checksum'), edges)

    return found


# Cargo writes an edge as `name` when the lock holds one version of it, `name version` when it holds several, and
# `name version (source)` when one version comes from several sources.
def _edge(text: str, by_name: dict[str, list[Id]]) -> Id:
    name, _, rest = text.partition(' ')
    version, _, source = rest.partition(' ')
    held = [each for each in by_name.get(name, []) if version in ('', each.version)]
    if source:
        held = [each for each in held if each.source == source.strip('()')]

    return held[0] if len(held) == 1 else Id(name, version or '?', source.strip('()') or None)


# Cargo treats `1.x` versions as one line, and `0.y.x` versions as one line per `y`: a dependency can move within a
# line but never across one, so two versions in different lines are separate packages to the resolver.
def line_of(version: str) -> str:
    """The semver line of `version`: its major, or `0.minor` below 1.0 (`0.0.patch` below 0.1)."""
    major, minor, patch, *_ = [*version.split('+', 1)[0].split('-', 1)[0].split('.'), '', '', '']
    if major == '0' and minor == '0':
        return f'0.0.{patch}'

    if major == '0':
        return f'0.{minor}'

    return major


def closure(root_lock: pathlib.Path) -> list[str] | None:
    """The facade's closure as `closures.lock` beside `root_lock` lists it; `None` when the file or list is missing."""
    path = root_lock.parent / CLOSURES
    try:
        with path.open('rb') as file:
            listed = tomllib.load(file).get('closure', {}).get(FACADE, {}).get('list')
    except OSError, tomllib.TOMLDecodeError:
        return None

    return [str(item) for item in listed] if isinstance(listed, list) else None


# The list writes a registry package as `name version` and a workspace crate as its bare name.
def _member(item: str, versions_of: dict[str, list[str]]) -> Package:
    name, _, version = item.partition(' ')
    if version:
        return name, version

    found = versions_of.get(name, [])

    return name, found[0] if len(found) == 1 else '?'


def compare(root_lock: pathlib.Path, other_lock: pathlib.Path) -> Comparison:
    """Both checks: the semver-line rule over every shared package, and the closure check over the facade's closure."""
    root, other = packages(root_lock), packages(other_lock)
    found = _drift(root, other)
    members = closure(root_lock)
    if members is None:
        found.append(f'{CLOSURES}: no [closure.{FACADE}] list beside {root_lock.name}, so the closure check cannot run')
        return Comparison(tuple(found), ())

    versions_of: dict[str, list[str]] = {}
    for name, version in root:
        versions_of.setdefault(name, []).append(version)

    notes: list[str] = []
    for member in (_member(item, versions_of) for item in members):
        lines, note = _closure_member(member, root, other)
        found += lines
        if note:
            notes.append(note)

    return Comparison(tuple(found), tuple(notes))


# A version another lock adds on a line the root lock already holds is a move of that package. A package only the
# other lock has (polars, plotly) or a second copy on a new line is not; the closure check covers what this misses.
def _drift(root: dict[Package, Locked], other: dict[Package, Locked]) -> list[str]:
    ours: dict[str, set[str]] = {}
    for name, version in root:
        ours.setdefault(name, set()).add(version)

    lines = []
    for name, version in sorted(other.keys() - root.keys()):
        held = ours.get(name, set())
        if line_of(version) in {line_of(each) for each in held}:
            lines.append(f'{name} {version}: the root lock has {", ".join(sorted(held))}')

    return lines


# The store's keys embed a hash over the closure as the root lock resolves it. Another lock builds the same closure
# only when it holds each member from the same source with the same checksum, and each edge the root lock gives a
# member lands on the same package. An added edge only turns on code inside a member (feature unification by polars
# or plotly), and a dropped one only leaves code out (a workspace crate's dev-dependencies, which a path dependency
# never resolves): neither changes a package the closure names, so both are notes.
def _closure_member(
    member: Package, root: dict[Package, Locked], other: dict[Package, Locked]
) -> tuple[list[str], str]:
    """The mismatch lines for one closure member, and its note ('' when the other lock gives it the root's edges)."""
    subject = f'{member[0]} {member[1]}'
    ours = root.get(member)
    theirs = other.get(member)
    if ours is None:
        return [f'{subject}: in the closure list but not in the root lock (closures.lock is stale)'], ''

    if theirs is None:
        return [f'{subject}: a member of the closure that this lock does not hold'], ''

    # From another source it is another package, whose checksum and edges say nothing about the root's.
    if theirs.source != ours.source:
        return [f'{subject}: source {theirs.source or "a path"}, the root lock has {ours.source or "a path"}'], ''

    lines = []
    if theirs.checksum != ours.checksum:
        lines.append(f'{subject}: checksum {_short(theirs.checksum)}, the root lock has {_short(ours.checksum)}')

    missing, added = ours.edges - theirs.edges, theirs.edges - ours.edges
    moved, dropped = set(), []
    for edge in sorted(missing):
        landed = sorted(str(each) for each in added if each.name == edge.name)
        if landed:
            lines.append(f'{subject}: its {edge.name} is {", ".join(landed)}, the root lock has {edge}')
            moved.add(edge.name)
        else:
            dropped.append(str(edge))

    gained = sorted(str(edge) for edge in added if edge.name not in moved)
    parts = ([f'gains {", ".join(gained)}'] if gained else []) + ([f'drops {", ".join(dropped)}'] if dropped else [])

    return lines, f'{subject}: {" and ".join(parts)}' if parts else ''


def _short(checksum: str | None) -> str:
    return checksum[:12] if checksum else 'none'


type Compare = Callable[[pathlib.Path], Comparison]
"""Compare one lock with the workspace's root lock and its closure record."""


def comparer(root: pathlib.Path) -> Compare:
    """`compare` bound to the root lock of the workspace at `root`.

    Raises:
        LockCheckUnavailable: The workspace has no root lock.
    """
    top = root / ROOT_LOCK
    if not top.is_file():
        raise LockCheckUnavailable(f'the workspace has no {ROOT_LOCK}')

    return lambda other: compare(top, other)
