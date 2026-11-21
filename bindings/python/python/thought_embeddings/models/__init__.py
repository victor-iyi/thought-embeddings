"""The model registry and the Hub files of each model, as store artifacts.

The registry (`models/registry.toml`) lists every model a recipe may name, with its commit, its files' sizes and
checksums, its licence and what a loader builds from it. It is found from the working directory, as on the command
line: the workspace that encloses it, else the one this package was built in. A model's files are `hub.file`
artifacts of the store, found by key with no network.

- `registry()`, `entry(name)`: the registry's models, each a `ModelEntry`.
- `status(store, name)`: which of a model's files the store holds, as a `ModelState`; `status_many(store, names)` for
  several models in one call, finding the registry once.
- `fetch(store, *names)`: the one call that downloads; `add(store, name, source)` imports the same files from a
  folder; `verify(store, name)` hashes them again.
- `pin(name)`: asks the Hub which commit a revision is and what it holds, and prints the registry entry.
- `parity(store, name, reference)`: runs a text encoder against reference outputs.

Example:
    >>> import contextlib, tempfile
    >>> import the
    >>> demo = the.demo_workspace(tempfile.mkdtemp())
    >>> store = the.Store(demo.store)
    >>> with contextlib.chdir(demo.root):
    ...     the.models.status(store, 'tiny-bert').complete
    True
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from os import PathLike
from types import MappingProxyType
from typing import Final, Literal, cast

from .._native import Cancel
from .._native import models as _native
from ..store import Store

type ModelStatus = Literal['candidate', 'pinned', 'verified']
"""How far a registry entry has been checked."""

type ModelRole = Literal['text-encoder', 'static-embedding', 'tokenizer', 'language-model']
"""What a registry entry is used for."""

type _Record = Mapping[str, object]

STATUSES: Final = cast('tuple[ModelStatus, ...]', tuple(_native.STATUSES))
"""The statuses an entry has."""

ROLES: Final = cast('tuple[ModelRole, ...]', tuple(_native.ROLES))
"""The roles an entry has."""

ModelError = _native.ModelError
"""Raised for an unknown model, a file the store lacks, a size or checksum that differs, or a licence not accepted."""


@dataclass(frozen=True, slots=True)
class ModelFile:
    """One file of a model, as the registry records it.

    Attributes:
        path: The file's path inside the repository.
        bytes: Its size in bytes; 0 while the entry is a candidate.
        sha256: Its SHA-256 as hex; empty while the entry is a candidate.
    """

    path: str
    bytes: int
    sha256: str

    @staticmethod
    def _from(record: _Record) -> ModelFile:
        """Reads one file record."""
        return ModelFile(
            path=cast('str', record['path']),
            bytes=cast('int', record['bytes']),
            sha256=cast('str', record['sha256']),
        )


@dataclass(frozen=True, slots=True)
class ModelEntry:
    """One model of the registry.

    Attributes:
        name: What a recipe writes.
        status: How far the entry has been checked.
        role: What it is used for.
        endpoint: The Hub the files come from.
        repo: The repository.
        revision: The commit the files are pinned to.
        files: The files, with their sizes and checksums.
        spec: What a loader builds from them: the width (`dim`), the longest input (`max_length`), the pooling and
            the prefixes of a text encoder, and so on; empty for a tokeniser alone.
        license: The licence's identifier.
        license_class: Whether the licence is `permissive`, restricted or not accepted.
        gated: Whether the repository asks for a token.
        languages: The languages the model covers; empty when the registry records none.
    """

    name: str
    status: ModelStatus
    role: ModelRole
    endpoint: str
    repo: str
    revision: str
    files: tuple[ModelFile, ...]
    spec: _Record = field(hash=False)
    license: str
    license_class: str
    gated: bool
    languages: tuple[str, ...]

    @property
    def dim(self) -> int | None:
        """The width of the vectors the model makes, or None for a model that embeds nothing."""
        width = self.spec.get('dim')

        return width if isinstance(width, int) else None

    @staticmethod
    def _from(record: _Record) -> ModelEntry:
        """Reads one entry record, every key once."""
        source = cast('_Record', record['source'])
        card = cast('_Record', record['card'])
        spec = record['spec']

        return ModelEntry(
            name=cast('str', record['name']),
            status=cast('ModelStatus', record['status']),
            role=cast('ModelRole', record['role']),
            endpoint=cast('str', source['endpoint']),
            repo=cast('str', source['repo']),
            revision=cast('str', source['revision']),
            files=tuple(ModelFile._from(file) for file in cast('list[_Record]', source['files'])),
            spec=MappingProxyType(dict(cast('_Record', next(iter(spec.values()))) if isinstance(spec, dict) else {})),
            license=cast('str', card['license']),
            license_class=cast('str', card['license_class']),
            gated=cast('bool', card['gated']),
            languages=tuple(cast('list[str]', card['languages'])),
        )


@dataclass(frozen=True, slots=True)
class FileState:
    """One file of a model, and whether the store holds it.

    Attributes:
        path: The file's path inside the repository.
        bytes: Its size in bytes.
        key: Its artifact's key, or None while the registry records no checksum for it.
        present: Whether the store holds it.
    """

    path: str
    bytes: int
    key: str | None
    present: bool

    @staticmethod
    def _from(record: _Record) -> FileState:
        """Reads one file state record."""
        return FileState(
            path=cast('str', record['path']),
            bytes=cast('int', record['bytes']),
            key=cast('str | None', record['key']),
            present=cast('bool', record['present']),
        )


@dataclass(frozen=True, slots=True)
class ModelState:
    """What the store holds of one model's files.

    Attributes:
        name: The model's name.
        files: Each file with whether it is present.
    """

    name: str
    files: tuple[FileState, ...]

    @property
    def complete(self) -> bool:
        """Whether the model has files and the store holds every one."""
        return bool(self.files) and all(file.present for file in self.files)

    @property
    def missing(self) -> int:
        """How many files the store lacks."""
        return sum(not file.present for file in self.files)

    @property
    def missing_bytes(self) -> int:
        """How many bytes of files the store lacks."""
        return sum(file.bytes for file in self.files if not file.present)

    @staticmethod
    def _from(record: _Record) -> ModelState:
        """Reads one model state record."""
        return ModelState(
            name=cast('str', record['name']),
            files=tuple(FileState._from(file) for file in cast('list[_Record]', record['files'])),
        )


@dataclass(frozen=True, slots=True)
class Parity:
    """A text encoder's parity record: every difference from the reference, and whether the gate passed.

    Attributes:
        model: The model's name.
        revision: The commit the reference and the files are.
        passed: Whether every check held.
        failures: What failed; empty when the gate passed.
        key: The record's key in the store.
        outcome: Whether the record was `created` now or found.
        report: The whole record: bounds, loads, batches, controls.
    """

    model: str
    revision: str
    passed: bool
    failures: tuple[str, ...]
    key: str
    outcome: str
    report: _Record = field(hash=False)

    @staticmethod
    def _from(record: _Record) -> Parity:
        """Reads one parity record."""
        report = cast('_Record', record['report'])

        return Parity(
            model=cast('str', report['model']),
            revision=cast('str', report['revision']),
            passed=cast('bool', record['passed']),
            failures=tuple(cast('list[str]', report['failures'])),
            key=cast('str', record['key']),
            outcome=cast('str', record['outcome']),
            report=MappingProxyType(dict(report)),
        )


def registry() -> tuple[ModelEntry, ...]:
    """Lists every model of the registry.

    Returns:
        tuple[ModelEntry, ...]: One `ModelEntry` per model, in the registry's order.

    Raises:
        ModelError: No workspace encloses the working directory, or the registry does not read.

    Example:
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> with contextlib.chdir(demo.root):
        ...     [entry.name for entry in the.models.registry()]
        ['tiny-bert']
    """
    return tuple(ModelEntry._from(record) for record in _native.registry())


def entry(name: str) -> ModelEntry:
    """Reads one model of the registry.

    Args:
        name (str): The model's name, as a recipe writes it.

    Returns:
        ModelEntry: The model.

    Raises:
        ModelError: The registry has no model of that name (the message lists the names).

    Example:
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> with contextlib.chdir(demo.root):
        ...     the.models.entry('tiny-bert').dim
        64
    """
    return ModelEntry._from(_native.entry(name))


def status(store: Store, name: str) -> ModelState:
    """Says which of a model's files the store holds, with no network.

    Args:
        store (Store): The store the model's files are artifacts of.
        name (str): The model's name.

    Returns:
        ModelState: The model's files and whether each is present.

    Raises:
        ModelError: The registry has no such model.

    Example:
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> store = the.Store(demo.store)
        >>> with contextlib.chdir(demo.root):
        ...     the.models.status(store, 'tiny-bert').missing
        0
    """
    return ModelState._from(_native.status(store, name))


def status_many(store: Store, names: Iterable[str]) -> tuple[ModelState, ...]:
    """Says which of several models' files the store holds, with no network, finding the registry once.

    Args:
        store (Store): The store the models' files are artifacts of.
        names (Iterable[str]): The models' names.

    Returns:
        tuple[ModelState, ...]: Each model's state, in the order of `names`.

    Raises:
        ModelError: The registry has no model of one of the names; nothing is read then.

    Example:
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> store = the.Store(demo.store)
        >>> with contextlib.chdir(demo.root):
        ...     [state.name for state in the.models.status_many(store, ['tiny-bert'])]
        ['tiny-bert']
    """
    return tuple(ModelState._from(record) for record in _native.status_many(store, list(names)))


def pin(
    name: str, *, revision: str = 'main', token: str | None = None, write: bool = False, cancel: Cancel | None = None
) -> str:
    """Asks the Hub which commit a revision is and what it holds, and returns the registry entry for it.

    The owner runs this: it makes a few small requests and writes nothing unless `write` is true.

    Args:
        name (str): The model's name.
        revision (str): The branch, tag or commit to pin; the entry records the commit it resolves to.
        token (str | None): A Hub access token for a gated model; `THE_HF_TOKEN` when None.
        write (bool): Replace the model's table in `models/registry.toml` with the result.
        cancel (Cancel | None): Stops the requests when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        str: The entry's `[[model]]` table as TOML text, with every size and SHA-256 filled in.

    Raises:
        ModelError: The model is unknown, the Hub's answer lacks what is needed, a header fails the shape check, or
            the registry cannot be rewritten.
        KeyboardInterrupt: The requests were interrupted.

    Example:
        >>> the.models.pin('e5-base-v2')  # doctest: +SKIP
        '[[model]]...'
    """
    return _native.pin(name, revision=revision, token=token, write=write, cancel=cancel)


def fetch(store: Store, *names: str, token: str | None = None, cancel: Cancel | None = None) -> tuple[ModelState, ...]:
    """Downloads the files of some models that the store lacks: the one call that uses the network.

    Downloads resume a partial file and are checked against the registry's size and checksum as the bytes arrive; each
    file becomes an artifact. Ctrl-C stops the call with the finished files kept, and a rerun resumes after them.

    Args:
        store (Store): The store the files become artifacts of.
        *names (str): The models to fetch.
        token (str | None): A Hub access token for a gated model; `THE_HF_TOKEN` when None.
        cancel (Cancel | None): Stops the fetch when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        tuple[ModelState, ...]: One state per model, as `status` returns it, after the fetch.

    Raises:
        ModelError: A model is unknown, unpinned or of a licence that is not accepted, or a file differs from the
            registry's size or checksum.
        KeyboardInterrupt: The fetch was interrupted.

    Example:
        >>> the.models.fetch(the.Store(), 'e5-base-v2')  # doctest: +SKIP
        (ModelState(name='e5-base-v2', files=(...)),)
    """
    return tuple(ModelState._from(record) for record in _native.fetch(store, *names, token=token, cancel=cancel))


def add(store: Store, name: str, source: str | PathLike[str], *, cancel: Cancel | None = None) -> ModelState:
    """Imports a model's files from a folder, under the keys a fetch would give them.

    Every file is read once and checked against the registry's size and checksum before anything is published, so a
    wrong file publishes nothing. The folder's files are copied, never moved.

    Args:
        store (Store): The store the files become artifacts of.
        name (str): The model's name.
        source (str | PathLike[str]): The folder that holds the files, at the paths the registry lists.
        cancel (Cancel | None): Stops the import when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        ModelState: The model's state after the import.

    Raises:
        ModelError: The model is unknown, a file is missing from the folder, or differs from the registry's.

    Example:
        >>> the.models.add(the.Store(), 'e5-base-v2', 'downloads/e5-base-v2')  # doctest: +SKIP
        ModelState(name='e5-base-v2', files=(...))
    """
    return ModelState._from(_native.add(store, name, source, cancel=cancel))


def verify(store: Store, name: str, *, cancel: Cancel | None = None) -> ModelState:
    """Hashes a model's stored files again and compares them with the registry.

    Args:
        store (Store): The store the files are artifacts of.
        name (str): The model's name.
        cancel (Cancel | None): Stops the check when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        ModelState: The model's state after the check.

    Raises:
        ModelError: The model is unknown, or a stored file differs from the registry's size or checksum.
        KeyboardInterrupt: The check was interrupted.

    Example:
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> store = the.Store(demo.store)
        >>> with contextlib.chdir(demo.root):
        ...     the.models.verify(store, 'tiny-bert').complete
        True
    """
    return ModelState._from(_native.verify(store, name, cancel=cancel))


def parity(store: Store, name: str, reference: str | PathLike[str], *, cancel: Cancel | None = None) -> Parity:
    """Runs a BERT-family encoder against reference outputs and records the result, or finds the record.

    The gate checks every stored file, the token ids, and the hidden states and pooled vectors in `f64` and `f32`
    against the reference. A gate that fails is recorded too: `failures` says why.

    Args:
        store (Store): The store the model's files and the record live in.
        name (str): The model's name.
        reference (str | PathLike[str]): The reference file (`.npz`) made by the reference implementation.
        cancel (Cancel | None): Stops the gate when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Parity: The record.

    Raises:
        TextError: A file is not in the store, the reference is malformed or names another revision, or the entry is
            not a BERT-family encoder.
        KeyboardInterrupt: The gate was interrupted.

    Example:
        >>> the.models.parity(the.Store(), 'tiny-bert', 'reference.npz')  # doctest: +SKIP
        Parity(model='tiny-bert', ...)
    """
    return Parity._from(_native.parity(store, name, reference, cancel=cancel))


__all__ = [
    'ROLES',
    'STATUSES',
    'FileState',
    'ModelEntry',
    'ModelError',
    'ModelFile',
    'ModelRole',
    'ModelState',
    'ModelStatus',
    'Parity',
    'add',
    'entry',
    'fetch',
    'parity',
    'pin',
    'registry',
    'status',
    'status_many',
    'verify',
]
