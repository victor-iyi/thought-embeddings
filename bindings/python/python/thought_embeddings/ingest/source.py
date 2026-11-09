"""The source index of any built dataset as typed objects, and the engine's fetch and verify.

The source index has one `Unit` per recording's source files: their content hashes, the native artifact parsed from
them (when the dataset has a native parse), and its parity against an independent reader. Dataset-specific readers of
a native artifact live in `thought_embeddings.data`.

Example:
    >>> import thought_embeddings
    >>> index = thought_embeddings.ingest.source(thought_embeddings.Store(), 'zuco1')
    >>> [(unit.subject, unit.task, unit.parity.state) for unit in index]
    [('ZAA', 'NR', 'unchecked'), ('ZAB', 'SR', 'unchecked')]
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast

from .._native import ingest as _native
from ..store import Store

type ParityState = Literal['unchecked', 'pass', 'fail']
"""Whether a unit's native digest was compared with the independent reference, and how it came out."""

type FetchOutcome = Literal['present', 'downloaded', 'resumed']
"""How `fetch` obtained a file."""

# The native module's JSON-shaped records; every key is read once, here, into typed fields.
type _Record = Mapping[str, object]
"""One record of the native module: a JSON object decoded into Python values."""


@dataclass(frozen=True, slots=True)
class Parity:
    """How a unit's native digest compared with the independent reference digest (`the ingest verify`).

    Attributes:
        state (ParityState): `'unchecked'` until a comparison ran, then `'pass'` or `'fail'`.
        key (str | None): The parity artifact's key, once a comparison ran.
        patterns (int): Patterns compared.
        mismatched (int): Patterns that did not match.

    Example:
        >>> index.units[0].parity.state
        'unchecked'
    """

    state: ParityState
    key: str | None = None
    patterns: int = 0
    mismatched: int = 0


@dataclass(frozen=True, slots=True)
class SourceFile:
    """One source file of a unit, by content.

    Attributes:
        path (str): Its path relative to the dataset's source folder.
        blake3 (str): BLAKE3 of its bytes.
        bytes (int): Its size.

    Example:
        >>> file = index.unit('resultsZAB_SR.mat').sources[0]
        >>> file.path, file.bytes
        ('resultsZAB_SR.mat', 5725)
    """

    path: str
    blake3: str
    bytes: int


@dataclass(frozen=True, slots=True)
class Unit:
    """One unit of a dataset's source: the files one recording is lowered from.

    Attributes:
        name (str): The unit's name, unique within the dataset, such as `'resultsZAB_NR.mat'`.
        subject (str): The subject, as the dataset codes it.
        session (str | None): The session, if the dataset has several.
        task (str | None): The task, if the dataset has several.
        sources (tuple[SourceFile, ...]): Its source files.
        native (str | None): The native artifact's key, if the dataset parses natively.
        root (Path | None): The native artifact's directory in the store.
        groups (Mapping[str, str]): Group hash of each column group of the native artifact.
        bytes (Mapping[str, int]): Bytes per column group of the native artifact.
        summary (Mapping[str, object]): The adapter's counts of the native artifact.
        digest (str | None): The native digest's key, once `verify` computed one.
        parity (Parity): The comparison with the reference digest.

    Example:
        >>> unit = index.units[0]
        >>> unit.name, unit.subject, unit.task, unit.native is not None
        ('resultsZAA_NR.mat', 'ZAA', 'NR', True)
    """

    name: str
    subject: str
    session: str | None
    task: str | None
    sources: tuple[SourceFile, ...]
    native: str | None
    root: Path | None
    groups: Mapping[str, str]
    bytes: Mapping[str, int]
    summary: Mapping[str, object]
    digest: str | None
    parity: Parity

    @classmethod
    def _from_record(cls, record: _Record) -> Unit:
        """Builds a unit from one entry of the native source index."""
        parity = cast(_Record, record['parity'])
        root = record.get('root')

        return cls(
            name=str(record['name']),
            subject=str(record['subject']),
            session=cast(str | None, record.get('session')),
            task=cast(str | None, record.get('task')),
            sources=tuple(
                SourceFile(path=str(s['path']), blake3=str(s['blake3']), bytes=int(cast(int, s['bytes'])))
                for s in cast(list[_Record], record['sources'])
            ),
            native=cast(str | None, record.get('native')),
            root=None if root is None else Path(str(root)),
            groups=MappingProxyType({k: str(v) for k, v in cast(_Record, record.get('groups', {})).items()}),
            bytes=MappingProxyType({k: int(cast(int, v)) for k, v in cast(_Record, record.get('bytes', {})).items()}),
            summary=MappingProxyType(dict(cast(_Record, record.get('summary') or {}))),
            digest=cast(str | None, record.get('digest')),
            parity=Parity(
                state=cast(ParityState, str(parity['state'])),
                key=cast(str | None, parity.get('key')),
                patterns=int(cast(int, parity.get('patterns', 0))),
                mismatched=int(cast(int, parity.get('mismatched', 0))),
            ),
        )

    @property
    def source_bytes(self) -> int:
        """The total size of its source files, in bytes.

        Example:
            >>> unit = index.units[0]
            >>> unit.source_bytes == sum(file.bytes for file in unit.sources)
            True
        """
        return sum(source.bytes for source in self.sources)


@dataclass(frozen=True, slots=True)
class SourceIndex:
    """A dataset's pinned source index: one `Unit` per recording's source, sorted by name.

    Attributes:
        key (str): The index artifact's key; it changes whenever any unit's sources, native artifact or parity does.
        dataset (str): The dataset id.
        native (str | None): The native artifact kind, such as `'zuco1.l2'`, if the dataset parses natively.
        verified (bool): Whether every unit passed its parity check when the index was published; later phases read
            only a verified source (see `require_verified`).
        units (tuple[Unit, ...]): The units, sorted by name.

    Example:
        >>> index = thought_embeddings.ingest.source(store, 'zuco1')
        >>> index.native, len(index), index.verified
        ('zuco1.l2', 2, False)
    """

    key: str
    dataset: str
    native: str | None
    verified: bool
    units: tuple[Unit, ...]

    @classmethod
    def _from_record(cls, record: _Record) -> SourceIndex:
        """Builds the index from the native module's record."""
        return cls(
            key=str(record['key']),
            dataset=str(record['dataset']),
            native=cast(str | None, record.get('native')),
            verified=bool(record['verified']),
            units=tuple(Unit._from_record(unit) for unit in cast(list[_Record], record['units'])),
        )

    def __len__(self) -> int:
        """The number of units."""
        return len(self.units)

    def __iter__(self) -> Iterator[Unit]:
        """Iterates over the units, sorted by name."""
        return iter(self.units)

    def unit(self, name: str) -> Unit:
        """Finds a unit by name.

        Args:
            name (str): The unit's name, such as `'resultsZAB_NR.mat'`.

        Returns:
            Unit: The unit.

        Raises:
            KeyError: The index holds no such unit.

        Example:
            >>> index.unit('resultsZAB_SR.mat').subject
            'ZAB'
        """
        for candidate in self.units:
            if candidate.name == name:
                return candidate

        raise KeyError(f'no unit {name!r} in the {self.dataset} source index')

    @property
    def all_pass(self) -> bool:
        """Whether every unit passed its parity check against the reference digest; true of an index with no units.

        Unlike `verified`, it is read from the units as they are now rather than recorded at publication.

        Example:
            >>> index.all_pass
            False
        """
        return all(unit.parity.state == 'pass' for unit in self.units)

    def require_verified(self) -> None:
        """The gate every consumer of the source calls: raises unless every unit passed its parity check.

        Raises:
            IngestError: The index is unverified, naming how many units are unchecked and which failed.

        Example:
            >>> index.require_verified()
            Traceback (most recent call last):
            thought_embeddings.ingest.IngestError: the source is not verified: 2 unchecked, 0 failed parity...
        """
        # The gate itself is Rust's, so the Python package can never accept an index the `the` binary refuses.
        _native.require_verified(self.verified, [(unit.name, unit.parity.state) for unit in self.units])


def source(store: Store, dataset_id: str) -> SourceIndex | None:
    """Reads a dataset's pinned source index without building anything.

    Args:
        store (Store): The store to read.
        dataset_id (str): The dataset id, such as `'zuco1'`.

    Returns:
        SourceIndex | None: The index, verified or not, or `None` if the dataset was never built into this store. Call
            `require_verified()` before reading it for anything downstream of ingest.

    Raises:
        IngestError: No adapter is implemented for `dataset_id`, the index or one of its native artifacts cannot be
            read, or the pinned index is gone or failed verification (build again to rebuild it).
        StoreError: The store failed.

    Example:
        >>> thought_embeddings.ingest.source(thought_embeddings.Store(), 'zuco1') is None
        False
    """
    record = _native.source_index(store, dataset_id)

    return None if record is None else SourceIndex._from_record(record)


@dataclass(frozen=True, slots=True)
class FetchedFile:
    """One file of a fetch.

    Attributes:
        path (str): Its path relative to the source folder.
        bytes (int): Its size.
        outcome (FetchOutcome): How it was obtained.
    """

    path: str
    bytes: int
    outcome: FetchOutcome


def fetch(
    store: Store,
    dataset_id: str,
    source_dir: str | PathLike[str] | None = None,
    *,
    jobs: int | None = None,
) -> tuple[FetchedFile, ...]:
    """Downloads a dataset's published files into its source folder: in parallel, resumable, checksummed.

    A file already at its published size is kept unread; a partial download from an interrupted run is resumed. Each
    download is checked against the SHA-256 its host publishes and fingerprinted from the same bytes, so a later
    `build` reads it once. Ctrl-C cancels cleanly.

    Args:
        store (Store): The store whose source-fingerprint cache records each download.
        dataset_id (str): The dataset id, such as `'zuco1'`.
        source_dir (str | PathLike[str] | None): Where the files go. Defaults to `<id>` under an absolute `$THE_DATA`,
            else under `res/data` in the thought-embeddings workspace.
        jobs (int | None): Downloads at once (at most 6); defaults to the available cores.

    Returns:
        tuple[FetchedFile, ...]: Every file the dataset's adapter reads, sorted by path.

    Raises:
        IngestError: The dataset has no adapter or no published files, a download fails, or a file does not match
            its published checksum.
        KeyboardInterrupt: Ctrl-C cancelled the fetch; finished files stay, partial ones resume on the next run.

    Example:
        >>> files = thought_embeddings.ingest.fetch(thought_embeddings.Store(), 'zuco1')  # doctest: +SKIP
        >>> len(files), files[0].outcome  # the full extract, already downloaded  # doctest: +SKIP
        (36, 'present')
    """
    record = _native.fetch(store, dataset_id, source_dir, jobs)

    return tuple(
        FetchedFile(path=str(f['path']), bytes=int(cast(int, f['bytes'])), outcome=cast(FetchOutcome, f['outcome']))
        for f in cast(list[_Record], record['files'])
    )


def verify(
    store: Store,
    dataset_id: str,
    references: str | PathLike[str] | None = None,
    *,
    jobs: int | None = None,
    allow_missing: bool = False,
) -> SourceIndex:
    """Compares every unit's native digest with an independent reader's, and returns the republished source index.

    Digests are computed here, once per native artifact, on every core; a build never computes them. Like
    `the ingest verify`, it fails unless every unit has a reference (or `allow_missing`) and no unit's parity failed,
    this run or an earlier one; the comparisons that ran are recorded either way.

    Args:
        store (Store): The store holding the built dataset.
        dataset_id (str): The dataset id, such as `'zuco1'`.
        references (str | PathLike[str] | None): The reference-digest folder. Defaults to `<id>` under an absolute
            `$THE_PARITY`, else under `res/parity` in the thought-embeddings workspace.
        jobs (int | None): Units digested at once; defaults to the available cores.
        allow_missing (bool): Accept a folder without a reference for some units (the dataset then stays unverified).

    Returns:
        SourceIndex: The source index with each checked unit's parity; `verified` only if every unit passed.

    Raises:
        IngestError: The dataset has no independent reader or was never built, the folder is unusable, some unit has
            no reference (unless `allow_missing`), or some unit's parity failed; when both of the last two apply,
            the message names both.

    Example:
        >>> thought_embeddings.ingest.verify(store, 'zuco1', references).verified
        True
    """
    record = _native.verify(store, dataset_id, references, jobs)
    index = source(store, dataset_id)
    if index is None:
        raise _native.IngestError(f'{dataset_id} was verified but no source.{dataset_id} pin was found')

    # Every reason to refuse goes in one message: naming only the missing references would hide a unit that failed.
    problems = []
    missing = cast(list[str], record['missing'])

    if missing and not allow_missing:
        problems.append(
            f'{len(missing)} of {len(index)} units have no reference digest: {", ".join(missing)} '
            '(pass allow_missing=True to accept a partial check)'
        )

    if failed := [unit.name for unit in index if unit.parity.state == 'fail']:
        problems.append(f'parity failed for {", ".join(failed)}')

    if problems:
        raise _native.IngestError('; '.join(problems))

    return index
