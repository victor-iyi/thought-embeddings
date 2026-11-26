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
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import TypedDict, cast

from .._native import Cancel
from .._native import ingest as _native
from ..store import Store

FetchOutcome = _native.FetchOutcome
ParityState = _native.ParityState


class _Asked(TypedDict, total=False):
    """The keyword options of an engine call that a caller set, by their native names."""

    refresh: bool
    cancel: Cancel


def _asked(*, refresh: bool = False, cancel: Cancel | None = None) -> _Asked:
    """The keyword options a caller set: each left at its default is left out of the native call.

    Args:
        refresh (bool): List the remote again.
        cancel (Cancel | None): The flag the call runs under.

    Returns:
        _Asked: The options that were set.
    """
    asked: _Asked = {}

    if refresh:
        asked['refresh'] = True

    if cancel is not None:
        asked['cancel'] = cancel

    return asked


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
    # Each unit by its name, which is unique in a dataset: `unit` is then a dictionary lookup, not a scan.
    _by_name: Mapping[str, Unit] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Indexes the units by name."""
        # A frozen dataclass refuses plain assignment; the lookup is derived from `units`, not part of its identity.
        # Reversed, so of two units with one name the first is kept, as a scan from the start would find.
        object.__setattr__(self, '_by_name', {unit.name: unit for unit in reversed(self.units)})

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
        if (found := self._by_name.get(name)) is None:
            raise KeyError(f'no unit {name!r} in the {self.dataset} source index')

        return found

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


def source(store: Store, dataset_id: str, *, cancel: Cancel | None = None) -> SourceIndex | None:
    """Reads a dataset's pinned source index without building anything.

    Args:
        store (Store): The store to read.
        dataset_id (str): The dataset id, such as `'zuco1'`.
        cancel (Cancel | None): Stops the lookup when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        SourceIndex | None: The index, verified or not, or `None` if the dataset was never built into this store. Call
            `require_verified()` before reading it for anything downstream of ingest.

    Raises:
        IngestError: Nothing is pinned under `dataset_id` and no adapter implements it (a mistyped id), the index or
            one of its native artifacts cannot be read, or the pinned index is gone or failed verification (build
            again to rebuild it).
        StoreError: The store failed.
        KeyboardInterrupt: Ctrl-C stopped the lookup of the units' native artifacts.

    Example:
        >>> thought_embeddings.ingest.source(thought_embeddings.Store(), 'zuco1') is None
        False
    """
    record = _native.source_index(store, dataset_id, cancel=cancel)

    return None if record is None else SourceIndex._from_record(record)


class FetchedFileRecord(TypedDict):
    """One file of a `FetchRecord`, as the native call writes it.

    Attributes:
        path (str): Its path relative to the source folder.
        bytes (int): Its size.
        outcome (FetchOutcome): How it was obtained.
    """

    path: str
    bytes: int
    outcome: FetchOutcome


class FetchRecord(TypedDict):
    """What the native `fetch` returns, every key of it: what `FetchSummary` is read from.

    Attributes:
        root (str): The source folder.
        downloaded (int): Bytes downloaded by this call.
        transferred (int): Bytes the transfers moved, resumed ones included.
        seconds (float): How long the fetch took.
        files (list[FetchedFileRecord]): Each file, in the order listed.
        leftovers (list[str]): Partial downloads left behind by an earlier run.
    """

    root: str
    downloaded: int
    transferred: int
    seconds: float
    files: list[FetchedFileRecord]
    leftovers: list[str]


@dataclass(frozen=True, slots=True)
class FetchedFile:
    """One file of a fetch.

    Attributes:
        path (str): Its path relative to the source folder.
        bytes (int): Its size.
        outcome (FetchOutcome): How it was obtained.

    Example:
        >>> file = FetchedFile('resultsZAB_NR.mat', 5725, 'resumed')
        >>> file.path, file.outcome
        ('resultsZAB_NR.mat', 'resumed')
    """

    path: str
    bytes: int
    outcome: FetchOutcome


@dataclass(frozen=True, slots=True)
class FetchSummary:
    """What one fetch did: where the files are, how much it downloaded, and each file's outcome.

    It reads as the sequence of its files (`len`, indexing, iteration), so a rerun that found everything in place
    shows as every outcome `'present'` and `downloaded == 0`.

    Attributes:
        root (Path): The source folder the files are in.
        downloaded (int): Bytes of the files this run completed: the whole of each downloaded or resumed file, the
            part a resumed one already had on disk included; 0 when every file was already there.
        seconds (float): How long the fetch took.
        files (tuple[FetchedFile, ...]): Every file the dataset's adapter reads, sorted by path.
        transferred (int): Bytes this run received from the hosts: less than `downloaded` when a file was resumed,
            more when a host would not resume one and sent it again from its start.
        leftovers (tuple[str, ...]): Partial downloads (`*.part` and the state saved beside one) that no fetched
            file will complete, relative to `root`. They are reported, never removed.

    Example:
        >>> summary = FetchSummary(Path('data/zuco1'), 0, 0.1, (FetchedFile('resultsZAB_NR.mat', 5725, 'present'),))
        >>> len(summary), summary[0].outcome, [file.path for file in summary]
        (1, 'present', ['resultsZAB_NR.mat'])
    """

    root: Path
    downloaded: int
    seconds: float
    files: tuple[FetchedFile, ...]
    transferred: int = 0
    leftovers: tuple[str, ...] = ()

    def __len__(self) -> int:
        """The number of files."""
        return len(self.files)

    def __iter__(self) -> Iterator[FetchedFile]:
        """Iterates over the files, sorted by path."""
        return iter(self.files)

    def __getitem__(self, index: int) -> FetchedFile:
        """The file at `index` in `files`."""
        return self.files[index]


def _fetch_summary(record: FetchRecord) -> FetchSummary:
    """Reads one fetch record, as every call that fetches returns it.

    Args:
        record (FetchRecord): The record.

    Returns:
        FetchSummary: The fetch.
    """
    return FetchSummary(
        root=Path(record['root']),
        downloaded=record['downloaded'],
        seconds=record['seconds'],
        files=tuple(FetchedFile(path=f['path'], bytes=f['bytes'], outcome=f['outcome']) for f in record['files']),
        transferred=record['transferred'],
        leftovers=tuple(record['leftovers']),
    )


# Six arguments, one over the linter's limit: the last three are keyword-only options of the one engine call.
def fetch(  # noqa: PLR0913
    store: Store,
    dataset_id: str,
    source_dir: str | PathLike[str] | None = None,
    *,
    downloads: int | None = None,
    refresh: bool = False,
    cancel: Cancel | None = None,
) -> FetchSummary:
    """Downloads a dataset's published files into its source folder: in parallel, resumable, checksummed.

    A file already at its published size is kept unread; a partial download from an interrupted run is resumed. Each
    download is checked against the SHA-256 its host publishes and fingerprinted from the same bytes, so a later
    `build` reads it once. Ctrl-C cancels cleanly.

    Args:
        store (Store): The store whose source-fingerprint cache records each download.
        dataset_id (str): The dataset id, such as `'zuco1'`.
        source_dir (str | PathLike[str] | None): Where the files go. Defaults to `<id>` under an absolute `$THE_DATA`,
            else under `res/data` in the thought-embeddings workspace.
        downloads (int | None): Downloads at once; at most 6, which is also the default.
        refresh (bool): List the dataset's remote again even when the pinned source index covers every file.
        cancel (Cancel | None): Stops the fetch when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        FetchSummary: What the fetch did; it reads as the sequence of its files, sorted by path.

    Raises:
        IngestError: The dataset has no adapter or no published files, a download fails, or a file does not match
            its published checksum.
        StoreError: The store failed.
        KeyboardInterrupt: Ctrl-C cancelled the fetch; finished files stay, partial ones resume on the next run.

    Example:
        >>> files = thought_embeddings.ingest.fetch(thought_embeddings.Store(), 'zuco1')  # doctest: +SKIP
        >>> len(files), files[0].outcome, files.downloaded  # the full extract, already there  # doctest: +SKIP
        (36, 'present', 0)
        >>> files.transferred, files.leftovers  # nothing asked of the hosts, nothing left behind  # doctest: +SKIP
        (0, ())
    """
    record = _native.fetch(store, dataset_id, source_dir, downloads, **_asked(refresh=refresh, cancel=cancel))

    return _fetch_summary(record)


# Six arguments, one over the linter's limit: the last three are keyword-only options of the one engine call.
def verify(  # noqa: PLR0913
    store: Store,
    dataset_id: str,
    references: str | PathLike[str] | None = None,
    *,
    jobs: int | None = None,
    allow_missing: bool = False,
    cancel: Cancel | None = None,
) -> SourceIndex:
    """Compares every unit's native digest with an independent reader's, and returns the republished source index.

    Digests are computed here, once per native artifact, on every core; a build never computes them. Like
    `the ingest verify`, it fails unless every unit has a reference (or `allow_missing`) and no unit's parity failed,
    this run or an earlier one; the comparisons that ran are recorded either way. The index returned is the one this
    run published, handed over by the run itself: the pin is not read back. Each unit's `parity` says how it came
    out, and a unit still `'unchecked'` after an `allow_missing` run is one with no reference.

    Args:
        store (Store): The store holding the built dataset.
        dataset_id (str): The dataset id, such as `'zuco1'`.
        references (str | PathLike[str] | None): The reference-digest folder. Defaults to `<id>` under an absolute
            `$THE_PARITY`, else under `res/parity` in the thought-embeddings workspace.
        jobs (int | None): Units digested at once; defaults to the available cores, fewer on a small-memory machine.
        allow_missing (bool): Accept a folder without a reference for some units (the dataset then stays unverified).
        cancel (Cancel | None): Stops the check when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        SourceIndex: The source index with each checked unit's parity; `verified` only if every unit passed.

    Raises:
        IngestError: The dataset has no independent reader or was never built, the folder is unusable, some unit has
            no reference (unless `allow_missing`), or some unit's parity failed; when both of the last two apply,
            the message names both.
        StoreError: The store failed.
        KeyboardInterrupt: Ctrl-C cancelled the check; the digests already computed stay in the store.

    Example:
        >>> thought_embeddings.ingest.verify(store, 'zuco1', references).verified
        True
    """
    # The engine refuses a partial or failed check itself, by the rule the command line uses, in one message.
    record = _native.verify(store, dataset_id, references, jobs, allow_missing=allow_missing, cancel=cancel)

    return SourceIndex._from_record(cast(_Record, record['source_index']))


__all__ = [
    'FetchOutcome',
    'FetchRecord',
    'FetchSummary',
    'FetchedFile',
    'FetchedFileRecord',
    'Parity',
    'ParityState',
    'SourceFile',
    'SourceIndex',
    'Unit',
    'fetch',
    'source',
    'verify',
]
