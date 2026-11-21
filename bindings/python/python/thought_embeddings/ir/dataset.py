"""THE-IR datasets as typed objects: the index, its card and capabilities, its recordings and its texts.

`dataset(store, id)` reads the dataset pinned in a store. Rust opens and checks the artifact once; the text tables are
NPY files that `Dataset.texts()` maps without a copy and decodes once, and `Dataset.recording(i)` opens a recording
with its own zero-copy readers (`thought_embeddings.ir.recording`).

Example:
    >>> import thought_embeddings
    >>> dataset = thought_embeddings.ir.dataset(thought_embeddings.Store(), 'zuco1')
    >>> recording = dataset.recording(0)
    >>> [(event, samples.shape) for event, samples in recording.epochs('sentence', 'eeg')]
    [(0, (6, 105)), (7, (5, 105))]
"""

import json
import threading
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import cast

from .._native import Cancel
from .._native import ir as _native
from ..store import Store
from .layout import (
    CAPABILITIES,
    EVENT_COLUMNS,
    EVENT_KINDS,
    EVENT_TEXT_COLUMNS,
    EXTENT_COLUMNS,
    IR_VERSION,
    LEVELS,
    NO_TEXT,
    NONE,
    ROLES,
    SPAN_COLUMNS,
    STREAM_KINDS,
    TIMINGS,
    EventKind,
    Float32Array,
    Int64Array,
    Level,
    Role,
    StreamKind,
    Timing,
    UInt64Array,
    _map,
    _Record,
)
from .recording import Recording, Stream


@dataclass(frozen=True, slots=True)
class RecordingEntry:
    """One recording of a dataset index.

    Attributes:
        key (str): The recording artifact's key.
        subject (str): The subject's code.
        session (str | None): The session.
        task (str): The task.
        run (str | None): The run.
        root (Path | None): Its artifact directory, when the index was read through a store.
        events (Mapping[str, int]): Events by kind.

    Example:
        >>> entry = dataset.recordings[0]
        >>> entry.subject, entry.task, entry.events['sentence']
        ('ZAA', 'NR', 3)
    """

    key: str
    subject: str
    session: str | None
    task: str
    run: str | None
    root: Path | None
    # Mappings cannot be hashed; leaving this one out of the hash keeps the hash consistent with equality, which
    # uses it.
    events: Mapping[str, int] = field(hash=False)


@dataclass(frozen=True, slots=True)
class Dataset:
    """A dataset in THE-IR: its card, capabilities, recordings and texts.

    Two datasets are equal, and hash equal, when they describe the same artifact; decoded texts held for reuse play no
    part.

    Attributes:
        root (Path): The dataset artifact's directory.
        key (str | None): The dataset artifact's key, when read through a store.
        id (str): The dataset id (`'zuco1'`).
        card (Mapping[str, object]): What the dataset is: name, modality, paradigm, citation, licence, preprocessing.
        verified (bool): Whether the adapter's check against an independent reader passed.
        verification (str): How it was verified, or why it is not.
        capabilities (frozenset[str]): What the data allows, computed from its contents.
        subjects (tuple[str, ...]): Subjects with neural data.
        tasks (tuple[str, ...]): Tasks.
        recordings (tuple[RecordingEntry, ...]): Recordings, sorted by subject, session, task and run.
        index (Mapping[str, object]): The whole index (`dataset.json`).

    Example:
        >>> dataset = thought_embeddings.ir.dataset(thought_embeddings.Store(), 'zuco1')
        >>> 'stimuli.shared' in dataset.capabilities, dataset.card['modality']
        (True, 'eeg')
    """

    root: Path
    key: str | None
    id: str
    # Mappings cannot be hashed; leaving this one out of the hash keeps the hash consistent with equality, which
    # uses it.
    card: Mapping[str, object] = field(hash=False)
    verified: bool
    verification: str
    capabilities: frozenset[str]
    subjects: tuple[str, ...]
    tasks: tuple[str, ...]
    recordings: tuple[RecordingEntry, ...]
    # Mappings cannot be hashed; leaving this one out of the hash keeps the hash consistent with equality, which
    # uses it.
    index: Mapping[str, object] = field(repr=False, hash=False)
    # The texts, decoded on the first `texts()` call and published here whole, in one attribute store, so a concurrent
    # caller sees either None or the complete mapping, never a partial one; None (not emptiness) means "not decoded",
    # so a dataset without texts is decoded once too.
    _texts: Mapping[int, tuple[Level, str]] | None = field(default=None, init=False, repr=False, compare=False)
    # Serialises the first decode, so concurrent first callers decode once and all get the same mapping.
    _texts_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    # The recordings a caller still holds, by artifact key: asking for one again returns it, already checked and with
    # its maps, instead of opening it a second time. Weak references, so the dataset keeps no recording alive itself.
    _opened: weakref.WeakValueDictionary[str, Recording] = field(
        default_factory=weakref.WeakValueDictionary, init=False, repr=False, compare=False
    )

    # Guards `_opened` and `_opening`; never held while a recording is opened, so threads open different recordings
    # side by side.
    _opened_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    # One lock per recording key, held while that recording is opened, so concurrent first callers open it once and
    # the others wait for it. At most one entry per recording of the index.
    _opening: dict[str, threading.Lock] = field(default_factory=dict, init=False, repr=False, compare=False)

    @staticmethod
    def open(path: str | PathLike[str]) -> Dataset:
        """Opens a dataset artifact directory (recording roots stay unresolved without a store).

        Args:
            path (str | PathLike[str]): The dataset's directory.

        Returns:
            Dataset: The opened dataset.

        Raises:
            IrError: The directory is not a valid dataset: a file is missing or malformed, or an invariant fails.

        Example:
            >>> bare = thought_embeddings.ir.Dataset.open(dataset.root)
            >>> bare.id, bare.key, bare.recordings[0].root
            ('zuco1', None, None)
        """
        return Dataset._from(cast(_Record, _native.open_dataset(Path(path))))

    @staticmethod
    def _from(record: _Record) -> Dataset:
        """Builds a dataset from the native module's record of an opened dataset index."""
        card = cast(_Record, record['card'])
        entries = []

        for entry in cast(list[_Record], record['recordings']):
            identity = cast(_Record, entry['id'])
            session, run, root = identity.get('session'), identity.get('run'), entry.get('root')

            entries.append(
                RecordingEntry(
                    key=str(entry['key']),
                    subject=str(identity['subject']),
                    session=None if session is None else str(session),
                    task=str(identity['task']),
                    run=None if run is None else str(run),
                    root=None if root is None else Path(str(root)),
                    events=MappingProxyType({k: int(cast(int, v)) for k, v in cast(_Record, entry['events']).items()}),
                )
            )

        key = record.get('key')

        return Dataset(
            root=Path(str(record['root'])),
            key=None if key is None else str(key),
            id=str(card['id']),
            card=MappingProxyType(dict(card)),
            verified=bool(record['verified']),
            verification=str(record['verification']),
            capabilities=frozenset(str(c) for c in cast(list[object], record['capabilities'])),
            subjects=tuple(str(s) for s in cast(list[object], record['subjects'])),
            tasks=tuple(str(t) for t in cast(list[object], record['tasks'])),
            recordings=tuple(entries),
            index=MappingProxyType(dict(record)),
        )

    def recording(self, index: int) -> Recording:
        """Opens recording `index` of the index, checking it in Rust.

        While a caller still holds the recording, asking for it again returns that same object, so it is checked once
        and its tables are mapped once; once every reference is gone, the next call opens it afresh. Threads asking
        for the same recording at once open it once: the first opens it while the others wait.

        Args:
            index (int): The recording's position in `recordings`; negative counts from the end.

        Returns:
            Recording: The opened recording.

        Raises:
            IndexError: The dataset has no such recording.
            ValueError: The dataset was opened from a bare directory, so recording roots are unknown.
            IrError: The recording's artifact fails its checks.
            StoreError: One of its tables could not be mapped.

        Example:
            >>> dataset.recording(-1).subject == dataset.recordings[-1].subject
            True
            >>> first = dataset.recording(0)
            >>> dataset.recording(0) is first
            True
        """
        entry = self.recordings[index]

        if entry.root is None:
            raise ValueError(f'{self.id} was opened without a store; use thought_embeddings.ir.dataset(store, id)')

        with self._opened_lock:
            if (held := self._opened.get(entry.key)) is not None:
                return held

            opening = self._opening.setdefault(entry.key, threading.Lock())

        with opening:
            # A thread that opened it while this one waited has kept it: take that one.
            with self._opened_lock:
                if (held := self._opened.get(entry.key)) is not None:
                    return held

            opened = Recording.open(entry.root)

            with self._opened_lock:
                self._opened[entry.key] = opened

            return opened

    def open_all(self) -> tuple[Recording, ...]:
        """Opens every recording of the index in one call, checking them side by side in Rust.

        A recording a caller still holds is taken as `recording(i)` would give it; the rest are opened together, on all
        cores, and kept as `recording(i)` keeps them. Threads asking for the same recording at once open it once.

        Returns:
            tuple[Recording, ...]: Every recording, in the order of `recordings`.

        Raises:
            ValueError: The dataset was opened from a bare directory, so recording roots are unknown.
            IrError: A recording's artifact fails its checks; the first in index order is named.
            StoreError: One of its tables could not be mapped.

        Example:
            >>> everything = dataset.open_all()
            >>> everything[0] is dataset.recording(0)
            True
        """
        entries = self.recordings

        if any(entry.root is None for entry in entries):
            raise ValueError(f'{self.id} was opened without a store; use thought_embeddings.ir.dataset(store, id)')

        # The locks are taken in index order, so two threads opening overlapping sets never wait on each other in a
        # cycle; each is held while the missing recordings are opened together.
        with self._opened_lock:
            locks = [self._opening.setdefault(entry.key, threading.Lock()) for entry in entries]

        opened: dict[str, Recording] = {}
        held: list[threading.Lock] = []

        try:
            for lock in dict.fromkeys(locks):
                lock.acquire()
                held.append(lock)

            with self._opened_lock:
                for entry in entries:
                    if (kept := self._opened.get(entry.key)) is not None:
                        opened[entry.key] = kept

            missing = [entry for entry in entries if entry.key not in opened]

            if missing:
                records = _native.open_recordings([cast(Path, entry.root) for entry in missing])
                fresh = {entry.key: Recording._from(cast(_Record, record)) for entry, record in zip(missing, records)}

                with self._opened_lock:
                    self._opened.update(fresh)

                opened.update(fresh)
        finally:
            for lock in reversed(held):
                lock.release()

        return tuple(opened[entry.key] for entry in entries)

    def texts(self) -> Mapping[int, tuple[Level, str]]:
        """Every text of the dataset by content id, decoded once from the merged text tables.

        Safe to call from several threads: the first call decodes while the others wait, and every caller gets the
        same complete mapping.

        Returns:
            Mapping[int, tuple[Level, str]]: Content id -> (level, text), read-only; the same mapping on every call.

        Example:
            >>> texts = dataset.texts()
            >>> text_id = thought_embeddings.ir.content_id('word', 'cat')
            >>> texts[text_id]
            ('word', 'cat')
        """
        # The unlocked read is the fast path once decoded: a single attribute load.
        if (texts := self._texts) is not None:
            return texts

        with self._texts_lock:
            if (texts := self._texts) is not None:
                return texts

            units = _map(self.root / _native.TEXT_UNITS_PATH)

            # Decoded straight from the map: a `memoryview` slice is a window on the mapped bytes, where `bytes(...)`
            # would copy the whole column first and each slice of it again.
            data = memoryview(_map(self.root / _native.TEXT_BYTES_PATH))

            # `tolist()` turns the table into Python ints in one C call; indexing NumPy scalars per field costs twice
            # as much on a large table.
            texts = MappingProxyType(
                {
                    uid: (LEVELS[level], str(data[start : start + length], 'utf-8'))
                    for uid, level, start, length in units.tolist()
                }
            )

            # A frozen dataclass refuses plain assignment; the cache is not part of its identity.
            object.__setattr__(self, '_texts', texts)

        return texts

    def missing(self, required: list[str]) -> list[str]:
        """The requirements in `required` the dataset does not meet; an entry `a|b` is met by either.

        The matching is done in Rust, by the rule every crate uses, so Python cannot drift from it: spaces around a
        name are ignored (`'a | b'`), and an entry naming something that is not a capability (`CAPABILITIES` lists
        them) is unmet, so a mistyped requirement never passes.

        Args:
            required (list[str]): Capability names, as an experiment's `requires` lists them.

        Returns:
            list[str]: The requirements not met, in order, as written.

        Example:
            >>> dataset.missing(['text.sentence', 'neural.trial', 'neural.word_onset | neural.fixation'])
            ['neural.trial']
        """
        return _native.unmet(list(self.capabilities), list(required))


def dataset(store: Store, dataset_id: str, *, cancel: Cancel | None = None) -> Dataset | None:
    """Reads the dataset pinned in `store`, with every recording located in the store.

    The recordings are located on every core, and each is checked when `Dataset.recording` opens it.

    Args:
        store (Store): The store the dataset was built into.
        dataset_id (str): The dataset id, such as `'zuco1'`.
        cancel (Cancel | None): Stops the lookup when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Dataset | None: The dataset, or None if it was never built into this store.

    Raises:
        IrError: The pinned index or one of its recordings cannot be read or fails its checks.
        IngestError: Nothing is pinned under `dataset_id` and no adapter implements it (a mistyped id).
        StoreError: The store failed, or the lookup was stopped.
        KeyboardInterrupt: Ctrl-C stopped the lookup of the recordings.

    Example:
        >>> zuco = thought_embeddings.ir.dataset(thought_embeddings.Store(), 'zuco1')
        >>> [(entry.subject, entry.task) for entry in zuco.recordings]
        [('ZAA', 'NR'), ('ZAB', 'SR')]
    """
    record = _native.dataset_index(store, dataset_id, cancel=cancel)

    if record is None:
        return None

    return Dataset._from(cast(_Record, record))


def card_json(dataset: Dataset) -> str:
    """The dataset's card as JSON with sorted keys and two-space indentation, for reports and run manifests.

    Args:
        dataset (Dataset): The dataset.

    Returns:
        str: The card; equal cards give equal text.

    Example:
        >>> json.loads(thought_embeddings.ir.card_json(dataset))['id']
        'zuco1'
    """
    return json.dumps(dict(dataset.card), sort_keys=True, indent=2)


# The layout names and the recording classes are re-exported: a dataset's API hands them out (`Recording`, `Level`,
# ...), so one import of this module gives a reader everything it names.
__all__ = [
    'CAPABILITIES',
    'EVENT_COLUMNS',
    'EVENT_KINDS',
    'EVENT_TEXT_COLUMNS',
    'EXTENT_COLUMNS',
    'IR_VERSION',
    'LEVELS',
    'NONE',
    'NO_TEXT',
    'ROLES',
    'SPAN_COLUMNS',
    'STREAM_KINDS',
    'TIMINGS',
    'Dataset',
    'EventKind',
    'Float32Array',
    'Int64Array',
    'Level',
    'Recording',
    'RecordingEntry',
    'Role',
    'Stream',
    'StreamKind',
    'Timing',
    'UInt64Array',
    'card_json',
    'dataset',
]
