"""THE-IR datasets and recordings as typed objects, with zero-copy NumPy readers for every table.

Rust opens and checks each artifact once (shapes, row references, span bounds, text ids); every table is then an NPY
file that `numpy.load(path, mmap_mode='r')` maps without a copy, read-only because the store's files are immutable.
NumPy is imported by the first reader that needs it, so `import thought_embeddings` stays cheap.

Example:
    >>> import thought_embeddings
    >>> dataset = thought_embeddings.ir.dataset(thought_embeddings.Store(), 'zuco1')
    >>> recording = dataset.recording(0)
    >>> [(event, samples.shape) for event, samples in recording.epochs('sentence', 'eeg')]
    [(0, (6, 105)), (7, (5, 105))]
"""

import json
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, cast

from .._native import ir as _native
from ..store import Store

# NumPy costs most of `import thought_embeddings`; annotations and `type` aliases are lazy, so only the readers import
# it at run time.
if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

type EventKind = Literal['sentence', 'word', 'fixation', 'word_onset', 'trial']
"""What an event is; see `EVENT_KINDS` for the codes."""

type Level = Literal['passage', 'sentence', 'word', 'label', 'character', 'phoneme']
"""The level of a text unit."""

type Float32Array = npt.NDArray[np.float32]
"""A float32 array: a read-only memory map or a view of one."""

type Int64Array = npt.NDArray[np.int64]
"""An int64 table: a read-only memory map."""

type UInt64Array = npt.NDArray[np.uint64]
"""A uint64 table: a read-only memory map."""

# The native module's JSON-shaped records; every key is read once, here, into typed fields.
type _Record = Mapping[str, object]
"""One record of the native module: a JSON object decoded into Python values."""

IR_VERSION: Final[int] = _native.IR_VERSION
"""The IR version this package reads."""

type Timing = Literal[
    'unknown', 'eye_tracker', 'trigger', 'photodiode', 'forced_alignment', 'manual', 'derived', 'interpolated'
]
"""How the source knows when an event happened; see `TIMINGS` for the codes."""

type Role = Literal['sole', 'attended', 'unattended', 'mixture', 'distractor']
"""An event's part among concurrent stimuli; see `ROLES` for the codes."""

EVENT_KINDS: Final[tuple[EventKind, ...]] = cast(tuple[EventKind, ...], tuple(_native.EVENT_KINDS))
"""Event kinds, indexed by the code in the event table's `kind` column."""

LEVELS: Final[tuple[Level, ...]] = cast(tuple[Level, ...], tuple(_native.LEVELS))
"""Text levels, indexed by the code in the unit table's `level` column."""

TIMINGS: Final[tuple[Timing, ...]] = cast(tuple[Timing, ...], tuple(_native.TIMINGS))
"""Timing kinds, indexed by the code in the event table's `timing` column."""

ROLES: Final[tuple[Role, ...]] = cast(tuple[Role, ...], tuple(_native.ROLES))
"""Roles, indexed by the code in the event table's `role` column."""

CAPABILITIES: Final[tuple[str, ...]] = tuple(_native.CAPABILITIES)
"""Every capability a dataset can have, by dotted name (`'text.sentence'`, `'neural.fixation'`, ...)."""

SPAN_COLUMNS: Final[tuple[str, ...]] = tuple(_native.SPAN_COLUMNS)
"""Column names of `Recording.spans()`: `part`, `start`, `rows`, `start_ns`."""

EVENT_COLUMNS: Final[tuple[str, ...]] = tuple(_native.EVENT_COLUMNS)
"""Column names of `Recording.events()`: `kind`, `parent`, `word_index`, `ordinal`, `timing`, `role`."""

EVENT_TEXT_COLUMNS: Final[tuple[str, ...]] = tuple(_native.EVENT_TEXT_COLUMNS)
"""Column names of `Recording.event_texts()`: `text`, `word`."""

EXTENT_COLUMNS: Final[tuple[str, ...]] = tuple(_native.EXTENT_COLUMNS)
"""Column names of `Recording.extents()`: `event`, `stream`, `span`, `onset`, `duration`."""

NONE: Final[int] = _native.NONE
"""Marks an absent row reference in the int64 tables."""

NO_TEXT: Final[int] = _native.NO_TEXT
"""Marks an absent text in the event text table."""

_SPAN: Final[Mapping[str, int]] = MappingProxyType({name: i for i, name in enumerate(SPAN_COLUMNS)})
"""Column index of each span-table column, by name."""

_EVENT: Final[Mapping[str, int]] = MappingProxyType({name: i for i, name in enumerate(EVENT_COLUMNS)})
"""Column index of each event-table column, by name."""

_EXTENT: Final[Mapping[str, int]] = MappingProxyType({name: i for i, name in enumerate(EXTENT_COLUMNS)})
"""Column index of each extent-table column, by name."""


def _map(path: Path) -> npt.NDArray[np.generic]:
    """Maps one NPY file read-only, importing NumPy on first use."""
    import numpy as np  # noqa: PLC0415 -- deferred so `import thought_embeddings` does not pay for NumPy

    return np.load(path, mmap_mode='r')


def _part_path(stream: str, part: int) -> str:
    """The path of one part file of a stream, relative to the recording's directory."""
    return f'streams/{stream}/part-{part}.npy'


def _spans_path(stream: str) -> str:
    """The path of a stream's span table, relative to the recording's directory."""
    return f'streams/{stream}/spans.npy'


@dataclass(frozen=True, slots=True)
class Stream:
    """One stream of a recording: a sampled signal with its channels.

    Attributes:
        name (str): The stream's name (`'eeg'`, `'gaze'`), unique in its recording.
        kind (str): `'neural'`, `'gaze'`, `'audio'` or `'auxiliary'`.
        rate_hz (float): Samples per second.
        rate_source (str): Where the rate comes from: the source's header, its documentation, or a measurement.
        channels (tuple[str, ...]): Channel names, one per sample column.
        montage (Mapping[str, object]): The montage as the IR stores it: name, frame, positions source, channels.
        parts (tuple[int, ...]): Rows of each part file.
        rows (int): Sample rows covered by spans.
        spans (int): Spans.

    Example:
        >>> eeg = recording.streams[recording.stream_index('eeg')]
        >>> eeg.kind, eeg.rate_hz, len(eeg.channels), eeg.spans
        ('neural', 500.0, 105, 4)
    """

    name: str
    kind: str
    rate_hz: float
    rate_source: str
    channels: tuple[str, ...]
    # Mappings cannot be hashed; leaving this one out of the hash keeps the hash consistent with equality, which uses it.
    montage: Mapping[str, object] = field(hash=False)
    parts: tuple[int, ...]
    rows: int
    spans: int

    @staticmethod
    def _from(record: _Record) -> Stream:
        """Builds a stream from one entry of the native recording record's `streams`."""
        montage = cast(_Record, record['montage'])
        channels = cast(list[_Record], montage['channels'])

        return Stream(
            name=str(record['name']),
            kind=str(record['kind']),
            rate_hz=float(cast(float, record['rate_hz'])),
            rate_source=str(record['rate_source']),
            channels=tuple(str(channel['name']) for channel in channels),
            montage=MappingProxyType(dict(montage)),
            parts=tuple(int(cast(int, rows)) for rows in cast(list[object], record['parts'])),
            rows=int(cast(int, record['rows'])),
            spans=int(cast(int, record['spans'])),
        )


@dataclass(frozen=True, slots=True)
class Recording:
    """One recording (a subject, session, task and run), opened and checked; every table maps without a copy.

    Two recordings are equal, and hash equal, when they describe the same artifact; the memory maps they hold play no
    part.

    Attributes:
        root (Path): The recording artifact's directory.
        dataset (str): The dataset id.
        subject (str): The subject's code.
        session (str | None): The session, if the source has sessions.
        task (str): The task or condition.
        run (str | None): The run, if the source has runs.
        streams (tuple[Stream, ...]): The streams, in index order.
        feature_names (tuple[str, ...]): Feature column names of `features()`.
        meta (Mapping[str, object]): The whole description (`recording.json`), provenance and omissions included.

    Example:
        >>> recording = dataset.recording(0)
        >>> fixations = recording.extents_of('fixation', 'eeg')
        >>> recording.extent(fixations[0]).shape
        (3, 105)
    """

    root: Path
    dataset: str
    subject: str
    session: str | None
    task: str
    run: str | None
    streams: tuple[Stream, ...]
    feature_names: tuple[str, ...]
    # Mappings cannot be hashed; leaving this one out of the hash keeps the hash consistent with equality, which uses it.
    meta: Mapping[str, object] = field(repr=False, hash=False)
    # One memory map per file for the recording's lifetime: re-mapping a part on every epoch costs more than reading it.
    # Keyed by the path relative to `root`, so a lookup builds no `Path`.
    _maps: dict[str, npt.NDArray[np.generic]] = field(default_factory=dict, repr=False, compare=False)

    @staticmethod
    def open(path: str | PathLike[str]) -> Recording:
        """Opens a recording artifact directory, checking every invariant in Rust first.

        Args:
            path (str | PathLike[str]): The recording's directory.

        Returns:
            Recording: The opened recording.

        Raises:
            IrError: The directory is not a valid recording: a file is missing or malformed, or an invariant fails.

        Example:
            >>> thought_embeddings.ir.Recording.open(recording.root) == recording
            True
        """
        return Recording._from(cast(_Record, _native.open_recording(Path(path))))

    @staticmethod
    def _from(record: _Record) -> Recording:
        """Builds a recording from the native module's record of an opened recording."""
        identity = cast(_Record, record['id'])
        session = identity.get('session')
        run = identity.get('run')

        return Recording(
            root=Path(str(record['root'])),
            dataset=str(identity['dataset']),
            subject=str(identity['subject']),
            session=None if session is None else str(session),
            task=str(identity['task']),
            run=None if run is None else str(run),
            streams=tuple(Stream._from(stream) for stream in cast(list[_Record], record['streams'])),
            feature_names=tuple(str(feature['name']) for feature in cast(list[_Record], record['features'])),
            meta=MappingProxyType(dict(record)),
        )

    def _load(self, relative: str) -> npt.NDArray[np.generic]:
        """Maps the file at `relative` (inside `root`) once, then serves the same read-only map."""
        if (found := self._maps.get(relative)) is None:
            found = self._maps[relative] = _map(self.root / relative)

        return found

    def stream_index(self, name: str) -> int:
        """The index of the stream called `name`.

        Args:
            name (str): The stream's name.

        Returns:
            int: Its index, as the extent table's `stream` column stores it.

        Raises:
            KeyError: The recording has no such stream.

        Example:
            >>> recording.stream_index('eeg'), recording.stream_index('gaze')
            (0, 1)
        """
        for index, stream in enumerate(self.streams):
            if stream.name == name:
                return index

        raise KeyError(f'{self.subject}/{self.task} has no stream {name!r}; it has {[s.name for s in self.streams]}')

    def part(self, stream: str, part: int = 0) -> Float32Array:
        """One part of a stream's samples, `(rows, channels)` time-major, read-only, without a copy.

        Args:
            stream (str): The stream's name.
            part (int): The part, from 0 to `len(Stream.parts) - 1`.

        Returns:
            Float32Array: The memory-mapped samples.

        Raises:
            KeyError: The recording has no such stream.
            FileNotFoundError: The stream has no such part.

        Example:
            >>> recording.part('eeg', 0).shape
            (11, 105)
        """
        self.stream_index(stream)

        return cast(Float32Array, self._load(_part_path(stream, part)))

    def spans(self, stream: str) -> Int64Array:
        """A stream's spans, `(spans, 4)`, columns `SPAN_COLUMNS`; a span is a run of contiguous rows of one part.

        Args:
            stream (str): The stream's name.

        Returns:
            Int64Array: The memory-mapped span table.

        Raises:
            KeyError: The recording has no such stream.

        Example:
            >>> recording.spans('eeg')[1].tolist()  # part, start, rows, start_ns (-1: unknown)
            [0, 6, 5, -1]
        """
        self.stream_index(stream)

        return cast(Int64Array, self._load(_spans_path(stream)))

    def span(self, stream: str, span: int) -> Float32Array:
        """The samples of one span, `(rows, channels)`, a read-only view.

        Args:
            stream (str): The stream's name.
            span (int): The span's row in `spans(stream)`; negative counts from the end.

        Returns:
            Float32Array: A view into the span's part.

        Raises:
            KeyError: The recording has no such stream.
            IndexError: The stream has no such span.

        Example:
            >>> recording.span('eeg', 1).shape
            (5, 105)
        """
        located = self.spans(stream)[span].tolist()
        start = located[_SPAN['start']]

        return self.part(stream, located[_SPAN['part']])[start : start + located[_SPAN['rows']]]

    def events(self) -> Int64Array:
        """Event rows, `(events, 6)`, columns `EVENT_COLUMNS`; parents always precede children.

        Returns:
            Int64Array: The memory-mapped event table.

        Example:
            >>> events = recording.events()
            >>> events.shape[1] == len(thought_embeddings.ir.EVENT_COLUMNS)
            True
        """
        return cast(Int64Array, self._load(_native.EVENTS_PATH))

    def event_texts(self) -> UInt64Array:
        """The text and word each event presents, `(events, 2)` content ids, `NO_TEXT` where none.

        Returns:
            UInt64Array: The memory-mapped event text table, one row per row of `events()`.

        Example:
            >>> recording.event_texts().shape == (len(recording.events()), 2)
            True
        """
        return cast(UInt64Array, self._load(_native.EVENT_TEXTS_PATH))

    def extents(self) -> Int64Array:
        """Where events lie in the streams, `(extents, 5)`, columns `EXTENT_COLUMNS`.

        `onset` and `duration` count rows from the start of the extent's span.

        Returns:
            Int64Array: The memory-mapped extent table.

        Example:
            >>> recording.extents()[0].tolist()  # event, stream, span, onset, duration
            [0, 0, 0, 0, 6]
        """
        return cast(Int64Array, self._load(_native.EXTENTS_PATH))

    def features(self) -> Float32Array | None:
        """Per-event feature values, NaN where an event has none.

        Returns:
            Float32Array | None: The memory-mapped feature table, `(events, len(feature_names))`, or None when the
                recording declares no features.

        Example:
            >>> recording.feature_names, recording.features().shape
            (('nFixations', 'FFD'), (13, 2))
        """
        if not self.feature_names:
            return None

        return cast(Float32Array, self._load(_native.FEATURES_PATH))

    def extent(self, row: npt.ArrayLike) -> Float32Array:
        """The samples one extent covers, `(duration, channels)`, a read-only view.

        Args:
            row (npt.ArrayLike): One row of `extents()`.

        Returns:
            Float32Array: A view into the extent's part.

        Raises:
            IndexError: The row names a stream or span the recording does not have; a negative stream or span code
                is refused, never counted from the end.

        Example:
            >>> recording.extent(recording.extents()[0]).shape
            (6, 105)
        """
        import numpy as np  # noqa: PLC0415 -- deferred so `import thought_embeddings` does not pay for NumPy

        values = np.asarray(row, dtype=np.int64).tolist()
        stream_code, span_code = values[_EXTENT['stream']], values[_EXTENT['span']]

        # A table row stores codes, not Python indices: -1 must not quietly name the last stream or span.
        if stream_code < 0 or span_code < 0:
            raise IndexError(
                f'extent row {values} names stream {stream_code}, span {span_code}; codes are never negative'
            )

        stream = self.streams[stream_code].name
        located = self.spans(stream)[span_code].tolist()
        onset = located[_SPAN['start']] + values[_EXTENT['onset']]

        return self.part(stream, located[_SPAN['part']])[onset : onset + values[_EXTENT['duration']]]

    def extents_of(self, kind: EventKind, stream: str) -> Int64Array:
        """The extents in one stream of every event of one kind, in event order; an event's several in table order.

        Args:
            kind (EventKind): The event kind.
            stream (str): The stream's name.

        Returns:
            Int64Array: The matching rows of `extents()` (a copy of those rows only).

        Raises:
            KeyError: The recording has no such stream.
            ValueError: `kind` is not one of `EVENT_KINDS`.

        Example:
            >>> recording.extents_of('fixation', 'eeg')[:, 0].tolist()  # their event rows; 9 is stored in two places
            [2, 4, 9, 9, 11]
        """
        if kind not in EVENT_KINDS:
            raise ValueError(f'unknown event kind {kind!r}; the kinds are {", ".join(EVENT_KINDS)}')

        extents = self.extents()
        events = self.events()
        code = EVENT_KINDS.index(kind)
        import numpy as np  # noqa: PLC0415 -- deferred so `import thought_embeddings` does not pay for NumPy

        rows = extents[extents[:, _EXTENT['stream']] == self.stream_index(stream)]
        rows = rows[events[rows[:, _EXTENT['event']], _EVENT['kind']] == code]

        # THE-IR orders a table by nothing but writing: a stable sort by event puts an event's extents together and
        # keeps them in table order, the order they read end to end in. Indexing returns a fresh contiguous array.
        return cast(Int64Array, rows[np.argsort(rows[:, _EXTENT['event']], kind='stable')])

    def epochs(self, kind: EventKind, stream: str) -> Iterator[tuple[int, Float32Array]]:
        """Yields `(event row, samples)` for every event of `kind` with samples in `stream`, in event order.

        An event's samples are its extent's, a read-only view of the memory map; an event stored in several extents
        (a segment whose head and tail sit in two places) yields them laid end to end in table order, which is a copy.
        In ZuCo that is every prefix slice, about one fixation in 23: some 0.8 GB copied over ZuCo 1.0's fixations.

        Args:
            kind (EventKind): The event kind.
            stream (str): The stream's name.

        Yields:
            tuple[int, Float32Array]: The event's row and its samples, `(rows, channels)`.

        Raises:
            KeyError: The recording has no stream of that name.
            ValueError: `kind` is not one of `EVENT_KINDS`.

        Example:
            >>> [(event, samples.shape) for event, samples in recording.epochs('fixation', 'eeg')]
            [(2, (3, 105)), (4, (2, 105)), (9, (4, 105)), (11, (3, 105))]
        """
        import numpy as np  # noqa: PLC0415 -- deferred so `import thought_embeddings` does not pay for NumPy

        rows = self.extents_of(kind, stream)
        # Resolved once for the whole kind, not per epoch: the spans these rows use, gathered in one NumPy call, and
        # each part's map. Per epoch this leaves a few list lookups and one slice of a memory map.
        located = self.spans(stream)[rows[:, _EXTENT['span']]].tolist()
        parts: dict[int, Float32Array] = {}
        event_column, onset_column, duration_column = _EXTENT['event'], _EXTENT['onset'], _EXTENT['duration']
        part_column, start_column = _SPAN['part'], _SPAN['start']

        pieces: list[Float32Array] = []
        current = -1
        for row, span in zip(rows.tolist(), located, strict=True):
            part = span[part_column]
            if (samples := parts.get(part)) is None:
                samples = parts[part] = self.part(stream, part)
            onset = span[start_column] + row[onset_column]
            piece = samples[onset : onset + row[duration_column]]

            # `extents_of` puts an event's extents together, in table order.
            if row[event_column] != current and pieces:
                yield current, pieces[0] if len(pieces) == 1 else cast(Float32Array, np.concatenate(pieces))
                pieces = []
            current = row[event_column]
            pieces.append(piece)
        if pieces:
            yield current, pieces[0] if len(pieces) == 1 else cast(Float32Array, np.concatenate(pieces))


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
    # Mappings cannot be hashed; leaving this one out of the hash keeps the hash consistent with equality, which uses it.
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
    # Mappings cannot be hashed; leaving this one out of the hash keeps the hash consistent with equality, which uses it.
    card: Mapping[str, object] = field(hash=False)
    verified: bool
    verification: str
    capabilities: frozenset[str]
    subjects: tuple[str, ...]
    tasks: tuple[str, ...]
    recordings: tuple[RecordingEntry, ...]
    # Mappings cannot be hashed; leaving this one out of the hash keeps the hash consistent with equality, which uses it.
    index: Mapping[str, object] = field(repr=False, hash=False)
    # The texts, decoded on the first `texts()` call and published here whole, in one attribute store, so a concurrent
    # caller sees either None or the complete mapping, never a partial one; None (not emptiness) means "not decoded",
    # so a dataset without texts is decoded once too.
    _texts: Mapping[int, tuple[Level, str]] | None = field(default=None, init=False, repr=False, compare=False)
    # Serialises the first decode, so concurrent first callers decode once and all get the same mapping.
    _texts_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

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

        Args:
            index (int): The recording's position in `recordings`; negative counts from the end.

        Returns:
            Recording: The opened recording.

        Raises:
            IndexError: The dataset has no such recording.
            ValueError: The dataset was opened from a bare directory, so recording roots are unknown.
            IrError: The recording's artifact fails its checks.

        Example:
            >>> dataset.recording(-1).subject == dataset.recordings[-1].subject
            True
        """
        root = self.recordings[index].root
        if root is None:
            raise ValueError(f'{self.id} was opened without a store; use thought_embeddings.ir.dataset(store, id)')

        return Recording.open(root)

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
            data = bytes(_map(self.root / _native.TEXT_BYTES_PATH))
            # `tolist()` turns the table into Python ints in one C call; indexing NumPy scalars per field costs twice
            # as much on a large table.
            texts = MappingProxyType(
                {
                    uid: (LEVELS[level], data[start : start + length].decode())
                    for uid, level, start, length in units.tolist()
                }
            )
            # A frozen dataclass refuses plain assignment; the cache is not part of its identity.
            object.__setattr__(self, '_texts', texts)

        return texts

    def missing(self, required: list[str]) -> list[str]:
        """The capabilities in `required` the dataset lacks; an entry `a|b` is met by either.

        Args:
            required (list[str]): Capability names, as an experiment's `requires` lists them.

        Returns:
            list[str]: The requirements not met, in order.

        Example:
            >>> dataset.missing(['text.sentence', 'neural.trial', 'neural.word_onset|neural.fixation'])
            ['neural.trial']
        """
        return [need for need in required if not any(option in self.capabilities for option in need.split('|'))]


def dataset(store: Store, dataset_id: str) -> Dataset | None:
    """Reads the dataset pinned in `store`, with every recording resolved and checked.

    Args:
        store (Store): The store the dataset was built into.
        dataset_id (str): The dataset id, such as `'zuco1'`.

    Returns:
        Dataset | None: The dataset, or None if it was never built into this store.

    Raises:
        IrError: The pinned index or one of its recordings cannot be read or fails its checks.
        StoreError: The store failed.

    Example:
        >>> zuco = thought_embeddings.ir.dataset(thought_embeddings.Store(), 'zuco1')
        >>> [(entry.subject, entry.task) for entry in zuco.recordings]
        [('ZAA', 'NR'), ('ZAB', 'SR')]
    """
    record = _native.dataset_index(store, dataset_id)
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
