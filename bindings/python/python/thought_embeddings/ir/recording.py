"""THE-IR recordings as typed objects, with zero-copy NumPy readers for every table.

Rust opens and checks each artifact once (shapes, row references, span bounds, text ids); every table is then an NPY
file that `numpy.load(path, mmap_mode='r')` maps without a copy, read-only because the store's files are immutable.
NumPy is imported by the first reader that needs it, so `import thought_embeddings` stays cheap.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

from .._native import ir as _native
from .layout import (
    _EVENT,
    _EXTENT,
    _SPAN,
    EVENT_KINDS,
    NO_TEXT,
    EventKind,
    Float32Array,
    Int64Array,
    UInt64Array,
    _group_rows,
    _map,
    _part_path,
    _Record,
    _spans_path,
)
from .stream import Stream

# NumPy costs most of `import thought_embeddings`; annotations and `type` aliases are lazy, so only the readers import
# it at run time.
if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt


# `weakref_slot`: a dataset keeps the recordings it opened only while a caller holds them.
@dataclass(frozen=True, slots=True, weakref_slot=True)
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
    # Mappings cannot be hashed; leaving this one out of the hash keeps the hash consistent with equality, which
    # uses it.
    meta: Mapping[str, object] = field(repr=False, hash=False)
    # One memory map per file for the recording's lifetime: re-mapping a part on every epoch costs more than reading
    # it. Keyed by the path relative to `root`, so a lookup builds no `Path`.
    _maps: dict[str, npt.NDArray[np.generic]] = field(default_factory=dict, repr=False, compare=False)
    # The same maps as plain arrays, for the readers that cut many small pieces: slicing a `numpy.memmap` runs
    # Python code on every slice (its `__getitem__` and `__array_finalize__`), slicing a plain view of it does not.
    _views: dict[str, npt.NDArray[np.generic]] = field(default_factory=dict, repr=False, compare=False)

    # Rows grouped by the event they name, sorted once on first use: `'children'` groups the event table by parent,
    # `'extents'` the extent table by event. A lookup of one event then reads only that event's rows.
    _groups: dict[str, tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]] = field(
        default_factory=dict, repr=False, compare=False
    )

    # Each stream's index by name: every reader looks its stream up, so the lookup is a dictionary's, not a scan.
    _stream_indices: Mapping[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Indexes the streams by name."""
        # A frozen dataclass refuses plain assignment; the lookup is derived from `streams`, not part of its identity.
        object.__setattr__(self, '_stream_indices', {stream.name: index for index, stream in enumerate(self.streams)})

    @staticmethod
    def open(path: str | PathLike[str]) -> Recording:
        """Opens a recording artifact directory, checking every invariant in Rust first.

        Args:
            path (str | PathLike[str]): The recording's directory.

        Returns:
            Recording: The opened recording.

        Raises:
            IrError: The directory is not a valid recording: a file is missing or malformed, or an invariant fails.
            StoreError: A table could not be mapped.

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

    def _view(self, relative: str) -> npt.NDArray[np.generic]:
        """The file at `relative` as a plain read-only array over its one map, made once: what the readers slice."""
        if (found := self._views.get(relative)) is None:
            import numpy as np  # noqa: PLC0415 -- deferred so `import thought_embeddings` does not pay for NumPy

            # No copy: `asarray` only drops the `memmap` subclass, and the view keeps the map alive.
            found = self._views[relative] = np.asarray(self._load(relative))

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
        if (index := self._stream_indices.get(name)) is None:
            raise KeyError(
                f'{self.subject}/{self.task} has no stream {name!r}; it has {[s.name for s in self.streams]}'
            )

        return index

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
        """A stream's spans, `(spans, len(SPAN_COLUMNS))`; a span is a run of contiguous rows of one part.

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
        self.stream_index(stream)

        located = self._view(_spans_path(stream))[span].tolist()
        start = located[_SPAN['start']]
        samples = cast(Float32Array, self._view(_part_path(stream, located[_SPAN['part']])))

        return samples[start : start + located[_SPAN['rows']]]

    def events(self) -> Int64Array:
        """Event rows, `(events, len(EVENT_COLUMNS))`; parents always precede children.

        Returns:
            Int64Array: The memory-mapped event table.

        Example:
            >>> events = recording.events()
            >>> events.shape[1] == len(thought_embeddings.ir.EVENT_COLUMNS)
            True
        """
        return cast(Int64Array, self._load(_native.EVENTS_PATH))

    def event_texts(self) -> UInt64Array:
        """The text and word each event presents as content ids, `(events, len(EVENT_TEXT_COLUMNS))`; `NO_TEXT` if none.

        Returns:
            UInt64Array: The memory-mapped event text table, one row per row of `events()`.

        Example:
            >>> recording.event_texts().shape == (len(recording.events()), 2)
            True
        """
        return cast(UInt64Array, self._load(_native.EVENT_TEXTS_PATH))

    def extents(self) -> Int64Array:
        """Where events lie in the streams, `(extents, len(EXTENT_COLUMNS))`.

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

        return self._cut(np.asarray(row, dtype=np.int64).tolist())

    def _cut(self, values: list[int]) -> Float32Array:
        """The samples the extent row `values` covers, as `extent` returns them."""
        stream_code, span_code = values[_EXTENT['stream']], values[_EXTENT['span']]

        # A table row stores codes, not Python indices: -1 must not quietly name the last stream or span.
        if stream_code < 0 or span_code < 0:
            raise IndexError(
                f'extent row {values} names stream {stream_code}, span {span_code}; codes are never negative'
            )

        stream = self.streams[stream_code].name
        located = self._view(_spans_path(stream))[span_code].tolist()
        onset = located[_SPAN['start']] + values[_EXTENT['onset']]
        samples = cast(Float32Array, self._view(_part_path(stream, located[_SPAN['part']])))

        return samples[onset : onset + values[_EXTENT['duration']]]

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

        import numpy as np  # noqa: PLC0415 -- deferred so `import thought_embeddings` does not pay for NumPy

        extents = self.extents()
        events = self.events()
        code = EVENT_KINDS.index(kind)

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
        # each part as a plain view of its map. Per epoch this leaves a few list lookups and one slice made in C.
        located = self.spans(stream)[rows[:, _EXTENT['span']]].tolist()
        parts: dict[int, Float32Array] = {}
        event_column, onset_column, duration_column = _EXTENT['event'], _EXTENT['onset'], _EXTENT['duration']
        part_column, start_column = _SPAN['part'], _SPAN['start']

        pieces: list[Float32Array] = []
        current = -1

        for row, span in zip(rows.tolist(), located, strict=True):
            part = span[part_column]

            if (samples := parts.get(part)) is None:
                samples = parts[part] = cast(Float32Array, self._view(_part_path(stream, part)))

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

    def _event_row(self, event: int) -> int:
        """Checks that `event` is a row of `events()` and returns it; a negative row is refused, as a code would be."""
        if not 0 <= event < len(self.events()):
            raise IndexError(f'{self.subject}/{self.task} has no event {event}; it has {len(self.events())} events')

        return event

    def _grouped(self, name: str) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
        """The rows of the event table by parent (`'children'`) or of the extent table by event (`'extents'`)."""
        if (found := self._groups.get(name)) is None:
            events = self.events()
            keys = events[:, _EVENT['parent']] if name == 'children' else self.extents()[:, _EXTENT['event']]
            found = self._groups[name] = _group_rows(cast(Int64Array, keys), len(events))

        return found

    def epoch(self, event: int, stream: str) -> Float32Array | None:
        """The samples of one event in `stream`: what `epochs` yields for it, without walking every event of its kind.

        The first call sorts the extent table by event, once per recording; every call then reads only the event's
        own extents.

        Args:
            event (int): The event's row in `events()`.
            stream (str): The stream's name.

        Returns:
            Float32Array | None: The samples, `(rows, channels)`: a read-only view, or a copy when the event is stored
                in several extents; None when the event has no samples in the stream.

        Raises:
            KeyError: The recording has no stream of that name.
            IndexError: The recording has no such event.

        Example:
            >>> recording.epoch(0, 'eeg').shape, recording.epoch(0, 'gaze') is None
            ((6, 105), True)
        """
        row, code = self._event_row(event), self.stream_index(stream)
        order, starts = self._grouped('extents')

        # The group keeps table order, the order an event's several extents read end to end in.
        mine = self._view(_native.EXTENTS_PATH)[order[starts[row] : starts[row + 1]]].tolist()
        pieces = [self._cut(extent) for extent in mine if extent[_EXTENT['stream']] == code]

        if not pieces:
            return None

        if len(pieces) == 1:
            return pieces[0]

        import numpy as np  # noqa: PLC0415 -- deferred so `import thought_embeddings` does not pay for NumPy

        return cast(Float32Array, np.concatenate(pieces))

    def children(self, event: int) -> list[int]:
        """The events whose parent is `event`, in event order: a sentence's words, a word's fixations.

        The first call sorts the event table by parent, once per recording; every call then reads only its answer.

        Args:
            event (int): The parent's row in `events()`.

        Returns:
            list[int]: The children's rows; empty when the event has none.

        Raises:
            IndexError: The recording has no such event.

        Example:
            >>> recording.children(0), recording.children(1)
            ([1, 6], [2, 3, 4, 5])
        """
        row = self._event_row(event)
        order, starts = self._grouped('children')

        return order[starts[row] : starts[row + 1]].tolist()

    def text(self, event: int) -> int:
        """The content id of what one event presents: its word when it has one, else its text.

        A sentence or a trial presents a text; a word, and a fixation on it, also name the word. `Dataset.texts()`
        maps the id to its level and text.

        Args:
            event (int): The event's row in `events()`.

        Returns:
            int: The content id, or `NO_TEXT` when the event presents neither.

        Raises:
            IndexError: The recording has no such event.

        Example:
            >>> dataset.texts()[recording.text(0)], dataset.texts()[recording.text(1)]
            (('sentence', 'The cat'), ('word', 'The'))
        """
        text, word = self._view(_native.EVENT_TEXTS_PATH)[self._event_row(event)].tolist()

        return text if word == NO_TEXT else word


__all__ = ['Recording', 'Stream']
