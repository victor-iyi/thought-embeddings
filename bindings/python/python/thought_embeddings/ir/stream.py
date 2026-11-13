"""One stream of a THE-IR recording as a typed object: what it carries, its rate, its channels and its montage.

Example:
    >>> eeg = recording.streams[0]
    >>> eeg.name, eeg.kind, eeg.parts
    ('eeg', 'neural', (11, 3, 4))
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import cast

from .layout import StreamKind, _Record


@dataclass(frozen=True, slots=True)
class Stream:
    """One stream of a recording: a sampled signal with its channels.

    Attributes:
        name (str): The stream's name (`'eeg'`, `'gaze'`), unique in its recording.
        kind (StreamKind): What it carries: one of `STREAM_KINDS`.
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
    kind: StreamKind
    rate_hz: float
    rate_source: str
    channels: tuple[str, ...]
    # Mappings cannot be hashed; leaving this one out of the hash keeps the hash consistent with equality, which
    # uses it.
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
            kind=cast(StreamKind, str(record['kind'])),
            rate_hz=float(cast(float, record['rate_hz'])),
            rate_source=str(record['rate_source']),
            channels=tuple(str(channel['name']) for channel in channels),
            montage=MappingProxyType(dict(montage)),
            parts=tuple(int(cast(int, rows)) for rows in cast(list[object], record['parts'])),
            rows=int(cast(int, record['rows'])),
            spans=int(cast(int, record['spans'])),
        )


__all__ = ['Stream']
