"""One stream of a THE-IR recording as a typed object: what it carries, its rate, its channels and its montage.

Example:
    >>> eeg = recording.streams[0]
    >>> eeg.name, eeg.kind, eeg.parts
    ('eeg', 'neural', (11, 3, 4))
"""

from dataclasses import dataclass, field

from .layout import MontageRecord, StreamKind, StreamRecord


@dataclass(frozen=True, slots=True)
class Stream:
    """One stream of a recording: a sampled signal with its channels.

    Attributes:
        name (str): The stream's name (`'eeg'`, `'gaze'`), unique in its recording.
        kind (StreamKind): What it carries: one of `STREAM_KINDS`.
        rate_hz (float): Samples per second.
        rate_source (str): Where the rate comes from: the source's header, its documentation, or a measurement.
        channels (tuple[str, ...]): Channel names, one per sample column.
        montage (MontageRecord): The montage as the IR stores it: name, frame, positions source, channels.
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
    montage: MontageRecord = field(hash=False)
    parts: tuple[int, ...]
    rows: int
    spans: int

    @staticmethod
    def _from(record: StreamRecord) -> Stream:
        """Builds a stream from one entry of the native recording record's `streams`."""
        montage = record['montage']

        return Stream(
            name=record['name'],
            kind=record['kind'],
            rate_hz=record['rate_hz'],
            rate_source=record['rate_source'],
            channels=tuple(channel['name'] for channel in montage['channels']),
            montage=montage,
            parts=tuple(record['parts']),
            rows=record['rows'],
            spans=record['spans'],
        )


__all__ = ['Stream']
