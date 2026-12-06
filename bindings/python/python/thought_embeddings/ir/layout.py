"""THE-IR's layout as the Python readers use it: the closed sets, the table columns and the read-only NPY map.

Every constant comes from the Rust layout through the native module, so `Recording` and `Dataset` index the tables by
the names and codes the writers used.

Example:
    >>> from thought_embeddings.ir import layout
    >>> layout.EVENT_KINDS
    ('sentence', 'word', 'fixation', 'word_onset', 'trial')
    >>> layout.EXTENT_COLUMNS
    ('event', 'stream', 'span', 'onset', 'duration')
"""

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, NotRequired, TypedDict

from .._native import ir as _native

Access = _native.Access
Capability = _native.Capability
EventKind = _native.EventKind
Level = _native.Level
Modality = _native.Modality
Paradigm = _native.Paradigm
Role = _native.Role
StreamKind = _native.StreamKind
Timing = _native.Timing

# NumPy costs most of `import thought_embeddings`; annotations and `type` aliases are lazy, so only the readers import
# it at run time.
if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

type Float32Array = npt.NDArray[np.float32]
"""A float32 array: a read-only memory map or a view of one."""

type Int64Array = npt.NDArray[np.int64]
"""An int64 table: a read-only memory map."""

type UInt64Array = npt.NDArray[np.uint64]
"""A uint64 table: a read-only memory map."""

type ChannelKind = Literal[
    'eeg',
    'meg_mag',
    'meg_grad',
    'ieeg',
    'eog',
    'ecg',
    'emg',
    'ref',
    'gaze_x',
    'gaze_y',
    'pupil',
    'time',
    'audio',
    'misc',
]
"""What a channel measures, as a montage names it.

Example:
    >>> from typing import get_args
    >>> 'gaze_x' in get_args(ChannelKind.__value__)
    True
"""

type ChannelUnit = Literal['microvolt', 'volt', 'tesla', 'tesla_per_metre', 'pixel', 'millisecond', 'arbitrary']
"""The physical unit of a channel's samples.

Example:
    >>> from typing import get_args
    >>> get_args(ChannelUnit.__value__)[0]
    'microvolt'
"""

type ChannelStatus = Literal['good', 'bad', 'interpolated', 'unknown']
"""Whether a channel's samples can be used as they are.

Example:
    >>> from typing import get_args
    >>> get_args(ChannelStatus.__value__)
    ('good', 'bad', 'interpolated', 'unknown')
"""

type Frame = Literal['head_metres', 'head_unit_sphere', 'mni_metres']
"""The coordinate frame a montage's positions are given in.

Example:
    >>> from typing import get_args
    >>> 'mni_metres' in get_args(Frame.__value__)
    True
"""

type PositionsProvenance = Literal['digitised', 'template', 'inferred']
"""Where a montage's positions come from: measured on the subject, a standard template, or inferred.

Example:
    >>> from typing import get_args
    >>> get_args(PositionsProvenance.__value__)
    ('digitised', 'template', 'inferred')
"""


class ChannelRecord(TypedDict):
    """One channel of a montage, as the IR stores it.

    Attributes:
        name (str): The channel's name, one per sample column.
        kind (ChannelKind): What it measures.
        unit (ChannelUnit): Its samples' unit.
        position (list[float] | None): Its position `[x, y, z]` in the montage's frame, if known.
        orientation (list[float] | None): Its orientation, for a sensor that has one.
        status (ChannelStatus): Whether its samples can be used as they are.

    Example:
        >>> channel: ChannelRecord = {
        ...     'name': 'Cz', 'kind': 'eeg', 'unit': 'microvolt', 'position': None, 'orientation': None,
        ...     'status': 'good',
        ... }
        >>> channel['kind']
        'eeg'
    """

    name: str
    kind: ChannelKind
    unit: ChannelUnit
    position: list[float] | None
    orientation: list[float] | None
    status: ChannelStatus


class MontageRecord(TypedDict):
    """A stream's montage, as the IR stores it.

    Attributes:
        name (str): The montage's name.
        frame (Frame | None): The frame of its positions, if it has any.
        provenance (PositionsProvenance | None): Where its positions come from, if it has any.
        positions_source (str): The file or template the positions were read from, or `none`.
        reference (str | None): The reference the samples are expressed against, if known.
        channels (list[ChannelRecord]): Its channels, in column order.

    Example:
        >>> montage: MontageRecord = {
        ...     'name': 'demo', 'frame': None, 'provenance': None, 'positions_source': 'none', 'reference': None,
        ...     'channels': [],
        ... }
        >>> montage['positions_source']
        'none'
    """

    name: str
    frame: Frame | None
    provenance: PositionsProvenance | None
    positions_source: str
    reference: str | None
    channels: list[ChannelRecord]


class StreamRecord(TypedDict):
    """One stream of a recording's description (`recording.json`): what `Stream` is read from.

    Attributes:
        name (str): The stream's name, unique in its recording.
        kind (StreamKind): What it carries.
        rate_hz (float): Samples per second.
        rate_source (str): Where the rate comes from.
        montage (MontageRecord): Its montage.
        parts (list[int]): Rows of each part file.
        rows (int): Sample rows covered by spans.
        spans (int): Spans.

    Example:
        >>> stream: StreamRecord = {
        ...     'name': 'eeg', 'kind': 'neural', 'rate_hz': 500.0, 'rate_source': 'header', 'parts': [3], 'rows': 3,
        ...     'spans': 1, 'montage': {
        ...         'name': 'demo', 'frame': None, 'provenance': None, 'positions_source': 'none', 'reference': None,
        ...         'channels': [],
        ...     },
        ... }
        >>> stream['rate_hz']
        500.0
    """

    name: str
    kind: StreamKind
    rate_hz: float
    rate_source: str
    montage: MontageRecord
    parts: list[int]
    rows: int
    spans: int


class FeatureRecord(TypedDict):
    """One per-event feature column of a recording.

    Attributes:
        name (str): The feature's name, a column of `Recording.features()`.
        event (EventKind): The kind of event it describes.
        unit (str): Its unit, in words.
        description (str): What it measures.

    Example:
        >>> feature: FeatureRecord = {'name': 'FFD', 'event': 'word', 'unit': 'ms', 'description': 'first fixation'}
        >>> feature['event']
        'word'
    """

    name: str
    event: EventKind
    unit: str
    description: str


class OmissionRecord(TypedDict):
    """Something the lowering left out of a recording, and how often.

    Attributes:
        count (int): How many were left out.
        what (str): What was left out, and why.

    Example:
        >>> omission: OmissionRecord = {'count': 2, 'what': 'fixations without samples'}
        >>> omission['count']
        2
    """

    count: int
    what: str


class ProvenanceRecord(TypedDict):
    """Where a recording comes from: its adapter, its source and everything the lowering left out.

    Attributes:
        adapter (str): The adapter that lowered it.
        adapter_version (int): That adapter's version.
        source (str): The source it was lowered from.
        omissions (list[OmissionRecord]): Everything left out.
        notes (list[str]): Notes on the lowering.

    Example:
        >>> provenance: ProvenanceRecord = {
        ...     'adapter': 'demo', 'adapter_version': 1, 'source': 'S1.csv', 'omissions': [], 'notes': []
        ... }
        >>> provenance['adapter_version']
        1
    """

    adapter: str
    adapter_version: int
    source: str
    omissions: list[OmissionRecord]
    notes: list[str]


class RecordingIdRecord(TypedDict):
    """Who and what a recording is.

    Attributes:
        dataset (str): The dataset id.
        subject (str): The subject's code.
        session (str | None): The session, if the source has sessions.
        task (str): The task or condition.
        run (str | None): The run, if the source has runs.
        aggregate (bool): Whether it pools several subjects (a grand average), so it adds no subject.

    Example:
        >>> identity: RecordingIdRecord = {
        ...     'dataset': 'zuco1', 'subject': 'ZAB', 'session': None, 'task': 'NR', 'run': None, 'aggregate': False
        ... }
        >>> identity['subject']
        'ZAB'
    """

    dataset: str
    subject: str
    session: str | None
    task: str
    run: str | None
    aggregate: bool


class CountsRecord(TypedDict):
    """What a recording holds, counted.

    Attributes:
        events (dict[str, int]): Events by kind.
        extents (int): Extents.
        texts (dict[str, int]): Distinct texts by level.

    Example:
        >>> counts: CountsRecord = {'events': {'sentence': 3}, 'extents': 9, 'texts': {'sentence': 3}}
        >>> counts['events']['sentence']
        3
    """

    events: dict[str, int]
    extents: int
    texts: dict[str, int]


class EpochWindow(TypedDict):
    """The window of an epoched recording, in nanoseconds relative to each event's onset.

    Attributes:
        window_ns (list[int]): `[start, end]`, such as `[-50_000_000, 550_000_000]` for -50 to 550 ms.

    Example:
        >>> window: EpochWindow = {'window_ns': [-50_000_000, 550_000_000]}
        >>> window['window_ns'][1] // 1_000_000
        550
    """

    window_ns: list[int]


class Epoched(TypedDict):
    """The form of a recording released as fixed windows around events.

    Attributes:
        epoched (EpochWindow): The window.

    Example:
        >>> form: SignalForm = {'epoched': {'window_ns': [0, 1_000_000]}}
        >>> isinstance(form, dict) and 'epoched' in form
        True
    """

    epoched: EpochWindow


type SignalForm = Literal['continuous', 'segmented'] | Epoched
"""How a recording's samples come: long spans, stretches cut by the source, or fixed windows around events.

Example:
    >>> form: SignalForm = 'segmented'
    >>> form
    'segmented'
"""


class RecordingRecord(TypedDict):
    """A recording's description (`recording.json`) with its directory as `root`: what `Recording` is read from.

    Attributes:
        ir_version (int): The IR version it was written with.
        id (RecordingIdRecord): Who and what.
        form (SignalForm): How its samples come.
        streams (list[StreamRecord]): Its streams, in index order.
        features (list[FeatureRecord]): Its per-event feature columns.
        counts (CountsRecord): What it holds, counted.
        provenance (ProvenanceRecord): Where it comes from and what was left out.
        root (str): Its artifact directory.

    Example:
        >>> record: RecordingRecord = _native.open_recording(recording.root)
        >>> record['id']['subject'], record['form']
        ('ZAA', 'segmented')
    """

    ir_version: int
    id: RecordingIdRecord
    form: SignalForm
    streams: list[StreamRecord]
    features: list[FeatureRecord]
    counts: CountsRecord
    provenance: ProvenanceRecord
    root: str


class StreamSummaryRecord(TypedDict):
    """One stream of a recording as a dataset index summarises it.

    Attributes:
        name (str): The stream's name.
        kind (StreamKind): What it carries.
        rate_hz (float): Samples per second.
        channels (int): Its montage's channel count.
        rows (int): Sample rows covered by spans.

    Example:
        >>> summary: StreamSummaryRecord = {
        ...     'name': 'eeg', 'kind': 'neural', 'rate_hz': 500.0, 'channels': 105, 'rows': 9
        ... }
        >>> summary['channels']
        105
    """

    name: str
    kind: StreamKind
    rate_hz: float
    channels: int
    rows: int


class RecordingEntryRecord(TypedDict):
    """One recording of a dataset index: what `RecordingEntry` is read from.

    Attributes:
        key (str): The recording artifact's key.
        id (RecordingIdRecord): Who and what.
        streams (list[StreamSummaryRecord]): Its streams.
        events (dict[str, int]): Events by kind.
        root (NotRequired[str]): Its artifact directory, when the index was read through a store.

    Example:
        >>> entry: RecordingEntryRecord = {
        ...     'key': '00' * 32, 'streams': [], 'events': {'sentence': 3}, 'id': {
        ...         'dataset': 'zuco1', 'subject': 'ZAB', 'session': None, 'task': 'NR', 'run': None, 'aggregate': False
        ...     },
        ... }
        >>> 'root' in entry
        False
    """

    key: str
    id: RecordingIdRecord
    streams: list[StreamSummaryRecord]
    events: dict[str, int]
    root: NotRequired[str]


class CardRecord(TypedDict):
    """What a dataset is, as its card says: what `Dataset.card` holds.

    Attributes:
        id (str): The dataset id.
        name (str): Its name.
        version (str): The release it was lowered from.
        modality (Modality): What was recorded.
        paradigm (Paradigm): What the subjects did.
        languages (list[str]): The languages of its texts.
        citation (str): How to cite it.
        doi (str | None): Its DOI, if it has one.
        license (str): Its licence.
        access (Access): How it is obtained.
        url (str): Where it is published.
        preprocessing (list[str]): What the source already did to the data.
        adapter (str): The adapter that lowers it.
        adapter_version (int): That adapter's version.

    Example:
        >>> dataset.card['modality'], dataset.card['access']
        ('eeg', 'open')
    """

    id: str
    name: str
    version: str
    modality: Modality
    paradigm: Paradigm
    languages: list[str]
    citation: str
    doi: str | None
    license: str
    access: Access
    url: str
    preprocessing: list[str]
    adapter: str
    adapter_version: int


class DatasetIndexRecord(TypedDict):
    """A dataset's index (`dataset.json`) with its directory as `root`: what `Dataset` is read from.

    Attributes:
        ir_version (int): The IR version it was written with.
        card (CardRecord): What the dataset is.
        verified (bool): Whether the native parse passed its parity gate.
        verification (str): How it was verified, or why it is not.
        recordings (list[RecordingEntryRecord]): The recordings, sorted by subject, session, task and run.
        subjects (list[str]): Subjects with neural samples, sorted.
        tasks (list[str]): Tasks of every recording, sorted.
        capabilities (list[Capability]): What the data allows, sorted.
        texts (dict[str, int]): Distinct texts by level.
        shared_texts (int): Distinct texts presented with neural samples to two or more subjects.
        root (str): The dataset artifact's directory.
        key (NotRequired[str]): The dataset artifact's key, when the index was read through a store.

    Example:
        >>> record: DatasetIndexRecord = _native.open_dataset(dataset.root)
        >>> record['card']['id'], 'key' in record
        ('zuco1', False)
    """

    ir_version: int
    card: CardRecord
    verified: bool
    verification: str
    recordings: list[RecordingEntryRecord]
    subjects: list[str]
    tasks: list[str]
    capabilities: list[Capability]
    texts: dict[str, int]
    shared_texts: int
    root: str
    key: NotRequired[str]


IR_VERSION: Final[int] = _native.IR_VERSION
"""The IR version this package reads."""

EVENT_KINDS: Final[tuple[EventKind, ...]] = tuple(_native.EVENT_KINDS)
"""Event kinds, indexed by the code in the event table's `kind` column."""

LEVELS: Final[tuple[Level, ...]] = tuple(_native.LEVELS)
"""Text levels, indexed by the code in the unit table's `level` column."""

TIMINGS: Final[tuple[Timing, ...]] = tuple(_native.TIMINGS)
"""Timing kinds, indexed by the code in the event table's `timing` column."""

ROLES: Final[tuple[Role, ...]] = tuple(_native.ROLES)
"""Roles, indexed by the code in the event table's `role` column."""

STREAM_KINDS: Final[tuple[StreamKind, ...]] = tuple(_native.STREAM_KINDS)
"""Every stream kind, as `Stream.kind` names it."""

CAPABILITIES: Final[tuple[Capability, ...]] = tuple(_native.CAPABILITIES)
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


# One stable sort answers every later "which rows name this key" in the time of the answer, where a comparison of the
# whole column per question costs the table's length each time.
def _group_rows(keys: Int64Array, groups: int) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Groups a table's rows by a column of row references: `order[starts[k] : starts[k + 1]]` are the rows naming `k`.

    Args:
        keys (Int64Array): The column; a negative value (`NONE`) names no row and belongs to no group.
        groups (int): How many rows the column can name: the length of the table it points into.

    Returns:
        tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]: `order`, the table's rows sorted by key and, within one
            key, kept in table order; and `starts`, `groups + 1` offsets into it.

    Example:
        >>> import numpy as np
        >>> order, starts = _group_rows(np.array([-1, 0, 0, 2, 0]), 3)
        >>> [order[starts[key] : starts[key + 1]].tolist() for key in range(3)]
        [[1, 2, 4], [], [3]]
    """
    import numpy as np  # noqa: PLC0415 -- deferred so `import thought_embeddings` does not pay for NumPy

    order = np.argsort(keys, kind='stable')
    starts = np.searchsorted(keys[order], np.arange(groups + 1))

    return order, starts


__all__ = [
    'Access',
    'CAPABILITIES',
    'Capability',
    'CardRecord',
    'ChannelKind',
    'ChannelRecord',
    'ChannelStatus',
    'ChannelUnit',
    'CountsRecord',
    'DatasetIndexRecord',
    'EVENT_COLUMNS',
    'EVENT_KINDS',
    'EVENT_TEXT_COLUMNS',
    'EXTENT_COLUMNS',
    'EpochWindow',
    'Epoched',
    'EventKind',
    'FeatureRecord',
    'Float32Array',
    'Frame',
    'IR_VERSION',
    'Int64Array',
    'LEVELS',
    'Level',
    'Modality',
    'MontageRecord',
    'NONE',
    'NO_TEXT',
    'OmissionRecord',
    'Paradigm',
    'PositionsProvenance',
    'ProvenanceRecord',
    'ROLES',
    'RecordingEntryRecord',
    'RecordingIdRecord',
    'RecordingRecord',
    'Role',
    'SPAN_COLUMNS',
    'STREAM_KINDS',
    'SignalForm',
    'StreamKind',
    'StreamRecord',
    'StreamSummaryRecord',
    'TIMINGS',
    'Timing',
    'UInt64Array',
]
