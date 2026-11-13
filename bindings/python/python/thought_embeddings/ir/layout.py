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
from typing import TYPE_CHECKING, Final, Literal, cast

from .._native import ir as _native

# NumPy costs most of `import thought_embeddings`; annotations and `type` aliases are lazy, so only the readers import
# it at run time.
if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

type EventKind = Literal['sentence', 'word', 'fixation', 'word_onset', 'trial']
"""What an event is; see `EVENT_KINDS` for the codes."""

type Level = Literal['passage', 'sentence', 'word', 'label', 'character', 'phoneme']
"""The level of a text unit."""

type Timing = Literal[
    'unknown', 'eye_tracker', 'trigger', 'photodiode', 'forced_alignment', 'manual', 'derived', 'interpolated'
]
"""How the source knows when an event happened; see `TIMINGS` for the codes."""

type Role = Literal['sole', 'attended', 'unattended', 'mixture', 'distractor']
"""An event's part among concurrent stimuli; see `ROLES` for the codes."""

type StreamKind = Literal['neural', 'gaze', 'audio', 'auxiliary']
"""What a stream carries; only `'neural'` streams count towards a dataset's neural capabilities."""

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

EVENT_KINDS: Final[tuple[EventKind, ...]] = cast(tuple[EventKind, ...], tuple(_native.EVENT_KINDS))
"""Event kinds, indexed by the code in the event table's `kind` column."""

LEVELS: Final[tuple[Level, ...]] = cast(tuple[Level, ...], tuple(_native.LEVELS))
"""Text levels, indexed by the code in the unit table's `level` column."""

TIMINGS: Final[tuple[Timing, ...]] = cast(tuple[Timing, ...], tuple(_native.TIMINGS))
"""Timing kinds, indexed by the code in the event table's `timing` column."""

ROLES: Final[tuple[Role, ...]] = cast(tuple[Role, ...], tuple(_native.ROLES))
"""Roles, indexed by the code in the event table's `role` column."""

STREAM_KINDS: Final[tuple[StreamKind, ...]] = cast(tuple[StreamKind, ...], tuple(_native.STREAM_KINDS))
"""Every stream kind, as `Stream.kind` names it."""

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
    'EventKind',
    'Float32Array',
    'Int64Array',
    'Level',
    'Role',
    'StreamKind',
    'Timing',
    'UInt64Array',
]
