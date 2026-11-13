"""The L2 layout the ZuCo readers index by: dataset ids, reading tasks, segment kinds and table columns.

Every constant comes from the Rust layout through the native module, so `L2File` reads the tables by the names and
codes the writer used.

Example:
    >>> from thought_embeddings.data.zuco import layout
    >>> layout.SEGMENT_KINDS
    ('absent', 'slice', 'prefix_slice', 'own', 'other')
    >>> layout.SENTENCE_COLUMNS
    ('eeg_start', 'rows', 'has_raw')
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, cast

from ..._native import zuco as _native

# NumPy costs most of `import thought_embeddings`; annotations and `type` aliases are lazy, so only the readers import
# it at run time.
if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

type Dataset = Literal['zuco1', 'zuco2']
"""A dataset whose native parse is this layout: `'zuco1'` (ZuCo 1.0) or `'zuco2'` (ZuCo 2.0)."""

type Task = Literal['SR', 'NR', 'TSR']
"""A reading task: `'SR'` sentiment (ZuCo 1.0 only), `'NR'` natural reading, `'TSR'` task-specific (relation)
reading."""

type SegmentKind = Literal['absent', 'slice', 'prefix_slice', 'own', 'other']
"""How a fixation's EEG is stored; see `L2File.segment_eeg`."""

type EtKind = Literal['absent', 'samples', 'other']
"""How a fixation's eye tracking is stored; see `L2File.segment_et`."""

DATASETS: Final[tuple[Dataset, ...]] = cast(tuple[Dataset, ...], tuple(_native.DATASETS))
"""The datasets whose native parse is this layout."""

type SampleArray = npt.NDArray[np.float32] | npt.NDArray[np.float64]
"""A sample array in its file's precision (float32 for ZuCo 1.0, float64 for ZuCo 2.0): a read-only memory map or view
of one, unless documented as a copy."""

SEGMENT_KINDS: Final[tuple[SegmentKind, ...]] = cast(tuple[SegmentKind, ...], tuple(_native.SEGMENT_KINDS))
"""EEG segment kinds, indexed by the code in the segment table's `kind` column."""

ET_KINDS: Final[tuple[EtKind, ...]] = cast(tuple[EtKind, ...], tuple(_native.ET_KINDS))
"""Eye-tracking segment kinds, indexed by the code in the segment table's `et_kind` column."""

SENTENCE_COLUMNS: Final[tuple[str, ...]] = tuple(_native.SENTENCE_COLUMNS)
"""Column names of `L2File.sentence_table()`."""

SEGMENT_COLUMNS: Final[tuple[str, ...]] = tuple(_native.SEGMENT_COLUMNS)
"""Column names of `L2File.segment_table()`."""

EEG_CHANNELS: Final[int] = _native.EEG_CHANNELS
"""EEG channels: the second dimension of every EEG array."""

ET_CHANNELS: Final[int] = _native.ET_CHANNELS
"""Eye-tracking channels (time in ms, gaze x, gaze y, pupil): the second dimension of every eye-tracking array."""

_SENTENCE: Final[Mapping[str, int]] = MappingProxyType({name: i for i, name in enumerate(SENTENCE_COLUMNS)})
"""Column index of each sentence-table column, by name."""

_SEGMENT: Final[Mapping[str, int]] = MappingProxyType({name: i for i, name in enumerate(SEGMENT_COLUMNS)})
"""Column index of each segment-table column, by name."""

__all__ = [
    'DATASETS',
    'EEG_CHANNELS',
    'ET_CHANNELS',
    'ET_KINDS',
    'SEGMENT_COLUMNS',
    'SEGMENT_KINDS',
    'SENTENCE_COLUMNS',
    'Dataset',
    'EtKind',
    'SampleArray',
    'SegmentKind',
    'Task',
]
