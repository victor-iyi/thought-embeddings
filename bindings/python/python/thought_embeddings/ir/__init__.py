"""THE-IR, the dataset-agnostic intermediate representation, read as NumPy arrays without copying.

Every dataset, whatever its format, paradigm or device, is lowered once into the same tables: streams of samples in
spans, events (sentence, word, fixation, word onset, trial) arranged by parent, extents placing events in streams,
per-event features, and texts identified by content, so the same sentence read by many subjects, or in two datasets,
is one id. `dataset(store, id)` reads a built dataset; its `capabilities` say what experiments it supports.

Example:
    >>> import thought_embeddings
    >>> from thought_embeddings import ir
    >>> zuco = ir.dataset(thought_embeddings.Store(), 'zuco1')
    >>> recording = zuco.recording(0)
    >>> event, samples = next(recording.epochs('fixation', 'eeg'))
    >>> samples.shape[1]
    105
"""

from .._native import ir as _native
from .dataset import Dataset, RecordingEntry, card_json, dataset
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
    Access,
    Capability,
    EventKind,
    Float32Array,
    Int64Array,
    Level,
    Modality,
    Paradigm,
    Role,
    StreamKind,
    Timing,
    UInt64Array,
)
from .recording import Recording, Stream

IrError = _native.IrError
"""Raised when a recording or dataset artifact is missing, malformed or breaks an IR invariant."""

content_id = _native.content_id
"""The content id of a text: a 64-bit hash of its level and whitespace-normalised text, never 0 (`NO_TEXT`)."""

open_recordings = _native.open_recordings
"""Opens and checks several recording directories side by side, as `open_recording` does one."""

normalize = _native.normalize
"""A text's identity form: whitespace runs collapsed to one space and trimmed, case and punctuation kept."""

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
    'Access',
    'Capability',
    'Dataset',
    'EventKind',
    'Float32Array',
    'Int64Array',
    'IrError',
    'Level',
    'Modality',
    'Paradigm',
    'Recording',
    'RecordingEntry',
    'Role',
    'Stream',
    'StreamKind',
    'Timing',
    'UInt64Array',
    'card_json',
    'content_id',
    'dataset',
    'normalize',
    'open_recordings',
]
