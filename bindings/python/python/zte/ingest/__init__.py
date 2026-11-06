"""The ZuCo corpus, parsed into the store once and read back as NumPy arrays without copying.

`parse` streams every `results<SUBJECT>_<TASK>.mat` file into a lossless L2 artifact (each file once, ever) and pins
the corpus index; `corpus` reads the pinned index; `probe` dumps any MAT file's schema. Each `IngestedFile` maps its
NPY columns read-only, so `file.eeg()` costs no copy however large the file.

Example:
    >>> import zte
    >>> from zte.ingest import parse
    >>> index = parse(zte.Store(), '/data/zuco_extracted')  # once; later calls are store hits
    >>> file = index.file('ZAB', 'NR')
    >>> file.eeg().shape, file.sentence_eeg(0).shape  # the real corpus store, corpus index 9249981d7efc
    ((757496, 105), (1837, 105))
"""

from ..zte import ingest as _native
from .corpus import (
    EEG_CHANNELS,
    ET_CHANNELS,
    ET_KINDS,
    SEGMENT_COLUMNS,
    SEGMENT_KINDS,
    SENTENCE_COLUMNS,
    CorpusIndex,
    EtKind,
    Float32Array,
    IngestedFile,
    Parity,
    ParityState,
    SampleCounts,
    SegmentCounts,
    SegmentKind,
    Task,
    corpus,
    parse,
)
from .schema import DimsRange, PathStats, Probe, VariableProbe, probe

IngestError = _native.IngestError

__all__ = [
    'EEG_CHANNELS',
    'ET_CHANNELS',
    'ET_KINDS',
    'SEGMENT_COLUMNS',
    'SEGMENT_KINDS',
    'SENTENCE_COLUMNS',
    'CorpusIndex',
    'DimsRange',
    'EtKind',
    'Float32Array',
    'IngestError',
    'IngestedFile',
    'Parity',
    'ParityState',
    'PathStats',
    'Probe',
    'SampleCounts',
    'SegmentCounts',
    'SegmentKind',
    'Task',
    'VariableProbe',
    'corpus',
    'parse',
    'probe',
]
