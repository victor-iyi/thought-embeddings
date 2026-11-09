"""The ZuCo corpora's native parse (L2) as typed objects, with zero-copy NumPy readers for each file's L2 columns.

ZuCo 1.0 and ZuCo 2.0 share one L2 layout, so one reader serves both: `corpus` reads a built ZuCo source index as a
`Corpus` of `L2File`s; `parse` builds the dataset first (once). `thought_embeddings.data.zuco1` and
`thought_embeddings.data.zuco2` bind the dataset. A file's sample columns keep its own precision: float32 for ZuCo 1.0,
float64 for ZuCo 2.0.
Every L2 column is an NPY file inside a store artifact, so it opens with `numpy.load(path, mmap_mode='r')`: nothing
is copied or decoded, pages are read on first touch, and the arrays are read-only because the store's files are
immutable. Every segment, a prefix slice included, is a view into one column; nothing is assembled. NumPy is imported
by the first reader that needs it, so `import thought_embeddings` stays cheap for store-only use.

Example:
    >>> import thought_embeddings
    >>> from thought_embeddings.data import zuco
    >>> corpus = zuco.corpus(thought_embeddings.Store(), 'zuco1')
    >>> file = corpus.file('ZAA', 'NR')
    >>> file.sentence_eeg(0).shape, file.segment_kind(0), file.segment_eeg(0).shape
    ((6, 105), 'slice', (3, 105))
"""

import json
import operator
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, SupportsIndex, cast

from .._native import ingest as _ingest
from .._native import zuco as _native
from ..ingest.build import build
from ..ingest.source import Parity, SourceIndex, Unit, source
from ..store import Store

# NumPy costs most of `import thought_embeddings`; annotations and `type` aliases are lazy, so only the readers import
# it at run time.
if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

type Dataset = Literal['zuco1', 'zuco2']
"""A dataset whose native parse is this layout: `'zuco1'` (ZuCo 1.0) or `'zuco2'` (ZuCo 2.0)."""

type Task = Literal['SR', 'NR', 'TSR']
"""A reading task: `'SR'` sentiment (ZuCo 1.0 only), `'NR'` natural reading, `'TSR'` task-specific (relation) reading."""

type SegmentKind = Literal['absent', 'slice', 'prefix_slice', 'own', 'other']
"""How a fixation's EEG is stored; see `L2File.segment_eeg`."""

type EtKind = Literal['absent', 'samples', 'other']
"""How a fixation's eye tracking is stored; see `L2File.segment_et`."""

DATASETS: Final[tuple[Dataset, ...]] = cast(tuple[Dataset, ...], tuple(_native.DATASETS))
"""The datasets whose native parse is this layout."""

type SampleArray = npt.NDArray[np.float32] | npt.NDArray[np.float64]
"""A sample array in its file's precision (float32 for ZuCo 1.0, float64 for ZuCo 2.0): a read-only memory map or view
of one, unless documented as a copy."""

# The native module's JSON-shaped records; every key is read once, here, into typed fields.
type _Record = Mapping[str, object]
"""One record of the native module: a JSON object decoded into Python values."""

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


def _int(record: _Record, name: str) -> int:
    """Reads the integer field `name` of a native record."""
    return int(cast(int, record[name]))


def _mapping(record: _Record, name: str) -> _Record:
    """Reads the object field `name` of a native record."""
    return cast(_Record, record[name])


def _counts(record: _Record, name: str) -> Mapping[str, int]:
    """Reads the object field `name` of a native record as read-only integer counts by key."""
    return MappingProxyType({key: int(cast(int, value)) for key, value in _mapping(record, name).items()})


def _dense_counts(record: _Record, name: str, kinds: tuple[str, ...]) -> Mapping[str, int]:
    """Counts per kind with every kind present, 0 where the file has none, so lookups never raise `KeyError`."""
    counts = _counts(record, name)

    return MappingProxyType({kind: counts.get(kind, 0) for kind in kinds})


@dataclass(frozen=True, slots=True)
class SampleCounts:
    """Rows of one file's sample columns.

    Attributes:
        eeg_rows (int): Rows of sentence EEG (`L2File.eeg()`).
        eeg_own_rows (int): Rows of own segments, which no sentence buffer holds (`L2File.eeg_own()`).
        et_rows (int): Rows of eye tracking (`L2File.et()`).
        segment_rows (int): Rows of every `105 x T` EEG segment before deduplication against sentence buffers.
        eeg_prefix_rows (int): Rows of prefix slices, stored whole, head included (`L2File.eeg_prefix()`).

    Example:
        >>> counts = corpus.files[0].samples
        >>> counts.eeg_rows, counts.dedup_fraction
        (11, 0.41666666666666663)
    """

    eeg_rows: int
    eeg_own_rows: int
    et_rows: int
    segment_rows: int
    eeg_prefix_rows: int = 0

    @property
    def dedup_fraction(self) -> float:
        """The fraction of segment rows served from sentence buffers instead of being stored again (0 with none)."""
        if self.segment_rows == 0:
            return 0.0

        return 1.0 - (self.eeg_own_rows + self.eeg_prefix_rows) / self.segment_rows


@dataclass(frozen=True, slots=True)
class SegmentCounts:
    """Fixation slots of one file, by how their samples are stored.

    Attributes:
        slots (int): Fixation slots (sentence, word, cell index): rows of `L2File.segment_table()`.
        eeg (Mapping[str, int]): Slots per EEG kind, every one of `SEGMENT_KINDS` present (0 when none).
        et (Mapping[str, int]): Slots per eye-tracking kind, every one of `ET_KINDS` present (0 when none).
        alignment (Mapping[str, int]): EEG segments per alignment: `'0'`, `'+1'`, `'-1'` (the buffer's sentence
            minus the segment's) or `'none'`.
        shifted_sentences (Mapping[str, tuple[int, ...]]): Sentences with a segment of each non-zero alignment.

    Example:
        >>> corpus.files[0].segments.eeg['slice']
        2
    """

    slots: int
    eeg: Mapping[str, int]
    et: Mapping[str, int]
    alignment: Mapping[str, int]
    shifted_sentences: Mapping[str, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class L2File:
    """One `results<SUBJECT>_<TASK>.mat` file as parsed into the store (L2), with readers for its L2 columns.

    Two files are equal when they name the same source and L2 artifact. The readers map each NPY column once per
    object and return read-only views into it.

    Attributes:
        name (str): The source file name, such as `'resultsZAB_NR.mat'`.
        subject (str): The subject code, such as `'ZAB'`.
        task (Task): The reading task.
        root (Path): The L2 artifact's directory in the store.
        l2 (str): The L2 artifact's key.
        digest (str | None): The digest artifact's key, once `thought_embeddings.ingest.verify` computed one.
        source_blake3 (str): BLAKE3 of the source `.mat` file.
        source_bytes (int): The source file's size.
        sentences (int): Sentences.
        sentences_with_raw (int): Sentences whose `rawData` is a `105 x T` matrix of the file's precision (the others
            have no EEG).
        words (int): Words.
        values (int): Values of the whole MATLAB tree.
        eeg_offset (int): Row of this file's first sentence EEG row if every file's `eeg()` were concatenated in
            index order.
        samples (SampleCounts): Rows of the sample columns.
        segments (SegmentCounts): Fixation slots by storage kind and alignment.
        groups (Mapping[str, str]): Group hash of each column group (`'samples/'`, `'index/'`, `'fields/'`).
        bytes (Mapping[str, int]): Bytes per column group.
        parity (Parity): The comparison with the reference digest.

    Example:
        >>> file = corpus.file('ZAB', 'SR')
        >>> file.eeg().shape
        (11, 105)
        >>> file.sentence_eeg(1).shape
        (5, 105)
    """

    name: str
    subject: str
    task: Task
    root: Path
    l2: str
    digest: str | None
    source_blake3: str
    source_bytes: int
    sentences: int
    sentences_with_raw: int
    words: int
    values: int
    eeg_offset: int
    samples: SampleCounts
    segments: SegmentCounts = field(compare=False)
    groups: Mapping[str, str] = field(compare=False)
    bytes: Mapping[str, int] = field(compare=False)
    parity: Parity = field(compare=False)
    # Mapped columns, by relative path; mutating the dict is allowed on a frozen instance and is idempotent.
    _arrays: dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def _from_unit(cls, unit: Unit, eeg_offset: int) -> L2File:
        """Builds a file from one unit of the source index, its summary being ZuCo's L2 counts."""
        summary = cast(_Record, unit.summary)
        samples = _mapping(summary, 'samples')
        segments = _mapping(summary, 'segments')
        shifted = _mapping(segments, 'shifted_sentences')
        if unit.root is None or unit.native is None or unit.task is None or len(unit.sources) != 1:
            raise ValueError(f'{unit.name} is not a parsed ZuCo results file')

        return cls(
            name=unit.name,
            subject=unit.subject,
            task=cast(Task, unit.task),
            root=unit.root,
            l2=unit.native,
            digest=unit.digest,
            source_blake3=unit.sources[0].blake3,
            source_bytes=unit.sources[0].bytes,
            sentences=_int(summary, 'sentences'),
            sentences_with_raw=_int(summary, 'sentences_with_raw'),
            words=_int(summary, 'words'),
            values=_int(summary, 'values'),
            eeg_offset=eeg_offset,
            samples=SampleCounts(
                eeg_rows=_int(samples, 'eeg_rows'),
                eeg_own_rows=_int(samples, 'eeg_own_rows'),
                et_rows=_int(samples, 'et_rows'),
                segment_rows=_int(samples, 'segment_rows'),
                eeg_prefix_rows=_int(samples, 'eeg_prefix_rows'),
            ),
            segments=SegmentCounts(
                slots=_int(segments, 'slots'),
                eeg=_dense_counts(segments, 'eeg', SEGMENT_KINDS),
                et=_dense_counts(segments, 'et', ET_KINDS),
                alignment=_counts(segments, 'alignment'),
                shifted_sentences=MappingProxyType(
                    {key: tuple(cast(list[int], value)) for key, value in shifted.items()}
                ),
            ),
            groups=unit.groups,
            bytes=unit.bytes,
            parity=unit.parity,
        )

    def path(self, relative: str | PathLike[str]) -> Path:
        """Returns the path of one of the artifact's files.

        Args:
            relative (str | PathLike[str]): The file's path inside the artifact, such as `'samples/eeg.npy'`.

        Returns:
            Path: The absolute path.

        Example:
            >>> file.path('report.json').is_file()
            True
        """
        return self.root / relative

    def _column(self, relative: str) -> np.ndarray:
        """Maps one NPY column read-only, once per object."""
        array = self._arrays.get(relative)
        if array is None:
            import numpy as np  # noqa: PLC0415 -- deferred so `import thought_embeddings` does not pay for NumPy

            array = np.load(self.root / relative, mmap_mode='r')
            self._arrays[relative] = array

        return array

    def eeg(self) -> SampleArray:
        """Maps every sentence's EEG, in sentence order.

        Returns:
            SampleArray: A read-only `(rows, 105)` memory map, time-major (one row per sample).

        Example:
            >>> file.eeg().shape
            (11, 105)
        """
        return self._column(_native.EEG_PATH)

    def eeg_own(self) -> SampleArray:
        """Maps the EEG of own segments, which no sentence buffer holds.

        Returns:
            SampleArray: A read-only `(rows, 105)` memory map.

        Example:
            >>> file.eeg_own().shape
            (3, 105)
        """
        return self._column(_native.EEG_OWN_PATH)

    def eeg_prefix(self) -> SampleArray:
        """Maps the prefix slices, each stored whole: its head repeats the end of a sentence buffer, its tail follows.

        Returns:
            SampleArray: A read-only `(rows, 105)` memory map.

        Example:
            >>> file.eeg_prefix().shape
            (4, 105)
        """
        return self._column(_native.EEG_PREFIX_PATH)

    def et(self) -> SampleArray:
        """Maps every eye-tracking segment, in file order.

        Returns:
            SampleArray: A read-only `(rows, 4)` memory map: time (ms), gaze x, gaze y, pupil.

        Example:
            >>> file.et().shape
            (12, 4)
        """
        return self._column(_native.ET_PATH)

    def sentence_table(self) -> npt.NDArray[np.uint64]:
        """Maps the sentence table: one row per sentence, columns `SENTENCE_COLUMNS`.

        Returns:
            npt.NDArray[np.uint64]: A read-only `(sentences, 3)` memory map: `eeg_start`, `rows`, `has_raw`.

        Example:
            >>> file.sentence_table()[1].tolist()
            [6, 5, 1]
        """
        return self._column(_native.SENTENCES_PATH)

    def segment_table(self) -> npt.NDArray[np.int64]:
        """Maps the segment table: one row per fixation slot (sentence, word, cell index), columns `SEGMENT_COLUMNS`.

        Returns:
            npt.NDArray[np.int64]: A read-only `(slots, 16)` memory map; absent references are -1.

        Example:
            >>> [SEGMENT_KINDS[code] for code in file.segment_table()[:, SEGMENT_COLUMNS.index('kind')]]
            ['slice', 'other', 'slice', 'absent', 'prefix_slice', 'own']
        """
        return self._column(_native.SEGMENTS_PATH)

    def sentence_eeg(self, sentence: SupportsIndex) -> SampleArray:
        """Returns one sentence's EEG.

        Args:
            sentence (SupportsIndex): The sentence index; negative counts from the end.

        Returns:
            SampleArray: A read-only `(T, 105)` view into `eeg()`; `(0, 105)` for a sentence without EEG.

        Raises:
            IndexError: There is no such sentence.

        Example:
            >>> file.sentence_eeg(0)[2, 3]
            np.float32(1002.003)
        """
        row = self.sentence_table()[operator.index(sentence)]
        start, rows = int(row[_SENTENCE['eeg_start']]), int(row[_SENTENCE['rows']])

        return self.eeg()[start : start + rows]

    def segment_kind(self, segment: SupportsIndex) -> SegmentKind:
        """Returns how one fixation slot's EEG is stored.

        Args:
            segment (SupportsIndex): The slot's row in `segment_table()`; negative counts from the end.

        Returns:
            SegmentKind: `'slice'`, `'prefix_slice'`, `'own'`, `'other'` or `'absent'`.

        Raises:
            IndexError: There is no such slot.

        Example:
            >>> file.segment_kind(4)
            'prefix_slice'
        """
        return SEGMENT_KINDS[int(self.segment_table()[operator.index(segment), _SEGMENT['kind']])]

    def segment_eeg(self, segment: SupportsIndex) -> SampleArray | None:
        """Returns one fixation's EEG segment, wherever its rows are stored.

        A `'slice'` is a view into a sentence buffer (`eeg()`), possibly a neighbouring sentence's when the
        recording is misaligned; an `'own'` segment is a view into `eeg_own()`, and a `'prefix_slice'` (which ends a
        sentence buffer and continues past it) a view into `eeg_prefix()`, where it is stored whole.

        Args:
            segment (SupportsIndex): The slot's row in `segment_table()`; negative counts from the end.

        Returns:
            SampleArray | None: The `(T, 105)` segment, a read-only view; `None` when the slot has no `105 x T` EEG of
            the file's precision (`'absent'`, or `'other'` such as a NaN placeholder).

        Raises:
            IndexError: There is no such slot.

        Example:
            >>> file.segment_eeg(0).shape
            (3, 105)
            >>> file.segment_eeg(1) is None
            True
        """
        row = self.segment_table()[operator.index(segment)]
        kind = SEGMENT_KINDS[int(row[_SEGMENT['kind']])]
        start, rows_in = int(row[_SEGMENT['start']]), int(row[_SEGMENT['rows_in']])
        own_start, own_rows = int(row[_SEGMENT['own_start']]), int(row[_SEGMENT['own_rows']])

        match kind:
            case 'slice':
                return self.eeg()[start : start + rows_in]
            case 'own':
                return self.eeg_own()[own_start : own_start + own_rows]
            case 'prefix_slice':
                prefix_start = int(row[_SEGMENT['prefix_start']])
                return self.eeg_prefix()[prefix_start : prefix_start + rows_in + own_rows]
            case 'absent' | 'other':
                return None

    def segment_et(self, segment: SupportsIndex) -> SampleArray | None:
        """Returns one fixation's eye-tracking segment.

        Args:
            segment (SupportsIndex): The slot's row in `segment_table()`; negative counts from the end.

        Returns:
            SampleArray | None: A read-only `(T, 4)` view into `et()`, or `None` when the slot has no `4 x T` eye
            tracking of the file's precision.

        Raises:
            IndexError: There is no such slot.

        Example:
            >>> file.segment_et(0).shape
            (3, 4)
        """
        row = self.segment_table()[operator.index(segment)]
        if ET_KINDS[int(row[_SEGMENT['et_kind']])] != 'samples':
            return None

        start, rows = int(row[_SEGMENT['et_start']]), int(row[_SEGMENT['et_rows']])

        return self.et()[start : start + rows]

    def report(self) -> dict[str, object]:
        """Reads the file's parse report: values by presence, NaNs, segments by kind and alignment, text, dedup.

        Returns:
            dict[str, object]: The decoded `report.json`.

        Example:
            >>> file.report()['sentences']
            3
        """
        return json.loads(self.path('report.json').read_text(encoding='utf-8'))


@dataclass(frozen=True, slots=True)
class Corpus:
    """A ZuCo corpus as built into the store: one `L2File` per results file, sorted by name.

    Attributes:
        dataset (Dataset): The dataset the corpus is.
        key (str): The source index artifact's key; it changes whenever any file's L2 or parity does.
        verified (bool): Whether every file passed its parity check when the index was published; later phases read
            only a verified corpus (see `require_verified`).
        files (tuple[L2File, ...]): The files, sorted by name.
        index (SourceIndex): The source index the corpus reads.

    Example:
        >>> corpus = thought_embeddings.data.zuco.parse(store, 'zuco1', corpus_dir)
        >>> len(corpus), corpus.file('ZAB', 'SR').sentences
        (2, 3)
    """

    dataset: Dataset
    key: str
    verified: bool
    files: tuple[L2File, ...]
    index: SourceIndex = field(repr=False, compare=False)

    @classmethod
    def _from_index(cls, dataset: Dataset, index: SourceIndex) -> Corpus:
        """Reads the source index of `dataset`: its units as L2 files, each with its offset into the concatenated EEG."""
        files = []
        offset = 0
        for unit in index.units:
            file = L2File._from_unit(unit, offset)
            files.append(file)
            offset += file.samples.eeg_rows

        return cls(dataset=dataset, key=index.key, verified=index.verified, files=tuple(files), index=index)

    def __len__(self) -> int:
        """The number of files."""
        return len(self.files)

    def __iter__(self) -> Iterator[L2File]:
        """Iterates over the files, sorted by name."""
        return iter(self.files)

    def file(self, subject: str, task: Task) -> L2File:
        """Finds one subject's file for one task.

        Args:
            subject (str): The subject code, such as `'ZAB'`.
            task (Task): The reading task.

        Returns:
            L2File: The file.

        Raises:
            KeyError: The corpus holds no such file.

        Example:
            >>> corpus.file('ZAA', 'NR').name
            'resultsZAA_NR.mat'
        """
        for candidate in self.files:
            if candidate.subject == subject and candidate.task == task:
                return candidate

        raise KeyError(f'no {task} file for subject {subject!r} in the corpus')

    @property
    def all_pass(self) -> bool:
        """Whether every file passed its parity check against the reference digest."""
        return self.index.all_pass

    def require_verified(self) -> None:
        """The gate every consumer of the corpus calls: raises unless every file passed its parity check.

        Raises:
            IngestError: The corpus is unverified, naming how many files are unchecked and which failed.

        Example:
            >>> corpus.require_verified()
            Traceback (most recent call last):
            thought_embeddings.ingest.IngestError: the source is not verified: 2 unchecked, 0 failed parity...
        """
        self.index.require_verified()


def parse(
    store: Store, dataset: Dataset, source_dir: str | PathLike[str] | None = None, *, jobs: int | None = None
) -> Corpus:
    """Builds a ZuCo dataset into the store, once, and returns its L2 corpus.

    The build parses every results file into L2 and lowers it into THE-IR; a rerun on an unchanged corpus does no
    work. It runs on a Rust worker thread while this call waits, so Ctrl-C cancels it cleanly (finished files stay
    published and a rerun does only the rest).

    Args:
        store (Store): The store to build into.
        dataset (Dataset): The dataset to build: `'zuco1'` or `'zuco2'`.
        source_dir (str | PathLike[str] | None): The corpus folder (or its `Matlab files` sub-folder). Defaults to
            the dataset id under an absolute `$THE_DATA`, else under `res/data` in the thought-embeddings workspace.
        jobs (int | None): Files run at once; defaults to the available cores, fewer on a small-memory machine.

    Returns:
        Corpus: The corpus. It is unverified (`verified` is `False`) until `the ingest verify` has passed for every
            file; a pass is carried across builds while each file's L2 and the digest specification are unchanged.

    Raises:
        IngestError: No corpus was given or found, it holds no results file, or a file cannot be parsed.

    Example:
        >>> corpus = thought_embeddings.data.zuco.parse(thought_embeddings.Store(), 'zuco2')  # doctest: +SKIP
        >>> len(corpus)  # the full ZuCo 2.0 extract  # doctest: +SKIP
        36
    """
    build(store, dataset, source_dir, jobs=jobs)
    built = corpus(store, dataset)
    if built is None:
        raise _ingest.IngestError(f'{dataset} was built but its source index is not pinned')

    return built


def corpus(store: Store, dataset: Dataset) -> Corpus | None:
    """Reads a built ZuCo corpus without building anything.

    Args:
        store (Store): The store to read.
        dataset (Dataset): The dataset to read: `'zuco1'` or `'zuco2'`.

    Returns:
        Corpus | None: The corpus, verified or not, or `None` if the dataset was never built into this store. Call
            `require_verified()` before reading it for anything downstream of ingest.

    Raises:
        IngestError: The index or one of its L2 artifacts cannot be read, or the pinned index is gone or failed
            verification (build again to rebuild it).

    Example:
        >>> thought_embeddings.data.zuco.corpus(thought_embeddings.Store(), 'zuco1') is None
        False
    """
    index = source(store, dataset)

    return None if index is None else Corpus._from_index(dataset, index)


__all__ = [
    'DATASETS',
    'EEG_CHANNELS',
    'ET_CHANNELS',
    'ET_KINDS',
    'SEGMENT_COLUMNS',
    'SEGMENT_KINDS',
    'SENTENCE_COLUMNS',
    'Corpus',
    'Dataset',
    'EtKind',
    'L2File',
    'SampleArray',
    'SampleCounts',
    'SegmentCounts',
    'SegmentKind',
    'Task',
    'corpus',
    'parse',
]
