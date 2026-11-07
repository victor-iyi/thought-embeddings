"""The corpus index as typed objects, with zero-copy NumPy readers for each file's L2 columns.

Every L2 column is an NPY file inside a store artifact, so it opens with `numpy.load(path, mmap_mode='r')`: nothing
is copied or decoded, pages are read on first touch, and the arrays are read-only because the store's files are
immutable. Only a prefix-slice segment, whose rows live in two files, is assembled into a new array. NumPy is imported
by the first reader that needs it, so `import zte` stays cheap for store-only use.
"""

import json
import operator
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, SupportsIndex, cast

from ..store import Store
from ..zte import ingest as _native

# NumPy costs most of `import zte`; annotations and `type` aliases are lazy, so only the readers import it at run time.
if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

type Task = Literal['SR', 'NR', 'TSR']
"""A reading task: `'SR'` sentiment, `'NR'` natural reading, `'TSR'` task-specific (relation) reading."""

type SegmentKind = Literal['absent', 'slice', 'prefix_slice', 'own', 'other']
"""How a fixation's EEG is stored; see `IngestedFile.segment_eeg`."""

type EtKind = Literal['absent', 'samples', 'other']
"""How a fixation's eye tracking is stored; see `IngestedFile.segment_et`."""

type ParityState = Literal['unchecked', 'pass', 'fail']
"""Whether a file's digest was compared with the independent reference, and how it came out."""

type Float32Array = npt.NDArray[np.float32]
"""A float32 array: a read-only memory map or view of one, unless documented as a copy."""

# The native module's JSON-shaped records; every key is read once, here, into typed fields.
type _Record = Mapping[str, object]

SEGMENT_KINDS: Final[tuple[SegmentKind, ...]] = cast(tuple[SegmentKind, ...], tuple(_native.SEGMENT_KINDS))
"""EEG segment kinds, indexed by the code in the segment table's `kind` column."""

ET_KINDS: Final[tuple[EtKind, ...]] = cast(tuple[EtKind, ...], tuple(_native.ET_KINDS))
"""Eye-tracking segment kinds, indexed by the code in the segment table's `et_kind` column."""

SENTENCE_COLUMNS: Final[tuple[str, ...]] = tuple(_native.SENTENCE_COLUMNS)
"""Column names of `IngestedFile.sentence_table()`."""

SEGMENT_COLUMNS: Final[tuple[str, ...]] = tuple(_native.SEGMENT_COLUMNS)
"""Column names of `IngestedFile.segment_table()`."""

EEG_CHANNELS: Final[int] = _native.EEG_CHANNELS
"""EEG channels: the second dimension of every EEG array."""

ET_CHANNELS: Final[int] = _native.ET_CHANNELS
"""Eye-tracking channels (time in ms, gaze x, gaze y, pupil): the second dimension of every eye-tracking array."""

_SENTENCE: Final[Mapping[str, int]] = MappingProxyType({name: i for i, name in enumerate(SENTENCE_COLUMNS)})
_SEGMENT: Final[Mapping[str, int]] = MappingProxyType({name: i for i, name in enumerate(SEGMENT_COLUMNS)})


def _int(record: _Record, name: str) -> int:
    return int(cast(int, record[name]))


def _str(record: _Record, name: str) -> str:
    return str(record[name])


def _mapping(record: _Record, name: str) -> _Record:
    return cast(_Record, record[name])


def _counts(record: _Record, name: str) -> Mapping[str, int]:
    return MappingProxyType({key: int(cast(int, value)) for key, value in _mapping(record, name).items()})


def _dense_counts(record: _Record, name: str, kinds: tuple[str, ...]) -> Mapping[str, int]:
    """Counts per kind with every kind present, 0 where the file has none, so lookups never raise `KeyError`."""
    counts = _counts(record, name)

    return MappingProxyType({kind: counts.get(kind, 0) for kind in kinds})


@dataclass(frozen=True, slots=True)
class SampleCounts:
    """Rows of one file's sample columns.

    Attributes:
        eeg_rows (int): Rows of sentence EEG (`IngestedFile.eeg()`).
        eeg_own_rows (int): Rows of segment EEG no sentence buffer holds (`IngestedFile.eeg_own()`).
        et_rows (int): Rows of eye tracking (`IngestedFile.et()`).
        segment_rows (int): Rows of every `105 x T` EEG segment before deduplication against sentence buffers.

    Example:
        >>> counts = index.files[0].samples
        >>> counts.eeg_rows, counts.dedup_fraction
        (11, 0.5)
    """

    eeg_rows: int
    eeg_own_rows: int
    et_rows: int
    segment_rows: int

    @property
    def dedup_fraction(self) -> float:
        """The fraction of segment rows served from sentence buffers instead of being stored again (0 with none)."""
        if self.segment_rows == 0:
            return 0.0

        return 1.0 - self.eeg_own_rows / self.segment_rows


@dataclass(frozen=True, slots=True)
class SegmentCounts:
    """Fixation slots of one file, by how their samples are stored.

    Attributes:
        slots (int): Fixation slots (sentence, word, cell index): rows of `IngestedFile.segment_table()`.
        eeg (Mapping[str, int]): Slots per EEG kind, every one of `SEGMENT_KINDS` present (0 when none).
        et (Mapping[str, int]): Slots per eye-tracking kind, every one of `ET_KINDS` present (0 when none).
        alignment (Mapping[str, int]): EEG segments per alignment: `'0'`, `'+1'`, `'-1'` (the buffer's sentence
            minus the segment's) or `'none'`.
        shifted_sentences (Mapping[str, tuple[int, ...]]): Sentences with a segment of each non-zero alignment.

    Example:
        >>> index.files[0].segments.eeg['slice']
        2
    """

    slots: int
    eeg: Mapping[str, int]
    et: Mapping[str, int]
    alignment: Mapping[str, int]
    shifted_sentences: Mapping[str, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class Parity:
    """How a file's L2 digest compared with the independent reference digest (`zte-rs ingest verify`).

    Attributes:
        state (ParityState): `'unchecked'` until a comparison ran, then `'pass'` or `'fail'`.
        key (str | None): The parity artifact's key, once a comparison ran.
        patterns (int): Path patterns compared.
        mismatched (int): Patterns that did not match.

    Example:
        >>> index.files[0].parity.state
        'unchecked'
    """

    state: ParityState
    key: str | None = None
    patterns: int = 0
    mismatched: int = 0


@dataclass(frozen=True, slots=True)
class IngestedFile:
    """One `results<SUBJECT>_<TASK>.mat` file as parsed into the store, with readers for its L2 columns.

    Two files are equal when they name the same source and L2 artifact. The readers map each NPY column once per
    object and return read-only views into it.

    Attributes:
        name (str): The source file name, such as `'resultsZAB_NR.mat'`.
        subject (str): The subject code, such as `'ZAB'`.
        task (Task): The reading task.
        root (Path): The L2 artifact's directory in the store.
        l2 (str): The L2 artifact's key.
        digest (str): The digest artifact's key.
        source_blake3 (str): BLAKE3 of the source `.mat` file.
        source_bytes (int): The source file's size.
        sentences (int): Sentences.
        sentences_with_raw (int): Sentences whose `rawData` is a `105 x T` single matrix (the others have no EEG).
        words (int): Words.
        values (int): Values of the whole MATLAB tree.
        eeg_offset (int): Row of this file's first sentence EEG row if every file's `eeg()` were concatenated in
            index order.
        samples (SampleCounts): Rows of the sample columns.
        segments (SegmentCounts): Fixation slots by storage kind and alignment.
        groups (Mapping[str, str]): Group hash of each column group (`'samples/'`, `'index/'`, `'fields/'`).
        bytes (Mapping[str, int]): Bytes per column group, and `report.json` under its own name.
        parity (Parity): The comparison with the reference digest.

    Example:
        >>> file = index.file('ZAB', 'NR')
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
    digest: str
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
    def _from_record(cls, record: _Record) -> IngestedFile:
        """Builds a file from one entry of the native corpus index."""
        samples = _mapping(record, 'samples')
        segments = _mapping(record, 'segments')
        parity = _mapping(record, 'parity')
        shifted = _mapping(segments, 'shifted_sentences')

        return cls(
            name=_str(record, 'name'),
            subject=_str(record, 'subject'),
            task=cast(Task, _str(record, 'task')),
            root=Path(_str(record, 'root')),
            l2=_str(record, 'l2'),
            digest=_str(record, 'digest'),
            source_blake3=_str(record, 'source_blake3'),
            source_bytes=_int(record, 'source_bytes'),
            sentences=_int(record, 'sentences'),
            sentences_with_raw=_int(record, 'sentences_with_raw'),
            words=_int(record, 'words'),
            values=_int(record, 'values'),
            eeg_offset=_int(record, 'eeg_offset'),
            samples=SampleCounts(
                eeg_rows=_int(samples, 'eeg_rows'),
                eeg_own_rows=_int(samples, 'eeg_own_rows'),
                et_rows=_int(samples, 'et_rows'),
                segment_rows=_int(samples, 'segment_rows'),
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
            groups=MappingProxyType({key: str(value) for key, value in _mapping(record, 'groups').items()}),
            bytes=_counts(record, 'bytes'),
            parity=Parity(
                state=cast(ParityState, _str(parity, 'state')),
                key=cast(str | None, parity.get('key')),
                patterns=int(cast(int, parity.get('patterns', 0))),
                mismatched=int(cast(int, parity.get('mismatched', 0))),
            ),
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
            import numpy as np  # noqa: PLC0415 -- deferred so `import zte` does not pay for NumPy

            array = np.load(self.root / relative, mmap_mode='r')
            self._arrays[relative] = array

        return array

    def eeg(self) -> Float32Array:
        """Maps every sentence's EEG, in sentence order.

        Returns:
            Float32Array: A read-only `(rows, 105)` memory map, time-major (one row per sample).

        Example:
            >>> file.eeg().shape
            (11, 105)
        """
        return self._column(_native.EEG_PATH)

    def eeg_own(self) -> Float32Array:
        """Maps the segment EEG no sentence buffer holds: own segments and the tails of prefix slices.

        Returns:
            Float32Array: A read-only `(rows, 105)` memory map.

        Example:
            >>> file.eeg_own().shape
            (5, 105)
        """
        return self._column(_native.EEG_OWN_PATH)

    def et(self) -> Float32Array:
        """Maps every eye-tracking segment, in file order.

        Returns:
            Float32Array: A read-only `(rows, 4)` memory map: time (ms), gaze x, gaze y, pupil.

        Example:
            >>> file.et().shape
            (10, 4)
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
            npt.NDArray[np.int64]: A read-only `(slots, 15)` memory map; absent references are -1.

        Example:
            >>> file.segment_table()[:, SEGMENT_COLUMNS.index('kind')].tolist()
            [1, 4, 2, 3]
        """
        return self._column(_native.SEGMENTS_PATH)

    def sentence_eeg(self, sentence: SupportsIndex) -> Float32Array:
        """Returns one sentence's EEG.

        Args:
            sentence (SupportsIndex): The sentence index; negative counts from the end.

        Returns:
            Float32Array: A read-only `(T, 105)` view into `eeg()`; `(0, 105)` for a sentence without EEG.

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

    def segment_eeg(self, segment: SupportsIndex) -> Float32Array | None:
        """Returns one fixation's EEG segment, wherever its rows are stored.

        A `'slice'` is a view into a sentence buffer (`eeg()`), possibly a neighbouring sentence's when the
        recording is misaligned; an `'own'` segment is a view into `eeg_own()`. A `'prefix_slice'` ends a sentence
        buffer and continues in `eeg_own()`, so its rows are concatenated into a new array: the one case that copies.

        Args:
            segment (SupportsIndex): The slot's row in `segment_table()`; negative counts from the end.

        Returns:
            Float32Array | None: The `(T, 105)` segment, read-only unless it is a prefix slice's copy; `None` when the
            slot has no `105 x T` single EEG (`'absent'`, or `'other'` such as a NaN placeholder).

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
                import numpy as np  # noqa: PLC0415 -- deferred so `import zte` does not pay for NumPy

                head = self.eeg()[start : start + rows_in]
                tail = self.eeg_own()[own_start : own_start + own_rows]
                return np.concatenate((head, tail))
            case 'absent' | 'other':
                return None

    def segment_et(self, segment: SupportsIndex) -> Float32Array | None:
        """Returns one fixation's eye-tracking segment.

        Args:
            segment (SupportsIndex): The slot's row in `segment_table()`; negative counts from the end.

        Returns:
            Float32Array | None: A read-only `(T, 4)` view into `et()`, or `None` when the slot has no `4 x T` single
            eye tracking.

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
class CorpusIndex:
    """The pinned corpus index: one `IngestedFile` per results file, sorted by name.

    Attributes:
        key (str): The index artifact's key; it changes whenever any file's L2 or parity does.
        layout (int): The L2 layout version of every file listed.
        verified (bool): Whether every file passed its parity check when the index was published; later phases read
            only a verified corpus (see `require_verified`).
        files (tuple[IngestedFile, ...]): The files, sorted by name.

    Example:
        >>> index = zte.ingest.parse(store, corpus)
        >>> len(index), index.file('ZAB', 'SR').sentences
        (2, 3)
    """

    key: str
    layout: int
    verified: bool
    files: tuple[IngestedFile, ...]

    @classmethod
    def _from_record(cls, record: _Record) -> CorpusIndex:
        """Builds the index from the native module's record."""
        files = cast(list[_Record], record['files'])

        return cls(
            key=_str(record, 'key'),
            layout=_int(record, 'layout'),
            # Indexes published before the flag existed read as unverified, as they do in Rust.
            verified=bool(record.get('verified', False)),
            files=tuple(IngestedFile._from_record(file) for file in files),
        )

    def __len__(self) -> int:
        return len(self.files)

    def __iter__(self) -> Iterator[IngestedFile]:
        return iter(self.files)

    def file(self, subject: str, task: Task) -> IngestedFile:
        """Finds one subject's file for one task.

        Args:
            subject (str): The subject code, such as `'ZAB'`.
            task (Task): The reading task.

        Returns:
            IngestedFile: The file.

        Raises:
            KeyError: The index holds no such file.

        Example:
            >>> index.file('ZAA', 'NR').name
            'resultsZAA_NR.mat'
        """
        for candidate in self.files:
            if candidate.subject == subject and candidate.task == task:
                return candidate

        raise KeyError(f'no {task} file for subject {subject!r} in the corpus index')

    @property
    def all_pass(self) -> bool:
        """Whether every file passed its parity check against the reference digest."""
        return all(file.parity.state == 'pass' for file in self.files)

    def require_verified(self) -> None:
        """The gate every consumer of the corpus calls: raises unless every file passed its parity check.

        Raises:
            IngestError: The index is unverified, naming how many files are unchecked and which failed.

        Example:
            >>> zte.ingest.parse(store, corpus).require_verified()
            Traceback (most recent call last):
            zte.ingest.IngestError: the corpus is not verified: 36 unchecked, 0 failed parity ...
        """
        # The gate itself is Rust's, so the Python package can never accept an index the `zte-rs` binary refuses.
        _native.require_verified(self.verified, [(file.name, file.parity.state) for file in self.files])


def parse(store: Store, corpus: str | PathLike[str] | None = None, *, jobs: int | None = None) -> CorpusIndex:
    """Parses every `results<SUBJECT>_<TASK>.mat` file of a corpus into the store, once, and pins the index.

    A file already in the store costs one cached fingerprint check, so a rerun on an unchanged corpus does no work.
    The parse runs on a Rust worker thread while this call waits, so Ctrl-C works: it cancels the parse, files in
    flight leave nothing behind, finished files stay published (a rerun parses only the rest), and
    `KeyboardInterrupt` is raised; a second Ctrl-C stops waiting for the files in flight. A parse that had already
    finished keeps its index pinned and says so at INFO. Progress and timings are logged to the `zte` logger after
    `zte.init_logging()`.

    Args:
        store (Store): The store to parse into.
        corpus (str | PathLike[str] | None): The corpus folder (or its `Matlab files` sub-folder). Defaults to an
            absolute `$ZTE_CORPUS`, else `res/data/zuco` in the zte-rs checkout.
        jobs (int | None): Files parsed at once; defaults to the available cores, fewer on a small-memory machine.

    Returns:
        CorpusIndex: The corpus index, now pinned as `corpus`. It stays unverified (`verified` is `False`) until
            `zte-rs ingest verify` passes for every file.

    Raises:
        IngestError: No corpus was given or found, it holds no results file, or a file cannot be parsed.
        StoreError: The store failed.
        KeyboardInterrupt: The parse was interrupted and cancelled.

    Example:
        >>> index = zte.ingest.parse(zte.Store())
        >>> len(index)
        36
    """
    return CorpusIndex._from_record(_native.parse_index(store, corpus, jobs))


def corpus(store: Store) -> CorpusIndex | None:
    """Reads the pinned corpus index without parsing anything.

    Args:
        store (Store): The store to read.

    Returns:
        CorpusIndex | None: The index, verified or not, or `None` if no corpus has been parsed into this store. Call
            `require_verified()` before reading it for anything downstream of ingest.

    Raises:
        IngestError: The index or one of its L2 artifacts cannot be read, or the pinned index is gone or failed
            verification (parse again to rebuild it).
        StoreError: The store failed.

    Example:
        >>> index = zte.ingest.corpus(zte.Store())
        >>> index is None or index.layout == 1
        True
    """
    record = _native.pinned_index(store)

    return None if record is None else CorpusIndex._from_record(record)
