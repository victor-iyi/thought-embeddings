"""One parsed ZuCo results file (L2): its counts, and zero-copy NumPy readers for its sample columns and tables.

Every L2 column is an NPY file inside a store artifact, mapped read-only on first use; a sentence or a segment is a
view into one column, never a copy.
"""

import json
import operator
from collections.abc import Mapping
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, SupportsIndex, TypedDict, cast

from ..._native import zuco as _native
from ...ingest.source import Parity, Unit
from ...store import Json
from .layout import _SEGMENT, _SENTENCE, ET_KINDS, SEGMENT_KINDS, SampleArray, SegmentKind, Task

# NumPy costs most of `import thought_embeddings`; annotations and `type` aliases are lazy, so only the readers import
# it at run time.
if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt


class SampleCountsRecord(TypedDict):
    """Rows of one file's sample columns, as its L2 summary records them.

    Attributes:
        eeg_rows (int): Rows of sentence EEG.
        eeg_own_rows (int): Rows of own segments, which no sentence buffer holds.
        eeg_prefix_rows (int): Rows of prefix slices, stored whole.
        et_rows (int): Rows of eye tracking.
        segment_rows (int): Rows of every EEG segment before deduplication.

    Example:
        >>> unit = thought_embeddings.ingest.source(store, 'zuco1').units[0]
        >>> sorted(cast(L2SummaryRecord, unit.summary)['samples']) == sorted(SampleCountsRecord.__required_keys__)
        True
    """

    eeg_rows: int
    eeg_own_rows: int
    eeg_prefix_rows: int
    et_rows: int
    segment_rows: int


class SegmentCountsRecord(TypedDict):
    """Fixation slots of one file by kind and alignment, as its L2 summary records them.

    Attributes:
        slots (int): Fixation slots.
        eeg (dict[str, int]): EEG segments by kind; a kind the file lacks is absent.
        et (dict[str, int]): Eye-tracking segments by kind; a kind the file lacks is absent.
        alignment (dict[str, int]): Slots by how they align with their sentence's buffer.
        shifted_sentences (dict[str, list[int]]): Sentences whose segments are shifted, by shift.

    Example:
        >>> segments: SegmentCountsRecord = {
        ...     'slots': 2, 'eeg': {'slice': 2}, 'et': {}, 'alignment': {}, 'shifted_sentences': {}
        ... }
        >>> segments['eeg']['slice']
        2
    """

    slots: int
    eeg: dict[str, int]
    et: dict[str, int]
    alignment: dict[str, int]
    shifted_sentences: dict[str, list[int]]


class L2SummaryRecord(TypedDict):
    """The counts the ZuCo adapter records of one file's L2 in the source index: a ZuCo `Unit.summary`.

    Attributes:
        sentences (int): Sentences.
        sentences_with_raw (int): Sentences whose raw EEG is a matrix of the file's precision.
        words (int): Words.
        values (int): Values of the whole tree, containers included.
        samples (SampleCountsRecord): Sample rows.
        segments (SegmentCountsRecord): Fixation slots by kind and alignment.

    Example:
        >>> unit = thought_embeddings.ingest.source(store, 'zuco1').units[0]
        >>> cast(L2SummaryRecord, unit.summary)['sentences']
        3
    """

    sentences: int
    sentences_with_raw: int
    words: int
    values: int
    samples: SampleCountsRecord
    segments: SegmentCountsRecord


def _dense_counts(counts: Mapping[str, int], kinds: tuple[str, ...]) -> Mapping[str, int]:
    """Counts per kind with every kind present, 0 where the file has none, so lookups never raise `KeyError`."""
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
    # The same maps as plain arrays, for the readers that cut one sentence or segment at a time: slicing a
    # `numpy.memmap` runs Python code on every slice (its `__getitem__` and `__array_finalize__`), slicing a plain
    # view of it does not.
    _views: dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def _from_unit(cls, unit: Unit, eeg_offset: int) -> L2File:
        """Builds a file from one unit of the source index, its summary being ZuCo's L2 counts."""
        # Checked before the summary is read: a unit of another kind has no L2 counts to look up.
        if unit.root is None or unit.native is None or unit.task is None or len(unit.sources) != 1:
            raise ValueError(f'{unit.name} is not a parsed ZuCo results file')

        # The generic source index holds an adapter's counts as open JSON; a ZuCo unit's are always this shape.
        summary = cast(L2SummaryRecord, unit.summary)
        samples, segments = summary['samples'], summary['segments']

        return cls(
            name=unit.name,
            subject=unit.subject,
            task=cast(Task, unit.task),
            root=unit.root,
            l2=unit.native,
            digest=unit.digest,
            source_blake3=unit.sources[0].blake3,
            source_bytes=unit.sources[0].bytes,
            sentences=summary['sentences'],
            sentences_with_raw=summary['sentences_with_raw'],
            words=summary['words'],
            values=summary['values'],
            eeg_offset=eeg_offset,
            samples=SampleCounts(
                eeg_rows=samples['eeg_rows'],
                eeg_own_rows=samples['eeg_own_rows'],
                et_rows=samples['et_rows'],
                segment_rows=samples['segment_rows'],
                eeg_prefix_rows=samples['eeg_prefix_rows'],
            ),
            segments=SegmentCounts(
                slots=segments['slots'],
                eeg=_dense_counts(segments['eeg'], SEGMENT_KINDS),
                et=_dense_counts(segments['et'], ET_KINDS),
                alignment=MappingProxyType(segments['alignment']),
                shifted_sentences=MappingProxyType(
                    {key: tuple(value) for key, value in segments['shifted_sentences'].items()}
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

    def _view(self, relative: str) -> np.ndarray:
        """One column as a plain read-only array over its one map, made once: what the per-row readers slice."""
        view = self._views.get(relative)

        if view is None:
            import numpy as np  # noqa: PLC0415 -- deferred so `import thought_embeddings` does not pay for NumPy

            # No copy: `asarray` only drops the `memmap` subclass, and the view keeps the map alive.
            view = self._views[relative] = np.asarray(self._column(relative))

        return view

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
            >>> from thought_embeddings.data.zuco import SEGMENT_COLUMNS, SEGMENT_KINDS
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
        # One `tolist()` turns the row into Python ints in one C call.
        row = self._view(_native.SENTENCES_PATH)[operator.index(sentence)].tolist()
        start = row[_SENTENCE['eeg_start']]

        return self._view(_native.EEG_PATH)[start : start + row[_SENTENCE['rows']]]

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
        return SEGMENT_KINDS[int(self._view(_native.SEGMENTS_PATH)[operator.index(segment), _SEGMENT['kind']])]

    def segment_eeg(self, segment: SupportsIndex) -> SampleArray | None:
        """Returns one fixation's EEG segment, wherever its rows are stored.

        A `'slice'` is a view into a sentence buffer (`eeg()`), possibly a neighbouring sentence's when the
        recording is misaligned; an `'own'` segment is a view into `eeg_own()`, and a `'prefix_slice'` (which ends a
        sentence buffer and continues past it) a view into `eeg_prefix()`, where it is stored whole.

        Args:
            segment (SupportsIndex): The slot's row in `segment_table()`; negative counts from the end.

        Returns:
            SampleArray | None: The `(T, 105)` segment, a read-only view; `None` when the slot has no `105 x T` EEG
                of the file's precision (`'absent'`, or `'other'` such as a NaN placeholder).

        Raises:
            IndexError: There is no such slot.

        Example:
            >>> file.segment_eeg(0).shape
            (3, 105)
            >>> file.segment_eeg(1) is None
            True
        """
        # One `tolist()` turns the row into Python ints in one C call.
        row = self._view(_native.SEGMENTS_PATH)[operator.index(segment)].tolist()
        rows_in, own_rows = row[_SEGMENT['rows_in']], row[_SEGMENT['own_rows']]

        match SEGMENT_KINDS[row[_SEGMENT['kind']]]:
            case 'slice':
                start = row[_SEGMENT['start']]

                return self._view(_native.EEG_PATH)[start : start + rows_in]
            case 'own':
                own_start = row[_SEGMENT['own_start']]

                return self._view(_native.EEG_OWN_PATH)[own_start : own_start + own_rows]
            case 'prefix_slice':
                prefix_start = row[_SEGMENT['prefix_start']]

                return self._view(_native.EEG_PREFIX_PATH)[prefix_start : prefix_start + rows_in + own_rows]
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
        row = self._view(_native.SEGMENTS_PATH)[operator.index(segment)].tolist()

        if ET_KINDS[row[_SEGMENT['et_kind']]] != 'samples':
            return None

        start = row[_SEGMENT['et_start']]

        return self._view(_native.ET_PATH)[start : start + row[_SEGMENT['et_rows']]]

    # The report holds a census per field path of the source tree, keyed by the file's own paths: an open shape.
    def report(self) -> dict[str, Json]:
        """Reads the file's parse report: values by presence, NaNs, segments by kind and alignment, text, dedup.

        Returns:
            dict[str, Json]: The decoded `report.json`.

        Example:
            >>> file.report()['sentences']
            3
        """
        return json.loads(self.path('report.json').read_text(encoding='utf-8'))


__all__ = ['L2File', 'L2SummaryRecord', 'SampleCounts', 'SampleCountsRecord', 'SegmentCounts', 'SegmentCountsRecord']
