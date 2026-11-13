"""A ZuCo corpus as built into the store: its parsed files, and the gate only a verified corpus passes."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

from ...ingest.source import SourceIndex
from .file import L2File
from .layout import Dataset, Task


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
    # Each file by its subject and task, which name one results file: `file` is then a dictionary lookup, not a scan.
    _by_identity: Mapping[tuple[str, str], L2File] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Indexes the files by subject and task."""
        # A frozen dataclass refuses plain assignment; the lookup is derived from `files`, not part of its identity.
        # Reversed, so of two files with one subject and task the first is kept, as a scan from the start would find.
        by_identity = {(file.subject, file.task): file for file in reversed(self.files)}
        object.__setattr__(self, '_by_identity', by_identity)

    @classmethod
    def _from_index(cls, dataset: Dataset, index: SourceIndex) -> Corpus:
        """Reads the source index of `dataset`: its units as L2 files, each with its offset into all the EEG."""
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
        if (found := self._by_identity.get((subject, task))) is None:
            raise KeyError(f'no {task} file for subject {subject!r} in the corpus')

        return found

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


__all__ = ['Corpus']
