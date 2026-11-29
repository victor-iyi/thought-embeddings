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

from os import PathLike

from ..._native import ingest as _ingest
from ...ingest.build import _warn_unmet
from ...ingest.source import SourceIndex, source
from ...store import Store
from .corpora import Corpus
from .file import L2File, SampleCounts, SegmentCounts
from .layout import (
    DATASETS,
    EEG_CHANNELS,
    ET_CHANNELS,
    ET_KINDS,
    SEGMENT_COLUMNS,
    SEGMENT_KINDS,
    SENTENCE_COLUMNS,
    Dataset,
    EtKind,
    SampleArray,
    SegmentKind,
    Task,
)


def parse(
    store: Store, dataset: Dataset, source_dir: str | PathLike[str] | None = None, *, jobs: int | None = None
) -> Corpus:
    """Builds a ZuCo dataset into the store, once, and returns its L2 corpus.

    The build parses every results file into L2 and lowers it into THE-IR; a rerun on an unchanged corpus does no
    work. It runs on a Rust worker thread while this call waits, so Ctrl-C cancels it cleanly (finished files stay
    published and a rerun does only the rest). The corpus returned is read from the source index the build pinned,
    handed over by the build itself: the pin is not read back.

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
        StoreError: The store failed.
        KeyboardInterrupt: Ctrl-C cancelled the build; finished files stay in the store.

    Warns:
        UserWarning: The lowered data lacks a capability `datasets/registry.toml` expects of the dataset.

    Example:
        >>> corpus = thought_embeddings.data.zuco.parse(thought_embeddings.Store(), 'zuco2')  # doctest: +SKIP
        >>> len(corpus)  # the full ZuCo 2.0 extract  # doctest: +SKIP
        36
    """
    # The engine's summary holds the source index it pinned: asking for it here spares a read back through the pin.
    summary = _ingest.build(store, dataset, source_dir, jobs, source_index=True)
    _warn_unmet(dataset, summary)

    if 'source_index' not in summary:
        raise _ingest.IngestError('the build handed back no source index')

    index = SourceIndex._from_record(summary['source_index'])

    return Corpus._from_index(dataset, index)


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
        StoreError: The store failed.
        KeyboardInterrupt: Ctrl-C stopped the lookup of the L2 artifacts.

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
