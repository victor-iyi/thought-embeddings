"""ZuCo 2.0's native parse (L2): `thought_embeddings.data.zuco` bound to the dataset `'zuco2'`.

ZuCo 2.0's results files are MAT v7.3 (HDF5) with `double` samples, so its L2 sample columns are float64. The reader,
its types (`Corpus`, `L2File`, ...) and the layout constants are `thought_embeddings.data.zuco`'s, shared by both ZuCo
corpora.

Example:
    >>> import thought_embeddings
    >>> from thought_embeddings.data import zuco2
    >>> corpus = zuco2.corpus(thought_embeddings.Store())  # doctest: +SKIP
    >>> corpus.files[0].eeg().dtype  # doctest: +SKIP
    dtype('float64')
"""

from os import PathLike
from typing import Final

from ..store import Store
from . import zuco

DATASET: Final[zuco.Dataset] = 'zuco2'
"""The dataset id."""


def parse(store: Store, source_dir: str | PathLike[str] | None = None, *, jobs: int | None = None) -> zuco.Corpus:
    """Builds ZuCo 2.0 into the store, once, and returns its L2 corpus (`thought_embeddings.data.zuco.parse`).

    Args:
        store (Store): The store to build into.
        source_dir (str | PathLike[str] | None): The corpus folder (or its `Matlab files` sub-folder). Defaults to
            `zuco2` under an absolute `$THE_DATA`, else under `res/data` in the thought-embeddings workspace.
        jobs (int | None): Files run at once; defaults to the available cores, fewer on a small-memory machine.

    Returns:
        zuco.Corpus: The corpus, unverified until `the ingest verify` has passed for every file.

    Example:
        >>> corpus = thought_embeddings.data.zuco2.parse(thought_embeddings.Store())  # doctest: +SKIP
        >>> len(corpus)  # the full ZuCo 2.0 extract  # doctest: +SKIP
        36
    """
    return zuco.parse(store, DATASET, source_dir, jobs=jobs)


def corpus(store: Store) -> zuco.Corpus | None:
    """Reads the built ZuCo 2.0 corpus without building anything (`thought_embeddings.data.zuco.corpus`).

    Args:
        store (Store): The store to read.

    Returns:
        zuco.Corpus | None: The corpus, verified or not, or `None` if ZuCo 2.0 was never built into this store.

    Example:
        >>> thought_embeddings.data.zuco2.corpus(store) is None  # a store that holds only ZuCo 1.0
        True
    """
    return zuco.corpus(store, DATASET)


__all__ = ['DATASET', 'corpus', 'parse']
