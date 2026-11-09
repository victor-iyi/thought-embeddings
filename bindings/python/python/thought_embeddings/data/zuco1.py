"""ZuCo 1.0's native parse (L2): `thought_embeddings.data.zuco` bound to the dataset `'zuco1'`.

ZuCo 1.0's results files are MAT v5 with `single` samples, so its L2 sample columns are float32. The reader, its types (`Corpus`,
`L2File`, ...) and the layout constants are `thought_embeddings.data.zuco`'s, shared by both ZuCo corpora.

Example:
    >>> import thought_embeddings
    >>> from thought_embeddings.data import zuco1
    >>> corpus = zuco1.corpus(thought_embeddings.Store())
    >>> corpus.file('ZAA', 'NR').eeg().dtype
    dtype('float32')
"""

from os import PathLike
from typing import Final

from ..store import Store
from . import zuco

DATASET: Final[zuco.Dataset] = 'zuco1'
"""The dataset id."""


def parse(store: Store, source_dir: str | PathLike[str] | None = None, *, jobs: int | None = None) -> zuco.Corpus:
    """Builds ZuCo 1.0 into the store, once, and returns its L2 corpus (`thought_embeddings.data.zuco.parse`).

    Args:
        store (Store): The store to build into.
        source_dir (str | PathLike[str] | None): The corpus folder (or its `Matlab files` sub-folder). Defaults to
            `zuco1` under an absolute `$THE_DATA`, else under `res/data` in the thought-embeddings workspace.
        jobs (int | None): Files run at once; defaults to the available cores, fewer on a small-memory machine.

    Returns:
        zuco.Corpus: The corpus, unverified until `the ingest verify` has passed for every file.

    Example:
        >>> corpus = thought_embeddings.data.zuco1.parse(thought_embeddings.Store())  # doctest: +SKIP
        >>> len(corpus)  # the full ZuCo 1.0 extract  # doctest: +SKIP
        36
    """
    return zuco.parse(store, DATASET, source_dir, jobs=jobs)


def corpus(store: Store) -> zuco.Corpus | None:
    """Reads the built ZuCo 1.0 corpus without building anything (`thought_embeddings.data.zuco.corpus`).

    Args:
        store (Store): The store to read.

    Returns:
        zuco.Corpus | None: The corpus, verified or not, or `None` if ZuCo 1.0 was never built into this store.

    Example:
        >>> thought_embeddings.data.zuco1.corpus(thought_embeddings.Store()) is None
        False
    """
    return zuco.corpus(store, DATASET)


__all__ = ['DATASET', 'corpus', 'parse']
