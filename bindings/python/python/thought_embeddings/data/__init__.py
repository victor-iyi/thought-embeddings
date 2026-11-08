"""Dataset-specific readers, for what only a dataset (or a family of datasets) has: its native parse.

Everything dataset-agnostic is in `thought_embeddings.ingest` (building any dataset) and `thought_embeddings.ir`
(reading any dataset as THE-IR). `zuco` reads the L2 files ZuCo 1.0 and ZuCo 2.0 share as NumPy arrays without
copying; `zuco1` and `zuco2` bind it to one corpus.

Example:
    >>> import thought_embeddings
    >>> from thought_embeddings.data import zuco1
    >>> zuco1.corpus(thought_embeddings.Store()).file('ZAA', 'NR').eeg().shape
    (11, 105)
"""

from . import zuco, zuco1, zuco2

__all__ = ['zuco', 'zuco1', 'zuco2']
