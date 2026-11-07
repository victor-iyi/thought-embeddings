"""Dataset-specific readers, one module per dataset, for what only that dataset has (its native parse).

Everything dataset-agnostic is in `thought_embeddings.ingest` (building any dataset) and `thought_embeddings.ir`
(reading any dataset as THE-IR); `zuco1` reads ZuCo 1.0's L2 files as NumPy arrays without copying.

Example:
    >>> import thought_embeddings
    >>> from thought_embeddings.data import zuco1
    >>> zuco1.corpus(thought_embeddings.Store()).file('ZAA', 'NR').eeg().shape
    (11, 105)
"""

from . import zuco1

__all__ = ['zuco1']
