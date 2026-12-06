"""The ingest engine for any implemented dataset: fetch its files, build it into the store once, verify its parse.

`build` runs a dataset's adapter (`DATASETS` lists them) and returns the dataset as THE-IR; `source` reads its source
index (one `Unit` per recording's source files); `fetch` downloads its published files; `verify` checks its native
parse against an independent reader; `probe` dumps the schema of any MAT v5 file (a v7.3 file is recognised and
refused). Readers of a dataset's native artifacts live in `thought_embeddings.data`.

Example:
    >>> import thought_embeddings
    >>> from thought_embeddings.ingest import build, source
    >>> zuco = build(thought_embeddings.Store(), 'zuco1')  # once; later calls are store hits  # doctest: +SKIP
    >>> len(zuco.recordings), source(thought_embeddings.Store(), 'zuco1').native  # the full extract  # doctest: +SKIP
    (36, 'zuco1.l2')
"""

from typing import Final

from .._native import ingest as _native
from .build import BuildRecord, build
from .schema import DimsRange, PathStats, Probe, VariableProbe, probe
from .source import (
    FetchedFile,
    FetchedFileRecord,
    FetchOutcome,
    FetchRecord,
    FetchSummary,
    Parity,
    ParityRecord,
    ParityState,
    SourceFile,
    SourceFileRecord,
    SourceIndex,
    SourceIndexRecord,
    Unit,
    UnitRecord,
    VerifyRecord,
    fetch,
    source,
    verify,
)

DATASETS: Final[tuple[str, ...]] = tuple(_native.DATASETS)
"""The ids of the datasets with an adapter, as `the datasets` marks them."""

IngestError = _native.IngestError
"""Raised when a dataset cannot be fetched, built, read or verified."""

__all__ = [
    'BuildRecord',
    'DATASETS',
    'DimsRange',
    'FetchOutcome',
    'FetchRecord',
    'FetchSummary',
    'FetchedFile',
    'FetchedFileRecord',
    'IngestError',
    'Parity',
    'ParityRecord',
    'ParityState',
    'PathStats',
    'Probe',
    'SourceFile',
    'SourceFileRecord',
    'SourceIndex',
    'SourceIndexRecord',
    'Unit',
    'UnitRecord',
    'VariableProbe',
    'VerifyRecord',
    'build',
    'fetch',
    'probe',
    'source',
    'verify',
]
