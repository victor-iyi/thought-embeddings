"""Lazy polars frames over a results bundle's raw files; a score without its basis is an error, never a null."""

from ._bundle import BUNDLE_SCHEMA, KEY_PREFIX, BundleLike, Card, FrameError, RunInfo, Source, card, find_run, manifest
from .embeddings import IN_SAMPLE, ROLES, ROWS_SCHEMA, EmbeddingTable, embeddings
from .scores import (
    FLOORS_SCHEMA,
    LADDER_SCHEMA,
    PER_QUERY_SCHEMA,
    PROBES_SCHEMA,
    SCORES_SCHEMA,
    floor_ladder,
    floors,
    not_held_out,
    per_query,
    probes,
    scores,
)
from .series import (
    RUNS_SCHEMA,
    SCALARS_SCHEMA,
    VALIDATION_SCHEMA,
    samples,
    scalars,
    validation,
)
from .series import runs_frame as runs

__all__ = [
    'BUNDLE_SCHEMA',
    'FLOORS_SCHEMA',
    'IN_SAMPLE',
    'KEY_PREFIX',
    'LADDER_SCHEMA',
    'PER_QUERY_SCHEMA',
    'PROBES_SCHEMA',
    'ROLES',
    'ROWS_SCHEMA',
    'RUNS_SCHEMA',
    'SCALARS_SCHEMA',
    'SCORES_SCHEMA',
    'VALIDATION_SCHEMA',
    'BundleLike',
    'Card',
    'EmbeddingTable',
    'FrameError',
    'RunInfo',
    'Source',
    'card',
    'embeddings',
    'find_run',
    'floor_ladder',
    'floors',
    'manifest',
    'not_held_out',
    'per_query',
    'probes',
    'runs',
    'samples',
    'scalars',
    'scores',
    'validation',
]
