"""One run's embeddings from a bundle: the vectors and a polars frame of what each row is."""

from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
import polars as pl
from numpy.typing import NDArray

from ._bundle import FrameError, Source, find_run

ARCHIVE: Final[str] = 'embeddings.npz'
"""The embeddings archive a bundle keeps per run."""

ROLES: Final[dict[int, str]] = {0: 'train', 1: 'validation', 2: 'test', 3: 'calibration', 255: 'none'}
"""A fold role's number, as `the embed` writes it -> its name."""

IN_SAMPLE: Final[frozenset[str]] = frozenset({'train', 'validation', 'calibration'})
"""Roles a fit may have seen: training, selection, and calibration (which an enrollment protocol fits on)."""

ROWS_SCHEMA: Final[pl.Schema] = pl.Schema(
    {
        'row': pl.Int64,
        'subject': pl.String,
        'task': pl.String,
        'content_id': pl.UInt64,
        'n_words': pl.Int64,
        'unit': pl.Int64,
        'role': pl.String,
        'in_sample': pl.Boolean,
        'pieces_total': pl.Int64,
    }
)
"""What each row of an embedding table is."""


@dataclass(frozen=True, slots=True)
class EmbeddingTable:
    """One run's embeddings (one fold, one model) with each row's subject, text, length and role."""

    run: str
    run_name: str
    held_out: str | None
    scratch: bool
    fixture: bool
    vectors: NDArray[np.float32]
    rows: pl.DataFrame
    pieces: NDArray[np.int64] | None
    text_ids: NDArray[np.uint64] | None
    text_vectors: NDArray[np.float32] | None

    def select(self, roles: Collection[str]) -> EmbeddingTable:
        """The rows of these roles only, renumbered from zero."""
        keep = self.rows.get_column('role').is_in(list(roles)).to_numpy()
        rows = self.rows.filter(pl.Series(keep)).with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias('row'))

        return replace(
            self,
            vectors=self.vectors[keep],
            rows=rows,
            pieces=None if self.pieces is None else self.pieces[keep],
        )


def _column(archive: np.lib.npyio.NpzFile, name: str) -> NDArray | None:
    """A column of the archive under `meta__<name>` or `<name>`, as the system writes them."""
    for key in (f'meta__{name}', name):
        if key in archive.files:
            return np.asarray(archive[key])

    return None


def _roles(role: NDArray | None, where: str) -> list[str]:
    """Each row's role name: the archive holds names, or the role numbers `the embed` writes (255 for none).

    Raises:
        FrameError: The archive has no role column, so no row can be called held out.
    """
    if role is None:
        raise FrameError(f'{where}: no `role` column, so nothing says which rows are held out')

    if role.dtype.kind in 'USO':
        return [str(name) or 'none' for name in role.tolist()]

    return [ROLES.get(int(code), 'none') for code in role.tolist()]


def embeddings(source: Source, run: str) -> EmbeddingTable:
    """The embeddings of one run (by key, key prefix, id or name), with what each row is.

    Raises:
        FrameError: The run has no archive, or the archive lacks the vectors, a row column or the roles.
    """
    info = find_run(source, run)
    path = info.folder / ARCHIVE
    if not path.is_file():
        raise FrameError(f'{path} is missing: the bundle was exported without embeddings for {info.name}')

    with np.load(path, allow_pickle=False) as archive:
        vectors = _column(archive, 'embeddings')
        subject = _column(archive, 'subject')
        content = _column(archive, 'content_id')
        if vectors is None or subject is None or content is None:
            raise FrameError(f'{path}: `embeddings`, `subject` and `content_id` are required')

        count = vectors.shape[0]
        task = _column(archive, 'task')
        n_words = _column(archive, 'n_words')
        unit = _column(archive, 'unit')
        role = _column(archive, 'role')
        pieces = _column(archive, 'word_pieces')
        text_ids = _column(archive, 'text_content_id')
        text_vectors = _column(archive, 'text_vectors')

    roles = _roles(role, str(path))
    rows = pl.DataFrame(
        {
            'row': np.arange(count, dtype=np.int64),
            'subject': subject.astype(str),
            'task': task.astype(str) if task is not None else [None] * count,
            'content_id': content.astype(np.uint64),
            'n_words': n_words.astype(np.int64) if n_words is not None else [None] * count,
            'unit': unit.astype(np.int64) if unit is not None else [None] * count,
            'role': roles,
            'in_sample': [name in IN_SAMPLE for name in roles],
            'pieces_total': pieces.sum(axis=1).astype(np.int64) if pieces is not None else [None] * count,
        },
        schema=ROWS_SCHEMA,
    )

    return EmbeddingTable(
        run=info.key,
        run_name=info.name,
        held_out=info.held_out,
        scratch=info.scratch,
        fixture=info.fixture,
        vectors=vectors.astype(np.float32, copy=False),
        rows=rows,
        pieces=pieces.astype(np.int64) if pieces is not None else None,
        text_ids=text_ids.astype(np.uint64) if text_ids is not None else None,
        text_vectors=text_vectors.astype(np.float32, copy=False) if text_vectors is not None else None,
    )
