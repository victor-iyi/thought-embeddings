"""What every diagnostic shares: the backend, the result record, blocked products and the brain-free features."""

import importlib
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from ..frames import EmbeddingTable

type Backend = Literal['numpy', 'cupy']
"""Where the linear algebra runs."""

type Matrix = NDArray[np.floating]
"""Rows by columns, on the host."""

# CuPy ships no type information and its arrays mirror NumPy's, so arrays on the chosen backend share one alias.
type DeviceArray = Any
"""An array on the chosen backend: a NumPy or a CuPy array."""

BLOCK_BYTES: Final[int] = 64 << 20
"""The most a blocked product holds at once."""

MIN_ROWS: Final[int] = 3
"""Fewer rows than this give no statistic here."""

RSA_ROWS: Final[int] = 2000
"""Rows RSA keeps at most (a seeded sample), so its square rank matrix stays near 32 MB."""

DESCRIPTIVE: Final[str] = 'descriptive'
"""What every result here is: a description, never evidence of a property."""


class DiagnosticsError(ValueError):
    """The inputs cannot give the statistic: rows disagree, a backend is missing, too few rows."""


@dataclass(frozen=True, slots=True)
class Statistic:
    """One descriptive statistic of one run's rows, its permutation control, and the same on brain-free features.

    Note:
        `p` is None where the control cannot give a meaningful one (a shuffled-columns control any correlated matrix
        beats); `permutations` is the number of draws actually used. `pairs` counts the row pairs a pairwise statistic
        stood on, and a statistic with none is NaN and says so in `note`.
    """

    name: str
    value: float
    rows: int
    control: str
    control_mean: float
    p: float | None
    permutations: int
    comparators: tuple[tuple[str, float], ...] = field(default=())
    comparator_controls: tuple[tuple[str, float], ...] = field(default=())
    pairs: int | None = None
    note: str = DESCRIPTIVE

    def __repr__(self) -> str:
        """Says the result is descriptive, with its rows, control and brain-free comparators."""
        controls = dict(self.comparator_controls)
        compared = (
            ', '.join(
                f'{name} {value:.4f}' + (f' (control {controls[name]:.4f})' if name in controls else '')
                for name, value in self.comparators
            )
            or 'none'
        )
        p = 'n/a' if self.p is None else f'{self.p:.4f}'
        pairs = '' if self.pairs is None else f', {self.pairs} pairs'

        return (
            f'Statistic({self.note} {self.name} {self.value:.4f} on {self.rows} rows{pairs}; '
            f'control ({self.control}, {self.permutations} draws) {self.control_mean:.4f}, p {p}; '
            f'brain-free on the same rows: {compared})'
        )


def module(backend: Backend) -> ModuleType:
    """NumPy, or CuPy when asked and installed.

    Raises:
        DiagnosticsError: CuPy was asked for and cannot be imported.
    """
    if backend == 'numpy':
        return np

    try:
        return importlib.import_module('cupy')
    except ImportError as error:
        raise DiagnosticsError(
            'backend cupy needs the gpu extra in the child kernel (CuPy is not installed)'
        ) from error


def host(value: DeviceArray) -> float:
    """A backend scalar as a host float."""
    return float(value.get() if hasattr(value, 'get') else value)


def rows_per_block(rows: int, width: int) -> int:
    """Rows per block so a `rows x width` float32 product stays under the memory bound."""
    return max(1, min(rows, BLOCK_BYTES // max(1, width * 4)))


def standardise(xp: ModuleType, x: Matrix) -> DeviceArray:
    """Columns centred and scaled to unit variance on the backend, in float32; a constant column stays zero."""
    values = xp.asarray(x, dtype=xp.float32)
    centred = values - values.mean(axis=0, dtype=xp.float64).astype(xp.float32)
    scale = centred.std(axis=0, dtype=xp.float64).astype(xp.float32)

    return centred / xp.where(scale > 0, scale, xp.float32(1))


def unit_rows(xp: ModuleType, x: Matrix) -> DeviceArray:
    """Standardised columns, then every row scaled to unit length (a zero row stays zero)."""
    values = standardise(xp, x)
    norms = xp.linalg.norm(values, axis=1, keepdims=True)

    return values / xp.where(norms > 0, norms, xp.float32(1))


def centred(xp: ModuleType, x: Matrix) -> DeviceArray:
    """Columns centred on the backend, float32."""
    values = xp.asarray(x, dtype=xp.float32)

    return values - values.mean(axis=0, dtype=xp.float64).astype(xp.float32)


def p_value(null: NDArray[np.float64], value: float, *, lower: bool) -> float | None:
    """The permutation p of `value` against its null draws, counting the observed value as one draw."""
    finite = null[np.isfinite(null)]
    if finite.size == 0 or math.isnan(value):
        return None

    extreme = (finite <= value) if lower else (finite >= value)

    return float((1 + int(extreme.sum())) / (1 + finite.size))


def null_mean(null: NDArray[np.float64]) -> float:
    """The mean of the finite null draws, NaN without one."""
    finite = null[np.isfinite(null)]

    return float(finite.mean()) if finite.size else math.nan


def checked(brain_free: Mapping[str, Matrix] | None, rows: int, *, columns: int = 1) -> dict[str, Matrix]:
    """The brain-free matrices of at least `columns` columns, each checked to hold the same rows."""
    found = {}
    for name, matrix in (brain_free or {}).items():
        if matrix.shape[0] != rows:
            raise DiagnosticsError(f'brain-free {name} has {matrix.shape[0]} rows, the embeddings {rows}')
        if matrix.shape[1] >= columns:
            found[name] = matrix

    return found


def compare(
    statistic: Callable[[Matrix], float], brain_free: Mapping[str, Matrix] | None, rows: int, *, columns: int = 1
) -> tuple[tuple[str, float], ...]:
    """The same statistic on each brain-free matrix of the same rows with at least `columns` columns.

    Note:
        A one-column feature has effective rank one and a uniformity set by its class balance alone, so those
        statistics pass `columns=2` and print no comparator that is fixed by construction.
    """
    return tuple((name, statistic(matrix)) for name, matrix in checked(brain_free, rows, columns=columns).items())


def gram_of(xp: ModuleType, values: DeviceArray) -> DeviceArray:
    """`values.T @ values` summed over row blocks in float64."""
    rows, width = values.shape
    gram = xp.zeros((width, width), dtype=xp.float64)
    step = rows_per_block(rows, width)
    for start in range(0, rows, step):
        block = values[start : start + step]
        gram += (block.T @ block).astype(xp.float64)

    return gram


def features(table: EmbeddingTable) -> dict[str, Matrix]:
    """Brain-free matrices on the table's rows: word count, and the piece signature and profile when present."""
    found: dict[str, Matrix] = {}
    words = table.rows.get_column('n_words')
    if words.null_count() == 0:
        found['word count'] = words.to_numpy().astype(np.float32).reshape(-1, 1)

    if table.pieces is not None:
        found['piece signature'] = table.pieces.sum(axis=1, dtype=np.float32).reshape(-1, 1)
        found['piece profile'] = table.pieces.astype(np.float32)

    return found


def text_targets(table: EmbeddingTable) -> Matrix | None:
    """Each row's text vector (by content id) when the archive carries the text gallery; None otherwise."""
    if table.text_ids is None or table.text_vectors is None:
        return None

    index = {int(content): position for position, content in enumerate(table.text_ids.tolist())}
    positions = [index.get(int(content), -1) for content in table.rows.get_column('content_id').to_list()]
    if min(positions, default=-1) < 0:
        return None

    return table.text_vectors[np.asarray(positions)]
