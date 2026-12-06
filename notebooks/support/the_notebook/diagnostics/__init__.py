"""Descriptive geometry of one run's embeddings, each statistic beside a permutation control and brain-free features.

Effective rank, alignment (within the rows and to the training readers), uniformity, debiased linear CKA and RSA run on
NumPy, or on CuPy when asked (imported only
then). Products are blocked in float32 with float64 sums, so no N x N x k array is ever made.
"""

from collections.abc import Collection
from dataclasses import dataclass
from typing import Final

import polars as pl

from ..frames import EmbeddingTable
from ._core import (
    BLOCK_BYTES,
    DESCRIPTIVE,
    MIN_ROWS,
    RSA_ROWS,
    Backend,
    DiagnosticsError,
    Matrix,
    Statistic,
    features,
    module,
    text_targets,
)
from .measures import alignment_uniformity, cross_alignment, effective_rank, linear_cka, pca2, rsa

__all__ = [
    'BLOCK_BYTES',
    'DESCRIPTIVE',
    'MIN_ROWS',
    'RSA_ROWS',
    'Backend',
    'DiagnosticsError',
    'Geometry',
    'Matrix',
    'Statistic',
    'alignment_uniformity',
    'cross_alignment',
    'effective_rank',
    'features',
    'geometry',
    'linear_cka',
    'module',
    'pca2',
    'rsa',
    'text_targets',
]


# Each control of effective rank needs an eigendecomposition per draw, so it is capped at this many draws.
RANK_DRAWS: Final[int] = 20
"""The most draws the effective rank's control takes."""

REFERENCE_ROLE: Final[str] = 'train'
"""The role whose rows held-out rows are aligned to: the training readers."""


@dataclass(frozen=True, slots=True)
class Geometry:
    """The descriptive statistics of one run's rows of some roles; never pooled across folds or models."""

    run: str
    run_name: str
    held_out: str | None
    roles: tuple[str, ...]
    scratch: bool
    fixture: bool
    statistics: tuple[Statistic, ...]
    skipped: tuple[tuple[str, str], ...] = ()

    def frame(self) -> pl.DataFrame:
        """One row per statistic, with the run's marks, pairs, and each brain-free comparator and its control."""
        rows = [
            {
                'run_name': self.run_name,
                'held_out': self.held_out,
                'roles': '+'.join(self.roles),
                'scratch': self.scratch,
                'fixture': self.fixture,
                'statistic': statistic.name,
                'value': statistic.value,
                'rows': statistic.rows,
                'pairs': statistic.pairs,
                'control': statistic.control,
                'control_mean': statistic.control_mean,
                'p': statistic.p,
                'draws': statistic.permutations,
                **{f'brain-free: {name}': value for name, value in statistic.comparators},
                **{f'brain-free control: {name}': value for name, value in statistic.comparator_controls},
                'note': statistic.note,
            }
            for statistic in self.statistics
        ]

        return pl.DataFrame(rows, infer_schema_length=None)

    def __repr__(self) -> str:
        """Names the run, the roles, its marks, each descriptive statistic and what was skipped."""
        inner = '\n  '.join(repr(statistic) for statistic in self.statistics)
        roles = '+'.join(self.roles)
        marks = ''.join(
            f' [{name.upper()}]' for name, on in (('fixture', self.fixture), ('scratch', self.scratch)) if on
        )
        skipped = ''.join(f'\n  skipped {name}: {why}' for name, why in self.skipped)

        head = f'Geometry({DESCRIPTIVE}{marks}; {self.run_name}, held out {self.held_out}, roles {roles})'

        return f'{head}:\n  {inner}{skipped}'


def geometry(
    table: EmbeddingTable,
    *,
    roles: Collection[str] = ('test',),
    permutations: int = 100,
    seed: int = 0,
    backend: Backend = 'numpy',
) -> Geometry:
    """Every statistic here on one run's rows of `roles`, each beside its control and the brain-free features.

    Note:
        Rows of role `none` are left out unless `roles` names them. A statistic the archive cannot give (no text
        vectors, no piece counts, no training rows) is listed in `skipped` with the reason.

    Raises:
        DiagnosticsError: The roles select fewer than three rows.
    """
    chosen = table.select(roles)
    if chosen.rows.height < MIN_ROWS:
        raise DiagnosticsError(f'{chosen.rows.height} rows of roles {", ".join(roles)}: too few for any statistic')

    x = chosen.vectors
    brain_free = features(chosen)
    groups = chosen.rows.get_column('content_id').to_numpy()
    skipped = []
    if table.pieces is None:
        skipped.append(('piece signature and profile comparators', 'the archive has no piece counts'))

    statistics = [
        effective_rank(x, brain_free=brain_free, permutations=min(permutations, RANK_DRAWS), seed=seed, backend=backend)
    ]
    statistics.extend(
        alignment_uniformity(x, groups, brain_free=brain_free, permutations=permutations, seed=seed, backend=backend)
    )
    reference = table.select((REFERENCE_ROLE,))
    if REFERENCE_ROLE in roles or reference.rows.is_empty():
        skipped.append(('alignment to the reference readers', 'no training rows outside the chosen roles'))
    else:
        statistics.append(
            cross_alignment(
                x,
                groups,
                reference.vectors,
                reference.rows.get_column('content_id').to_numpy(),
                permutations=permutations,
                seed=seed,
                backend=backend,
            )
        )

    target = text_targets(chosen)
    if target is None:
        skipped.append(('linear CKA and RSA', 'the archive has no text vectors for these rows'))
    else:
        statistics.append(
            linear_cka(x, target, brain_free=brain_free, permutations=permutations, seed=seed, backend=backend)
        )
        statistics.append(rsa(x, target, brain_free=brain_free, permutations=permutations, seed=seed, backend=backend))

    return Geometry(
        run=table.run,
        run_name=table.run_name,
        held_out=table.held_out,
        roles=tuple(roles),
        scratch=table.scratch,
        fixture=table.fixture,
        statistics=tuple(statistics),
        skipped=tuple(skipped),
    )
