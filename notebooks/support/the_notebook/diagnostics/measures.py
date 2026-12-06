"""The statistics: effective rank, alignment and uniformity, linear CKA, RSA, and a 2-D projection for maps."""

import math
from collections.abc import Mapping
from types import ModuleType
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ._core import (
    DESCRIPTIVE,
    MIN_ROWS,
    RSA_ROWS,
    Backend,
    DeviceArray,
    DiagnosticsError,
    Matrix,
    Statistic,
    centred,
    checked,
    compare,
    gram_of,
    host,
    module,
    null_mean,
    p_value,
    rows_per_block,
    standardise,
    unit_rows,
)

PAIR: Final[int] = 2
"""Rows a pair needs."""

UNBIASED_ROWS: Final[int] = 4
"""Rows the unbiased HSIC estimator needs."""

NO_PAIRS: Final[str] = 'not evaluable: no two rows share a text'
"""The note of an alignment with no pair to stand on."""


def _erank(xp: ModuleType, x: Matrix) -> float:
    """Effective rank (RankMe): the exponential of the entropy of the centred rows' normalised singular values."""
    eigen = xp.clip(xp.linalg.eigvalsh(gram_of(xp, centred(xp, x))), 0, None)
    singular = xp.sqrt(eigen)
    total = host(singular.sum())
    if total <= 0:
        return math.nan

    share = singular / total
    share = share[share > 0]

    return math.exp(-host((share * xp.log(share)).sum()))


def effective_rank(  # noqa: PLR0913 - the options are keyword-only
    x: Matrix,
    *,
    brain_free: Mapping[str, Matrix] | None = None,
    permutations: int = 20,
    seed: int = 0,
    backend: Backend = 'numpy',
) -> Statistic:
    """Effective rank of the centred rows (no scaling), beside the same with every column shuffled apart.

    Note:
        Any correlated matrix beats the shuffled-columns control, so no p is given; the control's mean is shown.
    """
    xp = module(backend)
    rng = np.random.default_rng(seed)
    value = _erank(xp, x)
    null = np.array([_erank(xp, rng.permuted(x, axis=0)) for _ in range(permutations)], dtype=np.float64)

    return Statistic(
        name='effective rank (centred rows)',
        value=value,
        rows=x.shape[0],
        control='each column shuffled on its own',
        control_mean=null_mean(null),
        p=None,
        permutations=permutations,
        comparators=compare(lambda matrix: _erank(xp, matrix), brain_free, x.shape[0], columns=2),
    )


def _pair_count(labels: NDArray[np.int64]) -> int:
    """The pairs of rows that share a label."""
    counts = np.bincount(labels)

    return int((counts * (counts - 1) // 2).sum())


def _alignment(xp: ModuleType, units: DeviceArray, labels: NDArray[np.int64]) -> float:
    """Mean squared distance between rows of the same group, from per-group sums: no pair is ever listed."""
    order = np.argsort(labels, kind='stable')
    grouped = labels[order]
    values = units[xp.asarray(order)].astype(xp.float64)
    starts = np.flatnonzero(np.r_[True, grouped[1:] != grouped[:-1]])
    counts = np.diff(np.r_[starts, grouped.size])
    pairs = float((counts * (counts - 1) / 2).sum())
    if pairs == 0:
        return math.nan

    ends = xp.asarray(starts + counts)
    begins = xp.asarray(starts)
    cumulative = xp.concatenate([xp.zeros((1, values.shape[1])), xp.cumsum(values, axis=0)])
    squares = xp.concatenate([xp.zeros(1), xp.cumsum((values * values).sum(axis=1))])
    sums = cumulative[ends] - cumulative[begins]
    norms = squares[ends] - squares[begins]
    # Over the pairs of a group of m rows, the summed squared distance is m * sum |x|^2 - |sum x|^2.
    within = xp.asarray(counts, dtype=xp.float64) * norms - (sums * sums).sum(axis=1)

    return host(within.sum()) / pairs


def _group_sums(
    values: NDArray[np.float64], labels: NDArray[np.int64], groups: int
) -> tuple[NDArray, NDArray, NDArray]:
    """Per label: the row count, the sum of rows and the sum of squared row norms."""
    sums = np.zeros((groups, values.shape[1]))
    np.add.at(sums, labels, values)

    return np.bincount(labels, minlength=groups), sums, np.bincount(labels, (values * values).sum(axis=1), groups)


def _cross(held: tuple[NDArray, NDArray, NDArray], reference: tuple[NDArray, NDArray, NDArray]) -> tuple[float, int]:
    """Mean squared distance over every held-out and reference pair of one text, and the number of such pairs."""
    held_count, held_sum, held_norm = held
    ref_count, ref_sum, ref_norm = reference
    pairs = int((held_count * ref_count).sum())
    if pairs == 0:
        return math.nan, 0

    # Over the pairs of a text, sum |h - t|^2 = |T| sum |h|^2 + |H| sum |t|^2 - 2 (sum h) . (sum t).
    total = (ref_count * held_norm + held_count * ref_norm - 2 * (held_sum * ref_sum).sum(axis=1)).sum()

    return float(total) / pairs, pairs


def cross_alignment(  # noqa: PLR0913 - the options are keyword-only
    x: Matrix,
    groups: NDArray[np.integer],
    reference: Matrix,
    reference_groups: NDArray[np.integer],
    *,
    permutations: int = 200,
    seed: int = 0,
    backend: Backend = 'numpy',
) -> Statistic:
    """Alignment of each held-out row with the reference (training) readers' rows of the same text.

    Note:
        Both sets share one column standardisation, then rows are unit length. The control shuffles the text labels
        of the held-out rows only, so the reference stays fixed.
    """
    xp = module(backend)
    rng = np.random.default_rng(seed)
    texts, labels = np.unique(np.r_[np.asarray(groups), np.asarray(reference_groups)], return_inverse=True)
    units = unit_rows(xp, np.concatenate([x, reference]))
    getter = getattr(units, 'get', None)
    values = np.asarray(getter() if callable(getter) else units, dtype=np.float64)
    count = x.shape[0]
    held_labels, ref_labels = labels[:count].astype(np.int64), labels[count:].astype(np.int64)
    ref = _group_sums(values[count:], ref_labels, texts.size)
    value, pairs = _cross(_group_sums(values[:count], held_labels, texts.size), ref)
    null = np.array(
        [
            _cross(_group_sums(values[:count], rng.permutation(held_labels), texts.size), ref)[0]
            for _ in range(permutations)
        ]
        if pairs
        else [],
        dtype=np.float64,
    )

    return Statistic(
        name='alignment to the reference readers (same text; columns standardised, unit rows)',
        value=value,
        rows=count,
        control='held-out text labels shuffled',
        control_mean=null_mean(null),
        p=p_value(null, value, lower=True) if pairs else None,
        permutations=permutations if pairs else 0,
        pairs=pairs,
        note=DESCRIPTIVE if pairs else 'not evaluable: no reference row shares a text with a held-out row',
    )


def _uniformity(xp: ModuleType, units: DeviceArray, t: float) -> float:
    """Log of the mean of exp(-t |x_i - x_j|^2) over all pairs of rows, in row blocks."""
    rows = units.shape[0]
    if rows < PAIR:
        return math.nan

    squares = (units * units).sum(axis=1)
    total = 0.0
    step = rows_per_block(rows, rows)
    for start in range(0, rows, step):
        block = units[start : start + step]
        distances = squares[start : start + step, None] + squares[None, :] - 2 * (block @ units.T)
        # The diagonal (a row with itself, distance zero) adds one per row and is taken back out.
        total += host(xp.exp(-t * xp.clip(distances, 0, None)).sum(dtype=xp.float64)) - block.shape[0]

    return math.log(max(total, 0.0) / (rows * (rows - 1))) if total > 0 else -math.inf


def alignment_uniformity(  # noqa: PLR0913 - the options are keyword-only
    x: Matrix,
    groups: NDArray[np.integer],
    *,
    brain_free: Mapping[str, Matrix] | None = None,
    t: float = 2.0,
    permutations: int = 200,
    seed: int = 0,
    backend: Backend = 'numpy',
) -> tuple[Statistic, Statistic]:
    """Alignment of rows that share a text (against shuffled text labels) and uniformity (against shuffled columns).

    Note:
        Alignment reports its pairs and is NaN with none; it carries no brain-free comparator, since every feature here
        is a function of the text and so aligns perfectly by construction.
    """
    xp = module(backend)
    rng = np.random.default_rng(seed)
    labels = np.unique(np.asarray(groups), return_inverse=True)[1].astype(np.int64)
    units = unit_rows(xp, x)
    pairs = _pair_count(labels)
    aligned = _alignment(xp, units, labels)
    draws = permutations if pairs else 0
    null = np.array([_alignment(xp, units, rng.permutation(labels)) for _ in range(draws)], dtype=np.float64)
    # Every brain-free feature here is a function of the text, so its same-text alignment is zero by construction.
    alignment = Statistic(
        name='alignment (same text; columns standardised, unit rows)',
        value=aligned,
        rows=x.shape[0],
        control='text labels shuffled',
        control_mean=null_mean(null),
        p=p_value(null, aligned, lower=True) if pairs else None,
        permutations=draws,
        pairs=pairs,
        note=DESCRIPTIVE if pairs else NO_PAIRS,
    )

    # Uniformity is O(n^2) per draw, so its control takes a few draws only, and with so few no p is given.
    shuffled_draws = max(1, min(permutations, 5))
    uniform = _uniformity(xp, units, t)
    shuffled = np.array([_uniformity(xp, unit_rows(xp, rng.permuted(x, axis=0)), t) for _ in range(shuffled_draws)])
    uniformity = Statistic(
        name=f'uniformity (t={t:g}; columns standardised, unit rows)',
        value=uniform,
        rows=x.shape[0],
        control='each column shuffled on its own',
        control_mean=null_mean(shuffled),
        p=None,
        permutations=shuffled_draws,
        comparators=compare(
            lambda matrix: _uniformity(xp, unit_rows(xp, matrix), t), brain_free, x.shape[0], columns=2
        ),
    )

    return alignment, uniformity


def _hsic(xp: ModuleType, a: DeviceArray, b: DeviceArray) -> float:
    """The unbiased HSIC of linear kernels (Song et al. 2012), from feature-space sums: no N x N kernel is made."""
    rows = a.shape[0]
    if rows < UNBIASED_ROWS:
        return math.nan

    cross = xp.zeros((b.shape[1], a.shape[1]), dtype=xp.float64)
    step = rows_per_block(rows, max(a.shape[1], b.shape[1]))
    for start in range(0, rows, step):
        cross += (b[start : start + step].T @ a[start : start + step]).astype(xp.float64)

    left = a.astype(xp.float64)
    right = b.astype(xp.float64)
    # The kernels with their diagonals removed, K~ = A A^T - diag and L~ likewise, enter only through these sums.
    k_diag = (left * left).sum(axis=1)
    l_diag = (right * right).sum(axis=1)
    k_sum = left.sum(axis=0)
    l_sum = right.sum(axis=0)
    trace = host((cross * cross).sum()) - host((k_diag * l_diag).sum())
    k_total = host(k_sum @ k_sum) - host(k_diag.sum())
    l_total = host(l_sum @ l_sum) - host(l_diag.sum())
    middle = host(((left @ k_sum - k_diag) * (right @ l_sum - l_diag)).sum())
    n = float(rows)

    return (trace + k_total * l_total / ((n - 1) * (n - 2)) - 2 * middle / (n - 2)) / (n * (n - 3))


def _cka(xp: ModuleType, a: DeviceArray, b: DeviceArray, self_a: float, self_b: float) -> float:
    """Debiased linear CKA of two centred matrices given each one's own unbiased HSIC."""
    if not self_a > 0 or not self_b > 0:
        return math.nan

    return _hsic(xp, a, b) / math.sqrt(self_a * self_b)


def linear_cka(  # noqa: PLR0913 - the options are keyword-only
    x: Matrix,
    y: Matrix,
    *,
    brain_free: Mapping[str, Matrix] | None = None,
    permutations: int = 100,
    seed: int = 0,
    backend: Backend = 'numpy',
) -> Statistic:
    """Debiased linear CKA between the rows and a target on the same rows (text vectors), against shuffled target rows.

    Note:
        The unbiased estimator sits near zero for unrelated matrices whatever their widths, so the model and each
        brain-free comparator compare on one scale; each comparator carries its own control under the same shuffles.

    Raises:
        DiagnosticsError: The two matrices have different row counts.
    """
    if x.shape[0] != y.shape[0]:
        raise DiagnosticsError(f'CKA needs the same rows: {x.shape[0]} and {y.shape[0]}')

    xp = module(backend)
    rng = np.random.default_rng(seed)
    target = centred(xp, y)
    self_target = _hsic(xp, target, target)
    sources = {'': centred(xp, x)} | {
        name: centred(xp, matrix) for name, matrix in checked(brain_free, x.shape[0]).items()
    }
    selves = {name: _hsic(xp, source, source) for name, source in sources.items()}
    values = {name: _cka(xp, source, target, selves[name], self_target) for name, source in sources.items()}
    nulls: dict[str, list[float]] = {name: [] for name in sources}
    for _ in range(permutations):
        shuffled = target[xp.asarray(rng.permutation(y.shape[0]))]
        for name, source in sources.items():
            nulls[name].append(_cka(xp, source, shuffled, selves[name], self_target))

    null = np.array(nulls.pop(''), dtype=np.float64)
    value = values.pop('')

    return Statistic(
        name='linear CKA (debiased; centred) with the text targets',
        value=value,
        rows=x.shape[0],
        control='target rows shuffled',
        control_mean=null_mean(null),
        p=p_value(null, value, lower=False),
        permutations=permutations,
        comparators=tuple(values.items()),
        comparator_controls=tuple((name, null_mean(np.array(draws))) for name, draws in nulls.items()),
    )


def _ranks(xp: ModuleType, values: DeviceArray) -> DeviceArray:
    """Average ranks (ties share their mean rank), as Spearman needs."""
    _, inverse, counts = xp.unique(values, return_inverse=True, return_counts=True)
    ends = xp.cumsum(counts)

    return (ends - (counts - 1) / 2.0)[inverse.reshape(-1)]


def _distances(xp: ModuleType, x: Matrix, upper: tuple[DeviceArray, DeviceArray]) -> DeviceArray:
    """The condensed Euclidean distances between rows of the standardised matrix."""
    values = standardise(xp, x)
    squares = (values * values).sum(axis=1)
    square = xp.clip(squares[:, None] + squares[None, :] - 2 * (values @ values.T), 0, None)

    return xp.sqrt(square[upper])


def _pearson(xp: ModuleType, a: DeviceArray, b: DeviceArray) -> float:
    """Pearson correlation of two vectors, NaN when either is constant."""
    a = a - a.mean()
    b = b - b.mean()
    scale = math.sqrt(host((a * a).sum()) * host((b * b).sum()))

    return host((a * b).sum()) / scale if scale > 0 else math.nan


def rsa(  # noqa: PLR0913 - the options are keyword-only
    x: Matrix,
    y: Matrix,
    *,
    brain_free: Mapping[str, Matrix] | None = None,
    permutations: int = 200,
    max_rows: int = RSA_ROWS,
    seed: int = 0,
    backend: Backend = 'numpy',
) -> Statistic:
    """Spearman correlation of the rows' distance structure with a target's, against shuffled target rows (Mantel).

    Raises:
        DiagnosticsError: The two matrices have different row counts, or fewer than three rows.
    """
    if x.shape[0] != y.shape[0]:
        raise DiagnosticsError(f'RSA needs the same rows: {x.shape[0]} and {y.shape[0]}')
    if x.shape[0] < MIN_ROWS:
        raise DiagnosticsError(f'RSA needs at least {MIN_ROWS} rows')

    xp = module(backend)
    rng = np.random.default_rng(seed)
    keep = (
        np.sort(rng.choice(x.shape[0], size=max_rows, replace=False))
        if x.shape[0] > max_rows
        else np.arange(x.shape[0])
    )
    count = keep.size
    upper = tuple(xp.asarray(index) for index in np.triu_indices(count, k=1))
    target = _ranks(xp, _distances(xp, y[keep], upper))
    # The target's ranks as a square matrix, so a shuffle of its rows is an index, not a new ranking.
    square = xp.zeros((count, count), dtype=xp.float64)
    square[upper] = target
    square = square + square.T

    sources = {'': _ranks(xp, _distances(xp, x[keep], upper))} | {
        name: _ranks(xp, _distances(xp, matrix[keep], upper))
        for name, matrix in checked(brain_free, x.shape[0]).items()
    }
    values = {name: _pearson(xp, source, target) for name, source in sources.items()}
    nulls: dict[str, list[float]] = {name: [] for name in sources}
    for _ in range(permutations):
        order = xp.asarray(rng.permutation(count))
        shuffled = square[order][:, order][upper]
        for name, source in sources.items():
            nulls[name].append(_pearson(xp, source, shuffled))

    null = np.array(nulls.pop(''), dtype=np.float64)
    value = values.pop('')

    return Statistic(
        name='RSA (Spearman of Euclidean distances; columns standardised) with the text targets',
        value=value,
        rows=count,
        control='target rows shuffled (Mantel)',
        control_mean=null_mean(null),
        p=p_value(null, value, lower=False),
        permutations=permutations,
        comparators=tuple(values.items()),
        comparator_controls=tuple((name, null_mean(np.array(draws))) for name, draws in nulls.items()),
    )


def pca2(x: Matrix, *, backend: Backend = 'numpy') -> NDArray[np.float64]:
    """The rows projected on their first two principal axes, each axis signed so its largest loading is positive."""
    xp = module(backend)
    values = centred(xp, x)
    _, vectors = xp.linalg.eigh(gram_of(xp, values))
    axes = vectors[:, ::-1][:, :2]
    signs = xp.sign(axes[xp.argmax(xp.abs(axes), axis=0), xp.arange(2)])
    projected = values.astype(xp.float64) @ (axes * xp.where(signs == 0, 1, signs))
    getter = getattr(projected, 'get', None)

    return np.asarray(getter() if callable(getter) else projected)
