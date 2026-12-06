"""Descriptive diagnostics: each statistic is right on small cases, has its control and brain-free comparators."""

import dataclasses
import importlib.util
import math

import numpy as np
import polars as pl
import pytest
from the_notebook import diagnostics, frames
from the_notebook.diagnostics import _core
from the_notebook.frames import EmbeddingTable


def rng() -> np.random.Generator:
    """A fixed generator."""
    return np.random.default_rng(7)


def test_effective_rank_is_near_the_width_for_isotropic_rows_and_one_for_a_line() -> None:
    isotropic = rng().standard_normal((4000, 8)).astype(np.float32)
    line = np.outer(rng().standard_normal(500), np.arange(1, 9)).astype(np.float32)

    wide = diagnostics.effective_rank(isotropic, permutations=3)
    narrow = diagnostics.effective_rank(line, permutations=3)

    assert wide.value == pytest.approx(8, abs=0.1)
    assert narrow.value == pytest.approx(1, abs=0.01)
    assert narrow.control_mean > 5
    assert narrow.p is None


def test_effective_rank_shows_variance_collapse_that_scaling_columns_would_hide() -> None:
    generator = rng()
    dominant = generator.standard_normal((400, 2)) @ generator.standard_normal((2, 64)) * 10
    collapsed = (dominant + 0.1 * generator.standard_normal((400, 64))).astype(np.float32)

    result = diagnostics.effective_rank(collapsed, permutations=2)

    assert result.value < 5
    assert result.name == 'effective rank (centred rows)'


def test_blocked_products_equal_one_product(monkeypatch: pytest.MonkeyPatch) -> None:
    values = rng().standard_normal((257, 6)).astype(np.float32)
    whole = diagnostics.effective_rank(values, permutations=0).value

    monkeypatch.setattr(_core, 'BLOCK_BYTES', 6 * 4 * 10)
    blocked = diagnostics.effective_rank(values, permutations=0).value

    assert blocked == pytest.approx(whole, rel=1e-6)


def test_alignment_is_zero_for_identical_rows_of_a_text_and_its_control_is_not() -> None:
    base = rng().standard_normal((20, 5)).astype(np.float32)
    rows = np.repeat(base, 3, axis=0)
    groups = np.repeat(np.arange(20), 3)

    alignment, uniformity = diagnostics.alignment_uniformity(rows, groups, permutations=50)

    assert alignment.value == pytest.approx(0, abs=1e-5)
    assert alignment.control_mean > 0.5
    assert alignment.p == pytest.approx(1 / 51)
    assert alignment.pairs == 60
    assert uniformity.permutations == 5
    assert uniformity.p is None


def test_alignment_with_no_shared_text_is_not_evaluable_and_says_so() -> None:
    values = rng().standard_normal((30, 4)).astype(np.float32)

    alignment, _ = diagnostics.alignment_uniformity(values, np.arange(30), permutations=10)

    assert math.isnan(alignment.value)
    assert alignment.pairs == 0
    assert alignment.p is None
    assert alignment.note.startswith('not evaluable')


def test_cross_alignment_pairs_each_held_out_row_with_the_reference_rows_of_its_text() -> None:
    texts = rng().standard_normal((10, 5)).astype(np.float32)
    held = texts + 0.01 * rng().standard_normal((10, 5)).astype(np.float32)
    reference = np.repeat(texts, 2, axis=0)

    result = diagnostics.cross_alignment(held, np.arange(10), reference, np.repeat(np.arange(10), 2), permutations=20)

    assert result.pairs == 20
    assert result.value < result.control_mean
    assert result.p == pytest.approx(1 / 21)


def test_uniformity_equals_the_pairwise_definition() -> None:
    values = rng().standard_normal((30, 4)).astype(np.float32)
    units = (values - values.mean(axis=0)) / values.std(axis=0)
    units /= np.linalg.norm(units, axis=1, keepdims=True)
    distances = ((units[:, None, :] - units[None, :, :]) ** 2).sum(axis=2)
    upper = distances[np.triu_indices(30, k=1)]
    expected = math.log(np.exp(-2 * upper).mean())

    _, uniformity = diagnostics.alignment_uniformity(values, np.arange(30), permutations=1)

    assert uniformity.value == pytest.approx(expected, rel=1e-4)


def debiased_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Debiased linear CKA from explicit kernels with zeroed diagonals (Song et al. 2012)."""

    def hsic(k: np.ndarray, l: np.ndarray) -> float:  # noqa: E741 - the estimator's own letters
        n = k.shape[0]
        k, l = k - np.diag(np.diag(k)), l - np.diag(np.diag(l))  # noqa: E741
        ones = np.ones(n)
        middle = ones @ k @ l @ ones

        return (np.trace(k @ l) + ones @ k @ ones * (ones @ l @ ones) / ((n - 1) * (n - 2)) - 2 * middle / (n - 2)) / (
            n * (n - 3)
        )

    xc, yc = (x - x.mean(axis=0)).astype(np.float64), (y - y.mean(axis=0)).astype(np.float64)
    kx, ky = xc @ xc.T, yc @ yc.T

    return hsic(kx, ky) / math.sqrt(hsic(kx, kx) * hsic(ky, ky))


def test_linear_cka_matches_the_debiased_formula_and_is_one_against_a_rotation_of_itself() -> None:
    x = rng().standard_normal((200, 6)).astype(np.float32)
    y = rng().standard_normal((200, 4)).astype(np.float32)
    rotation = np.linalg.qr(rng().standard_normal((6, 6)))[0].astype(np.float32)

    against_y = diagnostics.linear_cka(x, y, permutations=20)
    against_self = diagnostics.linear_cka(x, x @ rotation, permutations=20)

    assert against_y.value == pytest.approx(debiased_cka(x, y), rel=1e-4, abs=1e-6)
    assert against_self.value == pytest.approx(1, abs=1e-4)
    assert against_self.p == pytest.approx(1 / 21)


def test_linear_cka_of_unrelated_wide_matrices_is_near_zero_and_comparators_carry_controls() -> None:
    generator = rng()
    x = generator.standard_normal((300, 256)).astype(np.float32)
    y = generator.standard_normal((300, 768)).astype(np.float32)
    words = generator.integers(3, 30, size=(300, 1)).astype(np.float32)

    result = diagnostics.linear_cka(x, y, brain_free={'word count': words}, permutations=10)

    assert abs(result.value) < 0.05
    assert abs(result.control_mean) < 0.05
    assert [name for name, _ in result.comparator_controls] == ['word count']


def test_rsa_equals_spearman_of_pairwise_distances_with_ties() -> None:
    stats = pytest.importorskip('scipy.stats')
    distance = pytest.importorskip('scipy.spatial.distance')
    x = rng().standard_normal((40, 5)).astype(np.float32)
    lengths = rng().integers(3, 6, size=(40, 1)).astype(np.float32)
    standard = (x - x.mean(axis=0)) / x.std(axis=0)
    scaled = (lengths - lengths.mean()) / lengths.std()
    expected = stats.spearmanr(distance.pdist(standard), distance.pdist(scaled)).statistic

    result = diagnostics.rsa(x, lengths, permutations=20)

    assert result.value == pytest.approx(expected, abs=1e-5)
    assert result.rows == 40


def test_rsa_keeps_a_bounded_seeded_sample_of_rows() -> None:
    x = rng().standard_normal((300, 3)).astype(np.float32)

    first = diagnostics.rsa(x, x, permutations=5, max_rows=100)
    second = diagnostics.rsa(x, x, permutations=5, max_rows=100)

    assert first.rows == 100
    assert first.value == pytest.approx(1)
    assert first == second


def test_brain_free_comparators_are_computed_on_the_same_rows_and_named() -> None:
    x = rng().standard_normal((50, 4)).astype(np.float32)
    words = rng().integers(3, 9, size=(50, 1)).astype(np.float32)

    result = diagnostics.linear_cka(x, x, brain_free={'word count': words}, permutations=5)

    assert [name for name, _ in result.comparators] == ['word count']


def test_a_brain_free_matrix_of_other_rows_is_refused() -> None:
    x = rng().standard_normal((50, 4)).astype(np.float32)

    with pytest.raises(diagnostics.DiagnosticsError, match='rows'):
        diagnostics.effective_rank(x, brain_free={'word count': np.ones((49, 1))}, permutations=0)


def test_every_result_says_it_is_descriptive() -> None:
    x = rng().standard_normal((50, 4)).astype(np.float32)

    text = repr(diagnostics.effective_rank(x, permutations=2))

    assert text.startswith('Statistic(descriptive effective rank (centred rows)')
    assert 'on 50 rows' in text


@pytest.mark.skipif(importlib.util.find_spec('cupy') is not None, reason='CuPy is installed here')
def test_asking_for_cupy_without_it_says_what_is_missing() -> None:
    with pytest.raises(diagnostics.DiagnosticsError, match='CuPy'):
        diagnostics.effective_rank(np.ones((4, 2), dtype=np.float32), backend='cupy')


def test_pca2_is_deterministic_and_its_axes_are_uncorrelated() -> None:
    x = rng().standard_normal((100, 5)).astype(np.float32) * np.array([5, 3, 1, 1, 1], dtype=np.float32)

    first = diagnostics.pca2(x)
    second = diagnostics.pca2(x)

    assert np.array_equal(first, second)
    assert abs(float(np.corrcoef(first[:, 0], first[:, 1])[0][1])) < 1e-6
    assert first[:, 0].var() > first[:, 1].var()


def table() -> EmbeddingTable:
    """Twelve rows of one run: four texts read by three subjects, with text vectors and piece counts."""
    generator = rng()
    texts = generator.standard_normal((4, 6)).astype(np.float32)
    content = np.tile(np.arange(4, dtype=np.uint64), 3)
    vectors = texts[content.astype(int)] + 0.1 * generator.standard_normal((12, 6)).astype(np.float32)
    rows = pl.DataFrame(
        {
            'row': range(12),
            'subject': ['S1'] * 4 + ['S2'] * 4 + ['S3'] * 4,
            'task': ['read'] * 12,
            'content_id': content,
            'n_words': np.tile([3, 4, 5, 6], 3),
            'unit': range(12),
            'role': ['test'] * 4 + ['train'] * 8,
            'in_sample': [False] * 4 + [True] * 8,
            'pieces_total': np.tile([4, 5, 7, 8], 3),
        },
        schema=frames.ROWS_SCHEMA,
    )

    return EmbeddingTable(
        run='k',
        run_name='x/base/d/loso/S1/1',
        held_out='S1',
        scratch=False,
        fixture=True,
        vectors=vectors.astype(np.float32),
        rows=rows,
        pieces=np.tile(np.array([[1, 3, 0], [2, 2, 1], [3, 3, 1], [4, 2, 2]]), (3, 1)),
        text_ids=np.arange(4, dtype=np.uint64),
        text_vectors=texts,
    )


def test_geometry_runs_every_statistic_on_one_runs_rows_beside_brain_free_features() -> None:
    result = diagnostics.geometry(table(), roles=('test', 'train'), permutations=10)

    names = [statistic.name for statistic in result.statistics]
    assert names == [
        'effective rank (centred rows)',
        'alignment (same text; columns standardised, unit rows)',
        'uniformity (t=2; columns standardised, unit rows)',
        'linear CKA (debiased; centred) with the text targets',
        'RSA (Spearman of Euclidean distances; columns standardised) with the text targets',
    ]
    compared = {statistic.name: [name for name, _ in statistic.comparators] for statistic in result.statistics}
    assert compared[names[0]] == ['piece profile']
    assert compared[names[1]] == []
    assert compared[names[3]] == ['word count', 'piece signature', 'piece profile']
    frame = result.frame()
    assert frame.get_column('roles').unique().to_list() == ['test+train']
    assert frame.get_column('fixture').to_list() == [True] * len(names)
    assert repr(result).startswith('Geometry(descriptive [FIXTURE]')


def test_geometry_on_a_held_out_reader_aligns_it_to_the_training_readers_and_names_what_it_skipped() -> None:
    bare = dataclasses.replace(table(), pieces=None, text_ids=None, text_vectors=None)

    result = diagnostics.geometry(bare, permutations=10)

    by_name = {statistic.name: statistic for statistic in result.statistics}
    within = by_name['alignment (same text; columns standardised, unit rows)']
    across = by_name['alignment to the reference readers (same text; columns standardised, unit rows)']
    assert within.pairs == 0
    assert within.note.startswith('not evaluable')
    assert across.pairs == 8
    assert all(not statistic.comparators for statistic in result.statistics)
    assert [name for name, _ in result.skipped] == [
        'piece signature and profile comparators',
        'linear CKA and RSA',
    ]
    assert 'skipped linear CKA and RSA' in repr(result)


def test_geometry_refuses_roles_with_too_few_rows() -> None:
    with pytest.raises(diagnostics.DiagnosticsError, match='too few'):
        diagnostics.geometry(table(), roles=('calibration',))
