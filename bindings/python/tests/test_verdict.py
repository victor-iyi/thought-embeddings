"""Tests for `thought_embeddings.verdict`: scoring against NumPy and SciPy oracles and the reference's numbers."""

import json
import math
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Final

import numpy
import pytest
from scipy import stats

import thought_embeddings
from thought_embeddings import verdict, view

PARITY: Final[Path] = Path(__file__).resolve().parents[3] / 'crates' / 'the-verdict' / 'tests' / 'fixtures' / 'parity'
"""The fixtures `the-verdict`'s own parity tests read: embeddings and what the Python reference measured on them."""

# `json.loads` is untyped upstream; named so the reference's tables below stay honest about it.
type Json = Any
"""A value read from the reference's JSON: nested dicts, lists, numbers and strings."""

EXPECTED: Final[Json] = json.loads((PARITY / 'expected.json').read_text())
"""What the Python reference reported for those fixtures, number by number."""

RELATIVE: Final[float] = 1e-9
"""The deterministic numbers must agree to this relative error."""

KS: Final[tuple[int, ...]] = (1, 5, 10)
"""The cut-offs of a scorecard."""


def reference(case: str) -> Json:
    """The reference's results for one fixture case, by name of measurement."""
    return EXPECTED['cases'][case]


def toy(subjects: int = 3, texts: int = 12, dim: int = 8, seed: int = 4) -> tuple[verdict.Embeddings, numpy.ndarray]:
    """Random embeddings where each text has its own direction plus noise, one reading per subject and text."""
    rng = numpy.random.default_rng(seed)
    directions = rng.normal(size=(texts, dim))
    names = [f'S{subject}' for subject in range(subjects) for _ in range(texts)]
    stimulus = numpy.tile(numpy.arange(1, texts + 1, dtype=numpy.uint64), subjects)
    length = numpy.tile(numpy.arange(3, 3 + texts), subjects)
    vectors = numpy.tile(directions, (subjects, 1)) + 0.8 * rng.normal(size=(subjects * texts, dim))
    readings = verdict.Readings.from_names(subject=names, stimulus=stimulus, length=length)

    return verdict.Embeddings(vectors, readings, name='toy'), vectors


def oracle_cross_reader(vectors: numpy.ndarray, subject: numpy.ndarray, stimulus: numpy.ndarray, held: int) -> dict:
    """Cross-reader retrieval of one held-out subject, brute force, ranks from SciPy (no ties in random floats)."""
    unit = vectors / (numpy.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12)
    queries = numpy.flatnonzero(subject == held)
    gallery = numpy.flatnonzero(subject != held)
    ranks, chance_top1, chance_percentile = [], [], []

    for query in queries:
        positive = stimulus[gallery] == stimulus[query]

        if not positive.any():
            continue

        scores = unit[gallery] @ unit[query]
        order = stats.rankdata(-scores, method='min')
        n, k = len(gallery), int(positive.sum())

        ranks.append(order[positive].min())
        chance_top1.append(k / n)
        chance_percentile.append(1 - ((n + 1) / (k + 1) - 1) / max(n - 1, 1))

    ranks = numpy.array(ranks)

    return {
        'top1': float((ranks <= 1).mean()),
        'top5': float((ranks <= 5).mean()),
        'top10': float((ranks <= 10).mean()),
        'mrr': float((1 / ranks).mean()),
        'chance_top1': float(numpy.mean(chance_top1)),
        'chance_rank_percentile': float(numpy.mean(chance_percentile)),
        'scored': len(ranks),
    }


def metrics_of(card: verdict.Scorecard) -> dict[str, float]:
    """A scorecard's values and chance levels under the reference's names."""
    return {
        'top1': card['top-1'].value,
        'top5': card['top-5'].value,
        'top10': card['top-10'].value,
        'mrr': card['mrr'].value,
        'rank_percentile': card['rank_percentile'].value,
        'chance_top1': card['top-1'].chance,
        'chance_rank_percentile': card['rank_percentile'].chance,
    }


def assert_matches(card: verdict.Scorecard, expected: Json, where: str) -> None:
    """Every number the reference reports for a scoring equals the card's, to 1e-9 relative."""
    measured = metrics_of(card)
    queries = card['top-1'].basis.queries

    for name, value in measured.items():
        if name not in expected:
            continue

        assert value == pytest.approx(expected[name], rel=RELATIVE, abs=1e-15), f'{where}: {name}'

    assert queries.scored == expected['n_queries'], where
    assert queries.excluded_no_positive == expected['excluded_no_positive'], where


@pytest.fixture(scope='module')
def main() -> verdict.Embeddings:
    """The fixture archive `case-main.npz`, read once."""
    return verdict.Embeddings.load(PARITY / 'case-main.npz')


@pytest.fixture(scope='module')
def ties() -> verdict.Embeddings:
    """The fixture archive `case-ties.npz`, read once."""
    return verdict.Embeddings.load(PARITY / 'case-ties.npz')


def test_the_module_is_exported_and_the_shell_is_the_module() -> None:
    """`the.verdict` is `thought_embeddings.verdict`, and `__all__` names what the module defines."""
    import the  # noqa: PLC0415

    assert the.verdict is thought_embeddings.verdict
    assert all(hasattr(verdict, name) for name in verdict.__all__)
    assert verdict.GALLERIES == ('cross-reader', 'cross-reader-band', 'text', 'text-band')


def test_cross_reader_scoring_equals_a_brute_force_numpy_oracle() -> None:
    """Each held-out subject's top-k, MRR and chance levels equal NumPy cosine ranking with SciPy ranks."""
    embeddings, vectors = toy()
    subject = numpy.asarray(embeddings.readings.subject)
    stimulus = numpy.asarray(embeddings.readings.stimulus)

    for held, name in enumerate(embeddings.readings.subjects):
        card = verdict.score(embeddings, trained_on='undeclared', holdout=name, floors=[], resamples=50)
        expected = oracle_cross_reader(vectors, subject, stimulus, held)

        for key in ('top1', 'top5', 'top10', 'mrr', 'chance_top1', 'chance_rank_percentile'):
            assert metrics_of(card)[key] == pytest.approx(expected[key], rel=1e-9), (name, key)

        assert card['top-1'].basis.queries.scored == expected['scored']


def test_cross_reader_matches_the_reference_on_every_holdout_of_both_fixtures(
    main: verdict.Embeddings, ties: verdict.Embeddings
) -> None:
    """The unbanded cross-subject gallery reproduces what the Python reference measured, holdout by holdout."""
    for case, embeddings in (('main', main), ('ties', ties)):
        by_holdout = reference(case)['cross_subject_holdout_retrieval']['by_holdout']

        assert sorted(by_holdout) == sorted(embeddings.readings.subjects)

        for subject, expected in by_holdout.items():
            card = verdict.score(embeddings, trained_on='undeclared', holdout=subject, floors=[], resamples=50)

            assert_matches(card, expected, f'{case}/{subject}')


@pytest.mark.parametrize('tol', [0, 1, 2])
def test_banded_cross_reader_matches_the_reference_stratified_retrieval(main: verdict.Embeddings, tol: int) -> None:
    """A length band of `tol` words gives the reference's stratified numbers, exclusions counted."""
    by_holdout = reference('main')['stratified_retrieval']['by_holdout']

    for subject, cells in by_holdout.items():
        card = verdict.score(
            main,
            trained_on='undeclared',
            gallery='cross-reader-band',
            tol=tol,
            holdout=subject,
            floors=[],
            resamples=50,
        )

        assert_matches(card, cells[f'tol{tol}'], f'tol{tol}/{subject}')
        assert card['top-1'].basis.gallery == 'cross-reader-band'
        assert card['top-1'].basis.tol == tol


def test_text_galleries_match_the_reference_rescoring(main: verdict.Embeddings) -> None:
    """Ranking readings against the texts, whole or banded, equals the reference's `_rescore_cell`."""
    full = reference('main')['rescore_cell']['variants']['full']['by_holdout']

    for subject, held in full.items():
        whole = verdict.score(main, trained_on='undeclared', gallery='text', holdout=subject, floors=[], resamples=50)

        assert_matches(whole, held['cells']['text'], f'text/{subject}')

        for tol in (0, 1, 2):
            banded = verdict.score(
                main, trained_on='undeclared', gallery='text-band', tol=tol, holdout=subject, floors=[], resamples=50
            )

            assert_matches(banded, held['cells'][f'band_tol{tol}'], f'text-band{tol}/{subject}')


def test_the_length_floor_on_a_text_gallery_equals_the_reference_length_oracle(main: verdict.Embeddings) -> None:
    """With one reading per text as the query, the length floor equals the reference's `length_oracle` at 1e-9."""
    reported = reference('main')['length_oracle_median']['by_tol']
    texts = numpy.asarray(main.text_ids)
    stimulus = numpy.asarray(main.readings.stimulus)

    # The first reading of each text is its query.
    rows = [int(numpy.flatnonzero(stimulus == text)[0]) for text in texts]

    cards = verdict.floors(
        main, gallery='text', queries=rows, floors=[f'length:{tol}' for tol in (0, 1, 2)], resamples=50
    )

    assert sorted(cards) == ['length:0', 'length:1', 'length:2']

    for tol in (0, 1, 2):
        card = cards[f'length:{tol}']
        expected = reported[f'tol{tol}']

        assert card['top-1'].basis.gallery == 'text'
        assert card['top-1'].basis.queries.scored == len(texts)

        for name, key in (('top-1', 'top1'), ('top-5', 'top5'), ('top-10', 'top10'), ('mrr', 'mrr')):
            assert card[name].value == pytest.approx(expected[key], rel=RELATIVE, abs=1e-15), f'tol{tol} {name}'

        assert card['top-1'].chance == pytest.approx(expected['chance_top1'], rel=RELATIVE), f'tol{tol} chance'


def test_chance_and_tails_match_the_reference_grids() -> None:
    """`chance_rank_percentile` and `binomial_tail_python` equal the reference's grids, NaN and negative cases too."""
    for case in EXPECTED['chance_rank_percentile']['cases']:
        got = verdict.chance_rank_percentile(case['n'], case['k'])

        assert got == pytest.approx(case['expected'], rel=RELATIVE, abs=1e-15), case

    for case in EXPECTED['binomial_tail']['cases']:
        p = math.nan if case['p'] is None else case['p']
        got = verdict.binomial_tail_python(case['hits'], case['n'], p)

        if case['expected'] is None:
            assert math.isnan(got), case
        else:
            assert got == pytest.approx(case['expected'], rel=RELATIVE, abs=1e-15), case


@pytest.mark.parametrize(('hits', 'n', 'p'), [(3, 10, 0.2), (0, 5, 0.3), (7, 7, 0.5), (40, 400, 0.05), (2, 30, 0.01)])
def test_the_exact_tail_equals_scipy(hits: int, n: int, p: float) -> None:
    """`binomial_tail(hits, n, p)` is SciPy's survival function at `hits - 1`."""
    expected = float(stats.binom.sf(hits - 1, n, p)) if hits else 1.0

    assert verdict.binomial_tail(hits, n, p) == pytest.approx(expected, rel=1e-9)


def test_the_exact_tail_keeps_digits_where_one_minus_a_lower_sum_collapses() -> None:
    """40 of 40 at 1/700 is tiny but not zero for the log-space tail, and collapses in the reference's form."""
    assert 0 < verdict.binomial_tail(40, 40, 1 / 700) < 1e-100
    assert verdict.binomial_tail_python(40, 40, 1 / 700) < 1e-12


def test_bootstrap_intervals_bracket_the_mean_and_track_a_numpy_bootstrap() -> None:
    """The percentile interval of the mean agrees with NumPy's own bootstrap to within sampling noise."""
    values = numpy.random.default_rng(1).uniform(size=300)
    ours = verdict.bootstrap(values, resamples=4000, seed=5)
    rng = numpy.random.default_rng(2)
    means = rng.choice(values, size=(4000, len(values))).mean(axis=1)
    low, high = numpy.percentile(means, [2.5, 97.5])

    assert ours.level == 0.95
    assert ours.low <= values.mean() <= ours.high
    assert ours.low == pytest.approx(low, abs=0.01)
    assert ours.high == pytest.approx(high, abs=0.01)
    assert values.mean() in ours
    assert verdict.bootstrap(values, resamples=4000, seed=5) == ours, 'the same seed gives the same interval'


def test_the_bootstrap_matches_the_reference_within_the_stated_tolerance() -> None:
    """Bounds differ with the RNG: within 0.03 absolute plus one resample-mean step, as the Rust parity test states."""
    for case in EXPECTED['bootstrap_ci']['cases']:
        values = numpy.asarray(case['values'])
        ours = verdict.bootstrap(values, resamples=2000, seed=0)

        if not len(values):
            assert math.isnan(ours.low) and math.isnan(ours.high), 'no values, no interval'

            continue

        step = (values.max() - values.min()) / len(values)

        mean, low, high = case['by_seed']['seed0']

        assert ours.low <= values.mean() <= ours.high, case['name']
        assert mean == pytest.approx(values.mean(), rel=RELATIVE)
        assert abs(ours.low - low) <= 0.03 + step, case['name']
        assert abs(ours.high - high) <= 0.03 + step, case['name']


def test_paired_bootstrap_clears_zero_only_for_a_real_difference() -> None:
    """Paired differences above 0 give an interval above 0; identical values give exactly [0, 0]."""
    rng = numpy.random.default_rng(3)
    floor = rng.uniform(size=200)

    assert verdict.paired_bootstrap(floor + 0.2, floor, seed=1).above(0.0)
    assert not verdict.paired_bootstrap(floor, floor, seed=1).above(0.0)

    with pytest.raises(ValueError, match='same queries'):
        verdict.paired_bootstrap(floor, floor[:-1])


def test_a_metric_always_prints_its_value_interval_chance_p_basis_and_floors() -> None:
    """`repr` and `str` carry everything; there is no text form of the bare number."""
    embeddings, _ = toy()
    metric = verdict.score(embeddings, trained_on='undeclared', holdout='S0', resamples=100).top1

    for text in (repr(metric), str(metric)):
        assert f'{metric.value:.4f}' in text
        assert f'{metric.ci.low:.4f}' in text
        assert 'CI' in text
        assert f'chance {metric.chance:.4f}' in text
        assert 'binomial p' in text
        assert 'basis' in text
        assert 'cross-reader' in text
        assert 'denominator' in text
        assert 'floors' in text
        assert 'length +-0' in text

    assert metric.p is not None
    assert [floor.floor for floor in metric.floors] == ['length:0', 'length:1', 'length:2']
    assert all(floor.floor in {'length:0', 'length:1', 'length:2'} for floor in metric.cleared)
    assert metric.lift == pytest.approx(metric.value - metric.chance)


def test_records_are_immutable_and_compare_by_value() -> None:
    """Scorecards and their parts refuse assignment, and two scorings of the same arguments are equal."""
    embeddings, _ = toy()
    first = verdict.score(embeddings, trained_on='undeclared', holdout='S1', resamples=100)
    second = verdict.score(embeddings, trained_on='undeclared', holdout='S1', resamples=100)

    assert first == second
    assert first != verdict.score(embeddings, trained_on='undeclared', holdout='S2', resamples=100)

    for target, name in ((first, 'top1'), (first.top1, 'value'), (first.top1.ci, 'low'), (first.top1.basis, 'dataset')):
        with pytest.raises(AttributeError):
            setattr(target, name, 1)

    assert len(first) == 5
    assert [metric.name for metric in first] == list(verdict.METRICS)
    assert 'mrr' in first
    assert 'ndcg' not in first


def test_to_dict_and_to_json_carry_the_whole_record() -> None:
    """The dict and the JSON hold the metric's basis, floors and per-query values, and agree with each other."""
    embeddings, _ = toy()
    card = verdict.score(embeddings, trained_on='undeclared', holdout='S0', floors=['length:1'], resamples=100)
    record = card.to_dict()
    parsed = json.loads(card.to_json())

    assert parsed == record
    assert parsed['metrics'][0]['basis']['dataset'] == 'toy'
    assert parsed['metrics'][0]['floors'][0]['floor'] == {'floor': 'length', 'tol': 1}
    assert len(parsed['per_query']['rank_percentile']) == card['top-1'].basis.denominator
    assert '\n' in card.to_json(indent=2)
    assert card['top-1'].to_dict()['chance'] == card['top-1'].chance
    assert json.loads(card['top-1'].basis.to_json())['gallery'] == {'kind': 'cross_reader'}


def test_per_query_values_are_read_only_views_that_agree_with_the_metrics() -> None:
    """Per-query arrays are zero-copy and read-only, and pool to the metric values."""
    embeddings, _ = toy()
    card = verdict.score(embeddings, trained_on='undeclared', holdout='S0', floors=[], resamples=50)

    assert card.query_rank_percentile.mean() == pytest.approx(card['rank_percentile'].value)
    assert card.query_reciprocal.mean() == pytest.approx(card['mrr'].value)

    for k in KS:
        assert card.query_hits(k).mean() == pytest.approx(card[f'top-{k}'].value)

    with pytest.raises(KeyError, match='cut-off 3'):
        card.query_hits(3)

    assert not card.query_rank_percentile.flags.writeable
    assert card.query_rank_percentile.ctypes.data == card.query_rank_percentile.ctypes.data
    assert card.query_rank_percentile.base is not None
    assert card.query_rows.dtype == numpy.uint32
    assert set(card.query_rows.tolist()) == set(embeddings.readings.rows_of('S0').tolist())


def test_arrays_out_are_zero_copy_read_only_views() -> None:
    """Vectors and readings columns share memory between calls and refuse writes."""
    embeddings, vectors = toy()
    readings = embeddings.readings

    assert embeddings.vectors.ctypes.data == embeddings.vectors.ctypes.data
    assert numpy.shares_memory(embeddings.vectors, embeddings.vectors)
    assert embeddings.vectors.shape == vectors.shape
    assert numpy.allclose(embeddings.vectors, vectors)
    assert readings.stimulus.ctypes.data == readings.stimulus.ctypes.data

    for array in (embeddings.vectors, readings.subject, readings.task, readings.stimulus, readings.length):
        assert not array.flags.writeable

        with pytest.raises(ValueError, match='read-only'):
            array[0] = array[0]


def test_arrays_in_accept_any_numeric_dtype_and_refuse_the_wrong_kind() -> None:
    """Float32, float64 and integer vectors all score; text, floats where ids go and negative ids are refused."""
    readings = verdict.Readings.from_names(subject=['A', 'A', 'B', 'B'], stimulus=[1, 2, 1, 2])
    base = numpy.array([[1, 0], [0, 1], [1, 0], [0, 1]])

    for dtype in (numpy.float32, numpy.float64, numpy.int64, numpy.int16):
        embeddings = verdict.Embeddings(base.astype(dtype), readings)

        assert (
            verdict.score(embeddings, trained_on='undeclared', holdout='A', floors=[], resamples=20)['top-1'].value
            == 1.0
        )

    with pytest.raises(TypeError, match='numeric'):
        verdict.Embeddings(numpy.array([['a', 'b']] * 4), readings)

    with pytest.raises(TypeError, match='integers'):
        verdict.Readings.from_names(subject=['A'], stimulus=[1.5])

    with pytest.raises(OverflowError, match='does not fit'):
        verdict.Readings.from_names(subject=['A'], stimulus=[-1])

    with pytest.raises(ValueError, match='two-dimensional'):
        verdict.Embeddings(numpy.zeros(4), readings)

    with pytest.raises(ValueError, match='4 readings'):
        verdict.Embeddings(numpy.zeros((3, 2)), readings)


def test_a_64_bit_stimulus_id_keeps_every_bit() -> None:
    """Content ids use all 64 bits, so ids above 2**63 must survive the trip through NumPy."""
    big = numpy.array([2**63 + 5, 2**64 - 1, 2**63 + 5, 2**64 - 1], dtype=numpy.uint64)
    readings = verdict.Readings.from_names(subject=['A', 'A', 'B', 'B'], stimulus=big)

    assert readings.stimulus.tolist() == big.tolist()
    assert verdict.Readings.from_names(subject=['A'], stimulus=[2**64 - 1]).stimulus.tolist() == [2**64 - 1]


def test_options_are_keyword_only_and_closed_sets_are_checked() -> None:
    """Positional options are refused; unknown galleries and floors list their choices; tol must fit the gallery."""
    embeddings, _ = toy()

    with pytest.raises(TypeError):
        verdict.score(embeddings, 'cross-reader')  # type: ignore[call-arg, misc]

    with pytest.raises(ValueError, match='choose one of cross-reader, cross-reader-band, text, text-band'):
        verdict.score(embeddings, trained_on='undeclared', gallery='images')  # type: ignore[arg-type]

    with pytest.raises(ValueError, match='needs a tolerance'):
        verdict.score(embeddings, trained_on='undeclared', gallery='cross-reader-band')

    with pytest.raises(ValueError, match='no length band'):
        verdict.score(embeddings, trained_on='undeclared', gallery='cross-reader', tol=1)

    with pytest.raises(ValueError, match=r'length:TOL or signature:total\|multiset\|profile'):
        verdict.score(embeddings, trained_on='undeclared', floors=['length'])

    with pytest.raises(ValueError, match='unknown signature'):
        verdict.score(embeddings, trained_on='undeclared', floors=['signature:bag'])

    with pytest.raises(ValueError, match='level'):
        verdict.score(embeddings, trained_on='undeclared', level=1.5)

    with pytest.raises(ValueError, match='resamples'):
        verdict.score(embeddings, trained_on='undeclared', resamples=0)

    with pytest.raises(ValueError, match='not both'):
        verdict.score(embeddings, trained_on='undeclared', holdout='S0', queries=[0, 1])


def test_unknown_subjects_and_unscorable_queries_raise_typed_errors() -> None:
    """A missing subject is a KeyError naming the subjects; nothing to score is a `VerdictError`."""
    embeddings, _ = toy()

    with pytest.raises(KeyError, match='S0, S1, S2'):
        verdict.score(embeddings, trained_on='undeclared', holdout='nobody')

    alone = verdict.Readings.from_names(subject=['A', 'B'], stimulus=[1, 2])
    lonely = verdict.Embeddings(numpy.eye(2), alone)

    with pytest.raises(verdict.VerdictError, match='no query could be scored'):
        verdict.score(lonely, trained_on='undeclared', floors=[], resamples=20)

    with pytest.raises(verdict.VerdictError, match='text_ids and text_vectors'):
        verdict.score(embeddings, trained_on='undeclared', gallery='text')

    with pytest.raises(verdict.VerdictError, match='cannot read'):
        verdict.Embeddings.load(PARITY / 'nothing-here.npz')

    with pytest.raises(verdict.VerdictError, match='signature'):
        verdict.score(embeddings, trained_on='undeclared', floors=['signature:total'])


def test_signature_floors_run_when_piece_counts_are_given() -> None:
    """With piece counts the default floors include every signature kind, and an archive's own pieces are read."""
    embeddings, vectors = toy()
    pieces = numpy.tile(numpy.arange(1, 13)[:, None] % 3 + 1, (3, 4))
    with_pieces = verdict.Embeddings(vectors, embeddings.readings, pieces=pieces)

    card = verdict.score(with_pieces, trained_on='undeclared', holdout='S0', resamples=50)
    names = [floor.floor for floor in card.top1.floors]

    assert names == ['length:0', 'length:1', 'length:2', 'signature:total', 'signature:multiset', 'signature:profile']
    assert with_pieces.has_pieces
    assert not embeddings.has_pieces


def test_the_archive_load_reads_every_column(main: verdict.Embeddings) -> None:
    """`Embeddings.load` reads readings, vectors, pieces and the text table of a fixture archive."""
    with numpy.load(PARITY / 'case-main.npz') as archive:
        assert numpy.allclose(main.vectors, archive['embeddings'])
        assert main.readings.subjects == sorted(set(archive['meta__subject'].tolist()))
        assert main.readings.length.tolist() == archive['meta__n_words'].tolist()
        assert main.readings.stimulus.tolist() == archive['meta__content_id'].tolist()
        assert main.text_ids is not None
        assert main.text_vectors is not None
        assert main.text_ids.tolist() == archive['text_content_id'].tolist()
        assert numpy.allclose(main.text_vectors, archive['text_vectors'])

    assert main.name == 'case-main'
    assert main.has_pieces
    assert len(main) == len(main.readings) == 196
    assert main.dim == 16
    assert 'case-main' in repr(main)
    assert verdict.Embeddings.load(PARITY / 'case-main.npz', name='renamed').name == 'renamed'


def test_loso_scores_every_subject_and_summarises_the_folds(main: verdict.Embeddings) -> None:
    """Each fold equals a holdout scoring, and the summary is the numpy mean, sd and range of the fold values."""
    sweep = verdict.loso(main, trained_on='undeclared', gallery='cross-reader-band', tol=1, resamples=50)
    values = numpy.array([fold['top-1'].value for fold in sweep.folds])
    spread = sweep.summary.spread('top-1')

    assert sweep.subjects == main.readings.subjects
    assert len(sweep) == sweep.summary.folds == 6
    assert sweep['ZAA'] == sweep[0]
    assert sweep['ZAA'] == verdict.score(
        main, trained_on='undeclared', gallery='cross-reader-band', tol=1, holdout='ZAA', resamples=50
    )
    assert spread.mean == pytest.approx(values.mean())
    assert spread.sd == pytest.approx(values.std(ddof=1))
    assert (spread.min, spread.max) == (values.min(), values.max())
    assert sweep.summary.top1_above_chance == sum(fold.top1.value > fold.top1.chance for fold in sweep.folds)
    assert sweep.summary.top1_significant == sum(fold.top1.p is not None and fold.top1.p < 0.05 for fold in sweep.folds)
    assert 'Loso over ZAA' in repr(sweep)
    assert 'chance' in str(sweep.summary)
    assert json.loads(sweep.to_json())['summary']['folds'] == 6

    with pytest.raises(KeyError, match='ZZZ'):
        sweep['ZZZ']

    with pytest.raises(IndexError):
        sweep[6]

    with pytest.raises(KeyError, match='top-3'):
        sweep.summary.spread('top-3')

    only = verdict.loso(main, trained_on='undeclared', subjects=['ZBB'], resamples=50)

    assert only.subjects == ['ZBB']


def test_floors_alone_equal_the_floors_beside_a_score(main: verdict.Embeddings) -> None:
    """A floor scored alone is the value the scorecard lists for it, on the same queries."""
    card = verdict.score(main, trained_on='undeclared', gallery='cross-reader-band', tol=2, holdout='ZCC', resamples=50)
    alone = verdict.floors(main, gallery='cross-reader-band', tol=2, holdout='ZCC', resamples=50)

    assert list(alone) == [floor.floor for floor in card.top1.floors]

    for outcome in card.top1.floors:
        floor_card = alone[outcome.floor]

        assert floor_card.top1.value == outcome.value
        assert floor_card.top1.basis.queries == card.top1.basis.queries
        assert floor_card.top1.basis.gallery_key == card.top1.basis.gallery_key
        assert floor_card.top1.floors == []


def test_a_floor_is_cleared_only_when_the_paired_interval_lies_above_zero(main: verdict.Embeddings) -> None:
    """`cleared` is `difference.low > 0`, and the paired interval equals `paired_bootstrap` of the per-query values."""
    card = verdict.score(main, trained_on='undeclared', holdout='ZAA', floors=['length:0'], resamples=500, seed=3)
    floor = verdict.floors(main, holdout='ZAA', floors=['length:0'], resamples=500, seed=3)['length:0']
    outcome = card.top1.floors[0]
    paired = verdict.paired_bootstrap(card.query_hits(1), floor.query_hits(1), resamples=500, seed=3)

    assert outcome.cleared == (outcome.difference.low > 0)
    assert (outcome.difference.low, outcome.difference.high) == (paired.low, paired.high)


def test_concurrent_scorings_from_python_threads_agree(main: verdict.Embeddings) -> None:
    """Scorings from several Python threads all equal the single-threaded one; another seed differs."""
    expected = verdict.score(main, trained_on='undeclared', holdout='ZAA', resamples=300, seed=11)
    results: list[verdict.Scorecard] = []

    def work() -> None:
        results.append(verdict.score(main, trained_on='undeclared', holdout='ZAA', resamples=300, seed=11))

    threads = [threading.Thread(target=work) for _ in range(4)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    assert len(results) == 4
    assert all(result == expected for result in results)
    assert verdict.score(main, trained_on='undeclared', holdout='ZAA', resamples=300, seed=12) != expected


SCORE_IN_A_PROCESS: Final[str] = """
import sys
from thought_embeddings import verdict
embeddings = verdict.Embeddings.load(sys.argv[1])
sys.stdout.write(verdict.loso(embeddings, trained_on='undeclared', resamples=300, seed=11).to_json())
"""
"""A whole sweep, printed as JSON, in a process of its own so the rayon pool's size is the environment's."""


def test_the_same_seed_gives_the_same_sweep_on_one_thread_and_on_several() -> None:
    """Whole sweeps in processes with 1 and 7 rayon threads give the same JSON, byte for byte."""
    outputs = []

    for threads in ('1', '7'):
        env = {**os.environ, 'RAYON_NUM_THREADS': threads, 'THE_NO_DOTENV': '1'}
        done = subprocess.run(
            [sys.executable, '-I', '-c', SCORE_IN_A_PROCESS, str(PARITY / 'case-main.npz')],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )

        outputs.append(done.stdout)

    assert outputs[0] == outputs[1]
    assert json.loads(outputs[0])['summary']['folds'] == 6


def test_the_interpreter_runs_while_a_scoring_computes(main: verdict.Embeddings) -> None:
    """Another Python thread keeps running during a long scoring: the call releases the interpreter."""
    ticks = 0
    done = threading.Event()

    def count() -> None:
        nonlocal ticks

        while not done.is_set():
            ticks += 1

    counter = threading.Thread(target=count)
    counter.start()

    try:
        for _ in range(3):
            verdict.loso(main, trained_on='undeclared', resamples=1500)
    finally:
        done.set()
        counter.join()

    assert ticks > 1000


def kinds(store: thought_embeddings.Store) -> list[str]:
    """The kind of every artifact in a store, one entry per artifact, sorted."""
    return sorted(artifact.kind for key in store.keys() if (artifact := store.artifact(key)))


def test_a_second_scoring_with_a_store_makes_no_artifact_and_returns_the_same_scorecard(
    main: verdict.Embeddings, store: thought_embeddings.Store
) -> None:
    """The first scoring stores the readings, each floor's ranking and the scorecard; the second adds nothing."""
    arguments = {
        'trained_on': 'undeclared',
        'holdout': 'ZAA',
        'gallery': 'cross-reader-band',
        'tol': 1,
        'resamples': 100,
    }

    first = verdict.score(main, store=store, **arguments)
    after_first = kinds(store)
    second = verdict.score(main, store=store, **arguments)
    plain = verdict.score(main, **arguments)

    assert first == second == plain
    assert after_first.count('verdict.scorecard') == 1
    assert after_first.count('verdict.readings') == 1
    assert after_first.count('verdict.floor') == len(first.top1.floors) > 0
    assert kinds(store) == after_first, 'the second scoring found everything in the store'


def test_a_sweep_keeps_every_fold_in_the_store_so_a_rerun_and_a_single_fold_find_them(
    main: verdict.Embeddings, store: thought_embeddings.Store
) -> None:
    """A fold of `loso` is the stored scorecard of that holdout, so a rerun or a single fold makes nothing new."""
    sweep = verdict.loso(main, trained_on='undeclared', resamples=60, store=store)
    after_sweep = kinds(store)
    again = verdict.loso(main, trained_on='undeclared', resamples=60, store=store)
    one = verdict.score(main, trained_on='undeclared', holdout='ZBB', resamples=60, store=store)

    assert after_sweep.count('verdict.scorecard') == len(sweep) == 6
    assert again == sweep
    assert one == sweep['ZBB']
    assert kinds(store) == after_sweep


def test_floors_alone_read_and_fill_the_same_cache_as_a_scoring(
    main: verdict.Embeddings, store: thought_embeddings.Store
) -> None:
    """`floors(store=...)` finds the rankings a `score(store=...)` stored, and the other way round."""
    card = verdict.score(main, trained_on='undeclared', holdout='ZAA', resamples=50, store=store)
    after_score = kinds(store)
    alone = verdict.floors(main, holdout='ZAA', resamples=50, store=store)

    assert sorted(alone) == sorted(outcome.floor for outcome in card.top1.floors)
    assert kinds(store) == after_score, 'the floors-only call found each ranking in the store'

    fresh = verdict.floors(main, holdout='ZBB', resamples=50, store=store)

    assert kinds(store).count('verdict.floor') == after_score.count('verdict.floor') + len(fresh)


def test_readings_from_a_frame_carry_their_rows_and_roles(store: thought_embeddings.Store) -> None:
    """Readings of a folded frame are its epochs with a subject; the test role selects the queries of a scoring."""
    view.synthetic(store, 'readers', 'cohort')
    cohort = view.View(store, 'cohort')
    epochs = cohort.epochs('sentence', cohort.stream('neural'))
    masks = cohort.masks(epochs, 'sentence')
    splits = cohort.splits('loso', 'sentence')
    frame = cohort.frame(epochs, reference='average').fold(masks, splits, 0)
    readings = verdict.Readings.from_frame(cohort, frame)
    test = readings.with_role('test')

    assert readings.rows is not None
    assert readings.roles is not None
    assert len(readings) == len(readings.rows) == len(readings.roles) > 0
    assert len(test) > 0
    assert set(readings.rows.tolist()) <= set(frame.all.tolist())
    assert len({readings.subjects[readings.subject[row]] for row in test}) == 1, 'the queries are one held-out subject'

    rng = numpy.random.default_rng(0)
    embeddings = verdict.Embeddings(rng.normal(size=(len(readings), 6)), readings, name='cohort')
    card = verdict.score(embeddings, trained_on='undeclared', queries=test, floors=['length:0'], resamples=50)

    assert card.top1.basis.queries.total + card.top1.basis.queries.unlabelled == len(test)
    assert card.top1.basis.dataset == 'cohort'

    with pytest.raises(ValueError, match='did not come from a frame'):
        verdict.Readings.from_names(subject=['A'], stimulus=[1]).with_role('test')

    with pytest.raises(ValueError, match='choose one of train, validation, test, calibration'):
        readings.with_role('holdout')  # type: ignore[arg-type]


def test_trial_readings_have_class_labels_and_no_lengths(store: thought_embeddings.Store) -> None:
    """A KaraOne-shaped cohort scores on class labels with no lengths, and its length floors sit at chance."""
    view.synthetic(store, 'trial_cohort', 'trials')
    trials = view.View(store, 'trials')
    epochs = trials.epochs('trial', trials.stream('neural'))
    masks = trials.masks(epochs, 'trial')
    splits = trials.splits('loso', 'trial')
    frame = trials.frame(epochs, reference='average').fold(masks, splits, 0)
    readings = verdict.Readings.from_frame(trials, frame)

    assert not readings.length.any(), 'trials have no word counts'

    rng = numpy.random.default_rng(1)
    embeddings = verdict.Embeddings(rng.normal(size=(len(readings), 5)), readings, name='trials')
    card = verdict.score(
        embeddings, trained_on='undeclared', queries=readings.with_role('test'), floors=['length:0'], resamples=50
    )

    assert card.top1.floors[0].value == pytest.approx(card.top1.chance)
    assert not card.top1.floors[0].cleared


def test_readings_from_columns_validate_like_the_library() -> None:
    """Columns that disagree, or index past their tables, are a ValueError naming the column."""
    columns = {'subjects': ['A', 'B'], 'tasks': ['t'], 'subject': [0, 1], 'task': [0, 0], 'stimulus': [1, 1]}
    readings = verdict.Readings(**columns)

    assert len(readings) == 2
    assert readings.recording is None
    assert readings.rows is None
    assert readings.roles is None
    assert 'Readings(2 readings' in repr(readings)
    assert readings.rows_of('B').tolist() == [1]

    with pytest.raises(ValueError, match='`stimulus` has 1 entries|column `stimulus`'):
        verdict.Readings(**{**columns, 'stimulus': [1]})

    with pytest.raises(ValueError, match='there are 2 names'):
        verdict.Readings(**{**columns, 'subject': [0, 5]})

    with pytest.raises(ValueError, match='twice'):
        verdict.Readings(**{**columns, 'subjects': ['A', 'A']})

    with pytest.raises(KeyError, match='no subject'):
        readings.rows_of('C')

    with pytest.raises(TypeError):
        verdict.Readings(['A'], ['t'], [0], [0], [1])  # type: ignore[misc]


def test_the_error_is_an_exception_of_its_own_class() -> None:
    """`VerdictError` is an `Exception`, carries its message, and constructs like any exception."""
    error = verdict.VerdictError('no query could be scored')

    assert isinstance(error, Exception)
    assert str(error) == 'no query could be scored'

    with pytest.raises(verdict.VerdictError, match='scored'):
        raise error

    assert verdict.binomial_tail(3, 3, math.nan) == 1.0, 'an undefined chance level proves nothing'


def test_a_scoring_must_say_what_the_model_was_trained_on() -> None:
    """`trained_on` has no default: a call without it is a TypeError, not a silent 'undeclared'."""
    embeddings, _ = toy()

    with pytest.raises(TypeError, match='trained_on'):
        verdict.score(embeddings, holdout='S0')  # type: ignore[call-arg]

    with pytest.raises(TypeError, match='trained_on'):
        verdict.loso(embeddings)  # type: ignore[call-arg]


def test_an_undeclared_model_fit_prints_loudly_and_a_declared_one_prints_its_subjects() -> None:
    """The basis carries the declared model fit in data and in every printed metric."""
    embeddings, _ = toy()
    undeclared = verdict.score(embeddings, trained_on='undeclared', holdout='S0', floors=[], resamples=30).top1
    declared = verdict.score(embeddings, trained_on=['S1', 'S2'], holdout='S0', floors=[], resamples=30).top1
    leftover = verdict.score(embeddings, trained_on='all-but-holdout', holdout='S0', floors=[], resamples=30).top1

    assert undeclared.basis.model_fit == 'undeclared'
    assert undeclared.basis.trained_on is None
    assert 'model fit: undeclared' in str(undeclared)
    assert declared.basis.model_fit == 'declared'
    assert declared.basis.trained_on == ['S1', 'S2']
    assert 'trained on 2 subjects (S1, S2)' in str(declared)
    assert leftover.basis.trained_on == ['S1', 'S2']
    assert undeclared.basis != declared.basis


def test_scoring_a_subject_the_model_was_trained_on_is_refused() -> None:
    """A declared training set that holds a scored subject raises, whichever way the queries are given."""
    embeddings, _ = toy()

    with pytest.raises(verdict.VerdictError, match='trained on subject `S0`'):
        verdict.score(embeddings, trained_on=['S0'], holdout='S0', floors=[], resamples=30)

    with pytest.raises(verdict.VerdictError, match='trained on subject `S0`'):
        verdict.score(embeddings, trained_on=['S0'], queries=[0, 1], floors=[], resamples=30)

    with pytest.raises(verdict.VerdictError, match='trained on subject'):
        verdict.score(embeddings, trained_on=('S1',), floors=[], resamples=30)

    with pytest.raises(verdict.VerdictError, match='trained on subject `S1`'):
        verdict.loso(embeddings, trained_on=['S1'], floors=[], resamples=30)


def test_the_declared_model_fit_is_checked_for_what_it_names() -> None:
    """Unknown subjects, a lone string and 'all-but-holdout' without a holdout are refused with the reason."""
    embeddings, _ = toy()

    with pytest.raises(KeyError, match='ghost'):
        verdict.score(embeddings, trained_on=['ghost'], holdout='S0', resamples=30)

    with pytest.raises(ValueError, match="list, or 'undeclared'"):
        verdict.score(embeddings, trained_on='S1', holdout='S0', resamples=30)

    with pytest.raises(ValueError, match='needs holdout'):
        verdict.score(embeddings, trained_on='all-but-holdout', resamples=30)

    with pytest.raises(TypeError):
        verdict.score(embeddings, trained_on=3, holdout='S0', resamples=30)  # type: ignore[arg-type]


def test_a_sweep_declares_each_fold_its_own_training_set() -> None:
    """`'all-but-holdout'` leaves out each fold's own subject, so every fold of the sweep is a held-out result."""
    embeddings, _ = toy()
    sweep = verdict.loso(embeddings, trained_on='all-but-holdout', floors=[], resamples=30)

    assert [fold.top1.basis.trained_on for fold in sweep.folds] == [['S1', 'S2'], ['S0', 'S2'], ['S0', 'S1']]


def test_a_non_finite_embedding_is_refused_unless_dropping_is_asked_for() -> None:
    """A NaN row is a typed error by default; with `drop_non_finite=True` it is dropped and counted in the basis."""
    embeddings, vectors = toy(subjects=2, texts=6)
    bad = vectors.copy()
    bad[0, 0] = numpy.nan
    bad[7, 1] = numpy.inf
    damaged = verdict.Embeddings(bad, embeddings.readings, name='damaged')

    with pytest.raises(verdict.VerdictError, match='NaN or infinity'):
        verdict.score(damaged, trained_on='undeclared', holdout='S0', floors=[], resamples=30)

    with pytest.raises(verdict.VerdictError, match='NaN or infinity'):
        verdict.loso(damaged, trained_on='undeclared', floors=[], resamples=30)

    card = verdict.score(damaged, trained_on='undeclared', holdout='S0', floors=[], resamples=30, drop_non_finite=True)
    basis = card.top1.basis

    assert basis.queries.non_finite == 1
    assert basis.non_finite_candidates == 2, 'both bad rows are candidates; the gallery excludes a query'
    assert basis.queries.scored + basis.queries.excluded_no_positive == 5
    assert basis.queries.excluded_no_positive == 1, 'the query whose only positive was dropped is excluded and counted'
    assert 'non-finite' in str(card.top1)

    floors = verdict.floors(damaged, holdout='S0', floors=['length:0'], resamples=30, drop_non_finite=True)

    assert floors['length:0'].top1.basis.queries.non_finite == 1
    assert floors['length:0'].top1.basis.gallery_key == basis.gallery_key


def test_float32_matrices_widen_exactly_in_slabs_and_from_strided_views() -> None:
    """More values than one widening slab, and a transposed view, arrive as the exact float64 of the float32 input."""
    rows = 6000
    wide = numpy.random.default_rng(0).normal(size=(rows, 800)).astype(numpy.float32)
    readings = verdict.Readings.from_names(subject=['A', 'B'] * (rows // 2), stimulus=numpy.arange(rows) % 7 + 1)
    strided = numpy.asfortranarray(wide)

    for source in (wide, strided):
        assert numpy.array_equal(verdict.Embeddings(source, readings).vectors, wide.astype(numpy.float64))


def test_embeddings_keep_the_frame_their_readings_came_from(store: thought_embeddings.Store) -> None:
    """`embeddings.readings` is the readings it was built from, rows and roles included."""
    view.synthetic(store, 'readers', 'cohort')
    cohort = view.View(store, 'cohort')
    epochs = cohort.epochs('sentence', cohort.stream('neural'))
    masks = cohort.masks(epochs, 'sentence')
    splits = cohort.splits('loso', 'sentence')
    frame = cohort.frame(epochs, reference='average').fold(masks, splits, 0)
    readings = verdict.Readings.from_frame(cohort, frame)
    vectors = numpy.random.default_rng(0).normal(size=(len(readings), 6))
    embeddings = verdict.Embeddings(vectors, readings)

    assert embeddings.readings == readings
    assert embeddings.readings.rows is not None
    assert embeddings.readings.rows.tolist() == readings.rows.tolist()  # type: ignore[union-attr]
    assert embeddings.readings.with_role('test').tolist() == readings.with_role('test').tolist()


def test_repeated_queries_and_subjects_are_refused() -> None:
    """A repeated reading or subject would count one dependent row twice, so each is given once."""
    embeddings, _ = toy()

    with pytest.raises(ValueError, match='queries repeats 0'):
        verdict.score(embeddings, trained_on='undeclared', queries=[0, 0, 0, 1], resamples=30)

    with pytest.raises(ValueError, match='subjects repeats "A"|subjects repeats'):
        verdict.loso(embeddings, trained_on='undeclared', subjects=['S0', 'S0'], resamples=30)


def test_piece_counts_must_agree_between_the_readings_of_a_text() -> None:
    """Two readings of one stimulus with different (non-zero) piece counts are a corrupt table, refused by stimulus."""
    readings = verdict.Readings.from_names(subject=['A', 'A', 'B', 'B'], stimulus=[1, 2, 1, 2])
    vectors = numpy.eye(4, dtype=numpy.float32)
    agreeing = numpy.array([[1, 2, 0], [3, 3, 0], [1, 2, 0], [3, 3, 0]])
    padded = numpy.array([[1, 2, 0], [3, 3, 0], [0, 1, 2], [3, 0, 3]])
    clashing = numpy.array([[1, 2, 0], [3, 3, 0], [3, 3, 0], [3, 3, 0]])

    assert verdict.Embeddings(vectors, readings, pieces=agreeing).has_pieces
    assert verdict.Embeddings(vectors, readings, pieces=padded).has_pieces, 'zeros are padding, not counts'

    with pytest.raises(ValueError, match='pieces disagree for stimulus 1'):
        verdict.Embeddings(vectors, readings, pieces=clashing)


def test_a_piece_table_with_no_column_is_a_value_error() -> None:
    """A table of piece counts with a row per reading but no column is refused as a `ValueError`, not a panic."""
    readings = verdict.Readings.from_names(subject=['A', 'A', 'B', 'B'], stimulus=[1, 2, 1, 2])
    vectors = numpy.eye(4, dtype=numpy.float32)

    with pytest.raises(ValueError, match='pieces needs at least one column'):
        verdict.Embeddings(vectors, readings, pieces=numpy.zeros((len(readings), 0), dtype=numpy.int64))


def test_a_sweep_is_indexed_by_position_from_either_end_and_by_name() -> None:
    """Negative positions count from the end like a list; other key types are a TypeError."""
    embeddings, _ = toy()
    sweep = verdict.loso(embeddings, trained_on='undeclared', floors=[], resamples=30)

    assert sweep[-1] == sweep[2] == sweep['S2']
    assert sweep[-3] == sweep[0]

    for position in (3, -4):
        with pytest.raises(IndexError, match='of 3'):
            sweep[position]

    with pytest.raises(TypeError, match='subject name or position'):
        sweep[1.5]  # type: ignore[index]
