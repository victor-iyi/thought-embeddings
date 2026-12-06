"""The falsification predicates: fixed rules over Verdict fields, tested fold by fold, refusals with a reason."""

import numpy as np
import polars as pl
import pytest

pytest.importorskip('the')

from the_notebook import frames, predicates  # noqa: E402


def interval(result: predicates.Predicate, name: str) -> tuple[float, float]:
    """The `(low, high)` input `name` of a predicate's result."""
    value = result.inputs[name]
    assert isinstance(value, tuple)
    low, high = value

    return low, high


def vote(result: predicates.Predicate) -> str:
    """The vote count a predicate's result reports, in words."""
    value = result.inputs['vote']
    assert isinstance(value, str)

    return value


pytestmark = pytest.mark.needs_the

FOLDS = ('S1', 'S2', 'S3', 'S4')


def plan(
    arms: tuple[str, ...] = ('base', 'fixed'),
    folds: tuple[str, ...] = FOLDS,
    seeds: int = 1,
    *,
    gaze: bool | None = False,
) -> pl.DataFrame:
    """The runs frame of a plan: one run per arm, fold and seed, each recording whether its view has a gaze route."""
    rows = [
        {'run': f'{arm}-{fold}-{seed}', 'arm': arm, 'held_out': fold, 'seed': seed, 'gaze': gaze}
        for arm in arms
        for fold in folds
        for seed in range(1, seeds + 1)
    ]

    return pl.DataFrame(rows, schema={name: frames.RUNS_SCHEMA[name] for name in rows[0]})


def scores(  # noqa: PLR0913 - the fixture's options are keyword-only
    metric: str = 'top_1',
    *,
    p: float | None = 0.01,
    values: dict[str, float] | None = None,
    gallery: str = predicates.HEADLINE_GALLERY,
    folds: tuple[str, ...] = FOLDS,
    seeds: int = 1,
) -> pl.DataFrame:
    """Score rows for arms base and fixed, chance 0.25, on one basis, each held out and declared."""
    values = values or {'base': 0.6, 'fixed': 0.5}
    rows = [
        {
            'run': f'{arm}-{fold}-{seed}',
            'arm': arm,
            'seed': seed,
            'held_out': fold,
            'scratch': False,
            'fixture': True,
            'gallery': gallery,
            'gallery_key': f'key-{fold}',
            'basis_dataset': 'd',
            'positives': 'one_text',
            'denominator': 20,
            'queries_scored': 20,
            'model_fit': 'declared',
            'trained_on': ['S9'],
            'metric': metric,
            'k': 1 if metric == 'top_1' else None,
            'value': value,
            'chance': 0.25,
            'p': p,
        }
        for arm, value in values.items()
        for fold in folds
        for seed in range(1, seeds + 1)
    ]

    return pl.DataFrame(rows, schema={name: frames.SCORES_SCHEMA[name] for name in rows[0]})


def per_fold(values: list[float]) -> pl.DataFrame:
    """Base score rows with one value per fold of `FOLDS`."""
    return scores(values={'base': 0.0}).with_columns(pl.Series('value', values, dtype=pl.Float64))


def floors(values: dict[str, float], cleared: dict[str, int] | None = None) -> pl.DataFrame:
    """Floor rows for arm base, seed 1: each floor at its value, cleared on the first `n` folds."""
    cleared = cleared or dict.fromkeys(values, len(FOLDS))
    rows = [
        {
            'run': f'base-{fold}-1',
            'arm': 'base',
            'seed': 1,
            'held_out': fold,
            'scratch': False,
            'fixture': False,
            'gallery': predicates.HEADLINE_GALLERY,
            'metric': 'top_1',
            'floor': name,
            'floor_value': value,
            'cleared': index < cleared[name],
        }
        for name, value in values.items()
        for index, fold in enumerate(FOLDS)
    ]

    return pl.DataFrame(rows)


EVERY_FLOOR = dict.fromkeys(predicates.REQUIRED_FLOORS[predicates.HEADLINE_GALLERY], 0.3)


def test_the_thresholds_are_fixed_constants() -> None:
    assert (
        predicates.ALPHA,
        predicates.FOLD_FRACTION,
        predicates.MIN_FOLDS,
        predicates.RETAINED,
        predicates.PROBE_MARGIN,
        predicates.LEVEL,
        predicates.RESAMPLES,
        predicates.SEED,
    ) == (0.05, 0.75, 4, 0.5, 0.05, 0.95, 10_000, 0)


def test_the_rules_table_lists_each_rule_with_its_constants_and_the_galleries_never_tested() -> None:
    rules = predicates.rules()

    assert rules.get_column('predicate').to_list()[:4] == [
        '(a) top_1 on text_length_band:1 clears chance',
        '(b) every floor on text_length_band:1 is cleared',
        "(c) fixed keeps base's lift on text_length_band:1",
        '(d) length is not decodable beyond control',
    ]
    assert '"alpha": 0.05' in rules.item(0, 'constants')
    assert '"resamples": 10000' in rules.item(1, 'constants')
    assert 'bootstrap interval of mean d over folds' in rules.item(0, 'rule')
    assert 'shown, not tested: cross_reader_length_band:1' in rules.get_column('predicate').to_list()


def test_a_scratch_run_in_the_bundle_is_no_fold_of_the_plan() -> None:
    folds = ('S1', 'S2', 'S3')
    runs = plan(folds=folds).with_columns(scratch=pl.lit(value=False))
    rows = scores(folds=folds)
    extra = rows.filter(pl.col('held_out') == 'S1').with_columns(held_out=pl.lit('S4'), scratch=pl.lit(value=True))
    runs = pl.concat([runs, runs.head(1).with_columns(held_out=pl.lit('S4'), scratch=pl.lit(value=True))])

    result = predicates.clears_chance(pl.concat([rows, extra]), runs)

    assert result.outcome == 'not evaluable'
    assert result.reason == 'the plan holds 3 folds of arm base, fewer than 4'


def test_clears_chance_holds_when_the_fold_interval_of_score_minus_chance_lies_above_zero() -> None:
    result = predicates.clears_chance(scores(), plan())

    assert result.outcome == 'holds'
    assert interval(result, 'fold interval')[0] > 0
    assert result.inputs['sign test p'] == 0.0625
    assert result.inputs['vote'] == '4 of 4 planned folds clear chance at p < 0.05'
    assert (result.inputs['expected'], result.inputs['unscored']) == (4, 0)
    assert result.marks == ('fixture',)


def test_a_consistent_lift_holds_although_no_single_fold_is_significant() -> None:
    # Every fold sits above chance with p 0.2: the vote count finds nothing, the fold-level test finds the effect.
    result = predicates.clears_chance(scores(p=0.2, values={'base': 0.3}), plan())

    assert result.outcome == 'holds'
    assert vote(result).startswith('0 of 4')


def test_clears_chance_fails_when_every_fold_is_at_or_below_chance() -> None:
    result = predicates.clears_chance(per_fold([0.2, 0.25, 0.1, 0.25]), plan())

    assert result.outcome == 'fails'
    assert interval(result, 'fold interval')[1] <= 0


def test_clears_chance_is_not_shown_when_the_interval_straddles_zero() -> None:
    result = predicates.clears_chance(per_fold([0.35, 0.15, 0.30, 0.20]), plan())

    assert result.outcome == 'not shown'
    assert result.reason == (
        'mean difference from chance +0.0000, 95% fold bootstrap -0.0750 to +0.0750; sign test p 0.687 (2 of 4 folds '
        'above)'
    )


def test_the_power_line_names_the_hits_one_fold_needs_by_the_exact_tail() -> None:
    rows = scores().with_columns(pl.lit(700).alias('denominator'), pl.lit(0.0285).alias('chance'))

    line = predicates.power(rows)

    assert line == 'power: one fold clears chance at p < 0.05 with 28 of 700 queries (4.0%; chance 0.0285)'
    assert predicates.power(rows, metric='mrr').startswith('power: no held-out mrr')


def test_a_planned_run_without_a_report_makes_the_predicate_not_evaluable() -> None:
    partial = scores().filter(pl.col('held_out') != 'S4')

    result = predicates.clears_chance(partial, plan())

    assert result.outcome == 'not evaluable'
    assert '1 of 4 planned cells have no report' in result.reason


def test_allowing_a_partial_plan_enters_an_unscored_fold_as_no_effect_and_marks_it() -> None:
    partial = scores().filter(pl.col('held_out') != 'S4')

    result = predicates.clears_chance(partial, plan(), allow_partial=True)
    two_missing = predicates.clears_chance(partial.filter(pl.col('held_out') != 'S3'), plan(), allow_partial=True)

    assert result.outcome == 'holds'
    assert result.inputs['folds above'] == 3
    assert result.inputs['unscored'] == 1
    assert 'partial' in result.marks
    assert two_missing.outcome == 'not shown'


def test_seeds_of_one_fold_are_one_fold_not_several_cells() -> None:
    one_fold = scores(folds=('S1',), seeds=4)

    result = predicates.clears_chance(one_fold, plan(folds=('S1',), seeds=4))

    assert result.outcome == 'not evaluable'
    assert 'fewer than 4' in result.reason


def test_seeds_are_averaged_within_a_fold_before_the_folds_are_tested() -> None:
    # Seed 2 of every fold sits 0.2 below chance, seed 1 0.35 above: each fold's mean is 0.075 above chance.
    rows = scores(seeds=2).with_columns(
        pl.when(pl.col('seed') == 2).then(0.05).otherwise(0.6).alias('value'),
        pl.when(pl.col('seed') == 2).then(0.9).otherwise(pl.col('p')).alias('p'),
    )

    result = predicates.clears_chance(rows, plan(seeds=2))

    assert result.inputs['mean difference from chance'] == pytest.approx(0.075)
    assert result.inputs['folds above'] == 4
    assert vote(result).startswith('0 of 4')


def test_a_call_off_the_registered_constants_is_marked_non_default() -> None:
    result = predicates.clears_chance(scores(), plan(), alpha=0.25)

    assert 'non-default' in result.marks
    assert 'non-default' not in predicates.clears_chance(scores(), plan()).marks


def test_a_gallery_or_metric_off_the_headline_is_marked_non_default() -> None:
    on_text = predicates.clears_chance(scores(gallery='text'), plan(), gallery='text')
    on_top5 = predicates.clears_chance(scores('top_5'), plan(), metric='top_5')

    assert on_text.outcome != 'not evaluable'
    assert on_top5.outcome != 'not evaluable'
    assert 'non-default' in on_text.marks
    assert 'non-default' in on_top5.marks


def test_rows_not_shown_to_be_held_out_are_not_evaluated() -> None:
    leaky = scores().with_columns(pl.concat_list(pl.col('trained_on'), pl.col('held_out')).alias('trained_on'))
    undeclared = scores().with_columns(pl.lit('undeclared').alias('model_fit'))

    assert predicates.clears_chance(leaky, plan()).outcome == 'not evaluable'
    assert 'undeclared' in predicates.clears_chance(undeclared, plan()).reason


def test_rows_without_their_scratch_and_fixture_marks_are_not_evaluated() -> None:
    result = predicates.clears_chance(scores().drop('fixture'), plan())

    assert result.outcome == 'not evaluable'
    assert 'fixture' in result.reason


def test_a_duplicated_cell_is_refused_rather_than_counted_twice() -> None:
    rows = scores()

    result = predicates.clears_chance(pl.concat([rows, rows.head(1)]), plan())

    assert result.outcome == 'not evaluable'
    assert 'twice' in result.reason


def test_a_brain_free_floor_that_clears_chance_makes_a_hold_so_a_is_read_with_b() -> None:
    # A word-count retriever inside a one-word band: a modest value above chance on every fold.
    floor_like = scores(values={'base': 0.0569}, p=0.001).with_columns(pl.lit(0.0225).alias('chance'))

    result = predicates.clears_chance(floor_like, plan(arms=('base',)))

    assert result.outcome == 'holds'
    assert 'read with (b)' in result.rule


def test_clears_chance_is_not_evaluable_without_the_headline_gallery() -> None:
    result = predicates.clears_chance(scores(gallery='text'), plan())

    assert result.outcome == 'not evaluable'
    assert 'text_length_band:1' in result.reason


def test_clears_chance_is_not_evaluable_for_a_metric_without_p() -> None:
    result = predicates.clears_chance(scores('mrr', p=None), plan(), metric='mrr')

    assert result.outcome == 'not evaluable'
    assert 'binomial p' in result.reason


def test_clears_floors_tests_the_score_against_the_strongest_required_floor_of_each_fold() -> None:
    values = {**EVERY_FLOOR, 'signature total': 0.5}

    result = predicates.clears_floors(scores(), floors(values), plan())

    assert result.outcome == 'holds'
    assert result.inputs['mean difference from the strongest floor'] == pytest.approx(0.1)
    assert result.inputs['strongest floor'] == 'signature total in 4'


def test_clears_floors_fails_when_the_strongest_floor_matches_the_score_everywhere() -> None:
    result = predicates.clears_floors(scores(), floors({**EVERY_FLOOR, 'length +-0': 0.6}), plan())

    assert result.outcome == 'fails'


def test_clears_floors_keeps_the_joint_vote_and_the_per_floor_counts_as_supporting_inputs() -> None:
    rows = floors(EVERY_FLOOR, cleared={**dict.fromkeys(EVERY_FLOOR, 4), 'length +-0': 2})

    result = predicates.clears_floors(scores(), rows, plan())

    assert result.inputs['vote'] == '2 of 4 planned folds clear every floor'
    assert result.inputs['floor length +-0'] == '2 of 4 cells cleared'


def test_clears_floors_is_not_evaluable_while_a_required_floor_is_absent() -> None:
    result = predicates.clears_floors(scores(), floors({'length +-0': 0.3}), plan())

    assert result.outcome == 'not evaluable'
    assert 'signature total' in result.reason


def test_clears_floors_requires_the_gaze_floor_where_the_view_has_a_gaze_route() -> None:
    gaze = 'features->text gaze'

    missing = predicates.clears_floors(scores(), floors(EVERY_FLOOR), plan(gaze=True))
    present = predicates.clears_floors(scores(), floors({**EVERY_FLOOR, gaze: 0.55}), plan(gaze=True))

    assert missing.outcome == 'not evaluable'
    assert gaze in missing.reason
    assert present.outcome == 'holds'
    assert present.inputs['strongest floor'] == f'{gaze} in 4'


def test_clears_floors_is_not_evaluable_when_the_bundle_does_not_record_the_gaze_route() -> None:
    result = predicates.clears_floors(scores(), floors(EVERY_FLOOR), plan(gaze=None))

    assert result.outcome == 'not evaluable'
    assert 'gaze route' in result.reason


def rank_scores(base: np.ndarray, fixed: np.ndarray) -> pl.DataFrame:
    """Rank-percentile rows over as many folds as values, chance 0.5, base and fixed lifts as given."""
    folds = tuple(f'S{index:02d}' for index in range(base.size))
    rows = scores('rank_percentile', folds=folds, p=None)

    return rows.with_columns(
        pl.lit(0.5).alias('chance'), pl.Series('value', 0.5 + np.concatenate([base, fixed]), dtype=pl.Float64)
    )


def fold_plan(count: int) -> pl.DataFrame:
    """The plan of `rank_scores` over `count` folds."""
    return plan(folds=tuple(f'S{index:02d}' for index in range(count)))


def test_base_against_fixed_holds_fails_or_is_not_shown_by_its_interval() -> None:
    rng = np.random.default_rng(1)
    base = 0.2 + rng.normal(0, 0.01, 12)

    kept = predicates.base_against_fixed(rank_scores(base, 0.9 * base), fold_plan(12))
    lost = predicates.base_against_fixed(rank_scores(base, 0.1 * base), fold_plan(12))
    near = predicates.base_against_fixed(rank_scores(base, 0.5 * base + rng.normal(0, 0.1, 12)), fold_plan(12))

    assert kept.outcome == 'holds'
    assert interval(kept, 'share interval')[0] >= predicates.RETAINED
    assert lost.outcome == 'fails'
    assert near.outcome == 'not shown'
    assert 'duration or later latencies; read with the gaze floor' in kept.rule
    assert 'One-sided evidence' in kept.rule
    assert 'is a convention' in kept.rule


def test_base_against_fixed_is_not_evaluable_when_both_arms_sit_at_chance() -> None:
    outcomes = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        result = predicates.base_against_fixed(
            rank_scores(rng.normal(0, 0.011, 12), rng.normal(0, 0.011, 12)), fold_plan(12)
        )
        outcomes.append(result.outcome)

    assert outcomes.count('not evaluable') >= 36


def test_base_against_fixed_refuses_arms_scored_on_other_queries() -> None:
    rows = scores('rank_percentile', p=None, values={'base': 0.7, 'fixed': 0.6})
    other_queries = rows.with_columns(
        pl.when(pl.col('arm') == 'fixed').then(12).otherwise(pl.col('queries_scored')).alias('queries_scored')
    )
    other_key = rows.with_columns(
        pl.when(pl.col('arm') == 'fixed').then(pl.lit('k')).otherwise(pl.col('gallery_key')).alias('gallery_key')
    )

    assert 'queries_scored' in predicates.base_against_fixed(other_queries, plan()).reason
    assert 'gallery_key' in predicates.base_against_fixed(other_key, plan()).reason


def probe_rows(r2: np.ndarray, control: np.ndarray, folds: tuple[str, ...]) -> pl.DataFrame:
    """Length-probe rows of arm base, seed 1, one per fold."""
    return pl.DataFrame(
        {
            'run': [f'base-{fold}-1' for fold in folds],
            'arm': ['base'] * len(folds),
            'seed': [1] * len(folds),
            'held_out': list(folds),
            'scratch': [False] * len(folds),
            'fixture': [False] * len(folds),
            'target': ['length'] * len(folds),
            'r2': r2,
            'r2_control': control,
        }
    )


def test_the_length_probe_is_not_evaluable_without_probe_rows() -> None:
    assert predicates.length_probe(None, scores(), plan()).outcome == 'not evaluable'


def test_the_length_probe_fails_when_length_is_decodable_beyond_control_in_most_folds() -> None:
    probes = probe_rows(np.array([0.4, 0.5, 0.3, 0.0]), np.array([0.0, 0.0, 0.0, 0.1]), FOLDS)

    result = predicates.length_probe(probes, scores(), plan())

    assert result.outcome == 'fails'
    assert result.inputs['folds carrying length'] == 3
    assert '(a convention)' in result.rule


def test_the_length_probe_holds_under_its_own_null() -> None:
    folds = tuple(f'S{index:02d}' for index in range(12))
    outcomes = []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        probes = probe_rows(rng.normal(0, 0.02, 12), rng.normal(0, 0.02, 12), folds)
        outcomes.append(predicates.length_probe(probes, scores(folds=folds), plan(folds=folds)).outcome)

    assert outcomes.count('holds') == 200


def test_evaluate_returns_the_four_predicates_at_their_constants_and_table_lists_them() -> None:
    results = predicates.evaluate(scores(), floors(EVERY_FLOOR), plan())

    rows = predicates.table(results, status='status: a test strip')

    assert [result.name[:3] for result in results] == ['(a)', '(b)', '(c)', '(d)']
    assert [result.outcome for result in results[:2]] == ['holds', 'holds']
    assert rows.columns == ['predicate', 'outcome', 'reason', 'rule', 'marks', 'inputs', 'status']
    assert rows.get_column('status').to_list() == ['status: a test strip'] * 4
    printed = str(results[0]).split('inputs:')[1]
    assert printed.index('fold interval') < printed.index('sign test p') < printed.index('vote')
    assert '<b>' in results[0]._repr_html_()
