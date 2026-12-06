"""The standard figures, checked by their traces, shapes and annotations: chance and floors drawn, marks visible."""

import json

import numpy as np
import plotly.graph_objects as go
import polars as pl
import pytest
from the_notebook import figures, frames
from the_notebook.frames import EmbeddingTable
from the_notebook.status import Status

GALLERY = 'text_length_band:1'

STRIP = 'status: a test strip'
"""The status strip the figures under test are given."""
FOLDS = ('S1', 'S2', 'S3')


def context(arm: str, fold: str, seed: int, *, scratch: bool = False, fixture: bool = False) -> dict[str, object]:
    """The per-run columns of a row."""
    return {
        'run': f'{arm}-{fold}-{seed}',
        'run_id': f'{arm}{fold}{seed}',
        'run_name': f'x/{arm}/d/loso/{fold}/{seed}',
        'experiment': 'x',
        'dataset': 'd',
        'plan': 'p',
        'arm': arm,
        'seed': seed,
        'held_out': fold,
        'scratch': scratch,
        'fixture': fixture,
    }


def score_rows(metric: str = 'top_1', *, arms: tuple[str, ...] = ('base', 'fixed'), **marks: bool) -> pl.DataFrame:
    """Scores for every arm, fold and seed on one basis; base above fixed above chance."""
    rows = []
    for arm_index, arm in enumerate(arms):
        for fold_index, fold in enumerate(FOLDS):
            for seed in (1, 2):
                value = 0.6 - 0.1 * arm_index + 0.01 * fold_index
                rows.append(
                    {
                        **context(arm, fold, seed, **marks),
                        'gallery': GALLERY,
                        'gallery_spec': '{}',
                        'gallery_key': f'key-{fold}',
                        'basis_dataset': 'd',
                        'positives': 'one_text',
                        'denominator': 20,
                        'queries_total': 20,
                        'queries_scored': 20,
                        'excluded_no_positive': 0,
                        'unlabelled': 0,
                        'candidates_mean': 5.0,
                        'fit': 'train_split',
                        'model_fit': 'declared',
                        'trained_on': ['S9'],
                        'metric': metric,
                        'k': 1 if metric == 'top_1' else None,
                        'value': value,
                        'ci_low': value - 0.05,
                        'ci_high': value + 0.05,
                        'ci_level': 0.95,
                        'chance': 0.2 + 0.01 * fold_index,
                        'p': 0.001,
                        'floors_total': 1,
                        'floors_cleared': 1,
                    }
                )

    return pl.DataFrame(rows, schema=frames.SCORES_SCHEMA)


def floor_rows(scores: pl.DataFrame) -> pl.DataFrame:
    """One length floor per score row, on its basis."""
    rows = [
        {
            **{name: row[name] for name in frames.FLOORS_SCHEMA if name in row},
            'score': row['value'],
            'floor': 'length +-0',
            'floor_kind': 'length',
            'floor_spec': '{}',
            'floor_value': 0.3,
            'difference_low': 0.1,
            'difference_high': 0.3,
            'difference_level': 0.95,
            'cleared': True,
            'floor_fit': 'none',
        }
        for row in scores.iter_rows(named=True)
    ]

    return pl.DataFrame(rows, schema=frames.FLOORS_SCHEMA)


def names(figure: go.Figure) -> list[str]:
    """The trace names of a figure."""
    return [str(trace.get('name')) for trace in traces(figure)]


def traces(figure: go.Figure) -> list[dict]:
    """The figure's traces as plain JSON."""
    return figure.to_plotly_json()['data']


def layout(figure: go.Figure) -> dict:
    """The figure's layout as plain JSON."""
    return figure.to_plotly_json()['layout']


def shapes(figure: go.Figure) -> list[dict]:
    """The figure's shapes as plain JSON."""
    return layout(figure).get('shapes', [])


def annotation(figure: go.Figure, name: str) -> str:
    """The text of the annotation with this name."""
    (found,) = [item['text'] for item in layout(figure).get('annotations', []) if item.get('name') == name]

    return found


def test_the_forest_draws_every_arm_and_seed_with_chance_and_each_floor_per_fold() -> None:
    scores = score_rows()

    figure = figures.forest(scores, floor_rows(scores), gallery=GALLERY, status='status strip')

    assert names(figure)[:4] == ['base seed 1', 'base seed 2', 'fixed seed 1', 'fixed seed 2']
    chance = next(trace for trace in traces(figure) if trace.get('name') == 'chance')
    assert list(chance['x']) == pytest.approx([0.2, 0.21, 0.22])
    assert 'floor length +-0' in names(figure)
    assert all(trace['type'] == 'scatter' for trace in traces(figure))
    assert 'status strip' in annotation(figure, 'footer')
    assert 'chance 0.2000 to 0.2200' in annotation(figure, 'footer')
    assert layout(figure)['meta']['the']['kind'] == 'forest'


def test_a_figure_needs_its_status_strip() -> None:
    with pytest.raises(TypeError, match='status'):
        figures.forest(score_rows(), gallery=GALLERY)  # pyright: ignore[reportCallIssue]


def test_a_score_row_without_chance_is_refused() -> None:
    scores = score_rows().with_columns(
        pl.when(pl.col('held_out') == 'S2').then(None).otherwise(pl.col('chance')).alias('chance')
    )

    with pytest.raises(figures.FigureError, match='chance'):
        figures.forest(scores, gallery=GALLERY, status=STRIP)


def test_rows_of_two_galleries_are_refused_as_mixed_bases() -> None:
    scores = pl.concat([score_rows(), score_rows().with_columns(pl.lit('other').alias('positives'))])

    with pytest.raises(figures.FigureError, match='mixed bases'):
        figures.forest(scores, gallery=GALLERY, status=STRIP)


def test_fixture_and_scratch_runs_are_marked_on_the_figure() -> None:
    scores = score_rows(scratch=True, fixture=True)

    figure = figures.forest(scores, gallery=GALLERY, status=STRIP)

    assert layout(figure)['title']['text'].startswith('[FIXTURE] [SCRATCH]')
    assert 'synthetic' in annotation(figure, 'fixture')
    assert 'not identifiable' in annotation(figure, 'scratch')
    assert all(trace['marker']['symbol'].endswith('-open') for trace in traces(figure)[:4])


def test_arm_against_arm_pairs_folds_and_seeds_on_one_basis_with_the_diagonal() -> None:
    scores = score_rows('rank_percentile')

    figure = figures.arms(
        scores, floor_rows(scores), gallery=GALLERY, a='base', b='fixed', metric='rank_percentile', status=STRIP
    )

    (points,) = [trace for trace in traces(figure) if trace.get('name') == 'fixed against base']
    assert len(points['x']) == 6
    assert [shape['name'] for shape in shapes(figure)] == ['equal']
    assert {'chance', 'floor length +-0'} <= set(names(figure))
    assert 'fixed above base in 0 of 6' in annotation(figure, 'pairs')


def test_arms_on_different_denominators_are_refused() -> None:
    scores = score_rows('rank_percentile').with_columns(
        pl.when(pl.col('arm') == 'fixed').then(19).otherwise(pl.col('denominator')).alias('denominator')
    )

    with pytest.raises(figures.FigureError, match='denominator'):
        figures.arms(scores, gallery=GALLERY, a='base', b='fixed', metric='rank_percentile', status=STRIP)


def test_rank_percentiles_draw_one_ecdf_per_arm_and_seed_with_chance_and_floor_lines() -> None:
    scores = score_rows('rank_percentile', arms=('base',))
    queries = pl.DataFrame(
        [
            {**context('base', fold, seed), 'gallery': GALLERY, 'row': row, 'rank_percentile': row / 4}
            for fold in FOLDS
            for seed in (1, 2)
            for row in range(4)
        ]
    )

    figure = figures.rank_percentiles(queries, scores, floor_rows(scores), gallery=GALLERY, status=STRIP)

    assert names(figure) == ['base seed 1 (12 queries)', 'base seed 2 (12 queries)']
    drawn = {shape['name']: shape['type'] for shape in shapes(figure)}
    assert drawn == {'chance': 'rect', 'floor length +-0': 'line'}


def scalar_rows() -> pl.DataFrame:
    """Two loss terms over four updates of one run, one row lost."""
    rows = [
        {
            **context('base', 'S1', 1),
            'seq': u,
            't': 100.0 + 2 * u,
            'u': u,
            'name': name,
            'value': 1.0 / u,
            'attempt': 1,
            'lost': lost,
        }
        for u in (1, 2, 3, 4)
        for name, lost in (('loss/total', u == 3 and False), ('loss/e2t', u == 4))
    ]

    return pl.DataFrame(rows, schema=frames.SCALARS_SCHEMA)


def validation_rows() -> pl.DataFrame:
    """Validation rank percentiles at updates 2 and 4, the second selected, each with one floor."""
    floors = json.dumps([{'floor': {'floor': 'length', 'tol': 0}, 'value': 0.55, 'cleared': False}])
    rows = [
        {
            **context('base', 'S1', 1),
            'seq': u,
            't': 100.0 + u,
            'u': u,
            'metric': 'rank_percentile',
            'value': value,
            'gallery': 'text',
            'gallery_spec': '{}',
            'purpose': 'selection',
            'scorecard': f'c{u}',
            'chance': 0.5,
            'ci_low': value - 0.1,
            'ci_high': value + 0.1,
            'p': None,
            'gallery_key': 'k',
            'denominator': 16,
            'floors': floors,
            'basis': '{}',
            'selected': u == 4,
        }
        for u, value in ((2, 0.6), (4, 0.7))
    ]

    return pl.DataFrame(rows, schema=frames.VALIDATION_SCHEMA)


def test_training_dynamics_draw_loss_terms_validation_chance_floors_and_the_selected_update() -> None:
    figure = figures.training(scalar_rows(), validation_rows(), run='base-S1-1', status=STRIP)

    assert {'loss/total', 'loss/e2t', 'validation score', 'chance', 'floor length +-0', 'selected (update 4)'} <= set(
        names(figure)
    )
    assert [shape['name'] for shape in shapes(figure)] == ['selected']
    assert '1 scalar rows from redone work' in annotation(figure, 'lost')


def test_training_dynamics_footer_names_the_validation_basis_its_rows_carry_as_json() -> None:
    basis = {'positives': 'one_text', 'fit': {'kind': 'train_split', 'rows': 24}, 'model': {'kind': 'declared'}}
    validation = validation_rows().with_columns(pl.lit(json.dumps(basis)).alias('basis'))

    figure = figures.training(scalar_rows(), validation, run='base-S1-1', status=STRIP)

    assert 'positives one_text, denominator 16, fit train_split, model declared' in annotation(figure, 'footer')


def test_training_dynamics_refuse_validation_rows_without_chance() -> None:
    validation = validation_rows().with_columns(pl.lit(None, dtype=pl.Float64).alias('chance'))

    with pytest.raises(figures.FigureError, match='chance'):
        figures.training(scalar_rows(), validation, run='base-S1-1', status=STRIP)


def test_throughput_is_updates_per_second_from_scalar_times() -> None:
    figure = figures.throughput(scalar_rows(), status=STRIP)

    (trace,) = traces(figure)
    assert list(trace['y']) == pytest.approx([0.5, 0.5, 0.5])
    assert 'not a retrieval number' in annotation(figure, 'footer')


def test_resources_draw_cpu_gpu_memory_and_shade_each_stage_with_its_outcome() -> None:
    samples = pl.DataFrame(
        {
            't': [10.0, 11.0, 12.0],
            'cpu': [0.1, 0.5, 0.2],
            'ram_used': [1 << 30, 2 << 30, 1 << 30],
            'gpu_index': [0, 0, 0],
            'gpu_util': [0.0, 0.9, 0.1],
            'gpu_mem_used': [0, 1 << 30, 0],
            'gpu_power_w': [30.0, 70.0, 31.0],
        }
    )
    stages = pl.DataFrame(
        {
            'name': ['train', 'embed'],
            'start': [10.0, 11.5],
            'stop': [11.5, 12.0],
            'outcome': ['computed', 'hit'],
            'interrupted': [False, False],
        }
    )

    figure = figures.resources(samples, stages, fixture=False, status=STRIP)

    assert {'CPU', 'RAM', 'GPU 0 util', 'GPU 0 memory', 'GPU 0 power'} == set(names(figure))
    assert [shape['name'] for shape in shapes(figure)] == ['stage train (computed)', 'stage embed (hit)']


def test_a_heatmap_keeps_its_fixed_scale_and_says_it_is_descriptive() -> None:
    figure = figures.heatmap(
        np.eye(3),
        ['S1', 'S2', 'S3'],
        statistic='linear CKA',
        n=40,
        dataset='d',
        scratch=False,
        fixture=True,
        status=STRIP,
    )

    (trace,) = traces(figure)
    assert (trace['zmin'], trace['zmax']) == (0.0, 1.0)
    assert 'not evidence' in annotation(figure, 'illustration')
    assert '40 rows' in annotation(figure, 'footer')
    assert layout(figure)['title']['text'].startswith('[FIXTURE]')


def test_a_non_square_heatmap_is_refused() -> None:
    with pytest.raises(figures.FigureError, match='matrix'):
        figures.heatmap(
            np.ones((2, 3)), ['a', 'b'], statistic='s', n=1, dataset='d', scratch=False, fixture=False, status=STRIP
        )


def embedding_table() -> EmbeddingTable:
    """Six rows of one run: two held-out rows of S1, in-sample rows of S2 and S3."""
    rows = pl.DataFrame(
        {
            'row': range(6),
            'subject': ['S1', 'S1', 'S2', 'S2', 'S3', 'S3'],
            'task': ['read'] * 6,
            'content_id': [1, 2, 1, 2, 1, 2],
            'n_words': [3, 4, 3, 4, 3, 4],
            'unit': range(6),
            'role': ['test', 'test', 'train', 'train', 'validation', 'validation'],
            'in_sample': [False, False, True, True, True, True],
            'pieces_total': [None] * 6,
        },
        schema=frames.ROWS_SCHEMA,
    )

    return EmbeddingTable(
        run='k',
        run_name='x/base/d/loso/S1/1',
        held_out='S1',
        scratch=True,
        fixture=False,
        vectors=np.zeros((6, 4), dtype=np.float32),
        rows=rows,
        pieces=None,
        text_ids=None,
        text_vectors=None,
    )


def test_a_map_marks_held_out_rows_filled_and_in_sample_rows_open() -> None:
    table = embedding_table()

    figure = figures.embedding_map(table, np.zeros((6, 2)), method='PCA', dataset='d', status=STRIP)

    assert names(figure) == ['S1 (held out: test)', 'S2 (in-sample: train)', 'S3 (in-sample: validation)']
    assert not traces(figure)[0]['marker']['symbol'].endswith('-open')
    assert traces(figure)[1]['marker']['symbol'].endswith('-open')
    assert 'not evidence' in annotation(figure, 'illustration')
    assert 'one fold, one model' in layout(figure)['title']['text']
    assert annotation(figure, 'scratch')


def test_a_map_with_coordinates_for_other_rows_is_refused() -> None:
    with pytest.raises(figures.FigureError, match='coordinates'):
        figures.embedding_map(embedding_table(), np.zeros((5, 2)), method='PCA', dataset='d', status=STRIP)


def test_a_score_row_with_a_nan_chance_or_an_empty_basis_is_refused() -> None:
    nan_chance = score_rows().with_columns(pl.lit(float('nan')).alias('chance'))
    empty_basis = score_rows().with_columns(pl.lit('').alias('positives'))

    with pytest.raises(figures.FigureError, match='chance'):
        figures.forest(nan_chance, gallery=GALLERY, status=STRIP)
    with pytest.raises(figures.FigureError, match='positives'):
        figures.forest(empty_basis, gallery=GALLERY, status=STRIP)


def test_a_zero_denominator_or_a_chance_above_one_is_refused() -> None:
    with pytest.raises(figures.FigureError, match='denominator'):
        figures.forest(score_rows().with_columns(pl.lit(0).alias('denominator')), gallery=GALLERY, status=STRIP)
    with pytest.raises(figures.FigureError, match='outside 0 to 1'):
        figures.forest(score_rows().with_columns(pl.lit(1.5).alias('chance')), gallery=GALLERY, status=STRIP)


def test_a_floor_on_another_gallery_key_than_its_score_is_refused() -> None:
    scores = score_rows()
    floors = floor_rows(scores).with_columns(pl.lit('another-key').alias('gallery_key'))

    with pytest.raises(figures.FigureError, match='gallery_key'):
        figures.forest(scores, floors, gallery=GALLERY, status=STRIP)


def test_arms_on_different_gallery_keys_or_query_counts_are_refused() -> None:
    scores = score_rows('rank_percentile')
    keys = scores.with_columns(
        pl.when(pl.col('arm') == 'fixed').then(pl.lit('other')).otherwise(pl.col('gallery_key')).alias('gallery_key')
    )
    queries = scores.with_columns(
        pl.when(pl.col('arm') == 'fixed').then(12).otherwise(pl.col('queries_scored')).alias('queries_scored')
    )

    with pytest.raises(figures.FigureError, match='gallery_key'):
        figures.arms(keys, gallery=GALLERY, a='base', b='fixed', metric='rank_percentile', status=STRIP)
    with pytest.raises(figures.FigureError, match='queries_scored'):
        figures.arms(queries, gallery=GALLERY, a='base', b='fixed', metric='rank_percentile', status=STRIP)


def test_the_forest_refuses_a_fold_whose_arms_stand_on_different_bases_rather_than_averaging() -> None:
    scores = score_rows().with_columns(
        pl.when(pl.col('arm') == 'fixed').then(pl.col('chance') + 0.05).otherwise(pl.col('chance')).alias('chance')
    )

    with pytest.raises(figures.FigureError, match='differ in chance'):
        figures.forest(scores, gallery=GALLERY, status=STRIP)


def test_rows_without_their_scratch_and_fixture_columns_are_refused() -> None:
    scores = score_rows(fixture=True)

    with pytest.raises(figures.FigureError, match='fixture'):
        figures.forest(scores.drop('scratch', 'fixture'), gallery=GALLERY, status=STRIP)
    with pytest.raises(figures.FigureError, match='fixture'):
        figures.throughput(scalar_rows().drop('fixture'), status=STRIP)


def test_a_heatmap_takes_its_marks_explicitly() -> None:
    with pytest.raises(TypeError, match='scratch'):
        figures.heatmap(np.eye(2), ['a', 'b'], statistic='s', n=1, dataset='d', status=STRIP)  # pyright: ignore[reportCallIssue]


def test_rows_whose_model_saw_the_held_out_subject_or_did_not_say_are_refused() -> None:
    leaky = score_rows().with_columns(pl.concat_list(pl.col('trained_on'), pl.col('held_out')).alias('trained_on'))
    undeclared = score_rows().with_columns(pl.lit('undeclared').alias('model_fit'))

    with pytest.raises(figures.FigureError, match='trained on its held-out subject'):
        figures.forest(leaky, gallery=GALLERY, status=STRIP)
    with pytest.raises(figures.FigureError, match='declared training set'):
        figures.forest(undeclared, gallery=GALLERY, status=STRIP)


def test_the_footer_counts_queries_per_run_never_summed_over_arms_and_seeds() -> None:
    figure = figures.forest(score_rows(), gallery=GALLERY, status=STRIP)

    assert 'n 20 queries per run, 3 folds, 2 seeds, 12 runs' in annotation(figure, 'footer')


def test_the_footer_says_one_fold_and_one_seed_in_the_singular() -> None:
    one = score_rows(arms=('base',)).filter((pl.col('held_out') == 'S1') & (pl.col('seed') == 1))

    figure = figures.forest(one, gallery=GALLERY, status=STRIP)

    assert 'n 20 queries per run, 1 fold, 1 seed, 1 run' in annotation(figure, 'footer')


def test_the_resources_figure_carries_the_fixture_mark_in_its_title() -> None:
    samples = pl.DataFrame({'t': [0.0, 1.0], 'cpu': [0.1, 0.2], 'ram_used': [0, 0]})
    synthetic = Status(devices=(), devices_checked=None, encoders=(), scratch=False, fixture=True)

    stated = figures.resources(samples, fixture=True, status=STRIP)
    recorded = figures.resources(samples, status=synthetic)
    real = figures.resources(samples, fixture=False, status=synthetic)

    assert layout(stated)['title']['text'] == '[FIXTURE] Resources over time'
    assert layout(recorded)['title']['text'] == '[FIXTURE] Resources over time'
    assert layout(real)['title']['text'] == 'Resources over time'
    assert 'n 2 samples;' in annotation(stated, 'footer')
    with pytest.raises(figures.FigureError, match='synthetic'):
        figures.resources(samples, status=STRIP)


def test_a_heatmap_shows_the_note_it_is_given_instead_of_the_run_geometry_note() -> None:
    matrix = np.eye(2)
    marks = {'statistic': 'linear CKA', 'n': 1, 'dataset': 'd', 'scratch': False, 'fixture': False, 'status': STRIP}

    spaces = figures.heatmap(matrix, ['a', 'b'], note='CKA between text spaces on the same sentences', **marks)
    bare = figures.heatmap(matrix, ['a', 'b'], note='', **marks)

    assert annotation(spaces, 'illustration') == 'CKA between text spaces on the same sentences'
    assert 'illustration' not in [item.get('name') for item in layout(bare).get('annotations', [])]
    assert 'n 1 row' in annotation(bare, 'footer')
    assert 'n 1 rows' not in annotation(bare, 'footer')


def test_a_long_session_draws_a_bounded_number_of_points_and_keeps_its_peaks() -> None:
    count = 216_000
    cpu = np.full(count, 0.2)
    cpu[123_457] = 1.0
    samples = pl.DataFrame({'t': np.arange(count, dtype=np.float64), 'cpu': cpu, 'ram_used': np.zeros(count, np.int64)})

    figure = figures.resources(samples, fixture=False, status=STRIP)

    assert all(len(trace['x']) <= figures.POINTS for trace in traces(figure))
    (drawn,) = [trace for trace in traces(figure) if trace['name'] == 'CPU']
    assert max(drawn['y']) == 1.0
    assert f'at most {figures.POINTS} points per trace' in annotation(figure, 'footer')


def test_stage_bands_merge_runs_of_one_name_and_outcome_and_drop_empty_hits() -> None:
    samples = pl.DataFrame({'t': [0.0, 100.0], 'cpu': [0.1, 0.2], 'ram_used': [0, 0]})
    stages = pl.DataFrame(
        {
            'name': ['load'] * 2000 + ['train', 'embed'],
            'start': [float(index) / 40 for index in range(2000)] + [50.0, 60.0],
            'stop': [float(index + 1) / 40 for index in range(2000)] + [60.0, 60.0],
            'outcome': ['hit'] * 2000 + ['computed', 'hit'],
            'interrupted': [False] * 2002,
        }
    )

    figure = figures.resources(samples, stages, fixture=False, status=STRIP)

    assert [(shape['name'], shape['x0'], shape['x1']) for shape in shapes(figure)] == [
        ('stage load (hit)', 0.0, 50.0),
        ('stage train (computed)', 50.0, 60.0),
    ]


def ladder_rows(*, chance: float | None = 0.2) -> pl.DataFrame:
    """Two floors on two folds of one cross-reader gallery, each fold with its own chance."""
    rows = [
        {
            'fold': fold_index,
            'held_out': fold,
            'gallery': 'cross_reader',
            'gallery_spec': '{}',
            'gallery_key': f'key-{fold}',
            'basis_dataset': 'd',
            'positives': 'other_readers',
            'denominator': 8,
            'queries_total': 8,
            'queries_scored': 8,
            'excluded_no_positive': 0,
            'unlabelled': 0,
            'candidates_mean': 40.0,
            'fit': 'none',
            'model_fit': 'undeclared',
            'trained_on': [],
            'floor': floor,
            'floor_kind': floor.split()[0],
            'floor_spec': '{}',
            'metric': 'top_1',
            'k': 1,
            'value': 0.3 + 0.1 * floor_index,
            'chance': None if chance is None else chance + 0.01 * fold_index,
            'cache': 'found',
        }
        for fold_index, fold in enumerate(('S1', 'S2'))
        for floor_index, floor in enumerate(('length +-0', 'length +-1'))
    ]

    return pl.DataFrame(rows, schema=frames.LADDER_SCHEMA)


def test_the_floor_ladder_draws_each_floor_and_chance_on_every_fold_and_marks_a_fixture() -> None:
    figure = figures.ladder(ladder_rows(), fixture=True, status=STRIP)

    assert names(figure) == ['floor length +-0', 'floor length +-1', 'chance']
    assert [trace['x'] for trace in traces(figure)][:2] == [[0.3, 0.3], [0.4, 0.4]]
    assert 'synthetic' in annotation(figure, 'fixture')
    assert 'n 8 queries per fold, 2 folds, 2 floors' in annotation(figure, 'footer')
    assert 'chance 0.2000 to 0.2100' in annotation(figure, 'footer')


def test_a_ladder_of_real_data_carries_no_fixture_mark() -> None:
    figure = figures.ladder(ladder_rows(), fixture=False, status=STRIP)

    assert all(item.get('name') != 'fixture' for item in layout(figure).get('annotations', []))


def test_a_ladder_row_without_chance_or_of_another_metric_only_is_refused() -> None:
    with pytest.raises(figures.FigureError, match='chance'):
        figures.ladder(ladder_rows(chance=None), fixture=False, status=STRIP)

    with pytest.raises(figures.FigureError, match='no rows'):
        figures.ladder(ladder_rows(), metric='mrr', fixture=False, status=STRIP)
