"""Frames, figures, predicates and diagnostics on a real bundle exported from a demo workspace at test time."""

import contextlib
import json
import pathlib

import polars as pl
import pytest

the = pytest.importorskip('the')

from the_notebook import bundle, controls, diagnostics, figures, frames, predicates  # noqa: E402

pytestmark = pytest.mark.needs_the


@pytest.fixture(scope='module')
def exported(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """A bundle of four demo runs (arms base and band2, folds S1 and S2, seed 1), trained and evaluated on flex."""
    root = tmp_path_factory.mktemp('demo')
    workspace = the.demo_workspace(root / 'workspace')
    folder = pathlib.Path(workspace.root).resolve()
    with pytest.MonkeyPatch.context() as patch, contextlib.chdir(folder):
        for name, value in {
            'THE_NO_DOTENV': '1',
            'THE_STORE': str(folder / 'res' / 'store'),
            'THE_NB_WORKSPACE': str(folder),
            'THE_NB_RESULTS': str(root / 'results'),
            'THE_NB_DEVICE': 'flex',
            'THE_NB_FIXTURE': '1',
        }.items():
            patch.setenv(name, value)
        for name in ('THE_NB_SESSION', 'THE_NB_TIER', 'THE_NB_PARAMS'):
            patch.delenv(name, raising=False)

        store = the.Store(folder / 'res' / 'store')
        plan = the.train.plan(store, 'demo', 'demo', folds=['S1', 'S2'], seeds=[1])
        runs = [the.train.run(store, planned, device='flex') for planned in plan]

        return bundle.export(store, plan, runs, root / 'bundle', snapshot=False, out=lambda _line: None)


def test_every_held_out_score_of_a_real_export_carries_its_basis_and_chance(exported: pathlib.Path) -> None:
    scores = frames.scores(exported).collect()

    assert scores.height > 0
    assert set(scores.get_column('held_out').unique().to_list()) == {'S1', 'S2'}
    assert set(scores.get_column('arm').unique().to_list()) == {'base', 'band2'}
    for column in ('chance', 'gallery_key', 'basis_dataset', 'denominator', 'ci_low', 'ci_high'):
        assert scores.get_column(column).null_count() == 0
    assert scores.get_column('fixture').all()
    assert frames.runs(exported).collect().get_column('has_report').all()


def test_the_runs_frame_reads_the_gaze_route_the_exporter_wrote(exported: pathlib.Path) -> None:
    manifest = json.loads((exported / 'manifest.json').read_text(encoding='utf-8'))
    written = [entry['gaze_route'] for entry in manifest['runs']]
    read = frames.runs(exported).collect().get_column('gaze').to_list()

    assert all(isinstance(value, bool) for value in written)
    assert read == written


def test_real_floors_scalars_and_validation_read_back(exported: pathlib.Path) -> None:
    floors = frames.floors(exported).collect()
    scalars = frames.scalars(exported).collect()
    validation = frames.validation(exported).collect()

    assert floors.height > 0
    assert floors.get_column('cleared').dtype.is_(frames.FLOORS_SCHEMA['cleared'])
    assert 'loss/total' in scalars.get_column('name').to_list()
    assert validation.get_column('selected').sum() >= 1


def test_the_standard_figures_draw_from_a_real_export(exported: pathlib.Path) -> None:
    scores = frames.scores(exported).collect()
    floors = frames.floors(exported).collect()
    gallery = 'text'
    first = frames.runs(exported).collect().item(0, 'run')
    strip = bundle.load(exported).status()

    forest = figures.forest(scores, floors, gallery=gallery, status=strip)
    arms = figures.arms(scores, floors, gallery=gallery, a='base', b='band2', status=strip)
    ranks = figures.rank_percentiles(frames.per_query(exported), scores, floors, gallery=gallery, status=strip)
    training = figures.training(frames.scalars(exported), frames.validation(exported), run=first, status=strip)

    assert 'chance' in [trace.get('name') for trace in forest.to_plotly_json()['data']]
    assert '[FIXTURE]' in forest.to_plotly_json()['layout']['title']['text']
    footer = next(item for item in forest.to_plotly_json()['layout']['annotations'] if item.get('name') == 'footer')
    assert str(strip) in footer['text']
    assert 'fixture: synthetic data' in footer['text']
    assert any(trace.get('name') == 'chance' for trace in arms.to_plotly_json()['data'])
    assert any(shape['name'] == 'chance' for shape in ranks.to_plotly_json()['layout']['shapes'])
    assert any(shape['name'] == 'selected' for shape in training.to_plotly_json()['layout']['shapes'])


def test_predicates_on_a_two_fold_demo_export_give_no_outcome_and_say_why(exported: pathlib.Path) -> None:
    scores = frames.scores(exported)
    runs = frames.runs(exported)

    results = predicates.evaluate(scores, frames.floors(exported), runs, frames.probes(exported))
    on_text = predicates.clears_chance(scores, runs, gallery='text')

    assert [result.outcome for result in results] == ['not evaluable'] * 4
    assert on_text.outcome == 'not evaluable'
    assert 'fewer than 4' in on_text.reason


def test_controls_re_score_a_real_run_on_its_own_basis_and_stop_where_the_bundle_lacks_text_vectors(
    exported: pathlib.Path,
) -> None:
    loaded = bundle.load(exported)
    run = frames.runs(exported).collect().item(0, 'run')
    reported = (
        frames.scores(exported)
        .filter((pl.col('run') == run) & (pl.col('gallery') == 'cross_reader') & (pl.col('metric') == 'top_1'))
        .collect()
    )

    control = controls.negative_control(loaded, run, 'cross_reader', seed=1)
    rescored = controls._scored(controls._embeddings(loaded, run), loaded, run, 'cross_reader')

    assert rescored.top1.value == reported.item(0, 'value')
    assert control.top1.basis.gallery_key == reported.item(0, 'gallery_key')
    assert control.top1.basis.trained_on == reported.item(0, 'trained_on').to_list()
    with pytest.raises(controls.ControlError, match='carry no text vectors'):
        controls.negative_control(loaded, run)


def test_geometry_of_a_real_run_names_its_marks_pairs_and_what_it_skipped(exported: pathlib.Path) -> None:
    first = frames.runs(exported).collect().item(0, 'run')
    table = frames.embeddings(exported, first)

    result = diagnostics.geometry(table, roles=('test', 'train', 'validation'), permutations=5)
    strip = bundle.load(exported).status()
    figure = figures.embedding_map(table, diagnostics.pca2(table.vectors), method='PCA', dataset='demo', status=strip)

    assert table.rows.get_column('role').unique().sort().to_list() == ['test', 'train', 'validation']
    assert result.fixture
    assert result.statistics[1].pairs is not None
    assert result.skipped
    assert (
        'not evidence'
        in [
            item['text']
            for item in figure.to_plotly_json()['layout']['annotations']
            if item.get('name') == 'illustration'
        ][0]
    )
