"""Frames over a hand-made bundle: every row keeps its basis, and a score without one is refused."""

import json
import pathlib
import sys

import numpy as np
import polars as pl
import pytest
from the_notebook import frames, predicates
from the_notebook.frames import _bundle

BASIS = {
    'dataset': 'synthetic',
    'gallery': {'kind': 'text_length_band', 'tol': 1},
    'gallery_key': 'g' * 64,
    'positives': 'one_text',
    'queries': {'total': 4, 'scored': 4, 'excluded_no_positive': 0, 'unlabelled': 0, 'non_finite': 0},
    'denominator': 4,
    'candidates': {'mean': 5.0, 'median': 5.0, 'min': 5.0, 'max': 5.0},
    'fit': {'kind': 'train_split', 'rows': 12},
    'model': {'kind': 'declared', 'trained_on': ['S2', 'S3']},
    'non_finite_candidates': 0,
}
"""A complete basis."""

FLOOR = {
    'floor': {'floor': 'signature', 'kind': 'total'},
    'value': 0.3,
    'difference': {'low': 0.05, 'high': 0.4, 'level': 0.95},
    'cleared': True,
    'fit': {'kind': 'none'},
}
"""One cleared floor."""

HEADER = (
    'run,seq,t,u,name,value,source,attempt,lost,label,purpose,scorecard,chance,ci_low,ci_high,ci_level,p,gallery,'
    'gallery_key,denominator,floors,basis'
)
"""The CSV export's header."""


def metric(name: dict, value: float, **changes: object) -> dict:
    """One metric of a scorecard, with a basis, chance and one floor unless changed."""
    record = {
        'name': name,
        'value': value,
        'ci': {'low': value - 0.1, 'high': value + 0.1, 'level': 0.95},
        'chance': 0.25,
        'p': 0.01 if name['metric'] == 'top' else None,
        'basis': BASIS,
        'floors': [FLOOR],
    }
    record.update(changes)

    return record


def card(*metrics: dict) -> dict:
    """A scorecard of these metrics over four queries."""
    return {
        'metrics': list(metrics),
        'per_query': {
            'rows': [0, 1, 2, 3],
            'rank_percentile': [1.0, 0.75, 0.5, 0.25],
            'reciprocal': [1.0, 0.5, 0.33, 0.25],
            'ks': [1, 5, 10],
            'hit_at': [[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
        },
    }


def csv_line(u: int, name: str, value: float, *, score: bool = False) -> str:
    """One row of a CSV export: a scalar, or a validation score with its basis."""
    if not score:
        return f'k,{u},{1000.0 + u},{u},{name},{value},s,1,false,,,,,,,,,,,,,'

    floors = json.dumps([FLOOR]).replace('"', '""')
    basis = json.dumps(BASIS).replace('"', '""')

    return (
        f'k,{u},{1000.0 + u},{u},{name},{value},s,1,false,text,selection,c{u},0.5,0.4,0.9,0.95,,'
        f'"{{""kind"":""text""}}",{"g" * 64},4,"{floors}","{basis}"'
    )


def write_bundle(root: pathlib.Path, reports: dict[str, dict | None], *, fixture: bool = False) -> pathlib.Path:
    """A bundle with one run per entry (`arm`/`held_out`), each with a report unless None, an export and a card."""
    runs = []
    for index, (name, report) in enumerate(reports.items()):
        arm, held_out = name.split('/')
        identifier = f'r{index}'
        folder = root / 'runs' / identifier
        folder.mkdir(parents=True)
        if report is not None:
            (folder / 'report.json').write_text(json.dumps(report))
        lines = [HEADER, csv_line(1, 'loss/total', 2.0), csv_line(2, 'loss/total', 1.5)]
        lines += [csv_line(2, 'rank_percentile', 0.7, score=True), csv_line(4, 'rank_percentile', 0.8, score=True)]
        (folder / 'export.csv').write_text('\n'.join(lines) + '\n')
        (folder / 'card.json').write_text(json.dumps({'selected': {'unit': 4}, 'device': {'backend': 'flex'}}))
        runs.append(
            {
                'key': f'{index:064d}',
                'id': identifier,
                'name': f'x/{arm}/synthetic/loso/{held_out}/1',
                'arm': arm,
                'seed': 1,
                'held_out': held_out,
                'scratch': False,
                'state': 'finished',
            }
        )

    manifest = {
        'schema': 'the.notebooks.bundle/1',
        'plan': 'p' * 64,
        'experiment': 'x',
        'dataset': 'synthetic',
        'fixture': fixture,
        'runs': runs,
    }
    (root / 'manifest.json').write_text(json.dumps(manifest))

    return root


TOP1 = {'metric': 'top', 'k': 1}
RANK = {'metric': 'rank_percentile'}


def test_scores_have_one_row_per_run_gallery_and_metric_with_basis_and_chance(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(
        tmp_path,
        {
            'base/S1': {'text_length_band:1': card(metric(TOP1, 0.5), metric(RANK, 0.8))},
            'fixed/S1': {'text_length_band:1': card(metric(TOP1, 0.4), metric(RANK, 0.7))},
        },
    )

    rows = frames.scores(bundle).collect()

    assert rows.height == 4
    assert rows.schema == frames.SCORES_SCHEMA
    first = rows.row(0, named=True)
    assert (first['metric'], first['k'], first['gallery']) == ('top_1', 1, 'text_length_band:1')
    assert (first['chance'], first['denominator'], first['positives']) == (0.25, 4, 'one_text')
    assert first['trained_on'] == ['S2', 'S3']
    assert rows.get_column('p').null_count() == 2


def test_a_metric_without_a_basis_is_an_error_not_a_null(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': {'text': card(metric(TOP1, 0.5, basis=None))}})

    with pytest.raises(frames.FrameError, match='basis'):
        frames.scores(bundle)


def test_a_metric_without_chance_is_an_error(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': {'text': card(metric(TOP1, 0.5, chance=None))}})

    with pytest.raises(frames.FrameError, match='chance'):
        frames.scores(bundle)


def test_floors_carry_their_value_difference_and_outcome_on_the_scores_basis(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': {'text': card(metric(TOP1, 0.5))}})

    rows = frames.floors(bundle).collect()

    assert rows.height == 1
    row = rows.row(0, named=True)
    assert (row['floor'], row['floor_kind'], row['cleared']) == ('signature total', 'signature', True)
    assert (row['difference_low'], row['score'], row['chance']) == (0.05, 0.5, 0.25)
    assert row['gallery_key'] == 'g' * 64


def test_per_query_rows_follow_the_cards_queries(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': {'text': card(metric(TOP1, 0.5))}})

    rows = frames.per_query(bundle).collect()

    assert rows.get_column('row').to_list() == [0, 1, 2, 3]
    assert rows.get_column('hit_1').to_list() == [1.0, 0.0, 0.0, 0.0]


def test_a_run_without_a_report_is_never_scored_zero_and_is_marked_so_in_the_runs(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': {'text': card(metric(TOP1, 0.5))}, 'base/S2': None})

    scores = frames.scores(bundle).collect()
    runs = frames.runs(bundle).collect()

    assert scores.get_column('held_out').unique().to_list() == ['S1']
    assert runs.get_column('has_report').to_list() == [True, False]
    assert runs.get_column('selected_unit').to_list() == [4, 4]


def test_scalars_hold_no_score_and_validation_flags_the_selected_update(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': None})

    scalars = frames.scalars(bundle).collect()
    validation = frames.validation(bundle).collect()

    assert scalars.get_column('name').to_list() == ['loss/total', 'loss/total']
    assert validation.get_column('u').to_list() == [2, 4]
    assert validation.get_column('selected').to_list() == [False, True]
    assert validation.get_column('gallery').unique().to_list() == ['text']


def test_a_validation_score_without_a_basis_is_refused(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': None})
    export = bundle / 'runs' / 'r0' / 'export.csv'
    broken = csv_line(6, 'top_1', 0.5, score=True).rsplit(',"', 1)[0] + ','
    export.write_text(export.read_text() + broken + '\n')

    with pytest.raises(frames.FrameError, match='no basis'):
        frames.validation(bundle)


def test_embeddings_name_each_rows_role_and_mark_in_sample_rows(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': None})
    np.savez(
        bundle / 'runs' / 'r0' / 'embeddings.npz',
        embeddings=np.ones((4, 3), dtype=np.float32),
        subject=np.array(['S1', 'S1', 'S2', 'S3']),
        content_id=np.array([1, 2, 1, 2], dtype=np.uint64),
        n_words=np.array([3, 4, 3, 4]),
        role=np.array([2, 2, 0, 1], dtype=np.uint8),
        word_pieces=np.array([[1, 2, 0], [1, 1, 2], [1, 2, 0], [1, 1, 2]]),
    )

    table = frames.embeddings(bundle, 'r0')
    held_out = table.select(['test'])

    assert table.rows.get_column('role').to_list() == ['test', 'test', 'train', 'validation']
    assert table.rows.get_column('in_sample').to_list() == [False, False, True, True]
    assert table.rows.get_column('pieces_total').to_list() == [3, 4, 3, 4]
    assert held_out.vectors.shape == (2, 3)
    assert held_out.rows.get_column('row').to_list() == [0, 1]


def test_role_names_written_as_text_read_the_same_as_role_numbers(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': None})
    np.savez(
        bundle / 'runs' / 'r0' / 'embeddings.npz',
        embeddings=np.zeros((2, 2), dtype=np.float32),
        subject=np.array(['S1', 'S2']),
        content_id=np.array([1, 2], dtype=np.uint64),
        role=np.array(['test', '']),
    )

    table = frames.embeddings(bundle, 'r0')

    assert table.rows.get_column('role').to_list() == ['test', 'none']


def test_the_floor_ladder_reads_the_clis_shape_and_keeps_chance(tmp_path: pathlib.Path) -> None:
    floor_card = card(metric(TOP1, 0.3, floors=[]))
    ladder = {
        'dataset': 'synthetic',
        'gallery': {'kind': 'cross_reader_length_band', 'tol': 1},
        'folds': [
            {'fold': 0, 'held_out': 'S1', 'floors': [{'floor': {'floor': 'length', 'tol': 0}, 'scorecard': floor_card}]}
        ],
    }
    path = tmp_path / 'floors.json'
    path.write_text(json.dumps(ladder))

    rows = frames.floor_ladder(path).collect()

    assert rows.select('gallery', 'floor', 'metric', 'value', 'chance').row(0) == (
        'cross_reader_length_band:1',
        'length +-0',
        'top_1',
        0.3,
        0.25,
    )


def test_samples_keep_a_row_per_gpu_and_rows_without_a_gpu(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': None})
    session = bundle / 'resources' / 's1'
    session.mkdir(parents=True)
    gpu = {'index': 0, 'name': 'g', 'util': 0.5, 'mem_used': 1, 'mem_total': 2, 'power_w': 70.0, 'temp_c': 50.0}
    lines = [
        {'t': 1.0, 'cpu': 0.1, 'ram_used': 1, 'ram_total': 2, 'disk_free': 3, 'gpu': []},
        {'t': 2.0, 'cpu': 0.2, 'ram_used': 1, 'ram_total': 2, 'disk_free': 3, 'gpu': [gpu, {**gpu, 'index': 1}]},
    ]
    (session / 'samples.jsonl').write_text('\n'.join(json.dumps(line) for line in lines) + '\n')

    rows = frames.samples(bundle).collect().sort('t', 'gpu_index', nulls_last=False)

    assert rows.get_column('t').to_list() == [1.0, 2.0, 2.0]
    assert rows.get_column('gpu_index').to_list() == [None, 0, 1]
    assert rows.get_column('session').unique().to_list() == ['s1']


def test_a_manifest_of_another_schema_is_refused(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': None})
    manifest = json.loads((bundle / 'manifest.json').read_text())
    (bundle / 'manifest.json').write_text(json.dumps({**manifest, 'schema': 'other/1'}))

    with pytest.raises(frames.FrameError, match='schema'):
        frames.scores(bundle)


def test_the_runs_frame_reads_the_gaze_route_and_leaves_it_null_where_the_bundle_does_not_record_it(
    tmp_path: pathlib.Path,
) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': None, 'base/S2': None})
    manifest = json.loads((bundle / 'manifest.json').read_text())
    manifest['runs'][0]['gaze_route'] = True
    (bundle / 'manifest.json').write_text(json.dumps(manifest))

    gaze = frames.runs(bundle).collect().get_column('gaze').to_list()

    assert gaze == [True, None]

    manifest['runs'][1]['gaze_route'] = 'yes'
    (bundle / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(frames.FrameError, match='`gaze_route` is not a boolean'):
        frames.runs(bundle).collect()


def test_a_run_name_that_matches_two_runs_is_refused(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': None, 'base/S2': None})

    with pytest.raises(frames.FrameError, match='2 runs'):
        frames.find_run(bundle, '00000000')


def test_frames_are_lazy(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': {'text': card(metric(TOP1, 0.5))}})

    made = [frames.scores(bundle), frames.floors(bundle), frames.scalars(bundle), frames.runs(bundle)]

    assert all(isinstance(frame, pl.LazyFrame) for frame in made)


def test_an_archive_without_roles_is_refused_rather_than_read_as_held_out(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': None})
    np.savez(
        bundle / 'runs' / 'r0' / 'embeddings.npz',
        embeddings=np.zeros((2, 2), dtype=np.float32),
        subject=np.array(['S1', 'S2']),
        content_id=np.array([1, 2], dtype=np.uint64),
    )

    with pytest.raises(frames.FrameError, match='no `role` column'):
        frames.embeddings(bundle, 'r0')


def test_calibration_rows_are_in_sample() -> None:
    assert 'calibration' in frames.IN_SAMPLE


def test_each_report_is_parsed_once_for_every_report_frame_and_again_when_it_changes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': {'text': card(metric(TOP1, 0.5))}, 'base/S2': None})
    reads: list[str] = []
    real = _bundle.read_json
    monkeypatch.setattr(
        sys.modules['the_notebook.frames.scores'], 'read_json', lambda path: reads.append(path.name) or real(path)
    )

    for make in (frames.scores, frames.floors, frames.per_query, frames.probes):
        make(bundle).collect()
    report = bundle / 'runs' / 'r0' / 'report.json'
    report.write_text(json.dumps({'text': card(metric(TOP1, 0.75), metric(RANK, 0.6))}))
    changed = frames.scores(bundle).collect()

    assert reads == ['report.json', 'report.json']
    assert changed.height == 2


def test_a_rendered_card_is_shown_as_the_system_wrote_it(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(tmp_path, {'base/S1': None})
    folder = bundle / 'runs' / 'r0'
    (folder / 'card.text.html').write_text('<div>card</div>')
    (folder / 'card.text.txt').write_text('card text')

    shown = frames.card(bundle, 'r0', 'text')

    assert shown._repr_html_() == '<div>card</div>'
    assert str(shown) == 'card text'
    with pytest.raises(frames.FrameError, match=r'card\.text_length_band:1\.html is missing.*card\.text\.html'):
        frames.card(bundle, 'r0', 'text_length_band:1')


def test_score_rows_not_shown_to_be_held_out_are_listed(tmp_path: pathlib.Path) -> None:
    bundle = write_bundle(
        tmp_path, {'base/S1': {'text': card(metric(TOP1, 0.5))}, 'base/S2': {'text': card(metric(TOP1, 0.5))}}
    )
    scores = frames.scores(bundle).collect()
    undeclared = scores.with_columns(pl.lit('undeclared').alias('model_fit'))

    # The fixture's model was trained on S2 and S3, so the fold that holds out S2 is not held out.
    assert frames.not_held_out(scores).get_column('held_out').to_list() == ['S2']
    assert frames.not_held_out(undeclared).height == 2


def test_a_bundle_with_an_unscored_planned_run_is_not_judged_on_the_survivors(tmp_path: pathlib.Path) -> None:
    report = {predicates.HEADLINE_GALLERY: card(metric(TOP1, 0.5))}
    bundle = write_bundle(tmp_path, {f'base/H{index}': report for index in range(1, 5)} | {'base/H5': None})

    result = predicates.clears_chance(frames.scores(bundle), frames.runs(bundle))

    assert result.outcome == 'not evaluable'
    assert '1 of 5 planned cells have no report' in result.reason
