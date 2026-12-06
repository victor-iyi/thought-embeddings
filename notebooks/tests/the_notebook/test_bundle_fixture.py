"""The committed bundle export, read by the Python reader."""

import pathlib

import polars as pl
from the_notebook import bundle, frames
from the_notebook.figures._common import count_phrase

FIXTURE = pathlib.Path(__file__).resolve().parents[1] / 'fixtures' / 'bundle'
"""A format-2 export of the demo plan, cut to three runs."""


def test_the_bundle_fixture_reads_with_its_scratch_run_fixture_mark_and_recorded_strip() -> None:
    loaded = bundle.load(FIXTURE)

    scratch = [run for run in loaded.runs if run.scratch]
    assert [(run.arm, run.seed, run.held_out) for run in scratch] == [('base', 3, 'S3')]
    assert loaded.fixture
    assert all(run.fixture for run in loaded.runs)
    assert loaded.status().fixture
    assert loaded.status().scratch
    assert loaded.status().devices == ('flex:0',)


def test_the_footer_counts_the_queries_of_the_fixture() -> None:
    scores = frames.scores(FIXTURE).collect()

    rows = scores.filter((pl.col('gallery') == 'text') & (pl.col('metric') == 'top_1'))

    assert count_phrase(rows) == '8 queries per run, 2 folds, 2 seeds, 2 runs'
