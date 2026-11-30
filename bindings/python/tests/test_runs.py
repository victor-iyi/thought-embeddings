"""Tests for `the.runs`: listing, opening and reading runs, and requests to a live trainer.

A run's scores come back as Verdict's own scorecards, which print with their basis.
"""

import json
import os
import subprocess
import sys
import typing
from dataclasses import dataclass
from pathlib import Path

import pytest
from conftest import inside, literal

import the
from thought_embeddings import _native


@dataclass(frozen=True, slots=True)
class Finished:
    """A demo workspace with one evaluated run of a one-fold plan.

    Attributes:
        demo: The workspace.
        store: Its store.
        plan: The plan.
        run: The run, finished and evaluated.
    """

    demo: the.DemoWorkspace
    store: the.Store
    plan: the.train.Plan
    run: the.runs.Run


# Trained once for the module on the CPU: the tests read the run and change nothing it holds.
@pytest.fixture(scope='module')
def finished(tmp_path_factory: pytest.TempPathFactory) -> Finished:
    """One run of the demo experiment, trained and evaluated through the public calls.

    Args:
        tmp_path_factory (pytest.TempPathFactory): pytest's session-wide scratch directories.

    Returns:
        Finished: The workspace, its store, the plan and the run.
    """
    demo = the.demo_workspace(tmp_path_factory.mktemp('runs'))
    store = the.Store(demo.store)

    with inside(demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[1])
        run = the.train.run(store, plan[0], device='flex')

    return Finished(demo=demo, store=store, plan=plan, run=run)


def test_each_closed_set_alias_equals_the_native_list() -> None:
    """`RunState` and `EventKind` name exactly what the native module lists."""
    assert literal(the.runs.RunState) == the.runs.STATES
    assert literal(the.runs.EventKind) == the.runs.EVENT_KINDS


def test_a_listing_shows_the_run_with_its_state_and_report(finished: Finished) -> None:
    """`ls` gives a `RunSummary` per run, filtered by state, experiment and plan; its headline is a whole metric."""
    every = the.runs.ls(finished.store)

    assert [summary.key for summary in every] == [finished.run.key]

    summary = every[0]

    assert (summary.state, summary.done, summary.total) == ('finished', *finished.run.units)
    assert summary.report is not None
    assert summary.headline is not None and {'basis', 'chance', 'floors'} <= set(summary.headline)
    assert the.runs.ls(finished.store, state='running') == ()
    assert the.runs.ls(finished.store, experiment='nothing') == ()
    assert [row.key for row in the.runs.ls(finished.store, plan=finished.plan.key[:12])] == [finished.run.key]

    with pytest.raises(ValueError, match='choose one of'):
        the.runs.ls(finished.store, state=typing.cast('the.runs.RunState', 'nothing'))


def test_a_listing_row_hashes_and_its_metrics_cannot_be_changed(finished: Finished) -> None:
    """A row with a headline is hashable, and its selection and headline are read-only mappings."""
    (summary,) = the.runs.ls(finished.store)

    assert summary.headline is not None
    assert {summary, *the.runs.ls(finished.store)} == {summary}

    with pytest.raises(TypeError):
        summary.headline['basis'] = None  # type: ignore[index]


def test_a_run_opens_by_any_of_its_names(finished: Finished) -> None:
    """A key, a prefix and a name open the same run; an unknown name is a `RunsError` that repeats it."""
    run = finished.run

    for name in (run.key, run.key[:12], run.name):
        assert the.runs.open(finished.store, name).key == run.key

    opened = the.runs.open(finished.store, run.key)

    assert opened.name == run.name
    assert opened.recipe == run.recipe, "the open line's recipe reads back to the one the run trained"
    assert repr(opened).startswith(f"Run(name='{run.name}', state='finished'")

    with pytest.raises(the.runs.RunsError, match='nothing-here'):
        the.runs.open(finished.store, 'nothing-here')


def test_the_held_out_report_is_verdicts_scorecards_and_prints_a_basis(finished: Finished) -> None:
    """`report` gives the package's own `verdict.Scorecard` per gallery, and printing one prints its basis."""
    report = finished.run.report()

    assert set(report) == {'text', 'cross_reader'}
    assert all(isinstance(card, the.verdict.Scorecard) for card in report.values())
    assert 'basis:' in str(report['text'])
    assert report['text']['top-1'].basis.queries.scored > 0


def test_validation_scorecards_come_with_their_units(finished: Finished) -> None:
    """`scorecards` gives each validation card with the unit it was scored at; a label narrows them."""
    cards = finished.run.scorecards()

    assert cards
    assert all(isinstance(card, the.verdict.Scorecard) for _, card in cards)
    assert [unit for unit, _ in cards] == sorted(unit for unit, _ in cards)
    assert finished.run.scorecards(label='nothing') == []


def test_events_read_in_order_and_filtered_by_kind(finished: Finished) -> None:
    """Events come in sequence order from 0, `after` and `kinds` narrow them, and an unknown kind lists the kinds."""
    events = list(finished.run.events())

    assert [event.seq for event in events] == list(range(len(events)))
    assert events[0].kind == 'open'
    assert events[-1].kind == 'end'
    assert all(not event.lost for event in events)
    assert events[0].data['k'] == 'open'
    assert [event.seq for event in finished.run.events(after=len(events) - 2)] == [len(events) - 1]
    assert {event.kind for event in finished.run.events(kinds=['scalars', 'score'])} == {'scalars', 'score'}

    with pytest.raises(ValueError, match='choose one of'):
        finished.run.events(kinds=typing.cast('list[the.runs.EventKind]', ['nothing']))


def test_following_a_finished_run_reads_it_once_and_ends(finished: Finished) -> None:
    """`follow` on a run no process holds yields what is there and stops, as the command line's `--follow` does."""
    followed = [event.seq for event in finished.run.events(follow=True, timeout=30)]

    assert followed == [event.seq for event in finished.run.events()]


def test_a_series_is_read_only_arrays_over_the_runs_scalars(finished: Finished) -> None:
    """`series` gives a scalar's units, times and values as read-only arrays of one length; a non-scalar is refused."""
    series = finished.run.series('loss/total')

    assert len(series) > 0
    assert len(series.units) == len(series.seconds) == len(series.values) == len(series.sealed) == len(series)
    assert not series.values.flags.writeable
    assert list(series.units) == sorted(series.units)
    assert set(series.sealed.tolist()) == {1}, 'a finished run is read from its record'

    with pytest.raises(ValueError):
        finished.run.series('rank_percentile')


def test_verify_finds_a_clean_lineage(finished: Finished) -> None:
    """A finished run's chain has no break, and its record is the run's key."""
    report = the.runs.verify(finished.store, finished.run.key)

    assert report.clean
    assert report.record == finished.run.key
    assert report.links >= 1
    assert report.breaks == ()


def test_a_plans_summary_is_a_verdict_loso_per_arm_and_seed(finished: Finished) -> None:
    """`summary` gives Verdict's own `Loso` per `(arm, seed)`, its folds the plan's scored runs."""
    summary = the.runs.summary(finished.store, finished.plan.key, label='text')

    assert list(summary) == [('base', 1)]

    loso = summary[('base', 1)]

    assert isinstance(loso, the.verdict.Loso)
    assert loso.subjects == ['S1']


def test_a_summary_names_the_cells_it_could_not_score(finished: Finished, tmp_path: Path) -> None:
    """A plan with an unfinished run has no `Loso` for it, and `unscored` names its cell with the reason."""
    demo = the.demo_workspace(tmp_path)
    store = the.Store(demo.store)

    with inside(demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[1])

    summary = the.runs.summary(store, plan.key, label='text')

    assert len(summary) == 0
    assert ('base', 1) not in summary
    assert list(summary) == []
    assert not summary.complete

    [cell] = summary.unscored

    assert (cell['arm'], cell['seed'], cell['held_out']) == ('base', 1, 'S1')
    assert cell['kind'] == 'no_report'
    assert 'not finished' in str(cell['reason'])

    with pytest.raises(KeyError, match='unscored'):
        summary[('base', 1)]

    assert the.runs.summary(finished.store, finished.plan.key, label='text').complete


def test_a_run_exports_for_other_tools(finished: Finished, tmp_path: Path) -> None:
    """CSV, a TensorBoard event file and JSON are written where asked; an unknown format names the three."""
    written = finished.run.export(tmp_path / 'run.csv')

    assert written == tmp_path / 'run.csv'
    assert written.read_text().splitlines()[0]
    assert finished.run.export(tmp_path / 'events.tfevents', format='tfevents').stat().st_size > 0
    assert json.loads((finished.run.export(tmp_path / 'run.json', format='json')).read_text())

    with pytest.raises(ValueError, match='csv, tfevents, json'):
        finished.run.export(tmp_path / 'run.x', format=typing.cast('typing.Literal["csv"]', 'x'))


def test_a_run_a_plan_and_a_scorecard_draw_the_dashboards_score_bars(finished: Finished) -> None:
    """Each `_repr_html_` embeds the kit's score bar and stylesheet, and prints the cards for a script-free view."""
    for html in (
        finished.run._repr_html_(),
        finished.plan._repr_html_(),
        finished.run.report()['text']._repr_html_(),
    ):
        assert 'export function compactScoreBar(metric, options = {})' in html
        assert '.the-kit {' in html, "the kit's root tokens are scoped to the rendering's box"
        assert '<pre class="the-fallback">' in html
        assert 'basis:' in html or 'held out' in html or 'plan ' in html

    assert 'held out, text' in finished.run._repr_html_()


def test_a_scorecards_bars_draw_each_metric_as_its_dict_holds_it(finished: Finished) -> None:
    """The bars a scorecard draws carry each of its metrics exactly as `to_dict` gives them, in order."""
    card = finished.run.report()['text']
    html = card._repr_html_()
    items = json.loads(html.split('const items = ', 1)[1].split(';\n', 1)[0])

    assert [item['metric'] for item in items] == card.to_dict()['metrics']


def test_requests_steer_a_live_run_and_resume_starts_a_new_attempt(demo: the.DemoWorkspace) -> None:
    """Pause parks a running run, resume continues it, stop leaves it; resuming a stopped run is a new attempt."""
    store = the.Store(demo.store)

    with inside(demo):
        recipe = the.train.catalog().recipe('demo').replace({'budget.epochs': 2000})
        spec = the.train.scratch(recipe, dataset='demo', held_out='S1', seed=1)
        run = the.train.run(store, spec, device='flex', evaluate=False, wait=False)

        next(iter(run.events(kinds=['scalars'], follow=True, timeout=120)))
        run.pause(timeout=120)

        assert run.state == 'paused'

        run.resume()
        run.stop(timeout=120)

        assert run.wait() == 'stopped'

        run.resume()
        resumed = next(iter(run.events(kinds=['resume'], follow=True, timeout=120)))
        run.stop(timeout=120)

        assert run.wait() == 'stopped'

    assert resumed.attempt == 2

    with pytest.raises(the.runs.RunsError, match='not live|no process'):
        run.seal()


# Run in a fresh process, whose reader threads log a DEBUG event as they end: a follower dropped while its run is still
# live must end its thread then, not when the run ends.
DROPPED_FOLLOWER = """
import contextlib, json, logging, threading, time
import the

demo = the.demo_workspace({root})
store = the.Store(demo.store)
ended = threading.Event()


class Ended(logging.Handler):
    def emit(self, record):
        if record.getMessage().startswith('stopped following the run'):
            ended.set()


the.init_logging('DEBUG')
logger = logging.getLogger('thought_embeddings')
logger.setLevel(logging.DEBUG)
logger.addHandler(Ended())

with contextlib.chdir(demo.root):
    recipe = the.train.catalog().recipe('demo').replace({{'budget.epochs': 2000}})
    spec = the.train.scratch(recipe, dataset='demo', held_out='S1', seed=1)
    run = the.train.run(store, spec, device='flex', evaluate=False, wait=False)

    for event in run.events(kinds=['scalars'], follow=True, timeout=120):
        break

    stopped = ended.wait(10)
    live = run.state == 'running'
    run.stop(timeout=120)
    run.wait()

print(json.dumps({{'stopped': stopped, 'live': live}}))
"""
"""A script that follows a live run, drops the iterator after one event, and reports whether its thread ended."""


def test_a_follower_dropped_while_its_run_is_live_ends_its_reader_thread(tmp_path: Path) -> None:
    """Breaking out of `events(follow=True)` ends the reader thread at once, while the run goes on training."""
    script = DROPPED_FOLLOWER.format(root=repr(str(tmp_path / 'demo')))
    environment = os.environ | {'THE_LOG': 'warn,the_py=debug'}

    done = subprocess.run(
        [sys.executable, '-c', script], capture_output=True, text=True, check=False, env=environment, timeout=600
    )

    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == {'stopped': True, 'live': True}


def keys(record: type) -> frozenset[str]:
    """Every key a `TypedDict` declares, required or not.

    Args:
        record (type): The `TypedDict`.

    Returns:
        frozenset[str]: Its keys.
    """
    return frozenset(getattr(record, '__required_keys__') | getattr(record, '__optional_keys__'))


def test_the_runs_records_have_exactly_their_typed_keys(finished: Finished) -> None:
    """A listing row, a run's status, its lineage and a plan summary's unscored cells match their `TypedDict`s."""
    native = _native.runs
    (row,) = native.ls(finished.store)
    status = finished.run.status()

    assert set(row) == keys(the.runs.RunSummaryRecord)
    assert status is not None and set(status) == keys(the.runs.RunSummaryRecord)
    assert set(native.verify(finished.store, finished.run.key)) == keys(the.runs.LineageRecord)

    summary = the.runs.summary(finished.store, finished.plan.key, label='text')

    assert all(set(cell) == keys(the.runs.UnscoredRecord) for cell in summary.unscored)
    assert all(isinstance(event.data, dict) for event in finished.run.events(kinds=['open', 'end']))


def test_an_event_kind_outside_the_closed_set_is_refused_naming_the_kinds(finished: Finished) -> None:
    """A kind that is no event kind's name is a `ValueError` at the boundary that lists every kind."""
    with pytest.raises(ValueError, match='choose one of ' + ', '.join(the.runs.EVENT_KINDS)):
        finished.run.read().events(kinds=typing.cast('list[the.runs.EventKind]', ['nothing']))
