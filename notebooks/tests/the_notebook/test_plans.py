"""Plans: the matrix with stage marks from the runs' own records, a plan opened by key on an empty store, pins."""

import contextlib
import json
import os
import pathlib
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.needs_the

pytest.importorskip('the')

# After the skip: these import the package.
from the_notebook import plans, session

import the

KEY = 'f' * 64
"""A plan key no store holds."""


def binary() -> str | None:
    """The `the` binary: `THE_NB_TEST_BIN`, else the one on the path."""
    return os.environ.get('THE_NB_TEST_BIN') or shutil.which('the')


@pytest.fixture(scope='module')
def demo(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """A demo workspace standing as the repository's workspace."""
    root = tmp_path_factory.mktemp('plans') / 'demo'
    the.demo_workspace(root)
    (root / 'notebooks' / 'support').mkdir(parents=True)

    return root


@pytest.fixture(autouse=True)
def environment(demo: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A fresh session folder per test, on the demo's store."""
    folder = tmp_path / 'session'
    monkeypatch.setenv('THE_NB_ROOT', str(demo))
    monkeypatch.setenv('THE_NB_WORKSPACE', str(demo))
    monkeypatch.setenv('THE_NB_SESSION', str(folder))
    monkeypatch.setenv('THE_STORE', str(demo / 'res' / 'store'))
    monkeypatch.setenv('THE_NO_DOTENV', '1')

    return folder


def run_stops(folder: pathlib.Path) -> list[tuple[str, str]]:
    """The (run key, outcome) of every `run` stop mark of a session."""
    marks = [json.loads(line) for line in (folder / 'stages.jsonl').read_text().splitlines()]

    return [
        (mark['labels']['run'], mark['outcome']) for mark in marks if mark['event'] == 'stop' and mark['name'] == 'run'
    ]


def test_the_matrix_marks_each_run_computed_then_hit_from_its_own_records(
    demo: pathlib.Path, environment: pathlib.Path
) -> None:
    store = the.Store(demo / 'res' / 'store')
    with contextlib.chdir(demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1', 'S2'], seeds=[2])
    lines: list[str] = []

    first = plans.run(store, plan, devices=('flex',), out=lines.append)
    second = plans.run(store, plan, devices=('flex',), out=lines.append)

    keys = [planned.key for planned in plan]
    assert [run.state for run in first] == ['finished', 'finished']
    assert [run.key for run in second] == keys
    assert run_stops(environment) == [(keys[0], 'computed'), (keys[1], 'computed'), (keys[0], 'hit'), (keys[1], 'hit')]
    assert lines[-1] == '2 runs: 0 computed, 0 resumed, 2 hits'
    assert any(line.startswith('[') and '2/2 finished' in line for line in lines)


def test_the_closing_line_of_a_one_run_matrix_counts_in_the_singular(demo: pathlib.Path) -> None:
    store = the.Store(demo / 'res' / 'store')
    with contextlib.chdir(demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[2])
    lines: list[str] = []

    plans.run(store, plan, devices=('flex',), out=lines.append)
    plans.run(store, plan, devices=('flex',), out=lines.append)

    assert lines[-1] == '1 run: 0 computed, 0 resumed, 1 hit'
    assert session.counted(0, 'hit') == '0 hits'


def test_exec_overrides_are_printed_and_move_no_key(demo: pathlib.Path) -> None:
    store = the.Store(demo / 'res' / 'store')
    with contextlib.chdir(demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S3'], seeds=[2])
    lines: list[str] = []

    runs = plans.run(store, plan, devices=('flex',), exec=the.train.Exec(log_every=5, keep='last'), out=lines.append)

    assert runs[0].key == plan[0].key
    assert lines[0] == "exec overrides: {'exec.checkpoint.keep': 'last', 'exec.log_every': 5}"


def test_cadence_states_reach_the_tier_only_with_tier_every(demo: pathlib.Path, tmp_path: pathlib.Path) -> None:
    on_tier: dict[int, list[bool]] = {}

    # Folds no other test trains, so each run is computed here rather than found finished.
    for every, fold in ((0, 'S5'), (1, 'S6')):
        tier = tmp_path / f'tier{every}'
        tier.mkdir()
        store = the.Store(demo / 'res' / 'store', remote=str(tier))
        with contextlib.chdir(demo):
            plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=[fold], seeds=[1])
        options = the.train.Exec(tier_every=every, checkpoint_secs=0)

        (run,) = plans.run(store, plan, devices=('flex',), exec=options, out=lambda line: None)

        cadence = [str(event.data['state']) for event in run.events(kinds=['state']) if event.data['why'] == 'cadence']
        on_tier[every] = [(tier / 'objects' / key[:2] / key).is_dir() for key in cadence]

    assert on_tier[0] and not any(on_tier[0])
    assert on_tier[1] and all(on_tier[1])


@pytest.mark.skipif(
    binary() is None, reason='needs the `the` binary (THE_NB_TEST_BIN or on the path) to publish a plan'
)
def test_a_plan_opened_by_key_on_an_empty_store_with_a_folder_tier_trains_evaluates_and_projects(
    demo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    tier = tmp_path / 'tier'
    tier.mkdir()
    variables = os.environ | {'THE_STORE': str(demo / 'res' / 'store'), 'THE_NO_DOTENV': '1'}
    published = subprocess.run(
        [str(binary()), 'train', 'plan', 'demo', '--dataset', 'demo', '--arms', 'band2', '--folds', 'S1,S2']
        + ['--seeds', '1', '--remote', str(tier), '--push-inputs', '--json'],
        cwd=demo,
        env=variables,
        capture_output=True,
        text=True,
        check=True,
    )
    key = json.loads(published.stdout)['key']
    empty = the.Store(tmp_path / 'worker-store', remote=str(tier))
    lines: list[str] = []

    plan = plans.open(empty, key, out=lines.append)
    runs = plans.run(empty, plan, devices=('flex',), out=lines.append)
    projection = plans.tier_projection(empty, plan, tier)

    assert plan.key == key
    assert lines[0].startswith(f'opened plan {key[:12]}: demo on demo, 2 runs; fetched ')
    assert [run.state for run in runs] == ['finished', 'finished']
    assert all({'text', 'cross_reader'} <= set(run.report()) for run in runs)
    assert projection.run in {run.key for run in runs}
    assert projection.states > 0
    assert projection.pending == 0
    assert projection.fits


def test_a_key_no_store_holds_stops_with_the_planning_command(demo: pathlib.Path) -> None:
    with pytest.raises(session.Stop) as stopped:
        plans.open(the.Store(demo / 'res' / 'store'), KEY)

    assert '--push-inputs' in str(stopped.value)


def test_an_unpinned_entry_stops_with_its_pin_and_fetch_commands(demo: pathlib.Path, tmp_path: pathlib.Path) -> None:
    copy = tmp_path / 'unpinned'
    shutil.copytree(demo / 'experiments', copy / 'experiments')
    (copy / 'models').mkdir()
    registry = (demo / 'models' / 'registry.toml').read_text(encoding='utf-8')
    unpinned = '\n'.join(line for line in registry.splitlines() if 'sha256' not in line).replace(
        '  bytes =', '  sha256 = ""\n  bytes ='
    )
    (copy / 'models' / 'registry.toml').write_text(unpinned, encoding='utf-8')

    with pytest.raises(session.Stop) as stopped:
        plans.require_models(the.Store(demo / 'res' / 'store'), ['tiny-bert'], workspace=copy)

    message = str(stopped.value)
    assert 'the models pin tiny-bert --revision 0000000000000000000000000000000000000000 --write' in message
    assert 'the models fetch tiny-bert' in message


def test_a_pinned_but_unfetched_entry_stops_with_its_fetch_command_only(
    demo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    with pytest.raises(session.Stop) as stopped:
        plans.require_models(the.Store(tmp_path / 'empty'), ['tiny-bert'], workspace=demo)

    assert 'the models fetch tiny-bert' in str(stopped.value)
    assert 'models pin' not in str(stopped.value)


def test_a_plan_whose_protocol_this_catalogue_would_not_pick_stops_before_planning(
    demo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    store = the.Store(demo / 'res' / 'store')
    with contextlib.chdir(demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[1])
    copy = tmp_path / 'other'
    shutil.copytree(demo / 'experiments', copy / 'experiments')
    shutil.copytree(demo / 'models', copy / 'models')
    catalog = copy / 'experiments' / 'catalog.toml'
    catalog.write_text(
        catalog.read_text(encoding='utf-8').replace('protocols = ["loso"]', 'protocols = ["lofo", "loso"]')
    )

    with pytest.raises(session.Stop) as stopped:
        plans.open(store, plan.key, workspace=copy)

    assert 'The plan uses protocol loso; planning demo here would use lofo' in str(stopped.value)


def test_inputs_neither_here_nor_on_the_tier_stop_with_what_is_missing(
    demo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    store = the.Store(demo / 'res' / 'store')
    with contextlib.chdir(demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[1])
    tier = tmp_path / 'tier'
    tier.mkdir()
    worker = the.Store(tmp_path / 'worker', remote=str(tier))

    plans._open.require_inputs(store, [planned.bill for planned in plan])
    with pytest.raises(session.Stop) as stopped:
        plans._open.require_inputs(worker, [planned.bill for planned in plan])

    assert str(stopped.value).startswith(
        f'1 input(s) of the plan are neither here nor on the tier (bill {plan[0].bill[:12]}'
    )
    assert '--push-inputs' in str(stopped.value)


def test_an_unpinned_registry_on_a_worker_with_a_tier_names_the_tree_not_an_overlay(
    demo: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('THE_NB_TIER', str(tmp_path))

    with pytest.raises(session.Stop) as stopped:
        plans.require_models(the.Store(tmp_path / 'empty'), ['tiny-bert'], workspace=demo)

    assert 'use the commit or source bundle that holds them' in str(stopped.value)
    assert 'overlay' not in str(stopped.value)


class Held:
    """A run handle whose state is read from a script of states."""

    def __init__(self, key: str, states: list[str]) -> None:
        """A handle of `key` in the first of `states`."""
        self.key = key
        self._states = states

    @property
    def state(self) -> str:
        return self._states[0]


def test_runs_held_by_a_dead_claim_are_retried_until_it_lapses(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def matrix(*_args: object, **_kwargs: object) -> tuple[Held, ...]:
        calls.append(1)
        return (Held('a' * 64, ['finished']), Held('b' * 64, ['finished' if len(calls) > 1 else 'pending']))

    monkeypatch.setattr(plans, 'CLAIM_LIFETIME', 0.2)
    monkeypatch.setattr(plans, 'CLAIM_MARGIN', 0.0)
    monkeypatch.setattr(plans, 'RETRY_EVERY', 0.05)
    monkeypatch.setattr(the.train, 'matrix', matrix)
    lines: list[str] = []
    first = (Held('a' * 64, ['finished']), Held('b' * 64, ['pending']))

    runs = plans._retry_held(None, None, first, devices=('flex',), slots=1, exec=None, out=lines.append)  # type: ignore[arg-type]

    assert [run.state for run in runs] == ['finished', 'finished']
    assert len(calls) == 2
    assert lines == ['1 run(s) held by another worker; retrying until 0 s from now']


def test_a_run_a_live_worker_keeps_is_named_after_the_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plans, 'CLAIM_LIFETIME', 0.1)
    monkeypatch.setattr(plans, 'CLAIM_MARGIN', 0.0)
    monkeypatch.setattr(plans, 'RETRY_EVERY', 0.05)
    monkeypatch.setattr(the.train, 'matrix', lambda *_args, **_kwargs: (Held('c' * 64, ['running']),))
    lines: list[str] = []

    held = (Held('c' * 64, ['running']),)

    plans._retry_held(None, None, held, devices=('flex',), slots=1, exec=None, out=lines.append)  # type: ignore[arg-type]

    assert lines[-1] == f'1 run(s) still held by a live worker elsewhere: {"c" * 12}'
