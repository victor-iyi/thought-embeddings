"""Tests for `the.train`: recipes, the catalogue, plans keyed as `the train plan` keys them, and training.

Training leaves the interpreter free, and Ctrl-C during it is a stop that keeps a state.
"""

import json
import os
import subprocess
import sys
import tomllib
import typing
from pathlib import Path
from typing import Final

import pytest
from conftest import inside, literal, ticking

import the
import thought_embeddings

BINARY: Final[Path] = Path(__file__).resolve().parents[3] / 'target' / 'debug' / 'the'
"""The `the` binary a development build leaves; `scripts/check.sh` builds it before the Python tests."""


def keys(record: type) -> frozenset[str]:
    """Every key a `TypedDict` declares, required or not.

    Args:
        record (type): The `TypedDict`.

    Returns:
        frozenset[str]: Its keys.
    """
    return frozenset(getattr(record, '__required_keys__') | getattr(record, '__optional_keys__'))


def loss(recipe: the.train.Recipe) -> dict[str, the.store.Json]:
    """A recipe's `loss` table.

    Args:
        recipe (the.train.Recipe): The recipe.

    Returns:
        dict[str, the.store.Json]: The table, defaults filled.
    """
    return typing.cast('dict[str, the.store.Json]', recipe.to_dict()['loss'])


def test_each_closed_set_alias_equals_the_native_list() -> None:
    """`Slot`, `FeedMode` and `Keep` name exactly what the native module lists."""
    assert set(literal(the.train.Slot)) == set(the.train.SLOTS) == set(thought_embeddings._native.train.SLOTS)
    assert literal(the.train.FeedMode) == the.train.FEED_MODES
    assert literal(the.train.Keep) == the.train.KEEPS


def test_the_parts_cover_every_slot_and_refuse_an_unknown_one() -> None:
    """Every slot has at least one part, each part's fields carry defaults, and an unknown slot lists the choices."""
    every = the.train.parts()

    assert {part.slot for part in every} == set(the.train.SLOTS)
    assert all(isinstance(part, the.train.Part) for part in every)
    assert [part.kind for part in the.train.parts('loss')] == ['dsiglip', 'info_nce']
    assert all(field.default for part in every for field in part.fields)

    with pytest.raises(ValueError, match='choose one of'):
        the.train.parts(typing.cast('the.train.Slot', 'nothing'))


def test_a_recipe_reads_back_from_its_toml_and_its_dict(shared_demo: the.DemoWorkspace) -> None:
    """`to_toml` and `to_dict` read back to the same recipe; `replace` changes one path and `diff` names it."""
    with inside(shared_demo):
        recipe = the.train.catalog().recipe('demo')
        loaded = the.train.Recipe.load(Path('experiments') / 'recipes' / 'demo.toml')

    assert recipe == loaded
    assert the.train.Recipe.parse(recipe.to_toml()) == recipe
    assert tomllib.loads(recipe.to_toml())['loss'] == recipe.to_dict()['loss'], 'any TOML reader reads it'
    assert the.train.Recipe.from_dict(recipe.to_dict()) == recipe

    banded = recipe.replace({'loss.band': 2})

    assert loss(banded)['band'] == 2
    assert [difference['path'] for difference in banded.diff(recipe)] == ['/loss/band']
    assert recipe.diff(recipe) == []
    assert recipe.text_model == shared_demo.model
    assert repr(recipe).startswith("Recipe(model='encoder', text='tiny-bert'")


def test_a_recipe_that_does_not_read_is_a_train_error() -> None:
    """A bad schema, an unknown field and an unknown path are `TrainError`s that say what is wrong."""
    with pytest.raises(the.train.TrainError, match='schema'):
        the.train.Recipe.parse('schema = 9')

    with pytest.raises(the.train.TrainError):
        the.train.Recipe.from_dict({'nothing': 1})


def test_the_catalogue_is_the_working_directorys(shared_demo: the.DemoWorkspace) -> None:
    """Inside the demo the catalogue lists its two experiments and an arm's recipe carries the arm's change."""
    with inside(shared_demo):
        catalog = the.train.catalog()

        assert catalog.experiments == ['demo', 'demo-trials']
        assert catalog.datasets('demo') == ['demo']
        assert loss(catalog.recipe('demo', 'band2'))['band'] == 2

        with pytest.raises(the.train.TrainError, match='nothing'):
            catalog.recipe('nothing')


def test_the_same_plan_has_the_same_keys_from_python_as_from_the_command_line(
    shared_demo: the.DemoWorkspace,
) -> None:
    """`train.plan` gives the keys `the train plan --json` prints in the same workspace: one parser, one key."""
    if not BINARY.is_file():
        pytest.skip(f'the `the` binary is not built at {BINARY}; `cargo build -p the-cli` builds it')

    store = the.Store(shared_demo.store)

    with inside(shared_demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])

    environment = {name: value for name, value in os.environ.items() if not name.startswith('THE_')}
    environment['THE_NO_DOTENV'] = '1'
    printed = subprocess.run(
        [str(BINARY), '--json', 'train', 'plan', 'demo', '--dataset', 'demo', '--arms', 'base', '--seeds', '1'],
        cwd=shared_demo.root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert printed.returncode == 0, printed.stderr

    document = json.loads(printed.stdout)

    assert document['key'] == plan.key
    assert [run['key'] for run in document['runs']] == [run.key for run in plan]
    assert [run['name'] for run in document['runs']] == [run.name for run in plan]


def test_a_plan_lists_its_runs_with_their_specs(shared_demo: the.DemoWorkspace) -> None:
    """A plan is sized, indexable and iterable; each planned run's spec names its fold, seed and validators."""
    store = the.Store(shared_demo.store)

    with inside(shared_demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])
        again = the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])

    assert again.key == plan.key, 'planning again is a store hit with the same key'
    assert (plan.experiment, plan.dataset, plan.protocol) == ('demo', 'demo', 'loso')
    assert len(plan) == len(plan.runs) == len(list(plan)) > 1
    assert plan[-1].key == plan.runs[-1].key

    with pytest.raises(IndexError):
        plan[len(plan)]

    spec = plan[0].spec

    assert not spec.scratch
    assert spec.held_out == plan[0].held_out
    assert spec.validation, 'a catalogue run names its validators'
    assert spec.name == plan[0].name
    assert repr(plan).startswith("Plan(experiment='demo'")


def test_options_are_keyword_only(shared_demo: the.DemoWorkspace) -> None:
    """The selection and the run's options cannot be passed by position."""
    store = the.Store(shared_demo.store)

    with inside(shared_demo), pytest.raises(TypeError):
        the.train.plan(store, 'demo', 'demo', ['base'])  # type: ignore[misc]

    with pytest.raises(TypeError):
        the.train.scratch(the.train.catalog, 'demo', 'R01')  # type: ignore[misc]


def test_exec_writes_the_paths_a_run_takes() -> None:
    """`Exec` is keyword-only and writes each field set as its `exec.*` path, nothing for a field left None."""
    assert the.train.Exec().changes() == {}
    assert the.train.Exec(feed='stream', checkpoint_secs=5, keep='last').changes() == {
        'exec.feed': 'stream',
        'exec.checkpoint.secs': 5,
        'exec.checkpoint.keep': 'last',
    }

    with pytest.raises(TypeError):
        the.train.Exec('flex')  # type: ignore[misc]


def test_exec_slots_and_masks_take_auto_and_a_recipe_reads_both_back(shared_demo: the.DemoWorkspace) -> None:
    """`slots` takes a count or `auto` and `masks` takes `auto`, `host` or `device`; a recipe keeps each as written."""
    with inside(shared_demo):
        recipe = the.train.catalog().recipe('demo')

    def written(recipe: the.train.Recipe) -> tuple[the.store.Json, the.store.Json]:
        table = typing.cast('dict[str, the.store.Json]', recipe.to_dict()['exec'])

        return table['slots'], table['masks']

    assert written(recipe) == ('auto', 'auto'), 'the defaults'

    cases: list[tuple[the.train.Slots, the.train.Masks]] = [('auto', 'host'), (3, 'device'), (1, 'auto')]

    for slots, masks in cases:
        changes = the.train.Exec(slots=slots, masks=masks).changes()

        assert changes == {'exec.slots': slots, 'exec.masks': masks}
        assert written(recipe.replace({'exec.slots': slots, 'exec.masks': masks})) == (slots, masks)


def test_exec_writes_a_typed_device_as_a_recipe_spells_it() -> None:
    """A device given as a backend, a `(backend, index)` pair or a `Device` is written as the recipe spells it."""
    assert the.train.Exec(device='flex').changes() == {'exec.device': 'flex'}
    assert the.train.Exec(device=('cuda', 1)).changes() == {'exec.device': 'cuda:1'}
    assert the.train.Exec(device=the.compute.resolve('flex')).changes() == {'exec.device': 'flex:0'}


def test_parts_and_recipe_records_have_exactly_their_typed_keys(shared_demo: the.DemoWorkspace) -> None:
    """Each record the train binding returns carries exactly the keys its `TypedDict` declares."""
    with inside(shared_demo):
        recipe = the.train.catalog().recipe('demo')

    part = thought_embeddings._native.train.parts('loss')[0]
    banded = recipe.replace({'loss.band': 2})

    assert set(part) == keys(the.train.PartRecord)
    assert all(set(field) == keys(the.train.FieldRecord) for field in part['fields'])
    assert all(set(ref) == keys(the.train.PartRefRecord) for ref in recipe.parts)
    assert all(set(difference) == keys(the.train.RecipeDiffRecord) for difference in banded.diff(recipe))
    assert set(the.train.Exec(device='flex', feed='stream', checkpoint_secs=5, keep='last').changes()) <= keys(
        the.train.ExecChanges
    )


def test_a_slot_outside_the_closed_set_is_refused_naming_the_slots() -> None:
    """A slot that is no slot's name is a `ValueError` at the boundary that lists every slot."""
    with pytest.raises(ValueError, match='choose one of ' + ', '.join(the.train.SLOTS)):
        the.train.parts(typing.cast('the.train.Slot', 'nothing'))


def test_a_scratch_specs_protocol_is_the_catalogues_only_one_or_one_it_lists(shared_demo: the.DemoWorkspace) -> None:
    """The demo's one protocol is used when none is named; another is refused with the hint; a non-name lists them."""
    recipe = the.train.Recipe.load(Path(shared_demo.root) / 'experiments' / 'recipes' / 'demo.toml')

    with inside(shared_demo):
        assert the.train.scratch(recipe, dataset='demo', held_out='S1').protocol == 'loso'
        assert the.train.scratch(recipe, dataset='demo', held_out='S1', protocol='loso').protocol == 'loso'

        with pytest.raises(the.train.TrainError, match=r'enrollment.*protocol= names it'):
            the.train.scratch(recipe, dataset='demo', held_out='S1', protocol='enrollment')

        with pytest.raises(
            ValueError, match='choose one of loso, loso_stimulus, transfer_task, enrollment, hold_out_groups'
        ):
            the.train.scratch(recipe, dataset='demo', held_out='S1', protocol=typing.cast('the.view.Protocol', 'x'))


def test_a_scratch_spec_splits_its_fold_when_it_runs(demo: the.DemoWorkspace) -> None:
    """A scratch spec waits for a store to split its fold; trained, its run is marked scratch and finishes."""
    store = the.Store(demo.store)

    with inside(demo):
        held_out = the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])[0].held_out
        recipe = the.train.catalog().recipe('demo')
        spec = the.train.scratch(recipe, dataset='demo', held_out=held_out, seed=7)

        assert spec.scratch
        assert spec.validation is None
        assert spec.name == f'scratch/base/demo/loso/{held_out}/7'

        run = the.train.run(store, spec, device='flex', evaluate=False)

    assert run.state == 'finished'
    assert the.runs.open(store, run.key).name == spec.name
    assert [summary.scratch for summary in the.runs.ls(store) if summary.key == run.key] == [True]


def test_a_python_thread_keeps_counting_while_a_run_trains(demo: the.DemoWorkspace) -> None:
    """Training releases the interpreter: a Python thread counts throughout, and the run still finishes."""
    store = the.Store(demo.store)

    with inside(demo):
        planned = the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])[0]

        with ticking() as ticks:
            before = ticks()
            run = the.train.run(store, planned, device='flex', evaluate=False)
            during = ticks() - before

    assert run.state == 'finished'
    assert during > 1000, f'the thread counted only {during} times while the run trained'


def test_a_run_started_without_waiting_returns_at_once_and_waits_on_request(demo: the.DemoWorkspace) -> None:
    """`wait=False` hands back the run as soon as its key is known; `wait` then sees it finish, evaluated."""
    store = the.Store(demo.store)

    with inside(demo):
        planned = the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])[0]
        run = the.train.run(store, planned, device='flex', wait=False)

        assert run.key == planned.key
        assert run.wait() == 'finished'
        assert the.train.run(store, planned, device='flex').state == 'finished', 'a second run is a hit'

    assert run.report(), 'the finished run was evaluated'


def test_a_matrix_trains_each_planned_run_once(demo: the.DemoWorkspace) -> None:
    """One worker per device walks the plan; every run ends finished and evaluated, and a second matrix is all hits."""
    store = the.Store(demo.store)

    with inside(demo):
        whole = the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=[whole[0].held_out], seeds=[1])
        runs = the.train.matrix(store, plan, devices=['flex', 'flex'], exec=the.train.Exec(checkpoint_secs=600))

        assert [run.key for run in runs] == [run.key for run in plan]
        assert [run.state for run in runs] == ['finished']
        assert all(run.report() for run in runs)

        again = the.train.matrix(store, plan, devices=['flex'])

    assert [run.state for run in again] == ['finished']


def test_a_spec_of_another_kind_is_refused(shared_demo: the.DemoWorkspace) -> None:
    """`run` takes a planned run or a spec, nothing else."""
    with pytest.raises(TypeError, match='RunSpec or a PlannedRun'):
        the.train.run(the.Store(shared_demo.store), 'demo')  # type: ignore[arg-type]


# Run in a fresh process: a watcher thread presses Ctrl-C once the run has done a few updates.
CTRL_C_DURING_A_RUN = """
import _thread, contextlib, json, threading, time
import the

demo = the.demo_workspace({root})
store = the.Store(demo.store)

with contextlib.chdir(demo.root):
    held_out = the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])[0].held_out
    recipe = the.train.catalog().recipe('demo').replace({{'budget.epochs': 2000}})
    spec = the.train.scratch(recipe, dataset='demo', held_out=held_out, seed=1)

    def press():
        while not [row for row in the.runs.ls(store) if row.state == 'running' and row.done >= 3]:
            time.sleep(0.01)
        _thread.interrupt_main()

    threading.Thread(target=press, daemon=True).start()

    try:
        the.train.run(store, spec, device='flex', evaluate=False)
        outcome = 'returned'
    except KeyboardInterrupt:
        outcome = 'interrupted'

    first = the.runs.ls(store)[0]
    kept = [event.data for event in the.runs.open(store, first.key).events(kinds=['state'])]
    again = the.train.run(store, spec, device='flex', evaluate=False, wait=False)
    resumed = next(iter(again.events(kinds=['resume'], follow=True, timeout=120)), None)
    again.stop(timeout=120)
    ended = again.wait()

print(json.dumps({{
    'outcome': outcome,
    'state': first.state,
    'done': first.done,
    'kept': len(kept),
    'same': again.key == first.key,
    'resumed': None if resumed is None else resumed.attempt,
    'ended': ended,
}}))
"""
"""A script that interrupts a long scratch run, then runs it again and reports both, as one JSON line."""


def test_ctrl_c_during_a_run_keeps_a_state_and_a_rerun_continues(tmp_path: Path) -> None:
    """Ctrl-C stops the run after it publishes a state, then raises; the same call again resumes from that state."""
    script = CTRL_C_DURING_A_RUN.format(root=repr(str(tmp_path / 'demo')))

    done = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=False, timeout=600)

    assert done.returncode == 0, done.stderr

    found = json.loads(done.stdout.strip().splitlines()[-1])

    assert found['outcome'] == 'interrupted'
    assert found['state'] == 'stopped'
    assert found['done'] >= 3
    assert found['kept'] >= 1, 'a state was published before the interrupt was raised'
    assert found['same']
    assert found['resumed'] == 2, 'the second call is attempt 2, restored from the kept state'
    assert found['ended'] == 'stopped'
