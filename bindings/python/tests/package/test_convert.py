"""Tests for the records the native module hands Python: plain trees, sorted keys, exact ids, one shape each call.

`CATALOGUE` names every call that routes a serde record to Python, each a function of one `Context`; `dump.py`-style
tools import it to compare two builds record by record.
"""

import json
import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pytest
from conftest import inside

import thought_embeddings as the
from thought_embeddings import _native, verdict, view

MODEL: Final[str] = 'tiny-bert'
"""The demo workspace's one model."""

BIG: Final[int] = 2**64 - 1
"""The largest 64-bit unsigned id: above `i64::MAX`, so a float would lose it."""


@dataclass(frozen=True, slots=True)
class Context:
    """What the catalogue's calls read.

    Attributes:
        demo: A demo workspace; enter it with `inside` to read its catalogue and registry.
        store: Its store, holding one trained run and one planned run that has not started.
        run: The trained run's key.
        plan: The key of the plan whose run has not started.
        files: A folder holding the model's files, as `models.add` reads them.
        empty: A store with nothing in it, for `models.add`.
        trials: A view over a synthetic trial cohort.
    """

    demo: the.DemoWorkspace
    store: the.Store
    run: str
    plan: str
    files: Path
    empty: the.Store
    trials: view.View


def build_context(root: Path) -> Context:
    """Builds the workspace, the trained run, the planned run and the synthetic cohort under a folder.

    Args:
        root (Path): An empty folder.

    Returns:
        Context: What the catalogue reads.
    """
    demo = the.demo_workspace(root / 'demo')
    store = the.Store(demo.store)
    files = root / 'files'

    files.mkdir()

    with inside(demo):
        run = _native.nn._train_demo(store, demo.experiment, demo.dataset, device='flex')
        plan = the.train.plan(store, demo.experiment, demo.dataset, arms=['base'], folds=['S1'], seeds=[2])

        for file in the.models.status(store, MODEL).files:
            assert file.key is not None
            artifact = store.artifact(file.key)

            assert artifact is not None

            shutil.copyfile(artifact.path(file.path), files / file.path)

    cohort = the.Store(root / 'cohort')

    view.synthetic(cohort, 'trial_cohort', 'trials')

    return Context(
        demo=demo,
        store=store,
        run=run,
        plan=plan.key,
        files=files,
        empty=the.Store(root / 'empty'),
        trials=view.View(cohort, 'trials'),
    )


def frame_of(context: Context) -> view.Frame:
    """The cohort's trial epochs in fold 0 of a leave-one-subject-out split.

    Args:
        context (Context): The fixtures.

    Returns:
        view.Frame: The frame.
    """
    trials = context.trials
    epochs = trials.epochs('trial', trials.stream('neural'))

    return trials.frame(epochs).fold(trials.masks(epochs, 'trial'), trials.splits('loso', 'trial'), 0)


def epochs_of(context: Context) -> view.Epochs:
    """The cohort's trial epochs.

    Args:
        context (Context): The fixtures.

    Returns:
        view.Epochs: The epochs.
    """
    return context.trials.epochs('trial', context.trials.stream('neural'))


def splits_of(context: Context) -> view.Splits:
    """The cohort's leave-one-subject-out splits.

    Args:
        context (Context): The fixtures.

    Returns:
        view.Splits: The splits.
    """
    return context.trials.splits('loso', 'trial')


def events_of(context: Context) -> list[object]:
    """The data of every event of the trained run.

    Args:
        context (Context): The fixtures.

    Returns:
        list[object]: One record per event.
    """
    return [event.data for event in _native.runs.open(context.store, context.run).events()]


def recipe_of(context: Context) -> the.train.Recipe:
    """The demo experiment's recipe.

    Args:
        context (Context): The fixtures.

    Returns:
        the.train.Recipe: The recipe.
    """
    return the.train.catalog().recipe('demo')


def summary_unscored(context: Context) -> object:
    """The cells of the unstarted plan that a summary could not score.

    Args:
        context (Context): The fixtures.

    Returns:
        object: The records.
    """
    return the.runs.summary(context.store, context.plan, label='text').unscored


CATALOGUE: Final[dict[str, Callable[[Context], object]]] = {
    'models.registry': lambda context: _native.models.registry(),
    'models.entry': lambda context: _native.models.entry(MODEL),
    'models.status': lambda context: _native.models.status(context.store, MODEL),
    'models.fetch': lambda context: _native.models.fetch(context.store, MODEL),
    'models.add': lambda context: _native.models.add(context.empty, MODEL, context.files),
    'models.verify': lambda context: _native.models.verify(context.store, MODEL),
    'compute.devices': lambda context: _native.compute.devices(),
    'compute.resolve': lambda context: _native.compute.resolve('flex'),
    'compute.warm': lambda context: _native.compute.warm(
        context.store, context.demo.experiment, context.demo.dataset, device='flex'
    ),
    'train.parts': lambda context: _native.train.parts(),
    'train.parts(slot)': lambda context: _native.train.parts('loss'),
    'Recipe.diff': lambda context: recipe_of(context).diff(recipe_of(context).replace({'loss.band': 2})),
    'Recipe.to_dict': lambda context: recipe_of(context).to_dict(),
    'Recipe.parts': lambda context: recipe_of(context).parts,
    'Targets.card': lambda context: the.text.targets(context.store, context.demo.dataset, model=MODEL).card,
    'runs.ls': lambda context: _native.runs.ls(context.store),
    'runs.verify': lambda context: _native.runs.verify(context.store, context.run),
    'Run.status': lambda context: _native.runs.open(context.store, context.run).status(),
    'Event.data': events_of,
    'Summary.unscored': summary_unscored,
    'View.recordings': lambda context: context.trials.recordings,
    'Epochs.spec': lambda context: epochs_of(context).spec,
    'Epochs.reports': lambda context: epochs_of(context).reports,
    'Nan.reports': lambda context: context.trials.nan(context.trials.stream('neural')).reports,
    'Masks.reports': lambda context: context.trials.masks(epochs_of(context), 'trial').reports,
    'Splits.spec': lambda context: splits_of(context).spec,
    'Splits.folds': lambda context: splits_of(context).folds,
    'Splits.skipped': lambda context: splits_of(context).skipped,
    'Splits[0]': lambda context: splits_of(context)[0],
    'Splits.iter': lambda context: list(splits_of(context)),
    'Fitted.report': lambda context: frame_of(context).fit('zscore').report,
    'BandPower.report': lambda context: frame_of(context).band_power().report,
}
"""Every call that routes a serde record to Python, by the Python call that reaches it."""


def catalogue_record(context: Context, name: str) -> object:
    """Runs one catalogue entry inside the demo workspace.

    Args:
        context (Context): The fixtures.
        name (str): The entry's name in `CATALOGUE`.

    Returns:
        object: What the call returned.
    """
    with inside(context.demo):
        return CATALOGUE[name](context)


@pytest.fixture(scope='module')
def context(tmp_path_factory: pytest.TempPathFactory) -> Context:
    """The catalogue's fixtures, built once for the module.

    Args:
        tmp_path_factory (pytest.TempPathFactory): pytest's session-wide scratch directories.

    Returns:
        Context: The fixtures.
    """
    return build_context(tmp_path_factory.mktemp('convert'))


def walk(node: object, path: str = '') -> Iterator[tuple[str, object]]:
    """Every node of a record with its path, the node itself first.

    Args:
        node (object): A record.
        path (str): The path to it.

    Yields:
        tuple[str, object]: The path and the node.
    """
    yield path, node

    if isinstance(node, dict):
        for key, item in node.items():
            yield from walk(item, f'{path}/{key}')
    elif isinstance(node, list):
        for at, item in enumerate(node):
            yield from walk(item, f'{path}[{at}]')


def test_every_record_is_plain_python(context: Context) -> None:
    """Every node is None, bool, int, float, str, list or dict: no tuple, no NumPy scalar, no NaN."""
    plain = (type(None), bool, int, float, str, list, dict)

    for name in CATALOGUE:
        for path, node in walk(catalogue_record(context, name)):
            assert type(node) in plain, f'{name}{path} is a {type(node).__name__}'

            if isinstance(node, float):
                assert np.isfinite(node), f'{name}{path} is not finite'


def test_every_dict_has_string_keys_in_sorted_order(context: Context) -> None:
    """At every level the keys are `str` and come in ascending order, as JSON objects are stored."""
    for name in CATALOGUE:
        for path, node in walk(catalogue_record(context, name)):
            if isinstance(node, dict):
                assert all(type(key) is str for key in node), f'{name}{path} has a key that is not a str'
                assert list(node) == sorted(node), f'{name}{path} keys are out of order'


def type_tree(node: object) -> object:
    """A record with each leaf replaced by its type's name, so two records compare in shape as well as value.

    Args:
        node (object): A record.

    Returns:
        object: The same nesting, leaves as type names.
    """
    if isinstance(node, dict):
        return {key: type_tree(item) for key, item in node.items()}

    if isinstance(node, list):
        return [type_tree(item) for item in node]

    return type(node).__name__


def test_a_verdict_record_dict_equals_its_json() -> None:
    """`to_dict` and `json.loads(to_json())` agree in value and type at every node; the dict's keys are sorted."""
    rng = np.random.default_rng(4)
    texts, subjects = 12, 3
    directions = rng.normal(size=(texts, 8))
    names = [f'S{subject}' for subject in range(subjects) for _ in range(texts)]
    readings = verdict.Readings.from_names(
        subject=names,
        stimulus=np.tile(np.arange(1, texts + 1, dtype=np.uint64), subjects),
        length=np.tile(np.arange(3, 3 + texts), subjects),
    )
    embeddings = verdict.Embeddings(
        np.tile(directions, (subjects, 1)) + 0.8 * rng.normal(size=(subjects * texts, 8)), readings, name='toy'
    )
    card = verdict.score(embeddings, trained_on='undeclared', holdout='S0', floors=['length:1'], resamples=100)
    loso = verdict.loso(embeddings, trained_on='undeclared', resamples=100, seed=11)
    records = [card, card['top-1'], card['top-1'].basis, card['top-1'].ci, loso]

    for record in records:
        parsed = json.loads(record.to_json())
        made = record.to_dict()

        assert made == parsed, type(record).__name__
        assert type_tree(made) == type_tree(parsed), type(record).__name__

        # The JSON text keeps fields in declaration order; the dict sorts them, as every record of the module does.
        dicts = [node for _, node in walk(made) if isinstance(node, dict)]

        assert all(list(node) == sorted(node) for node in dicts), type(record).__name__


def test_a_large_unsigned_id_stays_an_exact_int(context: Context) -> None:
    """A 64-bit id above `i64::MAX` is an `int` with the id's digits, and echoed values keep their keys sorted."""
    # A float this large and whole is an id that went through a double and lost its low digits.
    for name in CATALOGUE:
        for path, node in walk(catalogue_record(context, name)):
            assert not (isinstance(node, float) and abs(node) >= 2**53 and node.is_integer()), f'{name}{path}'

    with inside(context.demo):
        recipe = recipe_of(context)
        mapping = cast('dict[str, Any]', recipe.to_dict())

        # A mapping with its keys in reverse order and a 64-bit value above `i64::MAX`, echoed back by `to_dict`.
        mapping['exec']['checkpoint']['secs'] = BIG
        changed = the.train.Recipe.from_dict(dict(reversed(list(mapping.items()))))
        difference = changed.diff(recipe)

    echoed = cast('dict[str, Any]', changed.to_dict())

    assert type(echoed['exec']['checkpoint']['secs']) is int
    assert echoed['exec']['checkpoint']['secs'] == BIG
    assert str(echoed['exec']['checkpoint']['secs']) == '18446744073709551615'
    assert list(echoed) == sorted(echoed)
    assert [item['left'] for item in difference if item['path'] == '/exec/checkpoint/secs'] == [BIG]
    assert all(list(item) == sorted(item) for item in difference)


def test_the_same_record_converts_the_same_twice(context: Context) -> None:
    """Two calls on one object give equal records with the same key order at every node."""
    for name in CATALOGUE:
        if name == 'compute.warm':
            continue

        first = catalogue_record(context, name)
        again = catalogue_record(context, name)

        assert type_tree(first) == type_tree(again), name
        assert [path for path, _ in walk(first)] == [path for path, _ in walk(again)], name


def test_a_run_summary_metric_arrives_as_a_dict(context: Context) -> None:
    """`runs.ls` gives `selection` and `headline`, where set, as dicts: never text, never a raw-value wrapper."""
    [summary] = _native.runs.ls(context.store, state='finished')
    seen = 0

    for field in ('selection', 'headline'):
        value = summary[field]

        if value is None:
            continue

        seen += 1

        assert isinstance(value, dict), field
        assert not any(
            key.startswith('$serde_json') for _, node in walk(value) if isinstance(node, dict) for key in node
        ), field

    assert seen, 'the trained demo run sets at least one of them'
