"""The feed: resident only inside the quarter rule, with the packed view as an upper bound of the arena."""

import contextlib
import pathlib

import numpy as np
import pytest

pytestmark = pytest.mark.needs_the

pytest.importorskip('the')

# After the skip: these import the package.
from the_notebook import feed

import the


@pytest.fixture(scope='module')
def planned(tmp_path_factory: pytest.TempPathFactory) -> tuple[the.Store, the.train.Plan]:
    """The demo's store and a plan of it."""
    demo = the.demo_workspace(tmp_path_factory.mktemp('feed') / 'demo')
    store = the.Store(demo.store)
    with contextlib.chdir(demo.root):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[1])

    return store, plan


def test_the_packed_view_is_every_epoch_row_by_the_widest_neural_stream(
    planned: tuple[the.Store, the.train.Plan],
) -> None:
    store, plan = planned

    views = feed.packed(store, plan)

    assert len(views) == 1
    view = views[0]
    artifact = store.artifact(view.epochs)
    assert artifact is not None
    table = np.load(artifact.path('epochs.npy'))
    assert view.rows == int(table[:, feed.ROWS].sum())
    assert view.bytes == (view.rows + 1) * view.channels * 4
    assert view.channels == feed.channels(store, 'demo')


def test_resident_is_chosen_only_inside_a_quarter_of_the_device_memory(
    planned: tuple[the.Store, the.train.Plan],
) -> None:
    store, plan = planned
    arena = feed.packed(store, plan)[0].bytes

    inside = feed.choose(store, plan, arena * 4)
    outside = feed.choose(store, plan, arena * 4 - 4)

    assert inside[0] == 'resident'
    assert outside[0] == 'stream'
    assert 'an upper bound of the arena' in inside[1]
    assert 'an upper bound of the arena' in outside[1]


def test_an_unknown_device_memory_streams_and_says_why(planned: tuple[the.Store, the.train.Plan]) -> None:
    store, plan = planned

    mode, reason = feed.choose(store, plan, None)

    assert mode == 'stream'
    assert 'unknown' in reason


def test_a_plan_whose_dataset_is_missing_streams(
    planned: tuple[the.Store, the.train.Plan], tmp_path: pathlib.Path
) -> None:
    _, plan = planned

    mode, reason = feed.choose(the.Store(tmp_path / 'empty'), plan, 1 << 40)

    assert mode == 'stream'
    assert 'not in this store' in reason
