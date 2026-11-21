"""The crossings of preparing every fold of a split in one call: `View.prepare(.., folds='all', transform='zscore')`.

It does the work `fold_prep.py` does, a fold and a z-score fit for each fold of the split over the epochs, masks and
frame, and asserts that the result is the very one the single calls make (every key, frame id and fit key).
"""

import contextlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from tally import Scenario, Tally, profiled

import the

NAME: Final[str] = 'fold-prep/one-call'
"""The script's name in the output."""


@dataclass(slots=True)
class State:
    """A workspace whose dataset the view reads, and what the counted part made.

    Attributes:
        root: The workspace folder.
        store: The store holding the dataset.
        dataset: The dataset's id.
        stream: The name of the dataset's neural stream, read outside the count.
        prepared: What the counted part made.
    """

    root: Path
    store: the.Store
    dataset: str
    stream: str
    prepared: the.view.Prepared | None = field(default=None)


def prepare(folder: Path) -> State:
    """Writes the demo workspace and finds the stream's name, outside the count.

    Args:
        folder (Path): Where to write the workspace.

    Returns:
        State: The workspace, its store, the demo dataset and its stream.
    """
    demo = the.demo_workspace(folder)
    store = the.Store(demo.store)

    with contextlib.chdir(demo.root):
        stream = the.view.View(store, demo.dataset).stream('neural')

    return State(root=demo.root, store=store, dataset=demo.dataset, stream=stream)


def measure(state: State, tally: Tally) -> None:
    """Opens the view and prepares every fold of the split in one call.

    Args:
        state (State): What `prepare` made.
        tally (Tally): Where the class call is counted.
    """
    with contextlib.chdir(state.root):
        view = tally.made(lambda: the.view.View(state.store, state.dataset))

        state.prepared = view.prepare('sentence', state.stream, unit='sentence', folds='all', transform='zscore')


def verify(state: State) -> None:
    """Asserts that the prepared views are what the single calls of `fold_prep.py` make.

    Args:
        state (State): What `measure` made.
    """
    prepared = state.prepared

    assert prepared is not None

    with contextlib.chdir(state.root):
        view = the.view.View(state.store, state.dataset)
        epochs = view.epochs('sentence', state.stream)
        masks = view.masks(epochs, 'sentence')
        splits = view.splits('loso', 'sentence')
        frame = view.frame(epochs)
        folded = [frame.fold(masks, splits, fold) for fold in range(len(splits.folds))]
        fits = [each.fit('zscore') for each in folded]

    assert (prepared.epochs.key, prepared.masks.key, prepared.splits.key) == (epochs.key, masks.key, splits.key)
    assert prepared.frame.id == frame.id
    assert [entry.frame.id for entry in prepared.folds] == [each.id for each in folded]
    assert [entry.fitted.key for entry in prepared.folds if entry.fitted] == [fit.key for fit in fits]


def execute(folder: Path, tally: Tally, profile: bool) -> float:  # noqa: FBT001
    """Sets the script up, times its counted part and checks what it made against the single calls.

    Args:
        folder (Path): Where the workspace goes.
        tally (Tally): Where the crossings are counted.
        profile (bool): Whether the counted part runs under the profile function.

    Returns:
        float: The wall time of the counted part, in seconds.
    """
    state = prepare(folder)
    started = time.perf_counter()

    if profile:
        profiled(tally, lambda: measure(state, tally))
    else:
        measure(state, tally)

    seconds = time.perf_counter() - started

    verify(state)

    return seconds


SCENARIO: Final[Scenario] = Scenario(NAME, execute)
"""The script as the probe runs it."""
