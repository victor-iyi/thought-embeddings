"""The crossings of preparing every fold of a split: epochs, masks, splits and a frame, then a fold and a fit each."""

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from tally import Scenario, Tally, timed

import the

NAME: Final[str] = 'fold-prep'
"""The script's name in the output."""


@dataclass(frozen=True, slots=True)
class State:
    """A workspace whose dataset the view reads.

    Attributes:
        root: The workspace folder.
        store: The store holding the dataset.
        dataset: The dataset's id.
    """

    root: Path
    store: the.Store
    dataset: str


def prepare(folder: Path) -> State:
    """Writes the demo workspace, outside the count.

    Args:
        folder (Path): Where to write the workspace.

    Returns:
        State: The workspace, its store and the demo dataset.
    """
    demo = the.demo_workspace(folder)

    return State(root=demo.root, store=the.Store(demo.store), dataset=demo.dataset)


def measure(state: State, tally: Tally) -> None:
    """Builds the views of the dataset, then a fold of the split and a z-score fit for each fold.

    Args:
        state (State): What `prepare` made.
        tally (Tally): Where class calls, getters and loop steps are counted.
    """
    with contextlib.chdir(state.root):
        view = tally.made(lambda: the.view.View(state.store, state.dataset))
        stream = view.stream('neural')
        epochs = view.epochs('sentence', stream)
        masks = view.masks(epochs, 'sentence')
        splits = view.splits('loso', 'sentence')
        frame = view.frame(epochs)

        for fold in tally.walk(range(tally.size(tally.get(splits, 'folds')))):
            frame.fold(masks, splits, fold).fit('zscore')


SCENARIO: Final[Scenario] = Scenario(
    NAME,
    lambda folder, tally, profile: timed(prepare, measure, folder, tally, profile=profile),
)
"""The script as the probe runs it."""
