"""One pass of `Batches` over a frame with a fixed NumPy step, packing on demand and packing one step ahead.

The rows are `batches/epoch/prefetch-0` and `batches/epoch/prefetch-1`: the same pass, size 8, the same stand-in for
a model step. With `prefetch=1` a native thread packs step `n + 1` while the step for `n` runs, so what falls is the
wall time (the step's NumPy work no longer waits for the next pack), not the crossings: each step still crosses once,
into `Frame.pack` or into the pack thread's iterator.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy
import numpy.typing
from tally import Scenario, Tally, timed

import the

STEP: Final[int] = 8
"""Epochs per step."""

WEIGHT_SIDE: Final[int] = 64
"""The side of the matrix every step multiplies by: a 64-channel frame's channels."""

REPEATS: Final[int] = 12
"""How many times a step multiplies, so that it takes about as long as packing a step."""


@dataclass(frozen=True, slots=True)
class State:
    """A scratch store's frame and the matrix the stand-in step multiplies by.

    Attributes:
        frame: The trial cohort's frame.
        weights: The matrix, fixed.
    """

    frame: the.view.Frame
    weights: numpy.typing.NDArray[numpy.float32]


def prepare(folder: Path) -> State:
    """Builds the synthetic trial cohort into a scratch store and its frame, outside the count.

    Args:
        folder (Path): Where to make the store.

    Returns:
        State: The frame and the fixed matrix.
    """
    store = the.Store(folder / 'store')

    the.view.synthetic(store, 'trial_cohort', 'data')

    view = the.view.View(store, 'data')
    frame = view.frame(view.epochs('trial', 'eeg'), reference='average')
    weights = numpy.random.default_rng(0).standard_normal((WEIGHT_SIDE, WEIGHT_SIDE)).astype(numpy.float32)

    return State(frame=frame, weights=weights)


def run(state: State, prefetch: int, tally: Tally) -> float:
    """One pass: every step packed and then put through the stand-in step.

    With `prefetch` the pack thread is started by a native class call and each step is the native iterator's own
    `__next__`: neither fires a `c_call` event, so each is counted here as a slot.

    Args:
        state (State): What `prepare` made.
        prefetch (int): The steps packed ahead.
        tally (Tally): Where the class call and the iterator's steps are counted.

    Returns:
        float: What the steps summed to, so that the work cannot be skipped.
    """
    total = 0.0

    if prefetch:
        tally.slots += 1

    for batch in the.view.Batches(state.frame, state.frame.all, size=STEP, prefetch=prefetch):
        if prefetch:
            tally.slots += 1

        step = batch.samples

        for _ in range(REPEATS):
            step = numpy.tanh(step @ state.weights)

        total += float(step.sum())

    return total


def scenario(prefetch: int) -> Scenario:
    """The script for one prefetch.

    Args:
        prefetch (int): The steps packed ahead.

    Returns:
        Scenario: The script as the probe runs it.
    """

    def measure(state: State, tally: Tally) -> None:
        """Walks one pass.

        Args:
            state (State): What `prepare` made.
            tally (Tally): Where crossings are counted.
        """
        run(state, prefetch, tally)

    return Scenario(
        f'batches/epoch/prefetch-{prefetch}',
        lambda folder, tally, profile: timed(prepare, measure, folder, tally, profile=profile),
    )


SCENARIOS: Final[tuple[Scenario, Scenario]] = (scenario(0), scenario(1))
"""The two rows."""
