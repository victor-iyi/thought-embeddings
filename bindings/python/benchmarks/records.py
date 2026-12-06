"""Ten thousand records converted through `plain`: the row `records/10k`.

The records are the `data` of every event of a trained demo run, read over and over: each is a JSON value that the old
path copied into a second tree before it built the Python objects. The events are read outside the count; each
getter read inside it is one slot.
"""

import contextlib
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from tally import Scenario, Tally, timed

import the

NAME: Final[str] = 'records/10k'
"""The row's name in the output."""

RECORDS: Final[int] = 10_000
"""The records the row converts."""


@dataclass(frozen=True, slots=True)
class State:
    """A trained run's events, held.

    Attributes:
        events: The events of the run, each read once outside the count.
    """

    events: list[the.runs.Event]


def prepare(folder: Path) -> State:
    """Trains one planned run of the demo experiment on Flex, then reads its events, outside the count.

    Args:
        folder (Path): Where to write the workspace.

    Returns:
        State: The run's events.
    """
    demo = the.demo_workspace(folder)
    store = the.Store(demo.store)

    with contextlib.chdir(demo.root):
        plan = the.train.plan(store, demo.experiment, demo.dataset, arms=['base'], folds=['S1'], seeds=[1])
        run = the.train.run(store, plan[0], device='flex')

    return State(events=list(run.read().events()))


def measure(state: State, tally: Tally) -> None:
    """Reads `data` of the events in turn until `RECORDS` records are converted.

    Args:
        state (State): What `prepare` made.
        tally (Tally): Where getter reads are counted.
    """
    for event in itertools.islice(itertools.cycle(state.events), RECORDS):
        tally.get(event, 'data')


SCENARIO: Final[Scenario] = Scenario(
    NAME,
    lambda folder, tally, profile: timed(prepare, measure, folder, tally, profile=profile),
)
"""The script as the probe runs it."""
