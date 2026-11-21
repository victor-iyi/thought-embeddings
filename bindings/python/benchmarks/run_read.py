"""The crossings of `read_a_run.py`'s reads made through one `Run.read()`: the row `run/read-all`."""

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from tally import Scenario, Tally, timed

import the

NAME: Final[str] = 'run/read-all'
"""The row's name in the output."""


@dataclass(frozen=True, slots=True)
class State:
    """A workspace with one finished run in its store.

    Attributes:
        root: The workspace folder.
        store: The store holding the run.
    """

    root: Path
    store: the.Store


def prepare(folder: Path) -> State:
    """Trains one planned run of the demo experiment on Flex, outside the count, as `read_a_run.py` does.

    Args:
        folder (Path): Where to write the workspace.

    Returns:
        State: The workspace and its store.
    """
    demo = the.demo_workspace(folder)
    store = the.Store(demo.store)

    with contextlib.chdir(demo.root):
        plan = the.train.plan(store, demo.experiment, demo.dataset, arms=['base'], folds=['S1'], seeds=[1])
        the.train.run(store, plan[0], device='flex')

    return State(root=demo.root, store=store)


def measure(state: State, tally: Tally) -> None:
    """Reads what `read_a_run.py` reads: the listing, the run's log once, its listing record, a series and the report.

    Args:
        state (State): What `prepare` made.
        tally (Tally): Where getters and loop steps are counted.
    """
    summary = the.runs.ls(state.store, state='finished')[0]
    run = the.runs.open(state.store, summary.key[:12])
    log = run.read()

    for event in tally.walk(log.events()):
        tally.get(event, 'kind')

    # State, units and name, from one listing record.
    run.status()

    log.series('loss/total')
    run.report()


SCENARIO: Final[Scenario] = Scenario(
    NAME,
    lambda folder, tally, profile: timed(prepare, measure, folder, tally, profile=profile),
)
"""The script as the probe runs it."""
