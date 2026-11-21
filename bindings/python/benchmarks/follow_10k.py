"""Following a run with `async for` over its first `FOLLOW_ROW_LINES` lines: the row `journey/py-follow-10k`.

The run is a demo run that logs every update, long enough to write that many lines. Each `__anext__` that comes back
pending is one delivery by the completer, so the probe counts those (its `slots`); one handed back completed crossed
to no other thread. Its wall time is read in a second run with no profile function.
"""

import asyncio
import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from tally import Scenario, Tally, timed

import the
from the.train import Exec

NAME: Final[str] = 'journey/py-follow-10k'
"""The row's name in the output."""

FOLLOW_ROW_LINES: Final[int] = 10_000
"""The lines the row follows."""

EPOCHS: Final[int] = 1500
"""Epochs of the followed run: the demo writes about seven lines an epoch when it logs every update."""


@dataclass(frozen=True, slots=True)
class State:
    """A workspace whose catalogue the run is planned from.

    Attributes:
        root: The workspace folder.
        store: Its store.
        spec: The run to train and follow.
    """

    root: Path
    store: the.Store
    spec: the.train.RunSpec


def prepare(folder: Path) -> State:
    """Writes the demo workspace and the run's spec, outside the count.

    Args:
        folder (Path): Where to write the workspace.

    Returns:
        State: The workspace, its store and the spec.
    """
    demo = the.demo_workspace(folder)

    with contextlib.chdir(demo.root):
        recipe = the.train.catalog().recipe('demo').replace({'budget.epochs': EPOCHS})
        spec = the.train.scratch(recipe, dataset='demo', held_out='S1', seed=1)

    return State(root=demo.root, store=the.Store(demo.store), spec=spec)


async def follow(run: the.runs.Run, tally: Tally) -> int:
    """Follows the run until it has given `FOLLOW_ROW_LINES` lines or ends, counting each pending `__anext__`.

    Args:
        run (the.runs.Run): The run, training.
        tally (Tally): Where the completer's deliveries are counted, and the lines reached kept.

    Returns:
        int: The lines followed.
    """
    events = run.events(follow=True, timeout=120).__aiter__()
    lines = 0

    while lines < FOLLOW_ROW_LINES:
        upcoming = events.__anext__()

        if not asyncio.isfuture(upcoming) or not upcoming.done():
            tally.slots += 1

        try:
            await upcoming
        except StopAsyncIteration:
            break

        lines += 1

    return lines


def measure(state: State, tally: Tally) -> None:
    """Trains the run on Flex and follows it with `async for`, then stops it.

    Args:
        state (State): What `prepare` made.
        tally (Tally): Where the completer's deliveries are counted.
    """
    with contextlib.chdir(state.root):
        run = the.train.run(state.store, state.spec, device='flex', evaluate=False, exec=Exec(log_every=1), wait=False)
        tally.notes['lines'] = asyncio.run(follow(run, tally))

        if run.state == 'running':
            run.stop(timeout=120)

        run.wait()


SCENARIO: Final[Scenario] = Scenario(
    NAME,
    lambda folder, tally, profile: timed(prepare, measure, folder, tally, profile=profile),
)
"""The script as the probe runs it."""
