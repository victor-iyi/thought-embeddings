"""Plans by key, the matrix with progress and stage marks, the tier budget, and the registry's pins."""

import contextlib
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import the

from .. import resources
from ..resources import Outcome
from ..session import counted
from ._common import Printer, workspace_of
from ._open import SHOWN, missing_models, open, require_models, text_models
from ._tier import TierProjection, tier_projection

__all__ = [
    'CLAIM_LIFETIME',
    'CLAIM_MARGIN',
    'ENDED',
    'PROGRESS_EVERY',
    'RETRY_EVERY',
    'SHOWN',
    'STARTED',
    'Printer',
    'TierProjection',
    'missing_models',
    'open',
    'outcome',
    'require_models',
    'run',
    'text_models',
    'tier_projection',
]

PROGRESS_EVERY: Final[float] = 10.0
"""Seconds between two progress lines of a running matrix."""

STARTED: Final[frozenset[str]] = frozenset({'claimed', 'preparing', 'running', 'paused', 'finishing'})
"""Run states that mean a worker holds the run."""

ENDED: Final[frozenset[str]] = frozenset({'finished', 'failed', 'stopped', 'stale', 'foreign'})
"""Run states no worker will move on its own."""

# The system's claim lifetime (the-runs `claims::LIFETIME`); a claim whose holder died lapses after it.
CLAIM_LIFETIME: Final[float] = 120.0
"""Seconds a claim on the tier lives without renewal."""

CLAIM_MARGIN: Final[float] = 30.0
"""Seconds waited past a claim's lifetime before the last retry, for clocks and a slow tier."""

RETRY_EVERY: Final[float] = 30.0
"""Seconds between two retries of runs another worker held."""


def outcome(run: the.runs.Run, since: float) -> tuple[Outcome, float, float] | None:
    """How a run's work since a time was done, and when, from the run's own records; None when nothing happened.

    Note:
        A finished run with no open since then is a hit; an open of a later attempt, or a resume, is resumed work.
    """
    opens: list[tuple[float, int]] = []
    resumed = False
    ends: list[float] = []

    for event in run.events(kinds=['open', 'resume', 'end']):
        if event.t < since:
            continue

        if event.kind == 'open':
            opens.append((event.t, event.attempt))
        elif event.kind == 'resume':
            resumed = True
        else:
            ends.append(event.t)

    now = time.time()
    if not opens:
        return ('hit', now, now) if run.state == 'finished' else None

    start, attempt = opens[0]
    label: Outcome = 'resumed' if resumed or attempt > 1 else 'computed'

    return label, start, max(ends, default=now)


def _progress(store: the.Store, plan: the.train.Plan, started: float) -> str:
    """One line on a plan's runs: how many finished, failed, running, and the running ones' units."""
    listed = the.runs.ls(store, plan=plan.key)
    states = [summary.state for summary in listed]
    live = [
        f'{summary.name} {summary.done}/{summary.total if summary.total is not None else "?"} {summary.unit}s'
        for summary in listed
        if summary.state in STARTED
    ]

    return (
        f'[{time.time() - started:7.1f} s] {states.count("finished")}/{len(listed)} finished, '
        f'{states.count("failed")} failed, {len(live)} running' + (f': {"; ".join(live)}' if live else '')
    )


def _follow(store: the.Store, plan: the.train.Plan, started: float, done: threading.Event, out: Printer) -> None:
    """Prints a progress line every few seconds until the matrix ends."""
    while not done.wait(PROGRESS_EVERY):
        try:
            out(_progress(store, plan, started))
        except the.runs.RunsError as error:
            out(f'progress unreadable: {error}')


def run(  # noqa: PLR0913 - the matrix's options, all keyword-only
    store: the.Store,
    plan: the.train.Plan,
    *,
    devices: Sequence[the.compute.DeviceName] = ('auto',),
    exec: the.train.Exec | None = None,
    slots: int = 1,
    workspace: Path | None = None,
    out: Printer = print,
) -> tuple[the.runs.Run, ...]:
    """Trains and evaluates a plan in the foreground, through the tier when the store has one, with progress lines.

    Note:
        The matrix call holds the cell, so the runtime stays busy and an interrupt stops every worker cleanly. Each
        run gets a stage mark whose times and outcome (computed, resumed, hit) come from its own records. With a tier,
        runs another worker held are retried until a dead worker's claim lapses. A lost VM loses a run's work since its
        last state on the tier: at the default `exec.tier_every` (0) no cadence state goes there, with N every N-th
        does (`exec.checkpoint_secs` sets the cadence). Sharing one Drive tier between several workers is unverified.
    """
    remote = store.status().remote is not None
    labels = {'experiment': plan.experiment, 'dataset': plan.dataset, 'plan': plan.key}
    if exec is not None:
        out(f'exec overrides: {exec.changes()}')

    started = time.time()
    done = threading.Event()
    follower = threading.Thread(target=_follow, args=(store, plan, started, done, out), daemon=True)
    runs: tuple[the.runs.Run, ...] = ()

    with resources.stage('matrix', **labels) as matrix:
        follower.start()
        try:
            with contextlib.chdir(workspace_of(workspace)):
                runs = the.train.matrix(store, plan, devices=devices, slots=slots, remote=remote, exec=exec)
                if remote:
                    runs = _retry_held(store, plan, runs, devices=devices, slots=slots, exec=exec, out=out)
        finally:
            done.set()
            follower.join()
            outcomes = [found for handle in runs or _handles(store, plan) if (found := _mark(handle, started, labels))]
            matrix.outcome = 'hit' if outcomes and all(found == 'hit' for found in outcomes) else 'computed'
            out(_progress(store, plan, started))

    counts = {label: outcomes.count(label) for label in ('computed', 'resumed', 'hit')}
    hits = counted(counts['hit'], 'hit')
    out(f'{counted(len(runs), "run")}: {counts["computed"]} computed, {counts["resumed"]} resumed, {hits}')

    return runs


def _retry_held(  # noqa: PLR0913 - the matrix's options, passed on
    store: the.Store,
    plan: the.train.Plan,
    runs: tuple[the.runs.Run, ...],
    *,
    devices: Sequence[the.compute.DeviceName],
    slots: int,
    exec: the.train.Exec | None,
    out: Printer,
) -> tuple[the.runs.Run, ...]:
    """Retries the runs another worker held, until their claims lapse; a dead worker's claim lapses after its life.

    Note:
        A worker skips a run claimed on the tier, so a run whose claimant died (a restarted kernel, a lost VM) would
        stay undone until its claim lapsed. This waits at most the claim's lifetime plus a margin, then returns
        whatever is still held by a live worker elsewhere.
    """
    held = [run.key for run in runs if run.state not in ENDED]
    if not held:
        return runs

    deadline = time.time() + CLAIM_LIFETIME + CLAIM_MARGIN
    out(f'{len(held)} run(s) held by another worker; retrying until {CLAIM_LIFETIME + CLAIM_MARGIN:.0f} s from now')
    while held and time.time() < deadline:
        time.sleep(min(RETRY_EVERY, max(deadline - time.time(), 0.0)))
        runs = the.train.matrix(store, plan, devices=devices, slots=slots, remote=True, exec=exec)
        held = [run.key for run in runs if run.state not in ENDED]

    if held:
        out(f'{len(held)} run(s) still held by a live worker elsewhere: {", ".join(key[:12] for key in held)}')

    return runs


def _handles(store: the.Store, plan: the.train.Plan) -> list[the.runs.Run]:
    """The plan's runs this store knows, after an interrupted matrix returned none."""
    handles: list[the.runs.Run] = []
    for planned in plan.runs:
        with contextlib.suppress(the.runs.RunsError):
            handles.append(the.runs.open(store, planned.key))

    return handles


def _mark(run: the.runs.Run, since: float, labels: dict[str, str]) -> Outcome | None:
    """Records one run's stage from its own records; None for a run that did nothing since then."""
    try:
        found = outcome(run, since)
    except the.runs.RunsError:
        return None

    if found is None:
        return None

    label, start, stop_time = found
    resources.record('run', start, stop_time, label, **labels, run=run.key, run_name=run.name)

    return label
