"""Runs on disk: the runs a store knows, listed, opened, read, steered, exported and checked.

A listing reads pins, live folders and one small file per run; it walks no run's log. A `Run` is read afresh each
time it is asked, so a live run's state, units and events move. Its validation scorecards and its held-out report are
the package's own `verdict.Scorecard` objects, so a score read from a run prints with its basis like any other.

- `ls(store, state=, experiment=, plan=)`: each run as a `RunSummary`.
- `open(store, run)`: one `Run`, by key, prefix, name or `PLAN#index`: `state`, `units`, `recipe`, `status()`,
  `pause()`, `resume()`, `stop()`, `seal()`, `wait()` (or `await run`), `events(follow=)` (`for` or `async for`),
  `series(name)`, `series_many(names)`, `scorecards()`, `report()`, `export(path)`, and `read()`, which reads the log
  once into a `RunLog` whose `events()`, `series()` and `scorecards()` read nothing more.
- `summary(store, plan, label=)`: Verdict's held-out leave-one-subject-out summary per arm and seed, as a `Summary`
  whose `unscored` names every cell without a card and why.
- `verify(store, run)`: a run's lineage, checked, as a `LineageReport`.
- `STATES`, `EVENT_KINDS`: the closed sets, by name.

Example:
    >>> import tempfile
    >>> import the
    >>> the.runs.ls(the.Store(tempfile.mkdtemp()))
    ()
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Literal, cast

from .._native import runs as _native
from ..store import Store

type RunState = Literal[
    'pending',
    'claimed',
    'preparing',
    'running',
    'paused',
    'stopped',
    'finishing',
    'finished',
    'failed',
    'stale',
    'foreign',
]
"""The state of a run."""

type EventKind = Literal[
    'open',
    'phase',
    'scalars',
    'counter',
    'score',
    'selection',
    'state',
    'sealed',
    'control',
    'resume',
    'frozen',
    'warn',
    'note',
    'episode',
    'end',
]
"""The kind of an event of a run's log."""

type _Record = Mapping[str, object]

STATES: Final = cast('tuple[RunState, ...]', tuple(_native.STATES))
"""The states a run can be in."""

EVENT_KINDS: Final = cast('tuple[EventKind, ...]', tuple(_native.EVENT_KINDS))
"""The kinds of event a run writes."""

RunsError = _native.RunsError
"""Raised for an unknown run or plan, a request no trainer answers, and a run with no held-out report yet."""

Run = _native.Run
"""One run, read afresh each time it is asked: its state, events, series, scorecards, report and requests."""

Event = _native.Event
"""One event of a run's log: its sequence number, time, units, kind, and the line as the journal holds it."""

Events = _native.Events
"""A run's events in sequence order; with `follow`, new ones as they are written."""

Series = _native.Series
"""One training scalar over a run, as read-only arrays."""

RunLog = _native.RunLog
"""One run's log, read once by `Run.read()` and held: its events, series and scorecards with no further store read."""

open = _native.open
"""Opens one run by key, unique prefix, name or `PLAN#index`."""

Summary = _native.Summary
"""A plan's summary per arm and seed, with the cells it could not score and why."""

summary = _native.summary
"""Verdict's held-out leave-one-subject-out summary of a plan, one per arm and seed, and the cells it left out."""


def _frozen(record: Mapping[str, object] | None) -> Mapping[str, object] | None:
    """A read-only copy of a record, or None.

    Args:
        record (Mapping[str, object] | None): The record, or None.

    Returns:
        Mapping[str, object] | None: The copy, or None when there was no record.
    """
    return None if record is None else MappingProxyType(dict(record))


@dataclass(frozen=True, slots=True)
class RunSummary:
    """One run as a listing shows it. Its score fields are Verdict's whole metric, never a bare number.

    Attributes:
        key: The run's key.
        id: The run's short id.
        name: The run's name: `experiment/arm/dataset/protocol/held-out/seed`.
        state: Its state.
        scratch: Whether it is outside the catalogue, so its numbers are marked scratch.
        experiment: The experiment.
        arm: The arm.
        dataset: The dataset.
        held_out: The held-out subject.
        seed: The seed.
        unit: What one unit is, such as `update`.
        done: Units done.
        total: Units planned, when known.
        rate: Units a second, when known.
        eta_s: Seconds left, estimated, when known.
        started_unix_ms: When it started, in milliseconds since the Unix epoch.
        updated_unix_ms: When it last wrote, in milliseconds since the Unix epoch.
        host: The machine that trains or trained it.
        device: The device it trains or trained on.
        attempt: Its attempt number.
        epoch: The numerics epoch it is keyed by.
        selection: The selection metric, as Verdict wrote it, when there is one.
        headline: The held-out report's first metric, as Verdict wrote it, when there is a report.
        report: The held-out report's key, when there is one.
    """

    key: str
    id: str
    name: str
    state: RunState
    scratch: bool
    experiment: str
    arm: str
    dataset: str
    held_out: str
    seed: int
    unit: str
    done: int
    total: int | None
    rate: float | None
    eta_s: float | None
    started_unix_ms: int
    updated_unix_ms: int
    host: str
    device: str
    attempt: int
    epoch: str
    selection: Mapping[str, object] | None = field(hash=False)
    headline: Mapping[str, object] | None = field(hash=False)
    report: str | None

    @staticmethod
    def _from(record: _Record) -> RunSummary:
        """Reads one listing record, every key once."""
        return RunSummary(
            key=cast('str', record['key']),
            id=cast('str', record['id']),
            name=cast('str', record['name']),
            state=cast('RunState', record['state']),
            scratch=cast('bool', record['scratch']),
            experiment=cast('str', record['experiment']),
            arm=cast('str', record['arm']),
            dataset=cast('str', record['dataset']),
            held_out=cast('str', record['held_out']),
            seed=cast('int', record['seed']),
            unit=cast('str', record['unit']),
            done=cast('int', record['done']),
            total=cast('int | None', record['total']),
            rate=cast('float | None', record['rate']),
            eta_s=cast('float | None', record['eta_s']),
            started_unix_ms=cast('int', record['started_unix_ms']),
            updated_unix_ms=cast('int', record['updated_unix_ms']),
            host=cast('str', record['host']),
            device=cast('str', record['device']),
            attempt=cast('int', record['attempt']),
            epoch=cast('str', record['epoch']),
            selection=_frozen(cast('Mapping[str, object] | None', record['selection'])),
            headline=_frozen(cast('Mapping[str, object] | None', record['headline'])),
            report=cast('str | None', record['report']),
        )


@dataclass(frozen=True, slots=True)
class LineageReport:
    """What checking a run's lineage found; nothing was moved.

    Attributes:
        run: The run's key.
        epoch: The numerics epoch it is keyed by.
        links: The segments of its chain.
        attempts: The attempts its segments name.
        scores: The score events read.
        record: The record's key, when the run is finished.
        breaks: Every break of the chain, one line each.
        losers: The ordinals of local copies that lost to the tier's: not forks.
        clean: Whether nothing is broken.
    """

    run: str
    epoch: str
    links: int
    attempts: tuple[int, ...]
    scores: int
    record: str | None
    breaks: tuple[str, ...]
    losers: tuple[int, ...]
    clean: bool


def ls(
    store: Store,
    *,
    state: RunState | None = None,
    experiment: str | None = None,
    plan: str | None = None,
) -> tuple[RunSummary, ...]:
    """Lists the runs this store knows, newest first; a plan's in plan order.

    Args:
        store (Store): The store.
        state (RunState | None): Only runs in this state.
        experiment (str | None): Only runs of this experiment.
        plan (str | None): Only this plan's runs: its pin's name (with or without `plan.`), its key, or a prefix.

    Returns:
        tuple[RunSummary, ...]: One summary per run.

    Raises:
        ValueError: The state is not a state.
        RunsError: The plan is unknown or ambiguous.

    Example:
        >>> import tempfile
        >>> import the
        >>> the.runs.ls(the.Store(tempfile.mkdtemp()), state='running')
        ()
    """
    records = _native.ls(store, state=state, experiment=experiment, plan=plan)

    return tuple(RunSummary._from(record) for record in records)


def verify(store: Store, run: str) -> LineageReport:
    """Checks a run's lineage and its held-out guard; moves nothing.

    Args:
        store (Store): The store.
        run (str): The run, as `open` takes it.

    Returns:
        LineageReport: What the check found.

    Raises:
        RunsError: The run is unknown, or nothing says under which numerics epoch it was keyed.

    Example:
        >>> import tempfile
        >>> import the
        >>> try:
        ...     the.runs.verify(the.Store(tempfile.mkdtemp()), 'nothing-here')
        ... except the.runs.RunsError as error:
        ...     print('nothing-here' in str(error))
        True
    """
    record = _native.verify(store, run)

    return LineageReport(
        run=cast('str', record['run']),
        epoch=cast('str', record['epoch']),
        links=cast('int', record['links']),
        attempts=tuple(cast('list[int]', record['attempts'])),
        scores=cast('int', record['scores']),
        record=cast('str | None', record['record']),
        breaks=tuple(cast('list[str]', record['breaks'])),
        losers=tuple(cast('list[int]', record['losers'])),
        clean=cast('bool', record['clean']),
    )


__all__ = [
    'EVENT_KINDS',
    'STATES',
    'Event',
    'EventKind',
    'Events',
    'LineageReport',
    'Run',
    'RunLog',
    'RunState',
    'RunSummary',
    'RunsError',
    'Series',
    'Summary',
    'ls',
    'open',
    'summary',
    'verify',
]
