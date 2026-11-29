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
from typing import Final, Literal, TypedDict

from .._native import runs as _native
from ..store import Json, Store

EventKind = _native.EventKind
ExportFormat = _native.ExportFormat
RunState = _native.RunState

STATES: Final = tuple(_native.STATES)
"""The states a run can be in."""

EVENT_KINDS: Final = tuple(_native.EVENT_KINDS)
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


# A Verdict metric is written by the verdict layer with its basis, chance and fit; a listing passes it on whole.
type Metric = dict[str, Json]
"""One whole Verdict metric as a listing carries it: its value with its basis, never a bare number.

Example:
    >>> from thought_embeddings.runs import Metric
    >>> metric: Metric = {'name': 'top1', 'value': 0.5}
    >>> sorted(metric)
    ['name', 'value']
"""

type MissingKind = Literal['no_report', 'report_absent', 'no_card']
"""Why a cell of a plan's summary has no card: no report yet, a report the store lacks, or no card of the label.

Example:
    >>> from typing import get_args
    >>> from thought_embeddings.runs import MissingKind
    >>> get_args(MissingKind.__value__)
    ('no_report', 'report_absent', 'no_card')
"""


class RunSummaryRecord(TypedDict):
    """One run as the native `ls` and `Run.status` return it, every key of it: what `RunSummary` is read from.

    Attributes:
        key (str): The run's key, as hex.
        id (str): Its short id: the first 16 hex digits of the key.
        name (str): Its name, `experiment/arm/dataset/protocol/held-out/seed`; the id when nothing names it.
        state (RunState): Its state.
        scratch (bool): Whether its recipe is outside the catalogue.
        experiment (str): The experiment.
        arm (str): The arm.
        dataset (str): The dataset it is measured on.
        held_out (str): The held-out subjects, joined by `,`.
        seed (int): The seed.
        unit (str): What one unit is, such as `update`.
        done (int): Units done.
        total (int | None): Units planned, when known.
        rate (float | None): Units a second, while live.
        eta_s (float | None): Seconds left, estimated, while live.
        started_unix_ms (int): When the newest attempt started, in Unix milliseconds; 0 when unknown.
        updated_unix_ms (int): When it last wrote, in Unix milliseconds.
        host (str): The machine it ran on.
        device (str): The device it trained on.
        attempt (int): The newest attempt's number; 0 before a first start.
        epoch (str): The numerics epoch it is keyed by; empty when nothing says.
        selection (Metric | None): The latest selection metric, whole.
        headline (Metric | None): The held-out report's first metric, whole.
        report (str | None): The held-out report's key.

    Example:
        >>> import tempfile
        >>> from thought_embeddings import Store, _native
        >>> records: list[RunSummaryRecord] = _native.runs.ls(Store(tempfile.mkdtemp()))
        >>> records
        []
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
    selection: Metric | None
    headline: Metric | None
    report: str | None


class LineageRecord(TypedDict):
    """A run's lineage as the native `verify` returns it, every key of it: what `LineageReport` is read from.

    Attributes:
        run (str): The run's key.
        epoch (str): The numerics epoch it is keyed by.
        links (int): The segments of its chain.
        attempts (list[int]): The attempts its segments name, in order.
        scores (int): The score events read.
        record (str | None): The record's key, when the run is finished.
        breaks (list[str]): Every break of the chain, one line each.
        losers (list[int]): The ordinals of local copies that lost to the tier's.
        clean (bool): Whether nothing is broken.

    Example:
        >>> record: LineageRecord = {
        ...     'run': 'ab' * 32, 'epoch': '1', 'links': 2, 'attempts': [1], 'scores': 3,
        ...     'record': None, 'breaks': [], 'losers': [], 'clean': True,
        ... }
        >>> record['clean']
        True
    """

    run: str
    epoch: str
    links: int
    attempts: list[int]
    scores: int
    record: str | None
    breaks: list[str]
    losers: list[int]
    clean: bool


class UnscoredRecord(TypedDict):
    """One cell a plan's `Summary` could not score, as `Summary.unscored` lists it.

    Attributes:
        arm (str): The cell's arm.
        seed (int): Its seed.
        held_out (str): Its held-out subject.
        reason (str): Why there is no card, in words.
        kind (MissingKind): The same reason, as a closed set to branch on.

    Example:
        >>> cell: UnscoredRecord = {
        ...     'arm': 'base', 'seed': 1, 'held_out': 'ZAB', 'reason': 'not finished', 'kind': 'no_report'
        ... }
        >>> cell['kind']
        'no_report'
    """

    arm: str
    seed: int
    held_out: str
    reason: str
    kind: MissingKind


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
    selection: Mapping[str, Json] | None = field(hash=False)
    headline: Mapping[str, Json] | None = field(hash=False)
    report: str | None

    @staticmethod
    def _from(record: RunSummaryRecord) -> RunSummary:
        """Reads one listing record, every key once."""
        selection, headline = record['selection'], record['headline']

        return RunSummary(
            key=record['key'],
            id=record['id'],
            name=record['name'],
            state=record['state'],
            scratch=record['scratch'],
            experiment=record['experiment'],
            arm=record['arm'],
            dataset=record['dataset'],
            held_out=record['held_out'],
            seed=record['seed'],
            unit=record['unit'],
            done=record['done'],
            total=record['total'],
            rate=record['rate'],
            eta_s=record['eta_s'],
            started_unix_ms=record['started_unix_ms'],
            updated_unix_ms=record['updated_unix_ms'],
            host=record['host'],
            device=record['device'],
            attempt=record['attempt'],
            epoch=record['epoch'],
            selection=None if selection is None else MappingProxyType(selection),
            headline=None if headline is None else MappingProxyType(headline),
            report=record['report'],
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
        run=record['run'],
        epoch=record['epoch'],
        links=record['links'],
        attempts=tuple(record['attempts']),
        scores=record['scores'],
        record=record['record'],
        breaks=tuple(record['breaks']),
        losers=tuple(record['losers']),
        clean=record['clean'],
    )


__all__ = [
    'EVENT_KINDS',
    'Event',
    'EventKind',
    'Events',
    'ExportFormat',
    'LineageRecord',
    'LineageReport',
    'Metric',
    'MissingKind',
    'Run',
    'RunLog',
    'RunState',
    'RunSummary',
    'RunSummaryRecord',
    'RunsError',
    'STATES',
    'Series',
    'Summary',
    'UnscoredRecord',
    'ls',
    'open',
    'summary',
    'verify',
]
