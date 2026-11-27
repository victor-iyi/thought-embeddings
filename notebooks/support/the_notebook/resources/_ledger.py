"""Writing the resources ledger: stage marks while work runs, and their mirror under the results root."""

import json
import logging
import os
import shutil
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal, Protocol, runtime_checkable

from .. import session

type Outcome = Literal['computed', 'resumed', 'hit']
"""How a stage's work was done: computed here, resumed from a state, or found finished."""


@runtime_checkable
class Loaded(Protocol):
    """A results bundle read back (`bundle.load`): the ledger is read at its folder."""

    @property
    def path(self) -> Path:
        """The bundle's folder."""
        ...

    @property
    def manifest(self) -> Mapping[str, object]:
        """The bundle's manifest."""
        ...


type Source = str | Path | Loaded
"""A session folder (holding `stages.jsonl`), a results bundle (holding `resources/<session>/`) or its loaded form."""

STAGES: Final[str] = 'stages.jsonl'
"""The marks file of a session folder."""

SAMPLES: Final[str] = 'samples.jsonl'
"""The samples file of a session folder."""

LABELS: Final[tuple[str, ...]] = ('experiment', 'dataset', 'plan', 'run')
"""The labels a row of the table is keyed by, beside the stage's name."""

MIRRORED: Final[str] = 'sessions'
"""The folder under the results root that holds each session's mirrored ledger, by session id."""

LEDGER: Final[tuple[str, ...]] = ('session.json', STAGES, SAMPLES)
"""The files of a session's ledger."""

log = logging.getLogger('the_notebook.resources')


@dataclass(slots=True)
class Stage:
    """An open stage; set `outcome` before it closes to label its stop mark.

    Attributes:
        id: The stage's id.
        name: Its short name.
        labels: Its labels.
        outcome: How its work was done, written on the stop mark.
    """

    id: str
    name: str
    labels: dict[str, object] = field(default_factory=dict)
    outcome: Outcome | None = None


def _marks_file() -> Path | None:
    """The session's marks file, or None outside a set-up session."""
    folder = session.current().folder
    if folder is None:
        return None

    return folder / STAGES


def _append(path: Path | None, record: Mapping[str, object]) -> None:
    """Appends one mark as one line: a single write, so lines from several writers never interleave."""
    if path is None:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as file:
        file.write(json.dumps(record, separators=(',', ':')) + '\n')


def record(
    name: str,
    start: float,
    stop: float,
    outcome: Outcome | None,
    **labels: object,
) -> str:
    """Writes a finished stage with times taken from elsewhere (a run's own records); returns its id."""
    marks = _marks_file()
    stage = str(uuid.uuid7())
    _append(marks, {'t': start, 'event': 'start', 'stage': stage, 'name': name, 'labels': labels, 'pid': os.getpid()})
    _append(marks, {'t': stop, 'event': 'stop', 'stage': stage, 'name': name, 'labels': labels, 'outcome': outcome})

    return stage


def _copy_new(source: Path, target: Path) -> None:
    """Appends to `target` what append-only `source` gained past `target`'s length; copies it whole if it shrank."""
    if not source.is_file():
        return

    have = target.stat().st_size if target.is_file() else 0
    if source.stat().st_size < have:
        shutil.copyfile(source, target)
        return

    with source.open('rb') as reading, target.open('ab') as writing:
        reading.seek(have)
        shutil.copyfileobj(reading, writing)


def mirror() -> Path | None:
    """Mirrors the session's ledger to `<results>/sessions/<id>/`, appending only what it gained; None outside one.

    Note:
        The results root is on Drive when Drive is attached, so the ledger outlives a lost VM up to the last stage
        that closed. A failed write is logged and never fails the stage.
    """
    current = session.current()
    if current.folder is None or not current.folder.is_dir():
        return None

    target = current.results / MIRRORED / current.id
    try:
        if target.resolve() == current.folder.resolve():
            return target

        target.mkdir(parents=True, exist_ok=True)
        card = current.folder / 'session.json'
        if card.is_file() and not (target / card.name).is_file():
            shutil.copyfile(card, target / card.name)

        for name in (STAGES, SAMPLES):
            _copy_new(current.folder / name, target / name)
    except OSError as error:
        log.warning('the ledger was not mirrored to %s: %s', target, error)

    return target


@contextmanager
def stage(name: str, **labels: object) -> Iterator[Stage]:
    """Marks a stage's start and stop in the session ledger; stages nest, and the sampler runs while one is open.

    Note:
        The start mark carries this process's id, so the sampler closes a stage whose process is gone; every stop
        mirrors the ledger.
    """
    marks = _marks_file()
    if marks is None:
        log.warning('no session folder: stage %r is not recorded', name)

    current = Stage(id=str(uuid.uuid7()), name=name, labels=dict(labels))
    _append(
        marks,
        {
            't': time.time(),
            'event': 'start',
            'stage': current.id,
            'name': name,
            'labels': current.labels,
            'pid': os.getpid(),
        },
    )

    try:
        yield current
    finally:
        _append(
            marks,
            {
                't': time.time(),
                'event': 'stop',
                'stage': current.id,
                'name': name,
                'labels': current.labels,
                'outcome': current.outcome,
            },
        )
        if marks is not None:
            mirror()
