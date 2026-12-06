"""Reading a results bundle's manifest and JSON files, with every missing field an error that names its place."""

import json
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol, runtime_checkable

type Json = dict[str, Json] | list[Json] | str | int | float | bool | None
"""A value read from a JSON file."""

KEY_PREFIX: Final[int] = 8
"""The shortest key prefix that may name a run."""

BUNDLE_SCHEMA: Final[str] = 'the.notebooks.bundle/1'
"""The manifest schema these frames read."""


class FrameError(ValueError):
    """A bundle file lacks a field a frame needs, such as a metric's basis or chance."""


@runtime_checkable
class BundleLike(Protocol):
    """Anything that knows its bundle folder, such as a loaded bundle."""

    @property
    def path(self) -> Path:
        """The bundle folder."""
        ...


type Source = BundleLike | str | os.PathLike[str]
"""A bundle, or the path of its folder."""


@dataclass(frozen=True, slots=True)
class RunInfo:
    """One run of a bundle as its manifest lists it, with the bundle-wide facts every row carries."""

    key: str
    id: str
    name: str
    arm: str | None
    seed: int | None
    held_out: str | None
    scratch: bool
    state: str
    folder: Path
    experiment: str
    dataset: str
    plan: str
    fixture: bool
    gaze: bool | None = None
    labels: tuple[str, ...] = ()

    def context(self) -> dict[str, str | int | bool | None]:
        """The columns every row of this run carries."""
        return {
            'run': self.key,
            'run_id': self.id,
            'run_name': self.name,
            'experiment': self.experiment,
            'dataset': self.dataset,
            'plan': self.plan,
            'arm': self.arm,
            'seed': self.seed,
            'held_out': self.held_out,
            'scratch': self.scratch,
            'fixture': self.fixture,
        }


def root(source: Source) -> Path:
    """The bundle folder of `source`."""
    if isinstance(source, str | os.PathLike):
        return Path(source)

    return Path(source.path)


def read_json(path: Path) -> Json:
    """Reads one JSON file, naming the file when it is missing or does not parse."""
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as error:
        raise FrameError(f'{path} is missing') from error
    except json.JSONDecodeError as error:
        raise FrameError(f'{path} is not JSON: {error}') from error


def obj(value: Json, where: str) -> dict[str, Json]:
    """`value` as an object, or an error naming `where`."""
    if not isinstance(value, dict):
        raise FrameError(f'{where}: expected an object, found {type(value).__name__}')

    return value


def seq(value: Json, where: str) -> list[Json]:
    """`value` as a list, or an error naming `where`."""
    if not isinstance(value, list):
        raise FrameError(f'{where}: expected a list, found {type(value).__name__}')

    return value


def field(record: Mapping[str, Json], name: str, where: str) -> Json:
    """`record[name]`, present and not null, or an error naming the place."""
    value = record.get(name)
    if value is None:
        raise FrameError(f'{where}: `{name}` is missing')

    return value


def text(record: Mapping[str, Json], name: str, where: str) -> str:
    """A string field that must be present."""
    value = field(record, name, where)
    if not isinstance(value, str):
        raise FrameError(f'{where}: `{name}` is not a string')

    return value


def number(record: Mapping[str, Json], name: str, where: str) -> float:
    """A number field that must be present (a JSON null, Verdict's NaN, is refused here)."""
    value = field(record, name, where)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise FrameError(f'{where}: `{name}` is not a number')

    return float(value)


def optional_number(record: Mapping[str, Json], name: str) -> float | None:
    """A number field that may be null, such as a metric's `p`."""
    value = record.get(name)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None

    return float(value)


def integer(record: Mapping[str, Json], name: str, where: str) -> int:
    """An integer field that must be present."""
    value = field(record, name, where)
    if isinstance(value, bool) or not isinstance(value, int):
        raise FrameError(f'{where}: `{name}` is not an integer')

    return value


def flag(record: Mapping[str, Json], name: str, where: str) -> bool:
    """A boolean mark that must be present: a run's `scratch`, a bundle's `fixture` (never defaulted)."""
    value = record.get(name)
    if not isinstance(value, bool):
        raise FrameError(f'{where}: `{name}` is not a boolean')

    return value


def manifest(source: Source) -> dict[str, Json]:
    """The bundle's `manifest.json`, checked for its schema; a loaded bundle's own parsed copy is not read again."""
    path = root(source) / 'manifest.json'
    loaded = getattr(source, 'manifest', None)
    record = obj(loaded if isinstance(loaded, dict) else read_json(path), str(path))
    schema = record.get('schema')
    if schema != BUNDLE_SCHEMA:
        raise FrameError(f'{path}: schema {schema!r}, expected {BUNDLE_SCHEMA!r}')

    return record


def runs(source: Source) -> Iterator[RunInfo]:
    """Every run the manifest lists, in its order."""
    folder = root(source)
    record = manifest(source)
    where = str(folder / 'manifest.json')
    experiment = text(record, 'experiment', where)
    dataset = text(record, 'dataset', where)
    plan = text(record, 'plan', where)
    fixture = flag(record, 'fixture', where)

    for index, entry in enumerate(seq(field(record, 'runs', where), where)):
        run = obj(entry, f'{where} runs[{index}]')
        place = f'{where} runs[{index}]'
        held_out = run.get('held_out')
        # A fold may hold out several subjects; the frames name a fold by its subjects joined.
        if isinstance(held_out, list):
            held_out = '+'.join(str(subject) for subject in held_out)

        identifier = text(run, 'id', place)
        arm = run.get('arm')
        seed = run.get('seed')
        # Whether the run's view has a gaze route: absent or null where the bundle does not record it, never `False`.
        gaze = run.get('gaze_route')
        if gaze is not None and not isinstance(gaze, bool):
            raise FrameError(f'{place}: `gaze_route` is not a boolean')

        labels = run.get('labels') or []

        yield RunInfo(
            key=text(run, 'key', place),
            id=identifier,
            name=text(run, 'name', place),
            arm=arm if isinstance(arm, str) else None,
            seed=seed if isinstance(seed, int) and not isinstance(seed, bool) else None,
            held_out=str(held_out) if held_out is not None else None,
            scratch=flag(run, 'scratch', place),
            state=str(run.get('state', 'unknown')),
            folder=folder / 'runs' / identifier,
            experiment=experiment,
            dataset=dataset,
            plan=plan,
            fixture=fixture,
            gaze=gaze,
            labels=tuple(str(label) for label in seq(labels, f'{place} labels')),
        )


def find_run(source: Source, run: str) -> RunInfo:
    """The run named by its key, a unique key prefix, its id or its name."""
    found = [
        info
        for info in runs(source)
        if run in {info.key, info.id, info.name} or (len(run) >= KEY_PREFIX and info.key.startswith(run))
    ]
    if len(found) != 1:
        raise FrameError(f'{len(found)} runs of {root(source)} match {run!r}; name one by key, id or name')

    return found[0]


@dataclass(frozen=True, slots=True)
class Card:
    """One held-out scorecard as the system rendered it at export: its HTML and its text, never redrawn here."""

    run: str
    label: str
    html: str
    text: str

    def __str__(self) -> str:
        """The card's text, as `str(card)` printed it."""
        return self.text

    def _repr_html_(self) -> str:
        """The card's HTML, as its `_repr_html_` wrote it."""
        return self.html


def card(source: Source, run: str, label: str) -> Card:
    """The rendered held-out card of one run (by key, key prefix, id or name) on one gallery label.

    Raises:
        FrameError: The bundle kept no rendered card for that run and label.
    """
    info = find_run(source, run)
    pages = {suffix: info.folder / f'card.{label}.{suffix}' for suffix in ('html', 'txt')}
    absent = [path for path in pages.values() if not path.is_file()]
    if absent:
        present = sorted(path.name for path in info.folder.glob('card.*.html'))
        raise FrameError(
            f'{absent[0]} is missing; the rendered cards of {info.name} are: {", ".join(present) or "none"}'
        )

    return Card(
        run=info.key,
        label=label,
        html=pages['html'].read_text(encoding='utf-8'),
        text=pages['txt'].read_text(encoding='utf-8'),
    )
