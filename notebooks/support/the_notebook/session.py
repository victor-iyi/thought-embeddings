"""The notebook session as the setup cell left it in the environment: folders, tier, device, parameters."""

import functools
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, NoReturn

if TYPE_CHECKING:
    import the

type Params = Mapping[str, object]
"""A notebook's parameters: one flat JSON object."""

MARKER: Final[str] = 'experiments/catalog.toml'
"""The file whose folder is a workspace."""

SUPPORT: Final[str] = 'notebooks/support'
"""The folder that tells the repository's workspace from a demo, fixture or overlay workspace."""

KIB: Final[int] = 1024
"""Bytes in a kibibyte."""

VARIABLES: Final[tuple[str, ...]] = (
    'THE_NB_ROOT',
    'THE_NB_SESSION',
    'THE_NB_WORKSPACE',
    'THE_NB_RESULTS',
    'THE_NB_TIER',
    'THE_NB_DEVICE',
    'THE_NB_FIXTURE',
    'THE_STORE',
)
"""The variables a session is read from; a change to any of them is a new session."""


class Stop(Exception):
    """A notebook stopping on purpose: one plain line, no traceback."""

    def _render_traceback_(self) -> list[str]:
        """The lines IPython shows in place of a traceback."""
        return [str(self)]


def stop(message: str) -> NoReturn:
    """Stops the cell with one plain line saying what to do."""
    raise Stop(message)


@dataclass(frozen=True, slots=True)
class Session:
    """Where this notebook works: the repository, the working workspace, its store, tier and results.

    Attributes:
        id: The session's id, the name of its folder; empty outside a set-up session.
        root: The repository's workspace (it holds `notebooks/support`).
        workspace: The working workspace: the repository, a demo, a fixture or an overlay root.
        folder: The session folder holding `session.json`, the stage marks and the samples; None outside a session.
        results: Where result bundles go.
        tier: The remote tier folder, or None.
        device: The device request, as `the.compute.resolve` takes it.
        fixture: Whether the working workspace holds synthetic data, so every output carries the fixture mark.
        store_root: The local store's folder (`THE_STORE`), or None when the setup cell set none.
        params: The notebook's parameters.
    """

    id: str
    root: Path
    workspace: Path
    folder: Path | None
    results: Path
    tier: Path | None
    device: str
    fixture: bool
    store_root: Path | None
    params: Params = field(default_factory=dict)

    def store(self, *, remote: bool = True) -> the.Store:
        """Opens the local store, with the session's tier passed explicitly when there is one and `remote` holds.

        Raises:
            Stop: The setup cell set no store.
        """
        import the  # noqa: PLC0415 - reading a bundle needs no package, so the package loads only here

        if self.store_root is None:
            stop('THE_STORE is not set: run the setup cell first (it chooses the store and says which).')

        tier = str(self.tier) if remote and self.tier is not None else None

        return the.Store(self.store_root, remote=tier)

    def session_folder(self) -> Path:
        """The session folder, where this notebook writes its outputs and ledger.

        Raises:
            Stop: There is no session: the setup cell has not run.
        """
        if self.folder is None:
            stop('There is no session folder: run the setup cell first (it makes one and says where).')

        return self.folder

    def device_name(self) -> the.compute.DeviceName:
        """The device request as every `device=` argument takes it: `auto`, a backend, or a `(backend, index)` pair.

        Raises:
            Stop: The request names no backend this package knows, or its index is not a number.
        """
        import the  # noqa: PLC0415 - as above

        backend, colon, index = self.device.partition(':')
        if backend == 'auto' and not colon:
            return 'auto'

        if backend not in the.compute.BACKENDS or (colon and not index.isdigit()):
            stop(f'THE_NB_DEVICE is {self.device!r}: name `auto`, a backend or `backend:index`.')

        return (backend, int(index)) if colon else backend

    def card(self) -> dict[str, object]:
        """The facts `setup` recorded in `session.json`, or an empty dict outside a session."""
        if self.folder is None:
            return {}

        path = self.folder / 'session.json'
        if not path.is_file():
            return {}

        return json.loads(path.read_text(encoding='utf-8'))

    def host(self) -> Host:
        """What `setup` recorded of the runtime, typed; empty outside a session or for a field it did not record."""
        found = self.card().get('host')
        record = found if isinstance(found, dict) else {}

        return Host(
            products=_texts(record.get('products')),
            gpus=tuple(str(gpu['name']) for gpu in record.get('gpus') or [] if isinstance(gpu, dict) and 'name' in gpu),
            card=_texts(record.get('card')),
        )


@dataclass(frozen=True, slots=True)
class Host:
    """The runtime as the setup cell recorded it in `session.json`.

    Attributes:
        products: How each product (`wheel`, `binary`) was had: built, found or downloaded.
        gpus: The names of the runtime's GPUs; empty without one.
        card: The runtime card's rows by name (`runtime`, `rustc`, `gpu`, ...).
    """

    products: Mapping[str, str]
    gpus: tuple[str, ...]
    card: Mapping[str, str]


def _texts(value: object) -> dict[str, str]:
    """A JSON object of text values as a dict; anything else is empty."""
    if not isinstance(value, dict):
        return {}

    return {str(name): str(text) for name, text in value.items()}


def size(count: float) -> str:
    """A byte count in binary units, as the command line prints them (`412.0 KiB`)."""
    value = float(count)
    for unit in ('B', 'KiB', 'MiB', 'GiB'):
        if abs(value) < KIB:
            return f'{value:.0f} {unit}' if unit == 'B' else f'{value:.1f} {unit}'

        value /= KIB

    return f'{value:.1f} TiB'


def counted(count: int, noun: str) -> str:
    """`1 fold`, `2 folds`: a count with its noun in the right number."""
    return f'{count} {noun}' if count == 1 else f'{count} {noun}s'


def find_root(start: Path | None = None) -> Path:
    """The repository's workspace: `THE_NB_ROOT`, else the nearest folder holding the marker and the support package.

    Raises:
        Stop: No such folder encloses `start` or this file.
    """
    if value := os.environ.get('THE_NB_ROOT'):
        return Path(value)

    for origin in (start or Path.cwd(), Path(__file__).resolve()):
        for folder in (origin, *origin.parents):
            if (folder / MARKER).is_file() and (folder / SUPPORT).is_dir():
                return folder

    stop('No workspace found: run the bootstrap cell, or work inside a clone of the repository.')


def _path(name: str) -> Path | None:
    """An environment variable read as a path; None when it is unset or empty."""
    value = os.environ.get(name, '')

    return Path(value) if value else None


def params() -> Params:
    """The notebook's parameters as the host last wrote them; empty outside a session."""
    path = _path('THE_NB_PARAMS')
    if path is None or not path.is_file():
        return {}

    return json.loads(path.read_text(encoding='utf-8'))


def current() -> Session:
    """The session from the environment the setup cell gave this kernel, with local defaults outside one.

    Note:
        The folders are read once per environment and working directory; the parameters on every call.
    """
    found = _current(tuple(os.environ.get(name, '') for name in VARIABLES), Path.cwd())

    return replace(found, params=params())


# Bounded: each distinct environment is a session, and a kernel sees a handful.
@functools.lru_cache(maxsize=8)
def _current(variables: tuple[str, ...], cwd: Path) -> Session:
    """The session of one environment, without its parameters."""
    del variables
    root = find_root(cwd)
    folder = _path('THE_NB_SESSION')

    return Session(
        id=folder.name if folder is not None else '',
        root=root,
        workspace=_path('THE_NB_WORKSPACE') or cwd,
        folder=folder,
        results=_path('THE_NB_RESULTS') or root / 'res' / 'notebooks' / 'results',
        tier=_path('THE_NB_TIER'),
        device=os.environ.get('THE_NB_DEVICE') or 'auto',
        fixture=os.environ.get('THE_NB_FIXTURE') == '1',
        store_root=_path('THE_STORE'),
    )
