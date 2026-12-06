"""Devices: which this build can open, one of them resolved by name, and a device warmed for an experiment.

A wheel is built with the portable CPU backend (`flex`); a GPU build adds `metal`, `cuda`, `rocm` or `vulkan` (see
`BUILT`). A device is named `auto`, a backend, or a backend and an index (`cuda:1`); one name means the same thing to
every call that takes a `device`.

- `devices()`: every device this build can open now, each a `Device`.
- `resolve(device)`: one device by name; a name that does not parse, or a backend this build lacks, raises
  `ComputeError` and the message lists the choices.
- `warm(store, experiment, dataset)`: one forward and backward pass at every distinct step shape of an experiment, so
  a run's first steps on a fresh device do not pay for compiling its kernels; a `WarmReport`.
- `BACKENDS`, `BUILT`, `PRECISIONS`: the closed sets, by name.

Example:
    >>> from the import compute
    >>> compute.resolve('flex').id
    'flex:0'
    >>> compute.devices()[-1].backend
    'flex'
"""

from dataclasses import dataclass
from typing import Final, Literal, TypedDict

from .._native import Cancel
from .._native import compute as _native
from ..store import Store

Backend = _native.Backend
FloatKind = _native.FloatKind
Precision = _native.Precision

# A device has structure (a backend and an index), so it is typed by its parts rather than as a free string; a name
# such as `'cuda:1'` still parses at run time, as the command line and `THE_DEVICE` spell it.
type DeviceName = Literal['auto'] | Backend | tuple[Backend, int] | Device
"""A device as every `device=` argument takes it: `'auto'`, a backend, a `(backend, index)` pair or a `Device`.

`'auto'` is the first backend of `BUILT` that reports a device; a backend alone is its device 0.

Example:
    >>> from thought_embeddings import compute
    >>> [compute.resolve(name).id for name in ('flex', ('flex', 0), compute.resolve('auto'))][:2]
    ['flex:0', 'flex:0']
"""

BACKENDS: Final[tuple[Backend, ...]] = tuple(_native.BACKENDS)
"""Every backend a device name can start with, compiled into this build or not."""

BUILT: Final[tuple[Backend, ...]] = tuple(_native.BUILT)
"""The backends compiled into this build, in the order `auto` tries them."""

PRECISIONS: Final[tuple[Precision, ...]] = tuple(_native.PRECISIONS)
"""The precisions a recipe can ask for."""

ComputeError = _native.ComputeError
"""Raised for a device name that does not parse, a backend this build lacks, or a device the machine does not have."""


class DeviceRecord(TypedDict):
    """One device as the native `devices` and `resolve` return it, every key of it: what `Device` is read from.

    Attributes:
        id (str): The device as a name takes it, such as `metal:0`.
        backend (Backend): Its backend.
        index (int): Its index among that backend's devices on this machine.
        name (str): The device's own name, or the host's CPU architecture for `flex`.
        memory_bytes (int | None): The device's memory in bytes where the backend reports it.
        unified_memory (bool): Whether the device works in the host's memory.
        driver (str | None): The driver or kernel target where the backend reports one.
        floats (list[FloatKind]): The float types the device computes in.
        fingerprint (str): BLAKE3 of what the device is, as 64 hex digits.
    """

    id: str
    backend: Backend
    index: int
    name: str
    memory_bytes: int | None
    unified_memory: bool
    driver: str | None
    floats: list[FloatKind]
    fingerprint: str


@dataclass(frozen=True, slots=True)
class Device:
    """A device this build can open, as the device reports itself.

    Attributes:
        id: The device as a name takes it, such as `metal:0`.
        backend: Its backend.
        index: Its index among that backend's devices on this machine.
        name: The device's own name, or the host's CPU architecture for `flex`.
        memory_bytes: The device's memory in bytes where the backend reports it, else None.
        unified_memory: Whether the device works in the host's memory, so an upload is a copy within RAM.
        driver: The driver or kernel target where the backend reports one, else None.
        floats: The float types the device computes in.
        fingerprint: BLAKE3 of the backend, adapter, driver, operating system and library versions, as 64 hex digits.
    """

    id: str
    backend: Backend
    index: int
    name: str
    memory_bytes: int | None
    unified_memory: bool
    driver: str | None
    floats: tuple[FloatKind, ...]
    fingerprint: str

    @staticmethod
    def _from(record: DeviceRecord) -> Device:
        """Reads one device record, every key once."""
        return Device(
            id=record['id'],
            backend=record['backend'],
            index=record['index'],
            name=record['name'],
            memory_bytes=record['memory_bytes'],
            unified_memory=record['unified_memory'],
            driver=record['driver'],
            floats=tuple(record['floats']),
            fingerprint=record['fingerprint'],
        )


def devices() -> tuple[Device, ...]:
    """Lists every device the backends compiled into this build can open now.

    A backend that reports no device lists nothing; a GPU may take a moment to open the first time.

    Returns:
        tuple[Device, ...]: One `Device` per device, in the order of `BUILT`.

    Raises:
        StoreError: The tuning folder cannot be created.

    Example:
        >>> from the import compute
        >>> [device.id for device in compute.devices()][-1]
        'flex:0'
    """
    return tuple(Device._from(record) for record in _native.devices())


def resolve(device: DeviceName = 'auto') -> Device:
    """Resolves a device by name and says what it is.

    Args:
        device (DeviceName): `auto` (the first backend this build holds that reports a device), a backend, a
            `(backend, index)` pair such as `('cuda', 1)`, or a `Device`.

    Returns:
        Device: The device.

    Raises:
        ComputeError: The name does not parse (the message lists the choices), the backend is not compiled into this
            build, or the machine has no such device.

    Example:
        >>> from the import compute
        >>> compute.resolve('flex').backend
        'flex'
    """
    return Device._from(_native.resolve(device))


class WarmTileRecord(TypedDict):
    """One tile of a warmed step's temporal stage, as the native `warm` returns it.

    Attributes:
        samples (int): Samples per window in the tile.
        windows (int): Windows the tile holds.

    Example:
        >>> from thought_embeddings.compute import WarmTileRecord
        >>> sorted(WarmTileRecord.__required_keys__)
        ['samples', 'windows']
    """

    samples: int
    windows: int


class WarmShapeRecord(TypedDict):
    """One distinct step shape of a warmed run, as the native `warm` returns it: what `WarmShape` is read from.

    Attributes:
        tiles (list[WarmTileRecord]): The temporal stage's tiles, in rising token order.
        words (int): Word slots per reading.
        rows (int): Readings in the batch, padding included.
        texts (int): Unique texts in the batch.
        first_ms (float): Milliseconds the first forward and backward pass at this shape took.

    Example:
        >>> from thought_embeddings.compute import WarmShapeRecord
        >>> sorted(WarmShapeRecord.__required_keys__)
        ['first_ms', 'rows', 'texts', 'tiles', 'words']
    """

    tiles: list[WarmTileRecord]
    words: int
    rows: int
    texts: int
    first_ms: float


class WarmRecord(TypedDict):
    """One run a device was warmed for, as the native `warm` returns it: what `WarmedRun` is read from.

    Attributes:
        run (str): The run's name.
        key (str): The run's key, as 64 hex characters.
        steps (int): Steps in the epoch read.
        count (int): Distinct shapes among them.
        shapes (list[WarmShapeRecord]): Each shape, in the order the epoch first meets it.
        total_ms (float): Milliseconds the passes took in all.

    Example:
        >>> from thought_embeddings.compute import WarmRecord
        >>> sorted(WarmRecord.__required_keys__)
        ['count', 'key', 'run', 'shapes', 'steps', 'total_ms']
    """

    run: str
    key: str
    steps: int
    count: int
    shapes: list[WarmShapeRecord]
    total_ms: float


@dataclass(frozen=True, slots=True)
class WarmTile:
    """One tile of a step's temporal stage.

    Attributes:
        samples: Samples per window, the stem's padding included.
        windows: Windows in the tile.
    """

    samples: int
    windows: int


@dataclass(frozen=True, slots=True)
class WarmShape:
    """One distinct step shape, and what its first pass cost.

    Attributes:
        tiles: The temporal stage's tiles, in rising token order.
        words: Word slots per reading.
        rows: Readings in the batch, padding included.
        texts: Unique texts in the batch: the loss's columns.
        first_ms: Milliseconds the first forward and backward pass at this shape took, the device waited for.
    """

    tiles: tuple[WarmTile, ...]
    words: int
    rows: int
    texts: int
    first_ms: float

    @staticmethod
    def _from(record: WarmShapeRecord) -> WarmShape:
        """Reads one shape record."""
        return WarmShape(
            tiles=tuple(WarmTile(samples=tile['samples'], windows=tile['windows']) for tile in record['tiles']),
            words=record['words'],
            rows=record['rows'],
            texts=record['texts'],
            first_ms=record['first_ms'],
        )


@dataclass(frozen=True, slots=True)
class WarmedRun:
    """One run a device was warmed for: the shapes of its first epoch, one pass each.

    Attributes:
        run: The run's name.
        key: The run's key, as 64 hex characters.
        steps: Steps in the epoch read.
        count: Distinct shapes among them.
        shapes: Each shape, in the order the epoch first meets it.
        total_ms: Milliseconds the passes took in all.
    """

    run: str
    key: str
    steps: int
    count: int
    shapes: tuple[WarmShape, ...]
    total_ms: float

    @staticmethod
    def _from(record: WarmRecord) -> WarmedRun:
        """Reads one warmed run's record."""
        return WarmedRun(
            run=record['run'],
            key=record['key'],
            steps=record['steps'],
            count=record['count'],
            shapes=tuple(WarmShape._from(shape) for shape in record['shapes']),
            total_ms=record['total_ms'],
        )


@dataclass(frozen=True, slots=True)
class WarmReport:
    """What `warm` ran: one entry per distinct recipe of the plan.

    Attributes:
        runs: The runs warmed, in plan order.
        count: The passes run in all: one per distinct shape of each run.
        total_ms: Milliseconds the passes took in all.
    """

    runs: tuple[WarmedRun, ...]
    count: int
    total_ms: float


def warm(
    store: Store, experiment: str, dataset: str, *, device: DeviceName = 'auto', cancel: Cancel | None = None
) -> WarmReport:
    """Warms a device for an experiment: one forward and backward pass at every distinct step shape of one epoch.

    The experiment is planned on the dataset as the catalogue says, and one run per distinct recipe is warmed: the
    first the plan holds. The plan is published and pinned in the store, as planning does. No optimiser step is taken
    and no state, segment or record of a run is stored; the inputs a run reads are found, or made as its first start
    would make them. The catalogue and the registry are those of the workspace enclosing the working directory. The
    interpreter is free meanwhile, and Ctrl-C stops between two steps.

    Args:
        store (Store): The store the dataset and the plan live in.
        experiment (str): The catalogue's experiment.
        dataset (str): The dataset it is planned on.
        device (DeviceName): The device, as `resolve` takes it.
        cancel (Cancel | None): Stops the work between two steps when fired; Ctrl-C fires only the call's own child.

    Returns:
        WarmReport: The runs warmed, each with its shapes and the time of each shape's first pass.

    Raises:
        ComputeError: The device name does not parse or names no device here, or the experiment cannot be planned or
            run.
        ModelError: No workspace encloses the working directory, or its registry does not read.
        StoreError: The store failed.

    Example:
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> with contextlib.chdir(demo.root):
        ...     report = the.compute.warm(the.Store(demo.store), demo.experiment, demo.dataset, device='flex')
        >>> report.count == sum(run.count for run in report.runs) > 0
        True
    """
    runs = tuple(
        WarmedRun._from(record) for record in _native.warm(store, experiment, dataset, device=device, cancel=cancel)
    )

    return WarmReport(
        runs=runs,
        count=sum(run.count for run in runs),
        total_ms=sum(run.total_ms for run in runs),
    )


__all__ = [
    'BACKENDS',
    'BUILT',
    'PRECISIONS',
    'Backend',
    'ComputeError',
    'Device',
    'DeviceName',
    'DeviceRecord',
    'FloatKind',
    'Precision',
    'WarmRecord',
    'WarmReport',
    'WarmShape',
    'WarmShapeRecord',
    'WarmTile',
    'WarmTileRecord',
    'WarmedRun',
    'devices',
    'resolve',
    'warm',
]
