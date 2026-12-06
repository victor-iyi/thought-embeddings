"""Training: the parts a recipe is made of, recipes, the catalogue, plans, one run and the run matrix.

The catalogue and the text model's registry are those of the workspace that encloses the working directory, as on
the command line, so work inside the workspace (`contextlib.chdir`); the store is always passed. A recipe is read
with the library's one parser, so the same recipe has the same key from `the train plan`, from Rust and from here.

Training runs on a thread of the extension with the interpreter released: other Python threads keep running, and
`run(..., wait=False)` returns at once with a `Run` whose training goes on. There is no callback on the step path;
watch a run with `run.events(follow=True)`. Ctrl-C while waiting is a stop: the run publishes its state, then
`KeyboardInterrupt` is raised, and the same call continues it.

- `parts(slot)`: the parts a recipe can name, each a `Part` with its `Field`s.
- `Recipe`: `parse`, `load`, `from_dict`, `replace({'loss.band': 2})`, `diff`, `to_toml`, `to_dict`.
- `catalog()`: the enclosing workspace's `Catalog`; `catalog().recipe(name, arm)`.
- `plan(store, experiment, dataset, arms=, folds=, seeds=)`: a `Plan` of `PlannedRun`s, each with its key.
- `scratch(recipe, dataset=, held_out=)`: a `RunSpec` for a recipe outside the catalogue, marked scratch.
- `run(store, spec)` and `matrix(store, plan)`: training, each giving `the.runs.Run` handles; `Exec` changes how a
  run executes without moving its key.
- `SLOTS`, `FEED_MODES`, `KEEPS`: the closed sets, by name.

Example:
    >>> import contextlib, tempfile
    >>> import the
    >>> demo = the.demo_workspace(tempfile.mkdtemp())
    >>> with contextlib.chdir(demo.root):
    ...     plan = the.train.plan(the.Store(demo.store), 'demo', 'demo', arms=['base'], seeds=[1])
    >>> [run.arm for run in plan][:2], len(plan.key)
    (['base', 'base'], 64)
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Final, Literal, TypedDict, cast

from .._native import train as _native
from ..compute import DeviceName
from ..runs import Run
from ..store import Json, Store

FeedMode = _native.FeedMode
Keep = _native.Keep
Slot = _native.Slot

type Masks = Literal['auto', 'host', 'device']
"""Where dropout masks are drawn: `auto` is the device on a GPU and the host on Flex; the bits are the same.

Example:
    >>> from typing import get_args
    >>> get_args(Masks.__value__)
    ('auto', 'host', 'device')
"""

type Slots = int | Literal['auto']
"""Runs a device trains at once: a count, or `auto`, one until the first run's peak shows how many fit.

Example:
    >>> from typing import get_args
    >>> get_args(Slots.__value__)
    (<class 'int'>, typing.Literal['auto'])
"""

type Autotune = Literal['minimal', 'balanced']
"""How hard kernels are tuned.

Example:
    >>> from typing import get_args
    >>> get_args(Autotune.__value__)
    ('minimal', 'balanced')
"""

type EvalDevice = Literal['same', 'flex']
"""Where a run is evaluated: on the device that trained it, or on the portable CPU backend.

Example:
    >>> from typing import get_args
    >>> get_args(EvalDevice.__value__)
    ('same', 'flex')
"""

SLOTS: Final = tuple(_native.SLOTS)
"""The slots a recipe fills, one part each."""

FEED_MODES: Final = tuple(_native.FEED_MODES)
"""How the feed can bring batches to the device."""

KEEPS: Final = tuple(_native.KEEPS)
"""Which checkpoints a run can keep."""

TrainError = _native.TrainError
"""Raised for a recipe that does not read, an unknown catalogue name, a run held elsewhere, and a run that fails."""

Recipe = _native.Recipe
"""A recipe: one part per slot, the keyed plain fields, and `exec`, read with the library's one parser."""

Catalog = _native.Catalog
"""The experiments and protocols of the enclosing workspace's catalogue."""

Plan = _native.Plan
"""An experiment's runs on a dataset, each with its key; a store artifact."""

PlannedRun = _native.PlannedRun
"""One run of a plan: its name, key, bill of inputs and spec."""

RunSpec = _native.RunSpec
"""One run to train: a recipe on one fold of a dataset, with a seed."""

catalog = _native.catalog
"""Reads the catalogue of the workspace that encloses the working directory."""

plan = _native.plan
"""Plans an experiment of the catalogue on a dataset: every run's key, nothing trained."""

scratch = _native.scratch
"""One run of a recipe outside the catalogue, marked scratch."""


class FieldRecord(TypedDict):
    """One field of a part, as the native `parts` lists it.

    Attributes:
        name (str): The field's name inside the part's table.
        kind (str): Its Rust type.
        default (str): Its default, as TOML text.
        doc (str): What it does.

    Example:
        >>> field: FieldRecord = {'name': 'band', 'kind': 'u32', 'default': '1', 'doc': 'How many neighbours count'}
        >>> field['default']
        '1'
    """

    name: str
    kind: str
    default: str
    doc: str


class PartRecord(TypedDict):
    """A part a recipe can name, as the native `parts` lists it: what `Part` is read from.

    Attributes:
        slot (Slot): The slot it fills.
        kind (str): Its name in that slot.
        version (int): Its version.
        summary (str): What it does, in one line.
        fields (list[FieldRecord]): Its fields, in declaration order.
        requires (list[str]): What it needs of a dataset, as capability names; `a|b` needs either.

    Example:
        >>> [record['kind'] for record in _native.parts('model')]
        ['brainmodule', 'encoder', 'windowed']
    """

    slot: Slot
    kind: str
    version: int
    summary: str
    fields: list[FieldRecord]
    requires: list[str]


class PartRefRecord(TypedDict):
    """A part as a key sees it, as `Recipe.parts` lists it.

    Attributes:
        slot (Slot): The slot.
        kind (str): The part's kind.
        version (int): The part's version.

    Example:
        >>> ref: PartRefRecord = {'slot': 'loss', 'kind': 'info_nce', 'version': 1}
        >>> ref['slot']
        'loss'
    """

    slot: Slot
    kind: str
    version: int


class RecipeDiffRecord(TypedDict):
    """One path at which two recipes differ, as `Recipe.diff` lists it.

    Attributes:
        path (str): A JSON pointer, such as `/loss/band`.
        left (Json): This recipe's value there; None when only the other has the key.
        right (Json): The other's value there; None when only this one has the key.

    Example:
        >>> difference: RecipeDiffRecord = {'path': '/loss/band', 'left': 1, 'right': 2}
        >>> difference['right']
        2
    """

    path: str
    # A recipe's fields hold any value a TOML table can: the value at a path has no one type.
    left: Json
    right: Json


# The paths are dotted, so the record needs the functional form; every key is optional, as each is one change.
ExecChanges = TypedDict(
    'ExecChanges',
    {
        'exec.device': str,
        'exec.feed': FeedMode,
        'exec.feed_threads': int,
        'exec.prefetch': int,
        'exec.masks': Masks,
        'exec.checkpoint.secs': int,
        'exec.checkpoint.keep': Keep,
        'exec.log_every': int,
        'exec.autotune': Autotune,
        'exec.tier_every': int,
        'exec.slots': Slots,
        'exec.eval_device': EvalDevice,
    },
    total=False,
)
"""Changes to how a run executes, by `exec.*` path: what `Exec.changes` writes and `run` and `matrix` take.

Example:
    >>> from thought_embeddings.train import Exec, ExecChanges
    >>> changes: ExecChanges = Exec(checkpoint_secs=60).changes()
    >>> changes
    {'exec.checkpoint.secs': 60}
"""


def _device_text(device: DeviceName) -> str:
    """A device as a recipe writes it: `'auto'`, a backend, or `backend:index`.

    Args:
        device (DeviceName): The device.

    Returns:
        str: Its name.

    Example:
        >>> _device_text('metal'), _device_text(('cuda', 1))
        ('metal', 'cuda:1')
    """
    if isinstance(device, str):
        return device

    if isinstance(device, tuple):
        return f'{device[0]}:{device[1]}'

    return device.id


@dataclass(frozen=True, slots=True)
class Field:
    """One field of a part: its name, its TOML type, its default as TOML text, and what it does.

    Attributes:
        name: The field's name inside the part's table.
        kind: Its type, as TOML spells it.
        default: Its default, as TOML text.
        doc: What it does.
    """

    name: str
    kind: str
    default: str
    doc: str


@dataclass(frozen=True, slots=True)
class Part:
    """A part a recipe can name in one slot.

    Attributes:
        slot: The slot it fills.
        kind: Its name in that slot, the value of the slot's `kind`.
        version: Its version: a change that moves numbers raises it, and so every key it is in.
        summary: What it does, in one line.
        fields: Its fields, with their defaults.
        requires: What it needs of a dataset, as capability names; `a|b` needs either.
    """

    slot: Slot
    kind: str
    version: int
    summary: str
    fields: tuple[Field, ...]
    requires: tuple[str, ...]

    @staticmethod
    def _from(record: PartRecord) -> Part:
        """Reads one part record, every key once."""
        return Part(
            slot=record['slot'],
            kind=record['kind'],
            version=record['version'],
            summary=record['summary'],
            fields=tuple(
                Field(name=field['name'], kind=field['kind'], default=field['default'], doc=field['doc'])
                for field in record['fields']
            ),
            requires=tuple(record['requires']),
        )


def parts(slot: Slot | None = None) -> tuple[Part, ...]:
    """Lists the parts a recipe can name, slot by slot, each with its fields and defaults.

    Args:
        slot (Slot | None): Only this slot's parts; every slot's when None.

    Returns:
        tuple[Part, ...]: The parts, in slot order and kind order within a slot.

    Raises:
        ValueError: The slot is not one of the slots.

    Example:
        >>> import the
        >>> [part.kind for part in the.train.parts('model')]
        ['brainmodule', 'encoder', 'windowed']
    """
    return tuple(Part._from(record) for record in _native.parts(slot))


@dataclass(frozen=True, slots=True, kw_only=True)
class Exec:
    """How a run executes: never part of its key, recorded in its card. A field left None keeps the recipe's value.

    Attributes:
        device: The device, as every `device=` argument takes it.
        feed: How batches reach the device.
        feed_threads: Threads that pack batches; 0 is max(2, cores / 4).
        prefetch: Batches packed ahead of the device.
        masks: Where dropout masks are drawn: `auto` (the device on a GPU, the host on Flex), `host` or `device`.
        checkpoint_secs: Seconds between two states.
        keep: Which checkpoints the run keeps.
        log_every: Updates between two logged lines.
        autotune: How hard kernels are tuned: `minimal` or `balanced`.
        tier_every: 0: only stop, pause and end states reach a tier; N: also every N-th cadence state.
        slots: Runs a device trains at once: a count, or `auto`, sized from the device's memory and a run's peak.
        eval_device: Where a run is evaluated: `same` or `flex`.
    """

    device: DeviceName | None = None
    feed: FeedMode | None = None
    feed_threads: int | None = None
    prefetch: int | None = None
    masks: Masks | None = None
    checkpoint_secs: int | None = None
    keep: Keep | None = None
    log_every: int | None = None
    autotune: Autotune | None = None
    tier_every: int | None = None
    slots: Slots | None = None
    eval_device: EvalDevice | None = None

    def changes(self) -> ExecChanges:
        """The fields set, as the recipe paths a run's `exec` takes them.

        Returns:
            ExecChanges: Each `exec.*` path and its value, in field order.

        Example:
            >>> from the.train import Exec
            >>> Exec(checkpoint_secs=60, keep='last').changes()
            {'exec.checkpoint.secs': 60, 'exec.checkpoint.keep': 'last'}
        """
        paths = {'checkpoint_secs': 'exec.checkpoint.secs', 'keep': 'exec.checkpoint.keep'}
        set_fields = {
            paths.get(field.name, f'exec.{field.name}'): value
            for field in fields(self)
            if (value := getattr(self, field.name)) is not None
        }

        if self.device is not None:
            set_fields['exec.device'] = _device_text(self.device)

        # Every key is one of `ExecChanges`' by construction: the fields above are its paths, one each.
        return cast(ExecChanges, set_fields)


def run(  # noqa: PLR0913 - the run's options, all keyword-only
    store: Store,
    spec: RunSpec | PlannedRun,
    *,
    device: DeviceName = 'auto',
    exec: Exec | None = None,
    evaluate: bool = True,
    wait: bool = True,
) -> Run:
    """Trains one run: a planned run of the catalogue, or a scratch spec, to its record or a stop.

    The run's inputs are built or found and its segments found by their keys, so a run stopped, interrupted or killed
    continues from its last state. It trains on a thread of the extension with the interpreter released; a finished
    run is scored once on its held-out subject when `evaluate`. Ctrl-C while waiting stops the run: it finishes its
    update and publishes a state, then `KeyboardInterrupt` is raised. Calling `run` again continues it.

    Args:
        store (Store): The store the dataset lives in, and the run goes to.
        spec (RunSpec | PlannedRun): A planned run of a plan, or a spec from `scratch`.
        device (DeviceName): The device; `'auto'` keeps the recipe's `exec.device`.
        exec (Exec | None): Changes to how the run executes; none moves its key.
        evaluate (bool): Whether a finished run is scored on its held-out subject.
        wait (bool): Whether to wait for the run to end; when False the call returns once its key is known.

    Returns:
        Run: The run.

    Raises:
        TrainError: The spec does not resolve, another process holds the run, or the run fails.
        KeyboardInterrupt: The wait was interrupted; the run stopped and kept its state.

    Example:
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> store = the.Store(demo.store)
        >>> with contextlib.chdir(demo.root):
        ...     plan = the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])
        ...     finished = the.train.run(store, plan[0], device='flex')
        >>> finished.state, finished.key == plan[0].key
        ('finished', True)
    """
    changes = exec.changes() if exec is not None else None

    return _native.run(store, spec, device=device, exec=changes, evaluate=evaluate, wait=wait)


def matrix(  # noqa: PLR0913 - the matrix's options, all keyword-only
    store: Store,
    plan: Plan,
    *,
    devices: Sequence[DeviceName] = ('auto',),
    slots: int | None = None,
    remote: bool = False,
    exec: Exec | None = None,
    wait: bool = True,
) -> tuple[Run, ...]:
    """Trains a plan with one worker per device, each on a thread of the extension.

    Each worker walks the whole plan: finished runs are hits, the others are trained and evaluated, so a run is
    trained once whatever the number of workers. Ctrl-C while waiting stops every worker after it publishes its run's
    state; the same call continues.

    Args:
        store (Store): The store the plan lives in; with `remote`, opened with its tier.
        plan (Plan): The plan.
        devices (Sequence[DeviceName]): The devices, one worker each.
        slots (int | None): Runs each worker trains at once; None follows the recipe's `exec.slots` (`auto`).
        remote (bool): Whether the workers work through the store's tier.
        exec (Exec | None): Changes to how the runs execute; none moves a key.
        wait (bool): Whether to wait for every worker to end.

    Returns:
        tuple[Run, ...]: Every run of the plan, in plan order.

    Raises:
        TrainError: A worker failed.
        KeyboardInterrupt: The wait was interrupted; the runs stopped and kept their states.

    Example:
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> store = the.Store(demo.store)
        >>> with contextlib.chdir(demo.root):
        ...     plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[1])
        ...     runs = the.train.matrix(store, plan, devices=['flex'])
        >>> [run.state for run in runs]
        ['finished']
    """
    changes = exec.changes() if exec is not None else None
    runs = _native.matrix(store, plan, devices=list(devices), slots=slots, remote=remote, exec=changes, wait=wait)

    return tuple(runs)


__all__ = [
    'FEED_MODES',
    'KEEPS',
    'SLOTS',
    'Autotune',
    'Catalog',
    'EvalDevice',
    'Exec',
    'ExecChanges',
    'FeedMode',
    'Field',
    'FieldRecord',
    'Keep',
    'Masks',
    'Part',
    'PartRecord',
    'PartRefRecord',
    'Plan',
    'PlannedRun',
    'Recipe',
    'RecipeDiffRecord',
    'RunSpec',
    'Slot',
    'Slots',
    'TrainError',
    'catalog',
    'matrix',
    'parts',
    'plan',
    'run',
    'scratch',
]
