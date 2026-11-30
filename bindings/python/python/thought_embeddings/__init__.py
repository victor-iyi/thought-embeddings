"""thought_embeddings: thought embeddings from brain recordings, built natively in Rust.

The heavy lifting lives in the Rust crates; this package exposes them by area, so the Python API and the `the` command
line never diverge:

- `thought_embeddings.store`: the content-addressed store (`Store`, `Artifact`, `StoreError`, `StoreStatus`), also
  importable from `thought_embeddings`.
- `thought_embeddings.ingest`: the engine, for any dataset: fetch its files, build it into the store once (native
  parse, lowering to THE-IR), verify its parse.
- `thought_embeddings.ir`: THE-IR, the dataset-agnostic representation every later stage reads, as NumPy arrays
  without copying.
- `thought_embeddings.view`: views over THE-IR for any dataset (epochs, masks, splits, frames, fitted transforms,
  packed batches), every table a NumPy array without a copy.
- `thought_embeddings.verdict`: embeddings scored on a gallery, every metric carrying its interval, chance level,
  basis and brain-free floors.
- `thought_embeddings.compute`: the devices this build can open, and one resolved by name.
- `thought_embeddings.models`: the model registry and each model's Hub files as store artifacts.
- `thought_embeddings.text`: text targets, piece counts, embeddings and token ids of a registry model.
- `thought_embeddings.nn`: what a recipe's model costs in closed form, and a finished run's held-out embeddings.
- `thought_embeddings.weights`: the weight containers, what a file holds, and its tensors read back.
- `thought_embeddings.train`: the parts a recipe is made of, recipes, the catalogue, plans, one run and the run
  matrix, training on a thread of the extension.
- `thought_embeddings.runs`: the runs a store knows, each read afresh, steered by requests, with its events, series,
  validation scorecards and held-out report.
- `thought_embeddings.dash`: the dashboard served from this process, a snapshot of it as one file, and the score
  bars a notebook draws.
- `thought_embeddings.data`: readers of what only one dataset, or one family of datasets, has: `zuco` reads the L2
  files ZuCo 1.0 and ZuCo 2.0 share, and `zuco1` and `zuco2` bind it to one corpus each.

- `thought_embeddings.aio`: the awaitable form of every long call, with the same arguments and results, holding no
  thread while it waits.

`init_logging` forwards the Rust crates' events to the Python logger `thought_embeddings`; `Cancel` stops the long
calls it is passed to as `cancel=`, and a `Task` is what a `start_<name>` form returns; `demo_workspace` writes a
small workspace of synthetic data in which models, text targets, plans and runs work with no download; `obtain`
fetches (and builds) datasets and fetches models in one call, on one network budget. Importing the package fills
`os.environ` from the workspace's `.env` for every `THE_*` variable the environment lacks or holds empty, and nothing
else; a malformed file raises `OSError`.

Example:
    >>> import tempfile
    >>> import thought_embeddings
    >>> store = thought_embeddings.Store(tempfile.mkdtemp())
    >>> store.put_bytes('demo.note', 'note.txt', b'hello')[1]
    'created'
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TypedDict

from . import _native
from ._native import Cancel, LogLevel, Task, __version__, _dotenv_values, init_logging

# Before the subpackages, so any default they read already sees `.env`. Empty counts as unset, as the Rust readers
# treat it; assigning `os.environ` also calls `putenv`, so the native code sees the same values.
for _name, _value in _dotenv_values():
    if _value and not os.environ.get(_name):
        os.environ[_name] = _value

from . import compute, dash, data, ingest, ir, models, nn, runs, store, text, train, verdict, view, weights  # noqa: E402
from .ingest import BuildRecord, FetchSummary  # noqa: E402
from .ingest.build import _index  # noqa: E402
from .ingest.source import FetchRecord, _fetch_summary  # noqa: E402
from .ir import Dataset  # noqa: E402
from .models import ModelState, ModelStateRecord  # noqa: E402
from .store import Artifact, Json, Key, Outcome, Store, StoreError, StoreStatus, Verification  # noqa: E402


class DemoWorkspaceRecord(TypedDict):
    """What the native `demo_workspace` returns, every key of it: what `DemoWorkspace` is read from.

    Attributes:
        root (str): The workspace's folder.
        store (str): The store inside it.
        model (str): The registry's one model.
        experiment (str): The catalogue's experiment on `dataset`.
        dataset (str): The dataset of readers.
        trials (str): The second experiment and its dataset.

    Example:
        >>> import tempfile
        >>> record: DemoWorkspaceRecord = _native.demo_workspace(tempfile.mkdtemp())
        >>> record['model'], record['experiment']
        ('tiny-bert', 'demo')
    """

    root: str
    store: str
    model: str
    experiment: str
    dataset: str
    trials: str


class ObtainedDatasetRecord(TypedDict):
    """One dataset of an `ObtainRecord`: its fetch, and its build when one was asked for.

    Attributes:
        id (str): The dataset's id.
        fetched (FetchRecord): Its fetch, as the native `ingest.fetch` returns it.
        built (BuildRecord | None): Its build with its dataset index, as the native `ingest.build` returns it; None
            when `obtain` was asked not to build.

    Example:
        >>> fetched: FetchRecord = {
        ...     'root': 'data/demo', 'downloaded': 0, 'transferred': 0, 'seconds': 0.0, 'files': [], 'leftovers': []
        ... }
        >>> entry: ObtainedDatasetRecord = {'id': 'demo', 'fetched': fetched, 'built': None}
        >>> entry['built'] is None
        True
    """

    id: str
    fetched: FetchRecord
    built: BuildRecord | None


class ObtainRecord(TypedDict):
    """What the native `obtain` returns, every key of it: what `Obtained` is read from.

    Attributes:
        datasets (list[ObtainedDatasetRecord]): One entry per dataset id, in order.
        models (list[ModelStateRecord]): One state per model name, in order.

    Example:
        >>> record: ObtainRecord = {'datasets': [], 'models': []}
        >>> _obtained(record)
        Obtained(datasets=(), models=())
    """

    datasets: list[ObtainedDatasetRecord]
    models: list[ModelStateRecord]


@dataclass(frozen=True, slots=True)
class DemoWorkspace:
    """A workspace of synthetic data, written by `demo_workspace`.

    Attributes:
        root: The workspace's folder: it holds `experiments/catalog.toml`, so it is a workspace.
        store: The store inside it, holding the datasets and the model's files.
        model: The registry's one model, a tiny text encoder.
        experiment: The catalogue's experiment on `dataset`.
        dataset: The dataset of readers, with words and gaze.
        trials: The second experiment and its dataset, of trials with class labels and no words.
    """

    root: Path
    store: Path
    model: str
    experiment: str
    dataset: str
    trials: str


def demo_workspace(root: str | PathLike[str], *, cancel: Cancel | None = None) -> DemoWorkspace:
    """Writes a small workspace of synthetic data in which models, text targets and plans work, with no download.

    The folder gets a catalogue with the experiments `demo` and `demo-trials`, a registry with the tiny text encoder
    `tiny-bert`, and a store holding the datasets `demo` and `demo-trials` and the model's files. The catalogue and
    the registry are found from the working directory, so work inside the workspace (`contextlib.chdir`) and pass
    its store.

    Args:
        root (str | PathLike[str]): The folder to make the workspace in; created if needed.
        cancel (Cancel | None): The flag the call runs under; the writer is short and runs to its end.

    Returns:
        DemoWorkspace: Where everything is.

    Raises:
        OSError: A file or folder could not be written.
        StoreError: The store failed.
        KeyboardInterrupt: The work was interrupted.

    Example:
        >>> import tempfile
        >>> import thought_embeddings
        >>> demo = thought_embeddings.demo_workspace(tempfile.mkdtemp())
        >>> (demo.root / 'experiments' / 'catalog.toml').is_file(), demo.model
        (True, 'tiny-bert')
    """
    record = _native.demo_workspace(Path(root), cancel=cancel)

    return DemoWorkspace(
        root=Path(record['root']),
        store=Path(record['store']),
        model=record['model'],
        experiment=record['experiment'],
        dataset=record['dataset'],
        trials=record['trials'],
    )


@dataclass(frozen=True, slots=True)
class ObtainedDataset:
    """What `obtain` did for one dataset: its fetch, and the dataset it built.

    Attributes:
        id: The dataset's id.
        fetched: Its fetch, as `ingest.fetch` returns it.
        dataset: The dataset as `ingest.build` returns it, or None when `obtain` was asked not to build.
    """

    id: str
    fetched: FetchSummary
    dataset: Dataset | None


@dataclass(frozen=True, slots=True)
class Obtained:
    """What `obtain` did: each dataset in the order given, and each model's state after its fetch.

    Attributes:
        datasets: One entry per dataset id, in order.
        models: One state per model name, in order, as `models.fetch` returns it.
    """

    datasets: tuple[ObtainedDataset, ...]
    models: tuple[ModelState, ...]


def _obtained(record: ObtainRecord) -> Obtained:
    """Reads the record `obtain` returns.

    Args:
        record (ObtainRecord): The record.

    Returns:
        Obtained: What was obtained.
    """
    datasets = []

    for dataset in record['datasets']:
        built = dataset['built']

        datasets.append(
            ObtainedDataset(
                id=dataset['id'],
                fetched=_fetch_summary(dataset['fetched']),
                dataset=None if built is None else Dataset._from(_index(built)),
            )
        )

    models = tuple(ModelState._from(state) for state in record['models'])

    return Obtained(datasets=tuple(datasets), models=models)


def obtain(  # noqa: PLR0913
    store: Store,
    *,
    datasets: Sequence[str] = (),
    models: Sequence[str] = (),
    build: bool = True,
    token: str | None = None,
    cancel: Cancel | None = None,
) -> Obtained:
    """Fetches (and builds) some datasets and fetches some models, in one call on one network budget.

    Every id and name is looked up before the first request, so an unknown one sends nothing; an id or name given
    twice is obtained once. The datasets and the models download side by side, each dataset building as its files
    land. Ctrl-C stops the call with the finished files kept, and a rerun resumes after them.

    Args:
        store (Store): The store everything becomes artifacts of.
        datasets (Sequence[str]): The dataset ids, such as `'zuco1'`.
        models (Sequence[str]): The model names, as the registry lists them.
        build (bool): Build each dataset as its files land.
        token (str | None): A Hub access token for a gated model; `THE_HF_TOKEN` when None.
        cancel (Cancel | None): Stops the call when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Obtained: Each dataset's fetch and build, and each model's state.

    Raises:
        IngestError: A dataset id has no adapter, or its fetch or build failed.
        ModelError: A model is unknown, or its fetch failed.
        StoreError: The store failed, or the call was stopped.
        KeyboardInterrupt: The call was interrupted.

    Example:
        >>> import tempfile
        >>> import thought_embeddings
        >>> thought_embeddings.obtain(thought_embeddings.Store(tempfile.mkdtemp()))
        Obtained(datasets=(), models=())
    """
    record = _native.obtain(
        store, datasets=list(datasets), models=list(models), build=build, token=token, cancel=cancel
    )

    return _obtained(record)


# Last: the awaitable forms copy the sync wrappers above and import them from their modules.
from . import aio  # noqa: E402

__all__ = [
    'Artifact',
    'Cancel',
    'DemoWorkspace',
    'DemoWorkspaceRecord',
    'Json',
    'Key',
    'LogLevel',
    'ObtainRecord',
    'Obtained',
    'ObtainedDataset',
    'ObtainedDatasetRecord',
    'Outcome',
    'Store',
    'StoreError',
    'StoreStatus',
    'Task',
    'Verification',
    '__version__',
    'aio',
    'compute',
    'dash',
    'data',
    'demo_workspace',
    'ingest',
    'init_logging',
    'ir',
    'models',
    'nn',
    'obtain',
    'runs',
    'store',
    'text',
    'train',
    'verdict',
    'view',
    'weights',
]
