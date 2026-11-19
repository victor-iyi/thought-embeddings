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

`init_logging` forwards the Rust crates' events to the Python logger `thought_embeddings`; `crates` lists where every
crate stands; `demo_workspace` writes a small workspace of synthetic data in which models, text targets, plans and
runs work with no download. Importing the package fills `os.environ` from the workspace's `.env` for every `THE_*`
variable the environment lacks or holds empty, and nothing else; a malformed file raises `OSError`.

Example:
    >>> import tempfile
    >>> import thought_embeddings
    >>> store = thought_embeddings.Store(tempfile.mkdtemp())
    >>> store.put_bytes('demo.note', 'note.txt', b'hello')[1]
    'created'
"""

import os
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

from ._native import CrateStatus, __version__, _dotenv_values, crates, init_logging
from ._native import demo_workspace as _demo_workspace

# Before the subpackages, so any default they read already sees `.env`. Empty counts as unset, as the Rust readers
# treat it; assigning `os.environ` also calls `putenv`, so the native code sees the same values.
for _name, _value in _dotenv_values():
    if _value and not os.environ.get(_name):
        os.environ[_name] = _value

from . import compute, dash, data, ingest, ir, models, nn, runs, store, text, train, verdict, view, weights  # noqa: E402
from .store import Artifact, Store, StoreError, StoreStatus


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


def demo_workspace(root: str | PathLike[str]) -> DemoWorkspace:
    """Writes a small workspace of synthetic data in which models, text targets and plans work, with no download.

    The folder gets a catalogue with the experiments `demo` and `demo-trials`, a registry with the tiny text encoder
    `tiny-bert`, and a store holding the datasets `demo` and `demo-trials` and the model's files. The catalogue and
    the registry are found from the working directory, so work inside the workspace (`contextlib.chdir`) and pass
    its store.

    Args:
        root (str | PathLike[str]): The folder to make the workspace in; created if needed.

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
    record = _demo_workspace(Path(root))

    return DemoWorkspace(
        root=Path(record['root']),
        store=Path(record['store']),
        model=record['model'],
        experiment=record['experiment'],
        dataset=record['dataset'],
        trials=record['trials'],
    )


__all__ = [
    'Artifact',
    'CrateStatus',
    'DemoWorkspace',
    'Store',
    'StoreError',
    'StoreStatus',
    '__version__',
    'compute',
    'crates',
    'dash',
    'data',
    'demo_workspace',
    'ingest',
    'init_logging',
    'ir',
    'models',
    'nn',
    'runs',
    'store',
    'text',
    'train',
    'verdict',
    'view',
    'weights',
]
