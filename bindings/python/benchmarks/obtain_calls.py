"""The crossings of getting two datasets and a model: three calls in series against one `the.obtain`.

The row `obtain/2ds-1model`. It never downloads: every request goes to a proxy on a local port nothing listens on,
and each call is caught where it raises. The row counts crossings only; the legs' timing is a Rust row.
"""

import contextlib
import os
import socket
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from tally import Scenario, Tally, timed

import the

NAME: Final[str] = 'obtain/2ds-1model'
"""The row's name in the output."""

DATASETS: Final[tuple[str, ...]] = ('zuco1', 'zuco2')
"""The datasets both forms ask for."""

MODEL: Final[str] = 'tiny-bert'
"""The model both forms ask for: the demo registry's, absent from the scratch store."""


@dataclass(frozen=True, slots=True)
class State:
    """A workspace whose registry names the model, and an empty store.

    Attributes:
        root: The workspace folder.
        store: An empty store, so every leg would download.
    """

    root: Path
    store: the.Store


def refused_port() -> str:
    """A local proxy URL on a port nothing listens on, so a request fails at once without leaving the machine.

    Returns:
        str: The URL.
    """
    with socket.create_server(('127.0.0.1', 0)) as server:
        port = server.getsockname()[1]

    return f'http://127.0.0.1:{port}'


def prepare(folder: Path) -> State:
    """Writes the demo workspace, an empty store and a scratch `THE_DATA`, and points every request at a refused port.

    Args:
        folder (Path): Where to write the workspace.

    Returns:
        State: The workspace and the empty store.
    """
    proxy = refused_port()

    for name in ('ALL_PROXY', 'HTTPS_PROXY', 'HTTP_PROXY'):
        os.environ[name] = proxy

    for name in ('all_proxy', 'https_proxy', 'http_proxy', 'NO_PROXY', 'no_proxy'):
        os.environ.pop(name, None)

    os.environ['THE_DATA'] = str(folder / 'data')
    demo = the.demo_workspace(folder / 'demo')

    return State(root=demo.root, store=the.Store(folder / 'store'))


def attempt(call: Callable[[], object]) -> None:
    """Calls `call`, which fails at its first request; the failure is the expected outcome here.

    Args:
        call (Callable[[], object]): A function of no arguments.
    """
    with contextlib.suppress(Exception):
        call()


def measure(state: State, tally: Tally) -> None:
    """Asks for the datasets and the model in three calls in series, then in one `the.obtain`.

    Args:
        state (State): What `prepare` made.
        tally (Tally): Where the calls are counted, under their own names.
    """
    del tally

    with contextlib.chdir(state.root):
        for dataset in DATASETS:
            attempt(lambda dataset=dataset: the.ingest.build(state.store, dataset, fetch=True))

        attempt(lambda: the.models.fetch(state.store, MODEL))
        attempt(lambda: the.obtain(state.store, datasets=DATASETS, models=[MODEL]))


SCENARIO: Final[Scenario] = Scenario(
    NAME,
    lambda folder, tally, profile: timed(prepare, measure, folder, tally, profile=profile),
)
"""The script as the probe runs it."""
