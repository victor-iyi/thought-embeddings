"""Shared fixtures: the tiny ZuCo-shaped corpus, the logging bridge, a network guard, and a check of records by type."""

import contextlib
import os
import signal
import socket
import threading
import time
import typing
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import UnionType
from typing import Final, Literal, TypeAliasType, Union, get_args, get_origin, get_type_hints, is_typeddict

# Before the package is imported, which would otherwise fill the environment from the developer's `.env`.
os.environ['THE_NO_DOTENV'] = '1'

# A shell that starts the tests in the background (`cmd &` without job control) hands them an ignored SIGINT, and
# Python then never raises `KeyboardInterrupt`: every Ctrl-C test would see its call return instead of stop. Taking
# the default handler back also reaches the interpreters the tests start, since `exec` resets a handled signal.
if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
    signal.signal(signal.SIGINT, signal.default_int_handler)

import pytest  # noqa: E402

import thought_embeddings  # noqa: E402

# Written by `cargo run -p the-data --example zuco_fixture -- bindings/python/tests/fixtures/zuco`; that example's
# docstring gives the formula behind every sample, which the tests check value for value.
CORPUS: Final[Path] = Path(__file__).resolve().parent / 'fixtures' / 'zuco'
"""The two-file synthetic ZuCo-shaped corpus."""

# Written by the independent scipy reader, `uv run --project tools/parity python -m parity <CORPUS>/*.mat --out <here>`;
# `tools/parity/tests` checks that it still writes these exact digests, so a verify that passes against them means the
# Rust parse and the scipy reader agree on every value of the fixture.
PARITY: Final[Path] = Path(__file__).resolve().parent / 'fixtures' / 'zuco-parity'
"""The independent scipy reader's reference digests of `CORPUS`."""


class RefusingProxy:
    """A local HTTP proxy that answers every request `403` and records what was asked of it.

    Pointing `ALL_PROXY` and friends at it keeps every test in the package off the network: a fetch fails at its first
    request, permanently, and the request line shows where it was going.
    """

    def __init__(self, delay: float = 0.0) -> None:
        """Starts listening on a free local port, serving from a daemon thread.

        Args:
            delay (float): Seconds to wait before each answer, for a test of a call that must stay interruptible.
        """
        self.requests: list[str] = []
        self.delay = delay
        self._server = socket.create_server(('127.0.0.1', 0))
        self.url = f'http://127.0.0.1:{self._server.getsockname()[1]}'
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        """Answers each connection with `403 Forbidden` until the socket is closed."""
        while True:
            try:
                connection, _ = self._server.accept()
            except OSError:
                return

            with connection:
                # The whole request head, not one `recv`: a partial read records a cut request line, and closing with
                # unread bytes resets the connection, which the client retries as a transient failure.
                head = b''

                while b'\r\n\r\n' not in head and (chunk := connection.recv(4096)):
                    head += chunk

                self.requests.append(head.split(b'\r\n', 1)[0].decode(errors='replace'))
                time.sleep(self.delay)
                connection.sendall(b'HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')

    def close(self) -> None:
        """Stops accepting connections."""
        self._server.close()


@pytest.fixture(autouse=True)
def proxy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[RefusingProxy]:
    """Routes every HTTP request through a refusing proxy and points `THE_DATA` at a scratch folder.

    Args:
        tmp_path (Path): pytest's per-test scratch directory.
        monkeypatch (pytest.MonkeyPatch): Restores the environment afterwards.

    Yields:
        RefusingProxy: The proxy, whose `requests` show any attempted download.
    """
    refusing = RefusingProxy()

    for name in ('ALL_PROXY', 'HTTPS_PROXY', 'HTTP_PROXY'):
        monkeypatch.setenv(name, refusing.url)

    for name in ('all_proxy', 'https_proxy', 'http_proxy', 'NO_PROXY', 'no_proxy'):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv('THE_DATA', str(tmp_path / 'data'))

    yield refusing

    refusing.close()


@pytest.fixture(scope='session')
def forwarded_logging() -> None:
    """Installs the package's logging, forwarding Rust events to Python's `logging`, once for the whole test session."""
    thought_embeddings.init_logging()


@pytest.fixture
def store(tmp_path: Path) -> thought_embeddings.Store:
    """A fresh store in a scratch directory.

    Args:
        tmp_path (Path): pytest's per-test scratch directory.

    Returns:
        thought_embeddings.Store: An empty store.
    """
    return thought_embeddings.Store(tmp_path / 'store')


# Built once for the whole session: a build is the slow part of a test, and these tests only read what it made.
@pytest.fixture(scope='session')
def zuco_store(tmp_path_factory: pytest.TempPathFactory) -> thought_embeddings.Store:
    """A store holding the fixture corpus, built once and shared: for tests that read it and change nothing in it.

    Args:
        tmp_path_factory (pytest.TempPathFactory): pytest's session-wide scratch directories.

    Returns:
        thought_embeddings.Store: The store, with `source.zuco1` and `dataset.zuco1` pinned.
    """
    shared = thought_embeddings.Store(tmp_path_factory.mktemp('zuco') / 'store')
    thought_embeddings.ingest.build(shared, 'zuco1', CORPUS, jobs=1)

    return shared


# A new object for each test: a `Dataset` keeps its decoded texts and the recordings it opened, which one test must
# not hand to the next.
@pytest.fixture
def zuco(zuco_store: thought_embeddings.Store) -> thought_embeddings.ir.Dataset:
    """The fixture corpus as THE-IR, read afresh from the shared store.

    Args:
        zuco_store (thought_embeddings.Store): The shared store holding the built corpus.

    Returns:
        thought_embeddings.ir.Dataset: The dataset.
    """
    dataset = thought_embeddings.ir.dataset(zuco_store, 'zuco1')

    assert dataset is not None

    return dataset


@pytest.fixture
def demo(tmp_path: Path) -> thought_embeddings.DemoWorkspace:
    """A fresh demo workspace: a catalogue, a registry with the tiny text encoder, and a store holding its datasets.

    Args:
        tmp_path (Path): pytest's per-test scratch directory.

    Returns:
        thought_embeddings.DemoWorkspace: The workspace; enter it with `inside` to read its catalogue and registry.
    """
    return thought_embeddings.demo_workspace(tmp_path / 'demo')


@pytest.fixture(scope='session')
def shared_demo(tmp_path_factory: pytest.TempPathFactory) -> thought_embeddings.DemoWorkspace:
    """A demo workspace built once for the session: for tests that read it and make nothing new in its store.

    Args:
        tmp_path_factory (pytest.TempPathFactory): pytest's session-wide scratch directories.

    Returns:
        thought_embeddings.DemoWorkspace: The workspace.
    """
    return thought_embeddings.demo_workspace(tmp_path_factory.mktemp('shared-demo'))


@dataclass(frozen=True, slots=True)
class Trained:
    """A demo workspace whose first planned run trained to its end.

    Attributes:
        demo: The workspace; enter it with `inside` to read its catalogue and registry.
        store: Its store, which holds the run.
        run: The finished run's key.
    """

    demo: thought_embeddings.DemoWorkspace
    store: thought_embeddings.Store
    run: str


# Trained once for the session on the CPU: the tests that read a finished run share it, and add to its store only
# what they are testing (embeddings, which a second call finds).
@pytest.fixture(scope='session')
def trained(tmp_path_factory: pytest.TempPathFactory) -> Trained:
    """A demo workspace with the first run of its `demo` plan trained to its end, through the tests' own helper.

    Args:
        tmp_path_factory (pytest.TempPathFactory): pytest's session-wide scratch directories.

    Returns:
        Trained: The workspace, its store and the run's key.
    """
    demo = thought_embeddings.demo_workspace(tmp_path_factory.mktemp('trained'))
    store = thought_embeddings.Store(demo.store)

    with inside(demo):
        run = thought_embeddings._native.nn._train_demo(store, demo.experiment, demo.dataset, device='flex')

    return Trained(demo=demo, store=store, run=run)


def inside(demo: thought_embeddings.DemoWorkspace) -> contextlib.AbstractContextManager[None]:
    """Works inside the demo workspace, where the catalogue and the registry are found from the working directory.

    Args:
        demo (thought_embeddings.DemoWorkspace): The workspace.

    Returns:
        contextlib.AbstractContextManager[None]: A context that changes the working directory and restores it.
    """
    return contextlib.chdir(demo.root)


@contextlib.contextmanager
def ticking() -> Generator[Callable[[], int]]:
    """Counts in a Python thread while the body runs: a call that holds the interpreter lock stops the count.

    Yields:
        Callable[[], int]: Reads how many times the thread has counted so far.
    """
    ticks = [0]
    stop = threading.Event()

    def count() -> None:
        """Counts until stopped."""
        while not stop.is_set():
            ticks[0] += 1

    thread = threading.Thread(target=count, daemon=True)
    thread.start()

    # The thread has started counting before the body begins, so a count that stops is the body's doing.
    while ticks[0] == 0:
        time.sleep(0.001)

    try:
        yield lambda: ticks[0]
    finally:
        stop.set()
        thread.join()


def literal(alias: object) -> tuple[str, ...]:
    """The values of a `type X = Literal[...]` alias.

    Args:
        alias (object): The alias.

    Returns:
        tuple[str, ...]: Its values, in order.
    """
    return typing.get_args(typing.cast('typing.TypeAliasType', alias).__value__)


def all_recordings(dataset: thought_embeddings.ir.Dataset) -> list[thought_embeddings.ir.Recording]:
    """Opens every recording of a dataset.

    Args:
        dataset (thought_embeddings.ir.Dataset): The dataset.

    Returns:
        list[thought_embeddings.ir.Recording]: Its recordings, in index order.
    """
    return [dataset.recording(index) for index in range(len(dataset.recordings))]


def typed_dict_mismatches(value: object, hint: type, at: str) -> list[str]:
    """Where a value departs from a `TypedDict`: it must hold exactly the declared keys, each of its declared type.

    Args:
        value (object): The value, as the binding returned it.
        hint (type): The `TypedDict`.
        at (str): Where the value sits, for the messages.

    Returns:
        list[str]: One line per departure; empty when the value fits.
    """
    if not isinstance(value, dict):
        return [f'{at}: {type(value).__name__} is not a dict']

    declared = hint.__required_keys__ | hint.__optional_keys__  # pyright: ignore[reportAttributeAccessIssue]
    missing = sorted(hint.__required_keys__ - value.keys())  # pyright: ignore[reportAttributeAccessIssue]
    extra = sorted(value.keys() - declared)
    found = [f'{at}: missing {missing}, unexpected {extra}'] if missing or extra else []
    fields = get_type_hints(hint)

    return found + [
        line for key in sorted(value.keys() & declared) for line in mismatches(value[key], fields[key], f'{at}.{key}')
    ]


def container_mismatches(value: object, hint: object, at: str) -> list[str]:
    """Where a value departs from `list[X]` or `dict[K, V]`: the container, then each item.

    Args:
        value (object): The value, as the binding returned it.
        hint (object): The `list` or `dict` type.
        at (str): Where the value sits, for the messages.

    Returns:
        list[str]: One line per departure; empty when the value fits.
    """
    kind = get_origin(hint)

    if not isinstance(value, kind):  # pyright: ignore[reportArgumentType]
        return [f'{at}: {type(value).__name__} is not a {kind.__name__}']  # pyright: ignore[reportOptionalMemberAccess]

    if isinstance(value, list):
        (item,) = get_args(hint)

        return [line for index, entry in enumerate(value) for line in mismatches(entry, item, f'{at}[{index}]')]

    key_type, item = get_args(hint)

    return [
        line
        for key, entry in value.items()  # pyright: ignore[reportAttributeAccessIssue]
        for line in mismatches(key, key_type, f'{at} key') + mismatches(entry, item, f'{at}[{key!r}]')
    ]


def mismatches(value: object, hint: object, at: str = 'record') -> list[str]:
    """Where a value the binding returned departs from the type that names it, walking every nested record.

    A `TypedDict` must hold exactly its declared keys (no more, no fewer); a union must match one of its members, a
    `Literal` one of its values, a list or dict each of its items.

    Args:
        value (object): The value, as the binding returned it.
        hint (object): The type the stubs give it.
        at (str): Where the value sits, for the messages.

    Returns:
        list[str]: One line per departure; empty when the value fits.
    """
    origin = get_origin(hint)

    if isinstance(hint, TypeAliasType):
        found = mismatches(value, hint.__value__, at)
    elif is_typeddict(hint):
        found = typed_dict_mismatches(value, hint, at)  # pyright: ignore[reportArgumentType]
    elif origin is Union or isinstance(hint, UnionType):
        members = [mismatches(value, member, at) for member in get_args(hint)]
        found = [] if any(not member for member in members) else min(members, key=len)
    elif origin is Literal:
        found = [] if value in get_args(hint) else [f'{at}: {value!r} is not one of {get_args(hint)}']
    elif origin in (list, dict):
        found = container_mismatches(value, hint, at)
    elif hint is None or hint is type(None):
        found = [] if value is None else [f'{at}: {value!r} is not None']
    else:
        # A bool is an int to Python, but a record never holds one where a number belongs; an int is a float there.
        number = isinstance(value, int) and not isinstance(value, bool)
        fits = (hint is float and (number or isinstance(value, float))) or (hint is int and number)
        fits = fits or (hint not in (int, float) and isinstance(value, hint))  # pyright: ignore[reportArgumentType]
        found = [] if fits else [f'{at}: {value!r} is not {hint}']

    return found
