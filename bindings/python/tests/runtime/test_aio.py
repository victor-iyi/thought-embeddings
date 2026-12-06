"""Tests for `the.aio`, awaited runs and followed events, `Run.read`, `Events.table` and `the.obtain`."""

import annotationlib
import asyncio
import contextlib
import doctest
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import FrameType, ModuleType
from typing import Final, cast

import pytest
from conftest import CORPUS, RefusingProxy, Trained, inside

import the
import thought_embeddings
from thought_embeddings import _native

TESTS: Final[Path] = Path(__file__).resolve().parents[1]
"""This folder, which a child process puts on its path to reach `conftest`."""

TOOL: Final[Path] = TESTS.parent / 'tools' / 'aio-gen' / 'aio_gen.py'
"""The renderer of `the.aio`."""

AWAITED_FOREIGN_RUNS: Final[int] = 200
"""The run handles the one-watcher test awaits together."""

DELAY: Final[float] = 5.0
"""Seconds a child's proxy waits before it answers, so a request stays in flight until it is stopped."""

PATIENCE: Final[float] = 300.0
"""Seconds a child process may take before the test calls it hung."""

LONG: Final[int] = 2000
"""Epochs of a scratch run that must still be training while a test looks at it."""


def tool() -> ModuleType:
    """The renderer, loaded from its path.

    Returns:
        ModuleType: The module.
    """
    spec = importlib.util.spec_from_file_location('aio_gen', TOOL)

    assert spec is not None and spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    sys.modules['aio_gen'] = module
    spec.loader.exec_module(module)

    return module


def entries() -> list[tuple[str, str, str, str, str]]:
    """Every awaitable call the native module lists.

    Returns:
        list[tuple[str, str, str, str, str]]: `(module, name, sync, native, form)` each.
    """
    return list(_native.AWAITABLES)


def native_of(module: str) -> object:
    """The native submodule of an area, or the native module for the top level.

    Args:
        module (str): The area.

    Returns:
        object: The module.
    """
    return getattr(_native, module) if module else _native


def public_of(module: str) -> object:
    """The public module of an area, or the package for the top level.

    Args:
        module (str): The area.

    Returns:
        object: The module.
    """
    return getattr(thought_embeddings, module) if module else thought_embeddings


def awaitable_of(module: str, name: str) -> Callable[..., object]:
    """The `the.aio` function of an entry.

    Args:
        module (str): The area.
        name (str): The name in `the.aio`.

    Returns:
        Callable[..., object]: The coroutine function.
    """
    area = getattr(the.aio, module) if module else the.aio

    return getattr(area, name)


def long_spec(demo: the.DemoWorkspace, seed: int = 1) -> the.train.RunSpec:
    """A scratch run of the demo experiment long enough to still be training while a test looks at it.

    Args:
        demo (the.DemoWorkspace): The workspace, whose catalogue is read from the working directory.
        seed (int): The run's seed.

    Returns:
        the.train.RunSpec: The spec.
    """
    recipe = the.train.catalog().recipe('demo').replace({'budget.epochs': LONG})

    return the.train.scratch(recipe, dataset='demo', held_out='S1', seed=seed)


def live(demo: the.DemoWorkspace, store: the.Store, seed: int = 1) -> the.runs.Run:
    """Starts a long scratch run and returns once it has written its first update.

    Args:
        demo (the.DemoWorkspace): The workspace.
        store (the.Store): Its store.
        seed (int): The run's seed.

    Returns:
        the.runs.Run: The run, training.
    """
    run = the.train.run(store, long_spec(demo, seed), device='flex', evaluate=False, wait=False)
    next(iter(run.events(kinds=['scalars'], follow=True, timeout=120)))

    return run


def run_child(script: str, environment: dict[str, str] | None = None) -> dict[str, object]:
    """Runs `script` in a fresh interpreter and returns the JSON object it printed last.

    Args:
        script (str): The Python source.
        environment (dict[str, str] | None): Variables to set beside the test's own.

    Returns:
        dict[str, object]: The child's report.
    """
    child = {name: value for name, value in os.environ.items() if name != 'THE_LOG'} | (environment or {})

    done = subprocess.run(
        [sys.executable, '-c', script], capture_output=True, text=True, check=False, env=child, timeout=PATIENCE
    )

    assert done.returncode == 0, done.stderr

    return json.loads(done.stdout.strip().splitlines()[-1])


# A child's own slow proxy, set before its first request: the client reads the proxy variables once per process.
PROXIED: Final[str] = """
import asyncio, contextlib, json, os, sys, threading, time
sys.path.insert(0, {tests!r})
from conftest import RefusingProxy
proxy = RefusingProxy(delay={delay})
for name in ('ALL_PROXY', 'HTTPS_PROXY', 'HTTP_PROXY'):
    os.environ[name] = proxy.url
for name in ('all_proxy', 'https_proxy', 'http_proxy', 'NO_PROXY', 'no_proxy'):
    os.environ.pop(name, None)
os.environ['THE_STORE'] = os.path.join({scratch!r}, 'default')
import the


def when_asked(then):
    def watch():
        while not proxy.requests:
            time.sleep(0.01)
        then()

    threading.Thread(target=watch, daemon=True).start()
"""
"""The start of a child script whose requests reach a slow refusing proxy."""


@dataclass(frozen=True, slots=True)
class Planned:
    """A demo workspace whose first planned run trained and was scored.

    Attributes:
        demo: The workspace.
        store: Its store.
        plan: The plan.
        run: The finished run.
    """

    demo: the.DemoWorkspace
    store: the.Store
    plan: the.train.Plan
    run: the.runs.Run


@pytest.fixture(scope='module')
def planned(tmp_path_factory: pytest.TempPathFactory) -> Planned:
    """One planned run of the demo experiment, trained and evaluated.

    Args:
        tmp_path_factory (pytest.TempPathFactory): pytest's session-wide scratch directories.

    Returns:
        Planned: The workspace, its store, the plan and the run.
    """
    demo = the.demo_workspace(tmp_path_factory.mktemp('aio-planned'))
    store = the.Store(demo.store)

    with inside(demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[1])
        run = the.train.run(store, plan[0], device='flex')

    return Planned(demo=demo, store=store, plan=plan, run=run)


def fired() -> the.Cancel:
    """A `Cancel` already fired.

    Returns:
        the.Cancel: The flag.
    """
    cancel = the.Cancel()
    cancel.cancel()

    return cancel


# -- cancel= on runs and models ---------------------------------------------------------------------------------------


# One call per child: the child's proxy answers one connection at a time, and the client reads the proxy once.
STOPPED: Final[dict[str, str]] = {
    'fetch': "the.models.fetch(store, 'tiny-bert', cancel=cancel)",
    'pin': "the.models.pin('tiny-bert', cancel=cancel)",
}
"""Each network call of `models`, as a child script calls it."""


@pytest.mark.parametrize('name', sorted(STOPPED))
def test_models_calls_stop_on_a_fired_cancel(name: str, tmp_path: Path, shared_demo: the.DemoWorkspace) -> None:
    """`models.fetch` and `models.pin` stop at once when their `Cancel` fires mid-request; `verify` before its work."""
    script = (
        PROXIED.format(tests=str(TESTS), delay=DELAY, scratch=str(tmp_path))
        + f"""
store = the.Store({str(tmp_path / 'store')!r})
cancel = the.Cancel()

with contextlib.chdir({str(shared_demo.root)!r}):
    when_asked(cancel.cancel)
    started = time.monotonic()

    try:
        {STOPPED[name]}
        raised = None
    except Exception as error:
        raised = type(error).__name__

print(json.dumps({{'raised': raised, 'seconds': time.monotonic() - started, 'asked': len(proxy.requests)}}))
"""
    )

    outcome = run_child(script)

    assert outcome['asked'] == 1, 'the call reached the proxy before it was stopped'
    assert outcome['raised'] in {'StoreError', 'ModelError'}, outcome
    assert cast('float', outcome['seconds']) < DELAY, 'stopped before the proxy answered'

    store = the.Store(shared_demo.store)

    with inside(shared_demo), pytest.raises(the.StoreError, match='cancel'):
        the.models.verify(store, 'tiny-bert', cancel=fired())


def model_folder(demo: the.DemoWorkspace, folder: Path) -> Path:
    """The demo model's files copied out of its store into a folder, at the paths the registry lists.

    Args:
        demo (the.DemoWorkspace): The workspace whose store holds the files.
        folder (Path): Where to put them.

    Returns:
        Path: The folder.
    """
    store = the.Store(demo.store)

    with inside(demo):
        state = the.models.status(store, 'tiny-bert')

    for file in state.files:
        assert file.key is not None

        artifact = store.artifact(file.key)

        assert artifact is not None

        target = folder / file.path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(artifact.path(artifact.files[0]), target)

    return folder


def test_add_is_cancellable(tmp_path: Path, shared_demo: the.DemoWorkspace) -> None:
    """`models.add` under a fired `Cancel` publishes nothing and raises the store's cancellation; unfired it imports."""
    folder = model_folder(shared_demo, tmp_path / 'files')
    store = the.Store(tmp_path / 'store')

    with inside(shared_demo):
        with pytest.raises(the.StoreError, match='cancel'):
            the.models.add(store, 'tiny-bert', folder, cancel=fired())

        assert the.models.status(store, 'tiny-bert').missing == 3
        assert the.models.add(store, 'tiny-bert', folder, cancel=the.Cancel()).complete


# -- the list, the renderer and the.aio -------------------------------------------------------------------------------


def sync_and_start(module: str, sync: str, native: str) -> tuple[Callable[..., object], Callable[..., object]]:
    """The native call of an entry and its `start_` twin; a method's are the class's.

    Args:
        module (str): The area.
        sync (str): The sync name.
        native (str): The native call.

    Returns:
        tuple[Callable[..., object], Callable[..., object]]: The native call and its twin.
    """
    owner, _, _ = sync.rpartition('.')
    holder = getattr(native_of(module), owner) if owner else native_of(module)

    return getattr(holder, native), getattr(holder, f'start_{native}')


@pytest.mark.parametrize('entry', entries(), ids=lambda entry: f'{entry[0]}.{entry[1]}')
def test_every_awaitable_has_a_start_twin_and_a_cancel_keyword(entry: tuple[str, str, str, str, str]) -> None:
    """Each listed native call has a `start_` twin with its very signature, and both take a keyword-only `cancel`."""
    module, _, sync, native, form = entry
    call, start = sync_and_start(module, sync, native)

    assert form in {'core', 'thread', 'either'}
    assert start.__text_signature__ == call.__text_signature__  # type: ignore[attr-defined]

    for function in (call, start):
        parameter = inspect.signature(function).parameters['cancel']

        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is None


def test_every_aio_module_is_the_text_rendered_from_the_list() -> None:
    """Each module of `the.aio` and each of its typing shells is exactly what the renderer writes for it."""
    renderer = tool()
    command = f'cd bindings/python && {renderer.COMMAND}'

    # Rendered once: each render runs the formatter, and the same texts serve both checks.
    files = dict(renderer.expected())

    for path, text in files.items():
        assert path.is_file(), f'{path} is missing; run `{command}`'

        if path.read_text() != text:
            print(f'--- expected {path} ---\n{text}')

        assert path.read_text() == text, f'{path} is stale; run `{command}`'

    assert renderer.stale(files) == [], f'a rendered file no entry asks for; run `{command}`'


def native_start_forms() -> set[tuple[str, str, str]]:
    """Every native `start_` call, at module level and on classes, as its area, its class (or '') and its native name.

    Returns:
        set[tuple[str, str, str]]: The forms found.
    """
    areas = [''] + [name for name in dir(_native) if isinstance(getattr(_native, name), ModuleType)]
    found: set[tuple[str, str, str]] = set()

    for area in areas:
        holder = native_of(area)
        owners = [('', holder)] + [(name, value) for name, value in vars(holder).items() if isinstance(value, type)]

        for owner, value in owners:
            for name in vars(value):
                if name.startswith('start_'):
                    found.add((area, owner, name.removeprefix('start_')))

    return found


def test_every_native_start_form_is_listed_among_the_awaitables() -> None:
    """No `start_` call ships without an entry of the awaitables list, so none lacks its name in `the.aio`."""
    listed = {(module, sync.rpartition('.')[0], native) for module, _, sync, native, _ in entries()}

    assert native_start_forms() - listed == set()


def comparable(function: Callable[..., object], *, receiver: bool) -> list[tuple[str, object, object]]:
    """A signature's parameters as kind and default, the receiver's name left out.

    Note:
        Annotations are read as forward references: a name imported for type checkers alone is not bound at run time.

    Args:
        function (Callable[..., object]): The function.
        receiver (bool): Whether its first parameter is a receiver, compared by kind only.

    Returns:
        list[tuple[str, object, object]]: Each parameter's name, kind and default.

    Example:
        >>> def method(self, key: str, *, cancel: object = None) -> None: ...
        >>> [(name, kind.name) for name, kind, _ in comparable(method, receiver=True)]
        [('receiver', 'POSITIONAL_OR_KEYWORD'), ('key', 'POSITIONAL_OR_KEYWORD'), ('cancel', 'KEYWORD_ONLY')]
    """
    signature = inspect.signature(function, annotation_format=annotationlib.Format.FORWARDREF)
    parameters = list(signature.parameters.values())
    rows: list[tuple[str, object, object]] = [
        (parameter.name, parameter.kind, parameter.default) for parameter in parameters
    ]

    if receiver:
        rows[0] = ('receiver', rows[0][1], rows[0][2])

    return rows


def stub_defaults(module: str, sync: str) -> dict[str, object]:
    """The defaults the generated stub gives the native function or method `sync` of an area, by parameter.

    Note:
        PyO3 spells only a literal default at run time; a typed one (`device = DeviceName::AUTO`) reads `...` there,
        while the stub carries its Python value, which the rendered awaitable copies.

    Args:
        module (str): The area, `''` for the native module itself.
        sync (str): The function, or `Class.method`.

    Returns:
        dict[str, object]: Each parameter with a literal default in the stub, and that default.

    Example:
        >>> stub_defaults('compute', 'resolve')
        {'device': 'auto'}
    """
    import ast  # noqa: PLC0415 -- only this helper parses stubs

    stub = Path(thought_embeddings._native.__file__).parent / '_native' / f'{module or "__init__"}.pyi'
    owner, _, name = sync.rpartition('.')
    scope: list[ast.stmt] = ast.parse(stub.read_text()).body

    if owner:
        scope = next(node.body for node in scope if isinstance(node, ast.ClassDef) and node.name == owner)

    function = next(node for node in scope if isinstance(node, ast.FunctionDef) and node.name == name)
    arguments = function.args
    positional = arguments.posonlyargs + arguments.args
    pairs = list(zip(positional[len(positional) - len(arguments.defaults) :], arguments.defaults, strict=True))
    pairs += [(a, d) for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True) if d is not None]

    return {argument.arg: default.value for argument, default in pairs if isinstance(default, ast.Constant)}


def with_stub_defaults(
    rows: list[tuple[str, object, object]], module: str, sync: str
) -> list[tuple[str, object, object]]:
    """`rows` of a native signature with each `...` default replaced by the value the stub gives it.

    Args:
        rows (list[tuple[str, object, object]]): The signature, as `comparable` reads it.
        module (str): The area.
        sync (str): The native function, or `Class.method`.

    Returns:
        list[tuple[str, object, object]]: The rows, each elided default spelled out.

    Example:
        >>> with_stub_defaults([('device', 'KEYWORD_ONLY', ...)], 'compute', 'resolve')
        [('device', 'KEYWORD_ONLY', 'auto')]
    """
    defaults = stub_defaults(module, sync)

    return [(name, kind, defaults.get(name, default) if default is ... else default) for name, kind, default in rows]


@pytest.mark.parametrize('entry', entries(), ids=lambda entry: f'{entry[0]}.{entry[1]}')
def test_every_aio_function_has_the_signature_of_its_sync_name(entry: tuple[str, str, str, str, str]) -> None:
    """A `the.aio` function takes its sync name's parameters, a method's receiver first; Python ones in full."""
    module, name, sync, _, _ = entry
    awaitable = awaitable_of(module, name)
    owner, _, method = sync.rpartition('.')

    assert inspect.iscoroutinefunction(awaitable)

    if owner:
        sync_function = getattr(getattr(public_of(module), owner), method)

        native = with_stub_defaults(comparable(sync_function, receiver=True), module, sync)

        assert comparable(awaitable, receiver=True) == native

        return

    sync_function = getattr(public_of(module), sync)

    if inspect.isfunction(sync_function):
        strings = annotationlib.Format.STRING

        assert inspect.signature(awaitable, annotation_format=strings) == inspect.signature(
            sync_function, annotation_format=strings
        )
    else:
        native = with_stub_defaults(comparable(sync_function, receiver=False), module, sync)

        assert comparable(awaitable, receiver=False) == native


@pytest.mark.parametrize('entry', entries(), ids=lambda entry: f'{entry[0]}.{entry[1]}')
def test_every_aio_function_shows_an_example_that_uses_it(entry: tuple[str, str, str, str, str]) -> None:
    """Each `the.aio` docstring has an `Example:` that skips nothing and uses it; `test_docstrings` runs it."""
    module, name, _, _, _ = entry
    docstring = inspect.getdoc(awaitable_of(module, name)) or ''
    examples = doctest.DocTestParser().get_examples(docstring.partition('\nExample:\n')[2])
    spelled = '.'.join(part for part in ('aio', module, name) if part)

    assert examples, f'the.{spelled} has no example'
    assert not any(example.options.get(doctest.SKIP) for example in examples)
    assert any(f'.{spelled}' in example.source for example in examples), f'the example of the.{spelled} never uses it'


def test_a_method_entry_renders_a_function_taking_the_receiver_first(planned: Planned) -> None:
    """`the.aio.runs.read(run)` takes the run first and gives what `run.read()` gives."""
    first = next(iter(inspect.signature(the.aio.runs.read).parameters.values()))

    assert first.name == 'run'
    assert first.kind is inspect.Parameter.POSITIONAL_ONLY

    awaited = asyncio.run(the.aio.runs.read(planned.run))
    synced = planned.run.read()

    assert awaited.key == synced.key
    assert len(awaited) == len(synced)
    assert [event.seq for event in awaited.events()] == [event.seq for event in synced.events()]


def test_two_calls_share_a_cancel_and_cancelling_one_task_leaves_the_other_to_complete(
    shared_demo: the.DemoWorkspace,
) -> None:
    """Two awaited calls on one `Cancel`: cancelling one task stops it alone, and the shared flag never fires."""
    store = the.Store(shared_demo.store)
    shared = the.Cancel()

    async def both() -> object:
        first = asyncio.create_task(the.aio.models.verify(store, 'tiny-bert', cancel=shared))
        second = asyncio.create_task(the.aio.models.verify(store, 'tiny-bert', cancel=shared))
        first.cancel()

        # Stopped, or already finished when the cancel landed: either way the other call is left alone.
        with contextlib.suppress(asyncio.CancelledError):
            await first

        return await second

    with inside(shared_demo):
        synced = the.models.verify(store, 'tiny-bert')
        awaited = asyncio.run(both())

    assert awaited == synced
    assert not shared.cancelled, 'a shared Cancel is never fired by one awaited call'


def test_a_cancelled_call_waits_for_its_job_to_stop_before_raising(tmp_path: Path) -> None:
    """Cancelling an awaited call fires its job's token and raises only once the job has stopped."""
    tasks: list[the.Task] = []

    def start(store: the.Store, dataset: str, source: Path, jobs: int, *, cancel: the.Cancel) -> the.Task:
        """`start_build`, keeping the Task it returns."""
        task = _native.ingest.start_build(store, dataset, source, jobs, cancel=cancel)
        tasks.append(task)

        return task

    started = sys.modules['thought_embeddings.aio._task'].started

    async def cancelled() -> bool:
        call = asyncio.create_task(started(start, the.Store(tmp_path / 'store'), 'zuco1', CORPUS, 1))

        while not tasks:
            await asyncio.sleep(0)

        call.cancel()

        with pytest.raises(asyncio.CancelledError):
            await call

        return cast('asyncio.Future[None]', tasks[0].stopped()).done()

    assert asyncio.run(cancelled()), 'the job had stopped when the cancellation was raised'


def test_an_awaited_call_returns_what_the_sync_call_returns(planned: Planned, tmp_path: Path) -> None:
    """`the.aio.runs.summary`, `models.verify`, `train.plan` and `ingest.build` give what their sync names give."""
    store = planned.store

    with inside(planned.demo):
        summary = the.runs.summary(store, planned.plan.key, label='text')
        awaited = asyncio.run(the.aio.runs.summary(store, planned.plan.key, label='text'))

        assert repr(awaited) == repr(summary)
        assert sorted(awaited) == sorted(summary)
        assert awaited.unscored == summary.unscored

        assert asyncio.run(the.aio.models.verify(store, 'tiny-bert')) == the.models.verify(store, 'tiny-bert')

        arguments = (store, 'demo', 'demo')
        options = {'arms': ['base'], 'folds': ['S1'], 'seeds': [1]}
        plan = asyncio.run(the.aio.train.plan(*arguments, **options))

        assert plan.key == the.train.plan(*arguments, **options).key == planned.plan.key

    # One store: a dataset names where its store keeps it, so two stores' copies differ by their root alone.
    built = the.Store(tmp_path / 'built')
    awaited_dataset = asyncio.run(the.aio.ingest.build(built, 'zuco1', CORPUS, jobs=1))

    assert awaited_dataset == the.ingest.build(built, 'zuco1', CORPUS, jobs=1)


def test_an_awaited_fetch_raises_what_the_sync_fetch_raises(tmp_path: Path) -> None:
    """`the.aio.ingest.fetch` against a refusing proxy raises the sync fetch's class, naming the same host."""
    script = (
        PROXIED.format(tests=str(TESTS), delay=0.0, scratch=str(tmp_path))
        + f"""
store = the.Store({str(tmp_path / 'store')!r})
source = {str(tmp_path / 'source')!r}


def raised(call):
    try:
        call()
    except Exception as error:
        return type(error).__name__, 'osf.io' in str(error)
    return None, False


synced = raised(lambda: the.ingest.fetch(store, 'zuco1', source))
awaited = raised(lambda: asyncio.run(the.aio.ingest.fetch(store, 'zuco1', source)))
hosts = sorted({{line.split()[1] for line in proxy.requests}})
print(json.dumps({{'synced': synced, 'awaited': awaited, 'hosts': hosts}}))
"""
    )

    report = run_child(script)

    assert report['awaited'] == report['synced'] == ['IngestError', True]
    assert all('osf.io' in host for host in cast('list[str]', report['hosts']))


# -- await run --------------------------------------------------------------------------------------------------------


def test_awaiting_a_run_trained_here_returns_the_state_wait_returns(demo: the.DemoWorkspace) -> None:
    """`await run` on a run this process trains gives the state `wait()` then gives."""
    store = the.Store(demo.store)

    with inside(demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[1])
        run = the.train.run(store, plan[0], device='flex', wait=False)

        async def awaited() -> str:
            return await run

        state = asyncio.run(awaited())

    assert state == run.wait() == 'finished'


# Trains one run here with a handler on the package's logger, and says what had reached it when `wait()` returned.
LOGGED: Final[str] = """
import contextlib, json, logging
import the

demo = the.demo_workspace({root!r})
store = the.Store(demo.store)
seen = []


class Seen(logging.Handler):
    def emit(self, record):
        seen.append(record.getMessage())


the.init_logging('INFO')
logger = logging.getLogger('thought_embeddings')
logger.setLevel(logging.INFO)
logger.addHandler(Seen())

with contextlib.chdir(demo.root):
    plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[1])
    run = the.train.run(store, plan[0], device='flex', wait=False)
    state = run.wait()
    at_return = list(seen)

print(json.dumps({{'state': state, 'seen': at_return}}))
"""
"""A child that trains a run and reports the records its handler had when the sync wait returned."""


def test_a_record_logged_by_a_run_reaches_a_handler_before_wait_ends(tmp_path: Path) -> None:
    """A record the training thread queues reaches Python's handlers before the sync `wait()` returns."""
    report = run_child(LOGGED.format(root=str(tmp_path / 'demo')), {'THE_LOG': 'warn,the_train=info'})

    assert report['state'] == 'finished'
    assert any(message.startswith('train run finished') for message in cast('list[str]', report['seen'])), report


def test_awaiting_a_finished_run_returns_at_once(planned: Planned) -> None:
    """A run trained elsewhere and already finished is answered on the watcher's first pass."""
    run = the.runs.open(planned.store, planned.run.key)

    async def awaited() -> str:
        return await run

    started = time.monotonic()
    state = asyncio.run(awaited())

    assert state == run.wait() == 'finished'
    assert time.monotonic() - started < 2.0


def test_cancelling_an_await_stops_only_the_wait(demo: the.DemoWorkspace) -> None:
    """`asyncio.wait_for` on a live run times out and leaves the run training; `stop()` is what stops it."""
    store = the.Store(demo.store)

    with inside(demo):
        run = live(demo, store)

        async def bounded() -> None:
            await asyncio.wait_for(run, 0.5)

        with pytest.raises(TimeoutError):
            asyncio.run(bounded())

        still = run.state
        run.stop(timeout=120)

    assert still == 'running'
    assert run.wait() == 'stopped'


def test_an_awaited_run_parks_no_python_thread(demo: the.DemoWorkspace) -> None:
    """While a live run is awaited, no Python thread is started for the wait."""
    store = the.Store(demo.store)

    with inside(demo):
        run = live(demo, store)
        before = threading.active_count()

        async def awaited() -> tuple[int, str]:
            waiting = asyncio.ensure_future(run)
            await asyncio.sleep(0.5)
            during = threading.active_count()
            run.stop(timeout=120)

            return during, await waiting

        during, state = asyncio.run(awaited())

    assert during == before
    assert state == 'stopped'


# Trains a few long runs in their own process, says their keys once each has written, then waits for them to end.
TRAINER: Final[str] = """
import contextlib, json, sys
import the

demo = the.demo_workspace({root!r})
store = the.Store(demo.store)

with contextlib.chdir(demo.root):
    recipe = the.train.catalog().recipe('demo').replace({{'budget.epochs': {epochs}}})
    runs = []

    for seed in (1, 2):
        spec = the.train.scratch(recipe, dataset='demo', held_out='S1', seed=seed)
        runs.append(the.train.run(store, spec, device='flex', evaluate=False, wait=False))

    for run in runs:
        next(iter(run.events(kinds=['scalars'], follow=True, timeout=120)))

    print(json.dumps({{'store': str(demo.store), 'keys': [run.key for run in runs]}}), flush=True)

    for run in runs:
        run.wait()
"""
"""A child that trains two long runs and prints their keys while they train."""


def threads_named(prefix: str) -> int | None:
    """How many threads of this process have a name starting with `prefix`, where the system says; else None.

    Args:
        prefix (str): The name's start.

    Returns:
        int | None: The count on Linux; None where thread names cannot be read.
    """
    if sys.platform != 'linux':
        return None

    names = [Path(path).read_text().strip() for path in map(str, Path('/proc/self/task').glob('*/comm'))]

    return sum(1 for name in names if name.startswith(prefix))


def thread_count() -> int:
    """How many threads this process has, as the system counts them.

    Returns:
        int: The count.
    """
    if sys.platform == 'linux':
        return len(list(Path('/proc/self/task').iterdir()))

    listed = subprocess.run(['ps', '-M', '-p', str(os.getpid())], capture_output=True, text=True, check=True)

    return len(listed.stdout.splitlines()) - 1


def settled_count(limit: float = 10.0) -> int:
    """The thread count once it stops falling, so threads that are ending are not counted.

    Args:
        limit (float): Seconds to wait at most.

    Returns:
        int: The count.
    """
    deadline = time.monotonic() + limit
    count = thread_count()

    while time.monotonic() < deadline:
        time.sleep(0.3)
        again = thread_count()

        if again == count:
            return count

        count = again

    return count


def test_two_hundred_awaited_foreign_runs_start_one_watcher_thread(tmp_path: Path) -> None:
    """Awaits of runs another process trains are served by one `the-await-run` thread, gone once all are answered."""
    script = TRAINER.format(root=str(tmp_path / 'demo'), epochs=LONG)
    child = {name: value for name, value in os.environ.items() if name != 'THE_LOG'}
    trainer = subprocess.Popen(  # noqa: S603
        [sys.executable, '-c', script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=child
    )

    try:
        assert trainer.stdout is not None

        said = json.loads(trainer.stdout.readline())
        store = the.Store(said['store'])
        keys = cast('list[str]', said['keys'])
        handles = [the.runs.open(store, keys[index % len(keys)]) for index in range(AWAITED_FOREIGN_RUNS)]

        # The runtime, the completer and the watcher start once; the watcher goes again when its one waiter is answered.
        finished = the.runs.open(store, keys[0])
        asyncio.run(the.aio.runs.read(finished))
        baseline = settled_count()
        tasks_before = threads_named('the-task')
        python_before = threading.active_count()

        async def gathered() -> tuple[int, int | None, int | None, int, list[str]]:
            waiting = asyncio.gather(*handles)
            await asyncio.sleep(1.0)
            during = (thread_count(), threads_named('the-await-run'), threads_named('the-task'))
            python = threading.active_count()

            for key in keys:
                the.runs.open(store, key).stop(timeout=120)

            return *during, python, list(await waiting)

        during, watchers, tasks, python, states = asyncio.run(gathered())
    finally:
        trainer.wait(timeout=PATIENCE)

    assert trainer.returncode == 0, trainer.stderr.read() if trainer.stderr else ''
    assert states == [handle.wait() for handle in handles]
    assert set(states) == {'stopped'}
    assert python == python_before, 'no Python thread was started for the awaits'

    if watchers is not None:
        assert watchers == 1
        assert tasks == tasks_before, 'no Task thread serves an awaited run'
    else:
        assert during == baseline + 1, 'one thread watches every awaited run'

    assert settled_count() == baseline, 'the watcher thread is gone once every await is answered'


def trained_pair(demo: the.DemoWorkspace, *, together: bool) -> list[tuple[str, dict[str, str]]]:
    """Trains the demo plan's two seeds, awaited together or one after the other, and reads their keys and reports.

    Args:
        demo (the.DemoWorkspace): The workspace.
        together (bool): Whether both train at once, awaited with `asyncio.gather`.

    Returns:
        list[tuple[str, dict[str, str]]]: Each run's key and its held-out cards, as text, by label.
    """
    store = the.Store(demo.store)

    with inside(demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[1, 2])

        if together:
            runs = [the.train.run(store, planned, device='flex', wait=False) for planned in plan]

            async def both() -> list[str]:
                return list(await asyncio.gather(*runs))

            assert asyncio.run(both()) == ['finished', 'finished']
        else:
            runs = [the.train.run(store, planned, device='flex') for planned in plan]

        return [(run.key, {label: str(card) for label, card in run.report().items()}) for run in runs]


def test_two_runs_awaited_together_finish_as_two_runs_made_in_series(tmp_path: Path) -> None:
    """Two runs trained at once and awaited together have the keys and held-out scores of the same two in series."""
    together = trained_pair(the.demo_workspace(tmp_path / 'together'), together=True)
    series = trained_pair(the.demo_workspace(tmp_path / 'series'), together=False)

    assert together == series


# -- async for --------------------------------------------------------------------------------------------------------


def test_async_follow_yields_every_event_once_in_seq_order(demo: the.DemoWorkspace) -> None:
    """`async for` over a run trained here gives each event once, in order: what a read after it ends gives."""
    store = the.Store(demo.store)

    with inside(demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[1])
        run = the.train.run(store, plan[0], device='flex', wait=False)

        async def followed() -> list[int]:
            return [event.seq async for event in run.events(follow=True, timeout=120)]

        seqs = asyncio.run(followed())
        run.wait()

    assert seqs == [event.seq for event in run.events()]
    assert seqs == sorted(set(seqs))


def test_async_follow_honours_its_timeout(demo: the.DemoWorkspace) -> None:
    """An `async for` that sees no new event for `timeout` seconds ends, while the run goes on."""
    store = the.Store(demo.store)

    with inside(demo):
        run = live(demo, store)

        async def followed() -> tuple[list[str], float]:
            started = time.monotonic()
            kinds = [event.kind async for event in run.events(kinds=['end'], follow=True, timeout=0.5)]

            return kinds, time.monotonic() - started

        kinds, seconds = asyncio.run(followed())
        still = run.state
        run.stop(timeout=120)
        run.wait()

    assert kinds == []
    assert 0.5 <= seconds < 30
    assert still == 'running'


def test_async_follow_parks_no_python_thread(demo: the.DemoWorkspace) -> None:
    """Following a live run with `async for` starts no Python thread."""
    store = the.Store(demo.store)

    with inside(demo):
        run = live(demo, store)
        before = threading.active_count()

        async def followed() -> int:
            counts = []

            async for _ in run.events(kinds=['scalars'], follow=True, timeout=60):
                counts.append(threading.active_count())

                if len(counts) == 3:
                    break

            return max(counts)

        during = asyncio.run(followed())
        run.stop(timeout=120)
        run.wait()

    assert during == before


# Breaks out of an `async for` on a live run, in a fresh process whose reader threads log as they end.
DROPPED: Final[str] = """
import asyncio, contextlib, json, logging, threading
import the

demo = the.demo_workspace({root!r})
store = the.Store(demo.store)
ended = threading.Event()


class Ended(logging.Handler):
    def emit(self, record):
        if record.getMessage().startswith('stopped following the run'):
            ended.set()


the.init_logging('DEBUG')
logger = logging.getLogger('thought_embeddings')
logger.setLevel(logging.DEBUG)
logger.addHandler(Ended())

with contextlib.chdir(demo.root):
    recipe = the.train.catalog().recipe('demo').replace({{'budget.epochs': {epochs}}})
    spec = the.train.scratch(recipe, dataset='demo', held_out='S1', seed=1)
    run = the.train.run(store, spec, device='flex', evaluate=False, wait=False)

    async def first():
        async for event in run.events(kinds=['scalars'], follow=True, timeout=120):
            break

        for _ in range(100):
            if ended.is_set():
                return True
            await asyncio.sleep(0.1)

        return False

    stopped = asyncio.run(first())
    live = run.state == 'running'
    run.stop(timeout=120)
    run.wait()

print(json.dumps({{'stopped': stopped, 'live': live}}))
"""
"""A script that breaks out of an async follow after one event and reports whether its reader ended."""


def test_breaking_out_of_an_async_follow_ends_its_reader(tmp_path: Path) -> None:
    """Breaking out of `async for` drops the iterator, which ends its reader thread while the run trains on."""
    script = DROPPED.format(root=str(tmp_path / 'demo'), epochs=LONG)

    report = run_child(script, {'THE_LOG': 'warn,the_py=debug'})

    assert report == {'stopped': True, 'live': True}


# -- Run.read, Run.status, Events.table -------------------------------------------------------------------------------


def test_run_read_equals_the_run_methods(trained: Trained) -> None:
    """A `RunLog`'s events, series and scorecards are what the run's own methods read."""
    run = the.runs.open(trained.store, trained.run)
    log = run.read()

    def events(source: Iterator[the.runs.Event]) -> list[tuple[int, str, int, bool, str]]:
        """Each event's fields."""
        return [(event.seq, event.kind, event.attempt, event.lost, event.source) for event in source]

    assert log.key == run.key
    assert events(log.events()) == events(run.events())
    assert events(log.events(kinds=['scalars'], after=3)) == events(run.events(kinds=['scalars'], after=3))
    assert list(log.series('loss/total').values) == list(run.series('loss/total').values)
    assert [(unit, str(card)) for unit, card in log.scorecards()] == [
        (unit, str(card)) for unit, card in run.scorecards()
    ]

    many = log.series_many(['loss/total'])

    assert list(many) == ['loss/total']
    assert list(many['loss/total'].units) == list(run.series_many(['loss/total'])['loss/total'].units)


class Crossings:
    """Counts the calls into the native module a profile function sees, as the crossing probe counts them."""

    def __init__(self) -> None:
        """Starts with nothing counted."""
        self.calls: list[str] = []

    def profile(self, frame: FrameType, event: str, argument: object) -> None:
        """Counts a `c_call` whose callee is native.

        Args:
            frame (FrameType): The frame.
            event (str): The event.
            argument (object): For a `c_call`, the callee.
        """
        del frame

        if event != 'c_call':
            return

        module = getattr(argument, '__module__', None) or ''
        owner = getattr(argument, '__self__', None)

        if module.startswith(('_native', 'thought_embeddings')) or (
            owner is not None and type(owner).__module__.startswith(('_native', 'thought_embeddings'))
        ):
            self.calls.append(getattr(argument, '__qualname__', '?'))


def test_run_read_reads_the_log_once(trained: Trained, tmp_path: Path) -> None:
    """After `read()`, every `RunLog` method answers from what it holds, with the store gone, in exact crossings."""
    copy = tmp_path / 'store'
    shutil.copytree(trained.store.root, copy)
    run = the.runs.open(the.Store(copy), trained.run)

    crossings = Crossings()
    sys.setprofile(crossings.profile)

    try:
        log = run.read()
        events = log.events()
        series = log.series('loss/total')
        cards = log.scorecards()
    finally:
        sys.setprofile(None)

    before = ([event.seq for event in events], list(series.values), [unit for unit, _ in cards], len(log))
    shutil.rmtree(copy)
    after = (
        [event.seq for event in log.events()],
        list(log.series('loss/total').values),
        [unit for unit, _ in log.scorecards()],
        len(log),
    )

    assert crossings.calls == ['Run.read', 'RunLog.events', 'RunLog.series', 'RunLog.scorecards']
    assert before == after
    assert before[0], 'the log held events'


def test_run_status_is_one_listing_record(trained: Trained) -> None:
    """`Run.status()` is the run's listing record, with the keys `runs.ls` reads."""
    run = the.runs.open(trained.store, trained.run)
    status = run.status()

    assert status is not None

    listed = next(summary for summary in the.runs.ls(trained.store) if summary.key == trained.run)

    assert status['key'] == listed.key
    assert status['state'] == listed.state == run.state
    assert set(status) == set(the.runs.RunSummary.__dataclass_fields__)


def test_events_table_columns_equal_the_iterated_events(trained: Trained) -> None:
    """Each column of `Events.table()` holds the field of every event the iterator would yield, in order."""
    log = the.runs.open(trained.store, trained.run).read()
    events = list(log.events())
    table = log.events().table()

    assert list(table['seq']) == [event.seq for event in events]
    assert list(table['t']) == [event.t for event in events]
    assert list(table['u']) == [event.u for event in events]
    assert list(table['attempt']) == [event.attempt for event in events]
    assert list(table['lost']) == [event.lost for event in events]

    iterator = log.events()
    next(iter(iterator))

    assert list(iterator.table()['seq']) == [event.seq for event in events[1:]], 'only the events not yet yielded'


def test_events_table_kinds_are_codes_into_event_kinds(trained: Trained) -> None:
    """`kind` holds each event's kind as its index into `EVENT_KINDS`."""
    log = the.runs.open(trained.store, trained.run).read()
    table = log.events().table()

    assert [the.runs.EVENT_KINDS[code] for code in table['kind']] == [event.kind for event in log.events()]
    assert str(table['kind'].dtype) == 'uint8'


def test_events_table_arrays_are_read_only(trained: Trained) -> None:
    """Every column is a read-only array."""
    table = the.runs.open(trained.store, trained.run).read().events().table()

    assert set(table) == {'seq', 't', 'u', 'kind', 'attempt', 'lost'}

    for name, column in table.items():
        assert not column.flags.writeable, name

        with pytest.raises(ValueError, match='read-only'):
            column[0] = column[0]


def test_events_table_of_a_following_list_is_a_value_error(trained: Trained) -> None:
    """A following iterator has no end to make columns of, so `table()` refuses it and names the way that works."""
    events = the.runs.open(trained.store, trained.run).events(follow=True, timeout=5)

    with pytest.raises(ValueError, match=r'run\.read\(\)\.events\(\)\.table\(\)'):
        events.table()


# -- the.obtain -------------------------------------------------------------------------------------------------------


def test_obtain_of_nothing_returns_an_empty_result(store: the.Store, proxy: RefusingProxy) -> None:
    """Obtaining no dataset and no model does nothing and sends no request."""
    assert the.obtain(store) == thought_embeddings.Obtained(datasets=(), models=())
    assert proxy.requests == []


def test_obtain_of_a_model_in_the_store_downloads_nothing(shared_demo: the.DemoWorkspace, proxy: RefusingProxy) -> None:
    """A model whose files the store holds is obtained with no request, its state what `models.fetch` gives."""
    store = the.Store(shared_demo.store)

    with inside(shared_demo):
        obtained = the.obtain(store, models=['tiny-bert'])
        fetched = the.models.fetch(store, 'tiny-bert')

    assert obtained.datasets == ()
    assert obtained.models == fetched
    assert obtained.models[0].complete
    assert proxy.requests == []


def test_obtain_of_an_unknown_dataset_fails_before_any_request(store: the.Store, proxy: RefusingProxy) -> None:
    """An unknown dataset id is refused, naming the implemented ones, before anything is asked of the network."""
    with pytest.raises(the.ingest.IngestError, match='zuco1'):
        the.obtain(store, datasets=['no-such-dataset'], models=['tiny-bert'])

    assert proxy.requests == []


def test_aio_obtain_returns_what_obtain_returns(shared_demo: the.DemoWorkspace) -> None:
    """`the.aio.obtain` gives what `the.obtain` gives."""
    store = the.Store(shared_demo.store)

    with inside(shared_demo):
        synced = the.obtain(store, models=['tiny-bert'])
        awaited = asyncio.run(the.aio.obtain(store, models=['tiny-bert']))

    assert awaited == synced
