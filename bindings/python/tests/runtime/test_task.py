"""Tests for the native `Task`: the `start_` forms, the completer, the log queue, the thread counts, fork and exit."""

import asyncio
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final, cast

import pytest
from conftest import CORPUS

import thought_embeddings
from thought_embeddings import _native

TESTS: Final[Path] = Path(__file__).resolve().parents[1]
"""This folder, which a child process puts on its path to reach `conftest`."""

TASKS: Final[int] = 256
"""Tasks the extension admits at once; the rest wait for a slot."""

CORES: Final[int] = os.cpu_count() or 1
"""The cores of this machine: the most Task threads that ever start."""

GATHERED: Final[int] = 200
"""Calls gathered at once by the thread-count test."""

DELAY: Final[float] = 3.0
"""Seconds a child's proxy waits before it answers, so a fetch stays in flight meanwhile."""

PATIENCE: Final[float] = 120.0
"""Seconds a child process may take before the test calls it hung."""

# Every child starts its own proxy and points the client at it before its first request, since the client reads the
# proxy variables once per process.
PREAMBLE: Final[str] = """
import asyncio, json, logging, os, sys, threading, time
sys.path.insert(0, {tests!r})
from conftest import CORPUS, RefusingProxy
proxy = RefusingProxy(delay={delay})
for name in ('ALL_PROXY', 'HTTPS_PROXY', 'HTTP_PROXY'):
    os.environ[name] = proxy.url
for name in ('all_proxy', 'https_proxy', 'http_proxy', 'NO_PROXY', 'no_proxy'):
    os.environ.pop(name, None)
import thought_embeddings
from thought_embeddings import _native
scratch = {scratch!r}
store = thought_embeddings.Store(os.path.join(scratch, 'store'))
source = os.path.join(scratch, 'source')


async def asked():
    while not proxy.requests:
        await asyncio.sleep(0.01)
"""


def run_child(
    script: str, tmp_path: Path, *, delay: float = DELAY, environment: dict[str, str] | None = None
) -> tuple[int, dict[str, object]]:
    """Runs `script` after the preamble in a fresh interpreter and returns its exit code and the JSON it printed last.

    Args:
        script (str): The Python source to run after the preamble.
        tmp_path (Path): A scratch directory for the child's stores and folders.
        delay (float): Seconds the child's proxy waits before it answers.
        environment (dict[str, str] | None): Variables to set in the child beside the test's own.

    Returns:
        tuple[int, dict[str, object]]: The exit code, and the last JSON object printed (empty if none).
    """
    preamble = PREAMBLE.format(tests=str(TESTS), delay=delay, scratch=str(tmp_path))
    child = {name: value for name, value in os.environ.items() if name != 'THE_LOG'} | (environment or {})

    done = subprocess.run(
        [sys.executable, '-c', preamble + script],
        capture_output=True,
        text=True,
        check=False,
        env=child,
        timeout=PATIENCE,
    )

    lines = [line for line in done.stdout.splitlines() if line.startswith('{')]

    assert lines or done.returncode != 0, done.stderr

    return done.returncode, (json.loads(lines[-1]) if lines else {'stderr': done.stderr})


def test_start_returns_at_once_and_the_result_matches_the_sync_call(tmp_path: Path) -> None:
    """`start_build` returns a Task before its result exists; the result equals the sync build's record."""
    synced = _native.ingest.build(thought_embeddings.Store(tmp_path / 'sync'), 'zuco1', CORPUS, jobs=1)

    async def started() -> tuple[bool, object]:
        task = _native.ingest.start_build(thought_embeddings.Store(tmp_path / 'task'), 'zuco1', CORPUS, jobs=1)
        pending = not cast(asyncio.Future[object], task.result()).done()

        return pending, await task.result()

    pending, awaited = asyncio.run(started())

    assert pending, 'the Task came back before its result'
    assert awaited == synced


def test_start_outside_a_running_loop_is_a_runtime_error(store: thought_embeddings.Store) -> None:
    """A `start_` form needs the running loop its futures belong to: without one it raises at once."""
    with pytest.raises(RuntimeError, match='no running event loop'):
        _native.ingest.start_source_index(store, 'zuco1')


# Every long call of this package's ingest, train, compute and dash modules and the root, with its `start_` form.
PAIRS: Final[tuple[tuple[Callable[..., object], Callable[..., object]], ...]] = (
    (_native.ingest.fetch, _native.ingest.start_fetch),
    (_native.ingest.build, _native.ingest.start_build),
    (_native.ingest.verify, _native.ingest.start_verify),
    (_native.ingest.source_index, _native.ingest.start_source_index),
    (_native.train.plan, _native.train.start_plan),
    (_native.compute.warm, _native.compute.start_warm),
    (_native.dash.serve, _native.dash.start_serve),
    (_native.dash.snapshot, _native.dash.start_snapshot),
    (_native.demo_workspace, _native.start_demo_workspace),
)
"""Each sync call and the `start_` form that runs the same body."""


@pytest.mark.parametrize(('sync', 'started'), PAIRS, ids=lambda call: call.__name__)
def test_every_start_form_has_its_sync_forms_signature(
    sync: Callable[..., object], started: Callable[..., object]
) -> None:
    """A `start_` form takes exactly its sync form's parameters, `cancel` included."""
    assert started.__name__ == f'start_{sync.__name__}'
    assert started.__text_signature__ == sync.__text_signature__  # type: ignore[attr-defined]
    assert 'cancel=None' in sync.__text_signature__  # type: ignore[attr-defined]


def test_a_task_admitted_with_a_fired_cancel_never_runs_its_body(tmp_path: Path) -> None:
    """A Task whose `Cancel` fired before it ran resolves with the store's cancellation and writes nothing."""
    fired = thought_embeddings.Cancel()
    fired.cancel()
    root = tmp_path / 'demo'

    async def started() -> object:
        return await _native.start_demo_workspace(root, cancel=fired).result()

    with pytest.raises(thought_embeddings.StoreError, match='cancel'):
        asyncio.run(started())

    assert not root.exists(), 'the body never ran'


def test_every_result_arrives_while_the_loop_thread_holds_the_interpreter(
    zuco_store: thought_embeddings.Store,
) -> None:
    """With the loop busy in pure Python, every delivery of more Tasks than there are slots is still scheduled."""
    count = TASKS + 10
    expected = _native.ingest.source_index(zuco_store, 'zuco1')

    async def gathered() -> tuple[int, list[object]]:
        loop = asyncio.get_running_loop()
        tasks = [_native.ingest.start_source_index(zuco_store, 'zuco1') for _ in range(count)]
        deadline = time.monotonic() + PATIENCE

        # Busy in Python, never awaiting: the completer still attaches between bytecodes and schedules each one.
        while len(loop._ready) < count and time.monotonic() < deadline:  # noqa: SLF001  # pyright: ignore[reportAttributeAccessIssue]
            pass

        scheduled = len(loop._ready)  # noqa: SLF001  # pyright: ignore[reportAttributeAccessIssue]

        return scheduled, await asyncio.gather(*(task.result() for task in tasks))

    scheduled, results = asyncio.run(gathered())

    assert scheduled >= count, 'every delivery was scheduled while the loop thread was busy'
    assert all(result == expected for result in results)


def test_a_closed_loop_drops_the_result_and_frees_its_slot(tmp_path: Path) -> None:
    """A Task that outlives its loop is dropped with one warning; a Task on a new loop still completes."""
    script = """
warnings = []

class Kept(logging.Handler):
    def emit(self, record):
        warnings.append(record.getMessage())

logging.getLogger('thought_embeddings.py.task').addHandler(Kept())
thought_embeddings.init_logging()


async def leave():
    _native.ingest.start_fetch(store, 'zuco1', source)
    await asked()


asyncio.run(leave())
deadline = time.monotonic() + 60

while not warnings and time.monotonic() < deadline:
    time.sleep(0.05)


async def again():
    empty = thought_embeddings.Store(os.path.join(scratch, 'empty'))

    return await _native.ingest.start_source_index(empty, 'zuco1').result()


after = asyncio.run(again())
print(json.dumps({'warnings': warnings, 'after': after}))
"""

    code, report = run_child(script, tmp_path)

    assert code == 0, report
    assert len(report['warnings']) == 1, report  # type: ignore[arg-type]
    assert 'closed' in report['warnings'][0]  # type: ignore[index]
    assert report['after'] is None, 'a Task on a new loop completed'


def test_a_cancelled_await_fires_only_its_child_and_waits_for_the_stop(tmp_path: Path) -> None:
    """An awaiting task cancelled mid-fetch fires the call's child `Cancel` and waits for the job to stop."""
    script = """
shared = thought_embeddings.Cancel()
seen = {}


async def fetched():
    job = shared.child()
    seen['job'] = job
    task = _native.ingest.start_fetch(store, 'zuco1', source, cancel=job)

    try:
        return await task.result()
    except asyncio.CancelledError:
        job.cancel()
        await asyncio.shield(task.stopped())
        seen['stopped'] = task.stopped().done()
        raise


async def main():
    started = time.monotonic()
    awaiting = asyncio.create_task(fetched())
    await asked()
    awaiting.cancel()

    try:
        await awaiting
    except asyncio.CancelledError:
        pass

    return time.monotonic() - started


seconds = asyncio.run(main())
report = {'job': seen['job'].cancelled, 'shared': shared.cancelled, 'stopped': seen['stopped'], 'seconds': seconds}
print(json.dumps(report))
"""

    code, report = run_child(script, tmp_path, delay=5.0)

    assert code == 0, report
    assert report['job'] is True
    assert report['shared'] is False, "only the call's child fired"
    assert report['stopped'] is True
    assert isinstance(report['seconds'], float) and report['seconds'] < 5.0, 'the stop came before the proxy answered'


def test_records_keep_arriving_during_a_long_awaited_build(tmp_path: Path) -> None:
    """While an awaited build waits on a slow proxy, its records reach a Python handler before the Task resolves."""
    script = """
arrived = []

class Kept(logging.Handler):
    def emit(self, record):
        arrived.append(time.monotonic())

logging.getLogger('thought_embeddings.ingest').addHandler(Kept())
logging.getLogger('thought_embeddings.ingest').setLevel(logging.DEBUG)
thought_embeddings.init_logging('DEBUG')


async def main():
    task = _native.ingest.start_build(store, 'zuco1', source, fetch=True)

    try:
        await task.result()
    except Exception as error:
        return type(error).__name__, time.monotonic()

    return None, time.monotonic()


raised, resolved = asyncio.run(main())
print(json.dumps({'raised': raised, 'before': sum(1 for at in arrived if at < resolved)}))
"""

    code, report = run_child(script, tmp_path)

    assert code == 0, report
    assert report['raised'] == 'IngestError'
    assert isinstance(report['before'], int) and report['before'] > 0, 'a record arrived while the Task was live'


def test_gathered_task_thread_calls_leave_the_global_pool_free(tmp_path: Path) -> None:
    """At one rayon thread, Task-thread builds contending on one store and a sync build beside them all finish."""
    script = f"""
synced = {{}}

def beside():
    synced['record'] = _native.ingest.build(thought_embeddings.Store(os.path.join(scratch, 'other')), 'zuco1', CORPUS)


async def main():
    thread = threading.Thread(target=beside)
    thread.start()
    tasks = [_native.ingest.start_build(store, 'zuco1', CORPUS) for _ in range({2 * CORES})]
    results = await asyncio.gather(*(task.result() for task in tasks))
    await asyncio.to_thread(thread.join)

    return results


keys = {{'dataset', 'key', 'source', 'capabilities', 'unmet'}}
results = asyncio.run(main())
expected = {{name: synced['record'][name] for name in keys}}
same = all({{name: result[name] for name in keys}} == expected for result in results)
print(json.dumps({{'count': len(results), 'same': same}}))
"""

    code, report = run_child(script, tmp_path, environment={'RAYON_NUM_THREADS': '1'})

    assert code == 0, report
    assert report == {'count': 2 * CORES, 'same': True}


def test_awaited_fetches_leave_the_global_pool_free(tmp_path: Path) -> None:
    """At one rayon thread, awaited fetching builds waiting on a slow proxy leave a sync build free to finish first."""
    script = f"""
order = []
shared = thought_embeddings.Cancel()


async def one(index):
    try:
        folder = os.path.join(scratch, f'source-{{index}}')
        await _native.ingest.start_build(store, 'zuco1', folder, fetch=True, cancel=shared).result()
    except Exception:
        pass

    order.append('task')


def beside():
    _native.ingest.build(thought_embeddings.Store(os.path.join(scratch, 'other')), 'zuco1', CORPUS, jobs=1)
    order.append('sync')
    shared.cancel()


async def main():
    tasks = [asyncio.ensure_future(one(index)) for index in range({2 * CORES})]
    await asked()
    await asyncio.to_thread(beside)
    await asyncio.gather(*tasks)


asyncio.run(main())
print(json.dumps({{'first': order[0], 'count': len(order)}}))
"""

    code, report = run_child(script, tmp_path, environment={'RAYON_NUM_THREADS': '1'})

    assert code == 0, report
    assert report == {'first': 'sync', 'count': 2 * CORES + 1}


def test_two_hundred_gathered_calls_start_at_most_cores_threads_once(tmp_path: Path) -> None:
    """Gathered Task-thread calls start at most one thread per core, and a second batch starts none."""
    script = f"""
import subprocess

_native.ingest.build(store, 'zuco1', CORPUS, jobs=1)


def threads():
    if sys.platform == 'linux':
        names = [open(path).read().strip() for path in __import__('glob').glob('/proc/self/task/*/comm')]
        return sum(1 for name in names if name.startswith('the-task'))

    listed = subprocess.run(['ps', '-M', '-p', str(os.getpid())], capture_output=True, text=True, check=True)
    return len(listed.stdout.splitlines())


async def batch():
    await asyncio.gather(*(_native.ingest.start_source_index(store, 'zuco1').result() for _ in range({GATHERED})))


python_before = threading.active_count()
before = threads()
asyncio.run(batch())
first = threads()
asyncio.run(batch())
second = threads()
print(json.dumps({{
    'before': before, 'first': first, 'second': second, 'python': threading.active_count() - python_before
}}))
"""

    code, report = run_child(script, tmp_path)

    assert code == 0, report
    assert report['second'] == report['first'], 'the second batch started no thread'
    assert report['python'] == 0, 'no Python thread was parked'

    if sys.platform == 'linux':
        assert 1 <= report['first'] <= min(CORES, GATHERED)  # type: ignore[operator]
    else:
        # Every thread of the process is counted here: beside the Task threads, a first Task may start the completer
        # and the async runtime's workers (`THE_IO_WORKERS`, 2 by default), if the build had not started them.
        others = 1 + int(os.environ.get('THE_IO_WORKERS') or 2)
        started = cast(int, report['first']) - cast(int, report['before'])

        assert 1 <= started <= min(CORES, GATHERED) + others, report


def test_an_awaited_fetch_reaches_the_refusing_proxy_and_raises_like_the_sync_call(tmp_path: Path) -> None:
    """`start_fetch` and a fetching `start_build` reach the proxy and raise the sync call's `IngestError`."""
    script = """
def raised(call):
    try:
        call()
    except Exception as error:
        return type(error).__name__, 'osf.io' in str(error)

    return None, False


async def awaited(start):
    return await start().result()


outcomes = [
    raised(lambda: _native.ingest.fetch(store, 'zuco1', source)),
    raised(lambda: asyncio.run(awaited(lambda: _native.ingest.start_fetch(store, 'zuco1', source)))),
    raised(lambda: asyncio.run(awaited(lambda: _native.ingest.start_build(store, 'zuco1', source, fetch=True)))),
]
print(json.dumps({'outcomes': outcomes, 'requests': proxy.requests}))
"""

    code, report = run_child(script, tmp_path, delay=0.0)

    assert code == 0, report
    assert report['outcomes'] == [['IngestError', True]] * 3
    assert report['requests'], 'every form asked the proxy'
    assert all('osf.io' in line for line in report['requests'])  # type: ignore[union-attr]


def test_a_forked_child_runs_sync_and_awaited_calls(tmp_path: Path) -> None:
    """After a Task ran, a forked child builds a dataset and runs a Task of its own, on state of its own."""
    script = """
import traceback, warnings


async def looked_up(at):
    return await _native.ingest.start_source_index(at, 'zuco1').result()


asyncio.run(looked_up(store))

with warnings.catch_warnings():
    warnings.simplefilter('ignore', DeprecationWarning)
    pid = os.fork()

if pid == 0:
    try:
        forked = thought_embeddings.Store(os.path.join(scratch, 'forked'))
        built = _native.ingest.build(forked, 'zuco1', CORPUS, jobs=1)
        index = asyncio.run(looked_up(forked))
        os._exit(0 if built['lowered'] == 2 and index is not None else 3)
    except BaseException:
        traceback.print_exc()
        os._exit(4)

_, status = os.waitpid(pid, 0)
print(json.dumps({'status': os.waitstatus_to_exitcode(status)}))
"""

    code, report = run_child(script, tmp_path)

    assert code == 0, report
    assert report == {'status': 0}


def test_exit_with_a_live_task_cancels_and_waits_for_it(tmp_path: Path) -> None:
    """A process that exits while a fetch waits on a slow proxy stops it and exits cleanly, before the proxy answers."""
    script = """
print(json.dumps({'started': time.monotonic()}), flush=True)


async def leave():
    _native.ingest.start_fetch(store, 'zuco1', source)
    await asked()


asyncio.run(leave())
"""

    started = time.monotonic()
    code, _ = run_child(script, tmp_path, delay=20.0)

    assert code == 0
    assert time.monotonic() - started < 20.0, 'the exit did not wait for the proxy'


# A demo workspace trained through a store with a remote tier, in a child that exits with its training live. The
# artifacts the demo wrote before the tier was attached are listed, so only what the training made is compared.
TRAINING: Final[str] = """
import the

demo = the.demo_workspace(os.path.join(scratch, 'demo'))
tier = os.path.join(scratch, 'tier')
os.makedirs(tier, exist_ok=True)


def objects(root):
    found = os.path.join(root, 'objects')
    return sorted(f'{shard}/{name}' for shard in os.listdir(found) for name in os.listdir(os.path.join(found, shard)))


before = objects(demo.store)
tiered = the.Store(demo.store, tier)
os.chdir(demo.root)
plan = the.train.plan(tiered, 'demo', 'demo', arms=['base'], seeds=[1])
"""


# Plans, inputs, floors and some scorecards stay local by design; these are what a run publishes as it trains.
RUN_KINDS: Final[frozenset[str]] = frozenset({'train.state', 'train.segment', 'train.run', 'train.report'})
"""The artifact kinds of a run's own records, which its uploader sends to the tier."""


def objects(root: Path) -> set[str]:
    """The artifacts a store or a tier holds, as `<shard>/<name>` under its `objects` folder.

    Args:
        root (Path): The store's or the tier's folder.

    Returns:
        set[str]: Every artifact's place.
    """
    found = root / 'objects'

    return {f'{shard.name}/{entry.name}' for shard in found.iterdir() for entry in shard.iterdir()}


def kind(store: Path, place: str) -> str:
    """The recipe kind of the artifact at `place` in `store`, read from its manifest.

    Args:
        store (Path): The store's folder.
        place (str): The artifact's `<shard>/<name>`.

    Returns:
        str: The kind, such as `train.state`.
    """
    manifest = json.loads((store / 'objects' / place / 'manifest.json').read_text())

    return str(manifest['recipe']['kind'])


def left_behind(tmp_path: Path, report: dict[str, object]) -> tuple[int, set[str], list[str]]:
    """How many run records the child's training made, which of them the tier lacks, and each run's state.

    Args:
        tmp_path (Path): The child's scratch directory.
        report (dict[str, object]): The child's report: `keys`, `store` and `before`.

    Returns:
        tuple[int, set[str], list[str]]: The records made, those missing from the tier, and the runs' states.
    """
    local = Path(str(report['store']))
    made = {place for place in objects(local) - set(report['before']) if kind(local, place) in RUN_KINDS}  # type: ignore[arg-type]
    store = thought_embeddings.Store(local)
    states = [thought_embeddings.runs.open(store, key).state for key in report['keys']]  # type: ignore[union-attr]

    return len(made), made - objects(tmp_path / 'tier'), states


def test_exit_with_a_live_run_stops_it_and_its_records_reach_the_tier(tmp_path: Path) -> None:
    """A process that exits while a run trains stops it; everything the run made is on the tier once it is gone."""
    script = (
        TRAINING
        + """
recipe = the.train.catalog().recipe('demo').replace({'budget.epochs': 2000})
spec = the.train.scratch(recipe, dataset='demo', held_out=plan[0].held_out, seed=1)
run = the.train.run(tiered, spec, device='flex', evaluate=False, wait=False)
deadline = time.monotonic() + 60

while not [row for row in the.runs.ls(tiered) if row.state == 'running' and row.done >= 3]:
    if time.monotonic() > deadline:
        break

    time.sleep(0.01)

print(json.dumps({'keys': [run.key], 'store': str(demo.store), 'before': before}), flush=True)
"""
    )

    code, report = run_child(script, tmp_path)

    assert code == 0, report

    made, missing, states = left_behind(tmp_path, report)

    assert states == ['stopped'], 'the exit stopped the run, which trains for far longer'
    assert made > 0, 'the stopped run published a state'
    assert not missing, 'every record the run made reached the tier'


def test_exit_with_a_live_matrix_flushes_its_publisher_to_the_tier(tmp_path: Path) -> None:
    """A process that exits while a matrix trains stops it; every artifact of every run it claimed is on the tier."""
    script = (
        TRAINING
        + """
runs = the.train.matrix(tiered, plan, devices=['flex'], remote=True, wait=False)
deadline = time.monotonic() + 60

def trained():
    return [row.key for row in the.runs.ls(tiered) if row.state == 'finished' or row.done >= 1]


claimed = trained()

while not claimed and time.monotonic() < deadline:
    time.sleep(0.01)
    claimed = trained()

print(json.dumps({'keys': claimed, 'store': str(demo.store), 'before': before}), flush=True)
"""
    )

    code, report = run_child(script, tmp_path)

    assert code == 0, report
    assert report['keys'], 'the matrix claimed a run before the exit'

    made, missing, states = left_behind(tmp_path, report)

    assert set(states) <= {'stopped', 'finished'}, states
    assert made > 0, 'the stopped runs published their states'
    assert not missing, 'every record the matrix made reached the tier'


def test_a_task_repr_names_its_call() -> None:
    """A Task's text names the call it runs."""

    async def started() -> str:
        task = _native.start_demo_workspace(Path('unused'), cancel=_fired())
        text = repr(task)

        with pytest.raises(thought_embeddings.StoreError):
            await task.result()

        return text

    assert asyncio.run(started()).startswith('Task(demo-workspace, slot=')


def test_a_dashboard_dropped_while_it_serves_is_stopped_off_the_loop_and_frees_its_port(tmp_path: Path) -> None:
    """A served dashboard nobody stopped is stopped on a thread other than the loop's, and its port is freed."""
    script = """
import gc, socket
from urllib.parse import urlsplit

stops = []


class Stops(logging.Handler):
    def emit(self, record):
        if record.getMessage() == 'stopping a dashboard released while it served':
            stops.append(record.thread)


thought_embeddings.init_logging('DEBUG')
logging.getLogger().setLevel(logging.DEBUG)
logging.getLogger().addHandler(Stops())


def accepts(port):
    with socket.socket() as probe:
        return probe.connect_ex(('127.0.0.1', port)) == 0


async def dropped():
    dashboard = await thought_embeddings.aio.dash.serve(store, port=0)
    port = urlsplit(dashboard.url).port
    serving = dashboard.running and accepts(port)

    started = time.monotonic()
    del dashboard
    gc.collect()
    await asyncio.sleep(0)
    held = time.monotonic() - started

    deadline = time.monotonic() + 30

    while (not stops or accepts(port)) and time.monotonic() < deadline:
        await asyncio.sleep(0.05)

    return serving, held, threading.get_ident(), accepts(port)


serving, held, loop, still = asyncio.run(dropped())
print(json.dumps({'serving': serving, 'held': held, 'loop': loop, 'stops': stops, 'still': still}))
"""

    code, found = run_child(script, tmp_path)

    assert code == 0, found
    assert found['serving'], found

    held = cast(float, found['held'])
    stops = cast(list[int], found['stops'])

    assert held < 1.0, f'the release held the loop for {held:.2f} s'
    assert len(stops) == 1, f'the dashboard was stopped {len(stops)} times: {found}'
    assert stops[0] != found['loop'], "the dashboard was stopped on the loop's thread"
    assert not found['still'], 'the dropped dashboard still accepts connections'


def _fired() -> thought_embeddings.Cancel:
    """A `Cancel` already fired.

    Returns:
        thought_embeddings.Cancel: The flag.
    """
    cancel = thought_embeddings.Cancel()
    cancel.cancel()

    return cancel
