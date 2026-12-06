"""Tests for `the.Cancel`: a flag that stops the long calls it is passed to, and the keyword every such call takes."""

import inspect
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest

import the
import thought_embeddings
from thought_embeddings import _native

TESTS: Final[Path] = Path(__file__).resolve().parents[1]
"""This folder, which a child process puts on its path to reach `conftest`."""

# Short of the proxy's delay by far: a call that waited for the proxy's answer would take all of it.
DELAY: Final[float] = 5.0
"""Seconds the child's proxy waits before it answers, so a fetch stays in flight until it is stopped."""

# Every child starts its own proxy and points the client at it before its first request, since the client reads the
# proxy variables once per process.
PREAMBLE: Final[str] = """
import json, os, signal, sys, threading, time
sys.path.insert(0, {tests!r})
from conftest import RefusingProxy
proxy = RefusingProxy(delay={delay})
for name in ('ALL_PROXY', 'HTTPS_PROXY', 'HTTP_PROXY'):
    os.environ[name] = proxy.url
for name in ('all_proxy', 'https_proxy', 'http_proxy', 'NO_PROXY', 'no_proxy'):
    os.environ.pop(name, None)
import thought_embeddings
from thought_embeddings import _native
store = thought_embeddings.Store({store!r})
source = {source!r}


def when_asked(then):
    def watch():
        while not proxy.requests:
            time.sleep(0.01)
        then()

    threading.Thread(target=watch, daemon=True).start()
"""


def run_child(script: str, tmp_path: Path, timeout: float = 120) -> dict[str, object]:
    """Runs `script` after the preamble in a fresh interpreter and returns the JSON object it printed last.

    Args:
        script (str): The Python source to run after the preamble.
        tmp_path (Path): A scratch directory for the store and the source folder.
        timeout (float): Seconds the child may take.

    Returns:
        dict[str, object]: The child's report.
    """
    preamble = PREAMBLE.format(
        tests=str(TESTS), delay=DELAY, store=str(tmp_path / 'store'), source=str(tmp_path / 'source')
    )
    environment = {name: value for name, value in os.environ.items() if name != 'THE_LOG'}

    done = subprocess.run(
        [sys.executable, '-c', preamble + script],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
        timeout=timeout,
    )

    assert done.returncode == 0, done.stderr

    return json.loads(done.stdout.splitlines()[-1])


def test_a_cancel_starts_unfired_and_stays_fired() -> None:
    """A new `Cancel` is not fired; once fired it stays fired, and firing it again changes nothing."""
    cancel = thought_embeddings.Cancel()

    assert not cancel.cancelled
    assert repr(cancel) == 'Cancel(cancelled=False)'

    cancel.cancel()
    cancel.cancel()

    assert cancel.cancelled
    assert repr(cancel) == 'Cancel(cancelled=True)'


def test_a_child_fires_with_its_parent_and_not_the_other_way() -> None:
    """Firing a child leaves its parent alone; firing a parent fires every child, and a fired one's child is fired."""
    parent = thought_embeddings.Cancel()
    first, second = parent.child(), parent.child()

    first.cancel()

    assert first.cancelled
    assert not parent.cancelled
    assert not second.cancelled

    parent.cancel()

    assert second.cancelled
    assert parent.child().cancelled


def test_the_cancel_is_one_class_under_both_names() -> None:
    """`the.Cancel` is `thought_embeddings.Cancel` is the native class, and it says so in its module."""
    assert the.Cancel is thought_embeddings.Cancel is _native.Cancel
    assert thought_embeddings.Cancel.__module__ == 'thought_embeddings'
    assert 'Cancel' in thought_embeddings.__all__


def test_a_fired_cancel_stops_a_sync_fetch_from_another_thread(tmp_path: Path) -> None:
    """A sync fetch in a Python thread stops once its `Cancel` is fired, long before the proxy would have answered."""
    script = """
cancel = thought_embeddings.Cancel()
outcome = {}

def fetch():
    try:
        _native.ingest.fetch(store, 'zuco1', source, cancel=cancel)
        outcome['raised'] = None
    except Exception as error:
        outcome['raised'] = type(error).__name__

started = time.monotonic()
when_asked(cancel.cancel)
worker = threading.Thread(target=fetch)
worker.start()
worker.join()
print(json.dumps({'raised': outcome['raised'], 'seconds': time.monotonic() - started, 'asked': len(proxy.requests)}))
"""

    report = run_child(script, tmp_path)

    assert report['asked'] == 1, 'the fetch reached the proxy before it was stopped'
    assert report['raised'] in {'IngestError', 'StoreError'}, "a stopped fetch raises the engine's cancellation"
    assert isinstance(report['seconds'], float) and report['seconds'] < DELAY


def test_ctrl_c_fires_only_the_calls_own_child(tmp_path: Path) -> None:
    """Ctrl-C during a sync fetch raises `KeyboardInterrupt` and leaves the `Cancel` the caller passed unfired."""
    script = """
shared = thought_embeddings.Cancel()
started = time.monotonic()
when_asked(lambda: signal.raise_signal(signal.SIGINT))

try:
    _native.ingest.fetch(store, 'zuco1', source, cancel=shared)
    raised = None
except KeyboardInterrupt:
    raised = 'KeyboardInterrupt'

print(json.dumps({'raised': raised, 'shared': shared.cancelled, 'seconds': time.monotonic() - started}))
"""

    report = run_child(script, tmp_path)

    assert report['raised'] == 'KeyboardInterrupt'
    assert report['shared'] is False, "the interrupt fired the call's own child, not the caller's flag"
    assert isinstance(report['seconds'], float) and report['seconds'] < DELAY


# The eight long calls of the ingest, train, compute and dash modules and the root, as the extension exports them.
LONG_CALLS: Final[tuple[Callable[..., object], ...]] = (
    _native.ingest.fetch,
    _native.ingest.build,
    _native.ingest.verify,
    _native.ingest.source_index,
    _native.train.plan,
    _native.compute.warm,
    _native.dash.snapshot,
    _native.demo_workspace,
)
"""Every native call that runs a long job, which takes `cancel=`."""

# Their public wrappers; `the.train.plan` is the native call itself.
WRAPPERS: Final[tuple[Callable[..., object], ...]] = (
    the.ingest.fetch,
    the.ingest.build,
    the.ingest.verify,
    the.ingest.source,
    the.train.plan,
    the.compute.warm,
    the.dash.snapshot,
    the.demo_workspace,
)
"""The package's functions over the long calls, which pass `cancel=` through."""


@pytest.mark.parametrize('call', LONG_CALLS + WRAPPERS, ids=lambda call: f'{call.__module__}.{call.__name__}')
def test_every_long_call_takes_a_keyword_only_cancel(call: Callable[..., object]) -> None:
    """Each long call, native or public, takes `cancel` by keyword only, defaulting to None."""
    parameter = inspect.signature(call).parameters['cancel']

    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None
