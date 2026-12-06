"""The bridge's state: which children exist and how each starts, the routing mode, and running a cell in a child."""

# Deferred annotations are the default only from 3.14; this module must also import on Colab's 3.12 and 3.13.
from __future__ import annotations

import ast
import contextlib
import importlib
import os
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Final

from . import routing
from .kernel import BridgeError, ChildError, ChildKernel, Result, Sink

CWD_EXPRESSION: Final[str] = "__import__('os').getcwd()"
"""A user expression the child evaluates after each routed cell, free of charge, to report its directory."""

# A child starts only as the setup cell configured it (its interpreter, session variables, package check, pid
# registry); nothing falls back to whatever program of that name is on the path.
UNCONFIGURED: Final[dict[str, str]] = {'the': 'no Python child: run the setup cell'}
"""The one line a cell that needs an unconfigured child stops with."""


@dataclass(slots=True)
class _State:
    mode: routing.Mode = 'off'
    paused: bool = False
    ended: bool = False


_state = _State()
_recipes: dict[str, tuple[list[str], dict[str, object]]] = {}
_kernels: dict[str, ChildKernel] = {}
_local_cache: list[bool] = []


def configure(name: str, argv: Sequence[str], **options: object) -> None:
    """Declare (or replace) how the child `name` starts; `options` are `ChildKernel`'s keyword arguments.

    Args:
        name (str): The child's name: 'the' (Python 3.14) or any other.
        argv (Sequence[str]): The kernel command, with `{connection_file}`.
        **options (object): `env`, `cwd`, `startup_timeout`, `interrupt_wait`, `prelude`, `registry`.
    """
    if name in _kernels:
        _kernels.pop(name).shutdown()
    _recipes[name] = (list(argv), dict(options))
    _state.ended = False


def kernel(name: str) -> ChildKernel:
    """Return the child called `name`, creating it from its recipe (not started yet).

    Raises:
        BridgeError: When no recipe is configured for `name`.
    """
    if name not in _kernels:
        if name not in _recipes:
            raise BridgeError(UNCONFIGURED.get(name, f'no child kernel called {name!r} is configured'))

        argv, options = _recipes[name]
        _kernels[name] = ChildKernel(name, argv, **options)  # type: ignore[arg-type]

    return _kernels[name]


def stop(name: str) -> None:
    """Stop the child `name` if it runs; its recipe stays, so the next cell starts a fresh one."""
    if name in _kernels:
        _kernels.pop(name).shutdown()


def mode() -> routing.Mode:
    """The current routing mode: 'off', 'routed', 'explicit' or 'local'."""
    return _state.mode


def python_here() -> bool:
    """Whether Python cells run in the host: local mode, or no Python child is configured and the host imports `the`."""
    return _state.mode == 'local' or ('the' not in _recipes and _local())


def shutdown_all() -> None:
    """Stop every child (also run at interpreter exit)."""
    for child in _kernels.values():
        child.shutdown()
    _kernels.clear()


def _run_synced(child: ChildKernel, code: str, sink: Sink | None = None) -> Result:
    """Run a cell in a Python child standing in the host's directory; the host follows wherever the cell moved."""
    child.start()
    here = os.getcwd()
    if child.known_cwd != here:
        child.execute(f'__import__("os").chdir({here!r})', silent=True)
        child.known_cwd = here
    try:
        result = child.execute(code, user_expressions={'cwd': CWD_EXPRESSION}, sink=sink)
    except ChildError:
        # A failed request carries no user expressions; one silent request reads where the cell left the child.
        with contextlib.suppress(BridgeError):
            _follow(child, child.execute('', silent=True, user_expressions={'cwd': CWD_EXPRESSION}))
        raise

    _follow(child, result)

    return result


def _follow(child: ChildKernel, result: Result) -> None:
    reported = result.user_expressions.get('cwd')
    if not isinstance(reported, dict) or reported.get('status') != 'ok':
        return

    try:
        path = ast.literal_eval(reported['data']['text/plain'])
    except (KeyError, TypeError, ValueError, SyntaxError):
        return
    if isinstance(path, str) and os.path.isdir(path):
        child.known_cwd = path
        if path != os.getcwd():
            os.chdir(path)


def _run_local(code: str) -> Result:
    shell = _shell()
    with _paused():
        outcome = shell.run_cell(code, store_history=False)
    error = outcome.error_in_exec or outcome.error_before_exec
    if error is not None:
        raise ChildError('local', type(error).__name__, str(error), [f'{type(error).__name__}: {error}'])

    return Result(status='ok', execution_count=None)


def _local() -> bool:
    """Whether the host runs the package itself: Python 3.14+ that imports `the`."""
    if not _local_cache:
        available = False
        if sys.version_info >= (3, 14):
            try:
                importlib.import_module('the')
                available = True
            except ImportError:
                available = False
        _local_cache.append(available)

    return _local_cache[0]


def _shell():  # noqa: ANN202 - IPython's shell type differs between versions
    from IPython import get_ipython  # noqa: PLC0415

    shell = get_ipython()
    if shell is None:
        raise BridgeError('the bridge needs an IPython kernel')

    return shell


@contextlib.contextmanager
def _paused() -> Iterator[None]:
    """Pause routing, so a cell run from inside the bridge is not sent back to a child."""
    previous, _state.paused = _state.paused, True
    try:
        yield
    finally:
        _state.paused = previous
