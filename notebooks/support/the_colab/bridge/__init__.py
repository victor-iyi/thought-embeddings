"""Runs notebook cells in child Jupyter kernels and shows their output in the host cell.

The host is the notebook's own kernel (Colab's Python 3.12/3.13 IPython). A child is a Jupyter kernel started from an
argv: the Python 3.14 ipykernel that can `import the`. Written from the Jupyter messaging protocol; standard library,
IPython and `jupyter_client` only.
"""

# Deferred annotations are the default only from 3.14; this module must also import on Colab's 3.12 and 3.13.
from __future__ import annotations

import atexit
import json
import os
from typing import Literal

from .kernel import BridgeError, ChildError, ChildKernel, KernelDied, Result
from .magics import ENDED, install
from .selftest import EXPLICIT_SWITCH, selftest
from .state import (
    CWD_EXPRESSION,
    UNCONFIGURED,
    _kernels,
    _local,
    _recipes,
    _run_local,
    _run_synced,
    _shell,
    _state,
    configure,
    kernel,
    mode,
    python_here,
    shutdown_all,
    stop,
)

__all__ = [
    'CWD_EXPRESSION',
    'ENDED',
    'EXPLICIT_SWITCH',
    'UNCONFIGURED',
    'BridgeError',
    'ChildError',
    'ChildKernel',
    'KernelDied',
    'Result',
    'attach',
    'configure',
    'detach',
    'end',
    'kernel',
    'mode',
    'push',
    'run',
    'selftest',
    'set_cwd',
    'shutdown_all',
    'stop',
]

type Route = Literal['auto', 'routed', 'explicit']
"""How `attach` routes: 'auto' (local when the host can, else routed), always 'routed', or 'explicit'."""


def attach(route: Route = 'auto', *, start: bool = True) -> Literal['local', 'routed', 'explicit']:
    """Send plain cells to the Python child: every user cell ('routed') or only `%%the` cells ('explicit').

    Args:
        route (Route): 'auto' routes, except that the notebook runs locally when the host itself imports `the`
            (Python 3.14+); 'routed' always uses the child; 'explicit' sends only `%%the` cells.
        start (bool): Start the child now, so the setup cell pays its start time.

    Returns:
        Literal['local', 'routed', 'explicit']: 'local' when the host runs the cells itself.
    """
    if route not in ('auto', 'routed', 'explicit'):
        raise ValueError(f"route must be 'auto', 'routed' or 'explicit', not {route!r}")

    install(_shell())
    _state.ended = False
    if route == 'auto' and _local():
        _state.mode = 'local'
        return 'local'

    _state.mode = 'explicit' if route == 'explicit' else 'routed'
    if start:
        kernel('the').start()

    return _state.mode


def detach() -> None:
    """Stop routing cells; the children keep running."""
    _state.mode = 'off'


def end() -> None:
    """Stop every child and forget how each starts; until the next setup a user cell shows `ENDED` and runs nothing."""
    _state.mode, _state.ended = 'off', True
    shutdown_all()
    _recipes.clear()


def push(**values: object) -> None:
    """Set globals in the Python child (in the host itself when local); values must be JSON-serialisable.

    Raises:
        TypeError: When a value cannot be written as JSON.
    """
    text = json.dumps(values)
    if python_here():
        _shell().user_ns.update(json.loads(text))
        return

    kernel('the').execute(f'globals().update(__import__("json").loads({text!r}))', silent=True)


def run(code: str) -> Result:
    """Run `code` in the Python child (in the host when local), output shown in the cell; raise `ChildError` on error.

    Raises:
        ChildError: When the code fails; it carries the child's own traceback.
    """
    if python_here():
        return _run_local(code)

    return _run_synced(kernel('the'), code)


def set_cwd(path: str | os.PathLike[str]) -> None:
    """Make `path` the working directory of the host and of every child (now, and when one starts later)."""
    path = os.path.abspath(os.fspath(path))
    os.chdir(path)
    for child in _kernels.values():
        child.cwd = path
        if child.running:
            child.execute(f'__import__("os").chdir({path!r})', silent=True)
            child.known_cwd = path
    for _argv, options in _recipes.values():
        options['cwd'] = path


atexit.register(shutdown_all)
