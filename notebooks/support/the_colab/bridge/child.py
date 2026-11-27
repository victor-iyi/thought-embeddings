"""Start-up code every Python child kernel runs silently: a `google.colab` hint, and `!` commands with no terminal.

The host sends this file's text to the child, which runs it under the module name `__the_bridge__` with `__procs__`
naming the pid registry module; importing it on the host does nothing.
"""

# Deferred annotations are the default only from 3.14; this file must also compile on Colab's 3.12 and 3.13.
from __future__ import annotations

import codecs
import contextlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Final

HINT: Final[str] = (
    'google.colab exists only in the Colab host kernel, not in this Python 3.14 child: '
    'put %%host on the first line of this cell to run it on the host'
)
"""The one line a `google.colab` import raises in the child."""

STOP_SECONDS: Final[float] = 5.0
"""Seconds an interrupted `!` command gets after SIGINT before it is killed."""

CHUNK: Final[int] = 65_536
"""Bytes read from a command's output at a time."""

SESSION_ENV: Final[str] = 'THE_NB_SESSION'
"""The session folder whose pid registry records each `!` command, so the next setup can stop an orphaned one."""

_procs: list[ModuleType] = []


class ColabHint(importlib.abc.MetaPathFinder):
    """Raises the one-line hint for `google.colab`, and lets `google` resolve to an empty package when absent."""

    def find_spec(
        self, fullname: str, path: Sequence[str] | None = None, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        """Refuse `google.colab` with the hint; leave every other name to the normal finders."""
        if fullname == 'google.colab' or fullname.startswith('google.colab.'):
            raise ModuleNotFoundError(HINT, name=fullname)
        if fullname != 'google':
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, 'find_spec'):
                continue
            spec = finder.find_spec(fullname, path, target)  # type: ignore[call-arg]
            if spec is not None:
                return spec

        # No `google` package in this interpreter: an empty namespace package, so `google.colab` reaches the hint.
        return importlib.machinery.ModuleSpec('google', None, is_package=True)


def run(command: str) -> int:
    """Run a shell command with stdin closed and no terminal, streaming its output; return its exit code.

    Note:
        A command that prompts fails at once instead of waiting on a terminal nobody can type into.
    """
    process = subprocess.Popen(  # noqa: S602 - a `!` line is a shell command by definition
        command,
        shell=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        preexec_fn=_death_hook(),  # noqa: PLW1509 - only the parent-death prctl, fork-safe
    )
    assert process.stdout is not None
    # Its own session keeps it out of the kernel's group; the registry lets `reap` find it and its children once the
    # kernel is gone (on Linux the parent-death signal ends the shell, not what the shell started).
    folder = os.environ.get(SESSION_ENV) if _procs else None
    if folder:
        _procs[0].register(folder, process.pid, 'shell')
    decoder = codecs.getincrementaldecoder('utf-8')('replace')
    try:
        while chunk := os.read(process.stdout.fileno(), CHUNK):
            sys.stdout.write(decoder.decode(chunk))
            sys.stdout.flush()
        sys.stdout.write(decoder.decode(b'', final=True))

        return process.wait()
    except KeyboardInterrupt:
        _stop(process)
        raise
    finally:
        process.stdout.close()
        if folder:
            with contextlib.suppress(OSError):
                _procs[0].unregister(folder, process.pid)


def _stop(process: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=STOP_SECONDS)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _death_hook() -> Callable[[], None] | None:
    return _procs[0].parent_death_hook() if _procs else None


def _load_procs(path: object) -> None:
    """Load the pid registry module from the host's file (the child's path need not hold `the_colab`)."""
    if _procs or not isinstance(path, str) or not os.path.isfile(path):
        return

    spec = importlib.util.spec_from_file_location('__the_bridge_procs__', path)
    if spec is None or spec.loader is None:
        return

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _procs.append(module)


def install() -> None:
    """Install the hint finder and replace the shell's `system` and `getoutput` with terminal-free versions."""
    _load_procs(globals().get('__procs__'))
    if not any(isinstance(finder, ColabHint) for finder in sys.meta_path):
        sys.meta_path.insert(0, ColabHint())
    for name in [name for name in sys.modules if name == 'google.colab' or name.startswith('google.colab.')]:
        del sys.modules[name]

    from IPython import get_ipython  # noqa: PLC0415 - only inside a kernel
    from IPython.utils.text import LSString, SList  # noqa: PLC0415

    shell = get_ipython()
    if shell is None:
        return

    def system(cmd: str) -> None:
        if cmd.rstrip().endswith('&'):
            raise OSError('Background processes not supported.')

        code = run(shell.var_expand(cmd, depth=1))
        shell.user_ns['_exit_code'] = code
        if getattr(shell, 'system_raise_on_error', False) and code != 0:
            raise subprocess.CalledProcessError(code, cmd)

    def getoutput(cmd: str, split: bool = True, depth: int = 0) -> SList | LSString:
        if cmd.rstrip().endswith('&'):
            raise OSError('Background processes not supported.')

        done = subprocess.run(  # noqa: S602 - a `!!` line is a shell cmd by definition
            shell.var_expand(cmd, depth=depth + 1),
            shell=True,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors='replace',
            start_new_session=True,
            preexec_fn=_death_hook(),  # noqa: PLW1509 - only the parent-death prctl, fork-safe
            check=False,
        )
        output = done.stdout + done.stderr

        return SList(output.splitlines()) if split else LSString(output)

    shell.system = shell.system_piped = system
    shell.getoutput = getoutput


if __name__ == '__the_bridge__':
    install()
