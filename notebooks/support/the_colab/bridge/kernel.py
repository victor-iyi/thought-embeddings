"""A child Jupyter kernel whose cells print into the host cell as they run."""

# Deferred annotations are the default only from 3.14; this module must also import on Colab's 3.12 and 3.13.
from __future__ import annotations

import collections
import contextlib
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final, cast

from jupyter_client.blocking.client import BlockingKernelClient
from jupyter_client.kernelspec import KernelSpecManager
from jupyter_client.manager import KernelManager

from .. import procs
from .output import (
    BridgeError,
    ChildError,
    HostSink,
    Interrupted,
    KernelDied,
    MimeBundle,
    RecordingSink,
    Result,
    Sink,
    Value,
    flush,
)

__all__ = [
    'BridgeError',
    'ChildError',
    'ChildKernel',
    'HostSink',
    'Interrupted',
    'KernelDied',
    'MimeBundle',
    'RecordingSink',
    'Result',
    'Sink',
    'Value',
    'environment',
    'flush',
]

type Message = dict[str, object]
"""One Jupyter message as jupyter_client returns it (header, parent_header, msg_type, content)."""

type Prelude = tuple[str, bool]
"""Code a child runs right after it starts, and whether it runs silently."""

POLL_SECONDS: Final[float] = 0.05
"""How long one wait for a child message lasts before the loop checks that the child is alive."""

REPLY_SECONDS: Final[float] = 5.0
"""How long to wait for the execute reply once the child is idle."""

# Long enough for a training run to stop at its next update, write its state and push it to a tier.
INTERRUPT_WAIT: Final[float] = 120.0
"""Seconds a child may take to stop after an interrupt before the host gives up waiting."""

STDERR_TAIL: Final[int] = 200
"""Lines of a child's process output kept for the report when it dies."""


CHILD_SOURCE: Final[Path] = Path(__file__).with_name('child.py')
"""Code every Python child runs silently at start: the `google.colab` hint and `!` commands without a terminal."""

# Variables the host's kernel sets for itself that would break a child of a different Python: Colab points PYTHONPATH
# at its own packages and MPLBACKEND at a backend the child may not have.
HOST_ONLY_ENV: Final[frozenset[str]] = frozenset(
    {
        'PYTHONPATH',
        'PYTHONHOME',
        'PYTHONSTARTUP',
        'VIRTUAL_ENV',
        'MPLBACKEND',
        'JPY_PARENT_PID',
        'PYDEVD_USE_FRAME_EVAL',
    }
)
"""Environment variables removed before a child starts."""

# A Python child loads no IPython configuration of the host's: Colab's own config names a kernel class only its host
# can import (the child would not start) and runs start-up lines that import `google.colab`. Command-line options win
# over every config file, the system-wide ones included; a private IPYTHONDIR keeps out the profile and its history.
ISOLATED: Final[tuple[str, ...]] = (
    '--IPKernelApp.kernel_class=ipykernel.ipkernel.IPythonKernel',
    '--InteractiveShellApp.exec_lines=[]',
    '--InteractiveShellApp.exec_files=[]',
    '--InteractiveShellApp.extensions=[]',
    '--InteractiveShellApp.matplotlib=None',
)
"""Options every ipykernel child starts with, so no host configuration reaches it."""

PROCS_SOURCE: Final[Path] = Path(__file__).resolve().parents[1] / 'procs.py'
"""The pid registry module, which a Python child loads by path to record the `!` commands it starts."""

_log = logging.getLogger(__name__)


def environment(extra: Mapping[str, str]) -> dict[str, str]:
    """The host environment minus `HOST_ONLY_ENV`, plus `extra`: what every child process starts with."""
    env = {key: value for key, value in os.environ.items() if key not in HOST_ONLY_ENV}
    if 'google.colab' in sys.modules or 'COLAB_RELEASE_TAG' in env or 'COLAB_NOTEBOOK_ID' in env:
        # The child has no `google.colab`; plotly's default there would be its own mime type, which needs a front-end
        # extension, while its 'colab' renderer emits plain HTML that loads plotly.js itself.
        env.setdefault('PLOTLY_RENDERER', 'colab')
    env.update(extra)

    return env


class ChildKernel:
    """A Jupyter kernel in a child process whose cells print into the host cell as they run.

    Note:
        Output is forwarded live and in order; a failing cell raises `ChildError` so the host cell fails too (which is
        what stops `nbconvert --execute` and "Run all").
    """

    # Each option is one fact about how the child starts; callers pass them by name through `configure`.
    def __init__(  # noqa: PLR0913
        self,
        name: str,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        startup_timeout: float = 120.0,
        interrupt_wait: float = INTERRUPT_WAIT,
        prelude: Sequence[Prelude] = (),
        registry: str | os.PathLike[str] | None = None,
        interrupt_mode: str = 'signal',
    ) -> None:
        """Describe a child; nothing starts until the first `execute` or `start`.

        Args:
            name (str): The name used in messages and by the magics.
            argv (Sequence[str]): The kernel command, with `{connection_file}` where the connection file goes.
            env (Mapping[str, str] | None): Variables set on top of the host environment (minus `HOST_ONLY_ENV`).
            cwd (str | os.PathLike[str] | None): The child's working directory at start; the host's by default.
            startup_timeout (float): Seconds to wait for the kernel to answer its first request.
            interrupt_wait (float): Seconds to let an interrupted cell finish stopping before the host gives up.
            prelude (Sequence[Prelude]): Cells run right after start, before the first user cell.
            registry (str | os.PathLike[str] | None): The session folder whose pid registry records the child;
                `THE_NB_SESSION` from `env` by default.
            interrupt_mode (str): How an interrupt reaches the child: 'signal' (SIGINT) or 'message' (a request).
        """
        self.name = name
        self.argv = list(argv)
        self.env = dict(env or {})
        self.cwd = os.fspath(cwd) if cwd is not None else None
        self.startup_timeout = startup_timeout
        self.interrupt_wait = interrupt_wait
        self.prelude = list(prelude)
        self.interrupt_mode = interrupt_mode
        registry = registry if registry is not None else self.env.get('THE_NB_SESSION') or None
        self.registry = os.fspath(registry) if registry is not None else None
        self.started_seconds: float | None = None
        self.known_cwd: str | None = None
        self._manager: KernelManager | None = None
        self._client: BlockingKernelClient | None = None
        self._pid: int | None = None
        self._start = ''
        self._spec_dir: str | None = None
        self._dead = False
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=STDERR_TAIL)

    @property
    def running(self) -> bool:
        """Whether the child process is alive."""
        return self._manager is not None and self._manager.is_alive()

    @property
    def pid(self) -> int | None:
        """The child's process id while it runs."""
        return self._pid if self.running else None

    def start(self) -> None:
        """Start the child, wait until it answers and run its prelude, or raise `KernelDied` with its output."""
        if self._manager is not None:
            return

        began = time.perf_counter()
        manager = KernelManager(kernel_name='child', kernel_spec_manager=self._spec_manager())
        cwd = self.cwd or os.getcwd()
        options: dict[str, object] = {}
        hook = procs.parent_death_hook()
        if hook is not None:
            options['preexec_fn'] = hook
        variables = environment(self.env)
        if self._isolated:
            variables['IPYTHONDIR'] = os.path.join(str(self._spec_dir), 'ipython')
        # The process's own stdout and stderr (not the cell's) are read here: left inherited, the host kernel would
        # capture them at the file-descriptor level and print them into whatever cell is running.
        manager.start_kernel(env=variables, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **options)
        self._pump(manager)
        # `KernelManager.client` builds its blocking client class; 7.4 annotates the base class.
        client = cast(BlockingKernelClient, manager.client())
        client.start_channels()
        try:
            client.wait_for_ready(timeout=self.startup_timeout)
        except BaseException as error:
            client.stop_channels()
            manager.shutdown_kernel(now=True)
            raise KernelDied(f'the {self.name!r} kernel did not start:\n{self.stderr_tail()}') from error

        self._manager, self._client, self._dead = manager, client, False
        self._pid = manager.provisioner.process.pid if manager.provisioner is not None else None  # type: ignore[attr-defined]
        self.known_cwd = cwd
        if self._pid is not None:
            kind = f'kernel:{self.name}'
            entry = procs.register(self.registry, self._pid, kind) if self.registry is not None else None
            self._start = entry.start if entry is not None else procs.start_token(self._pid)
        try:
            self._run_prelude()
        except BaseException:
            self.shutdown()
            raise

        self.started_seconds = time.perf_counter() - began

    def execute(
        self,
        code: str,
        *,
        silent: bool = False,
        user_expressions: Mapping[str, str] | None = None,
        sink: Sink | None = None,
    ) -> Result:
        """Run one cell in the child, forwarding its output live; raise `ChildError` if it fails.

        Note:
            A host interrupt interrupts the child, keeps forwarding until it is idle (at most `interrupt_wait`
            seconds), prints one line saying what was interrupted, and re-raises `KeyboardInterrupt`.
        """
        if self._dead:
            raise KernelDied(f'the {self.name!r} kernel died; `%bridge restart {self.name}` starts a new one')

        self.start()
        assert self._client is not None
        msg_id = self._client.execute(
            code,
            silent=silent,
            store_history=not silent,
            user_expressions=dict(user_expressions or {}),
            allow_stdin=False,
        )
        error: ChildError | None = None
        result = Result(status='ok', execution_count=None)
        sink = sink or HostSink()
        try:
            for message in self._messages(msg_id):
                error = self._forward(message, result, sink) or error
        except KeyboardInterrupt as interrupt:
            self._stop(msg_id, result, sink, code)
            raise Interrupted(*interrupt.args) from None
        finally:
            flush()

        reply = self._reply(msg_id)
        result.status = str(reply.get('status', result.status))
        count = reply.get('execution_count')
        result.execution_count = count if isinstance(count, int) else None
        expressions = reply.get('user_expressions')
        result.user_expressions = expressions if isinstance(expressions, dict) else {}
        if error is None and result.status == 'error':
            error = ChildError(
                self.name,
                str(reply.get('ename', 'Error')),
                str(reply.get('evalue', '')),
                list(reply.get('traceback', [])),  # type: ignore[arg-type]
            )
        if error is not None:
            raise error

        return result

    def interrupt(self) -> None:
        """Interrupt the running cell with a SIGINT; the child keeps its variables."""
        if self._manager is not None and self.running:
            self._manager.interrupt_kernel()

    def restart(self) -> None:
        """Stop the child (if alive) and start a fresh one; every variable is lost."""
        self.shutdown()
        self.start()

    def shutdown(self) -> None:
        """Stop the child process at once and close its channels."""
        if self._client is not None:
            self._client.stop_channels()
        if self._manager is not None:
            # A hard kill: it needs no event loop, so it also works from `atexit`, where a graceful shutdown fails on
            # ipykernel 6.17 ('Event loop stopped before Future completed'). The child leads its own process group, so
            # the subprocesses its cells started go too; each `!` command has a session of its own and a registry
            # entry, and is stopped by the child on interrupt or by `reap` once its owner is gone.
            if self._pid is not None:
                procs.stop(self._pid, self._start)
            process = self._manager.provisioner.process if self._manager.provisioner else None  # type: ignore[attr-defined]
            with contextlib.suppress(Exception):
                if process is not None:
                    process.kill()
                    process.wait(timeout=5)
                self._manager.cleanup_resources()
            if self.registry is not None and self._pid is not None:
                with contextlib.suppress(OSError):
                    procs.unregister(self.registry, self._pid)
        self._manager = self._client = None
        self._pid = None
        self._start = ''
        self._dead = False
        self.known_cwd = None
        if self._spec_dir is not None:
            shutil.rmtree(self._spec_dir, ignore_errors=True)
            self._spec_dir = None

    @property
    def _isolated(self) -> bool:
        """Whether this child is an ipykernel, which then starts with `ISOLATED` and a private IPYTHONDIR."""
        return any('ipykernel' in part for part in self.argv)

    def stderr_tail(self, lines: int = 20) -> str:
        """The last `lines` lines the child process wrote to its own stdout and stderr (not the cell's)."""
        return '\n'.join(list(self._stderr_tail)[-lines:])

    def _run_prelude(self) -> None:
        # The start-up code is Python: a child of another language (the Rust kernel) runs only its own prelude.
        start_up: list[Prelude] = []
        if self._isolated:
            source = CHILD_SOURCE.read_text(encoding='utf-8')
            namespace = f"{{'__name__': '__the_bridge__', '__procs__': {str(PROCS_SOURCE)!r}}}"
            start_up.append((f'exec(compile({source!r}, {str(CHILD_SOURCE.name)!r}, "exec"), {namespace})', True))

        for code, silent in [*start_up, *self.prelude]:
            self.execute(code, silent=silent)

    def _stop(self, msg_id: str, result: Result, sink: Sink, code: str) -> None:
        """Interrupt the child, forward what it prints while it stops, and say what was interrupted."""
        self.interrupt()
        began = time.monotonic()
        idle = False
        with contextlib.suppress(KeyboardInterrupt):
            for message in self._messages(msg_id, deadline=began + self.interrupt_wait):
                self._forward(message, result, sink)
            idle = self._last_idle
        waited = time.monotonic() - began
        first = next((line.strip() for line in code.splitlines() if line.strip()), '')
        if idle:
            text = f'Interrupted the {self.name!r} kernel while it ran `{first[:80]}`; it stopped after {waited:.1f} s.'
        else:
            text = (
                f'Interrupted the {self.name!r} kernel while it ran `{first[:80]}`; it had not stopped after '
                f'{waited:.0f} s, so it may still be finishing (`%bridge status`; `%bridge restart {self.name}` '
                'drops its variables).'
            )
        flush()
        sink.stream('stderr', text + '\n')
        _log.info('%s', text)

    def _spec_manager(self) -> KernelSpecManager:
        # A private kernelspec folder: argv and env stay ours, and nothing is installed for the user.
        self._spec_dir = tempfile.mkdtemp(prefix=f'bridge-{self.name}-')
        folder = os.path.join(self._spec_dir, 'child')
        os.makedirs(folder)
        argv = [*self.argv, *ISOLATED] if self._isolated else self.argv
        spec = {'argv': argv, 'display_name': self.name, 'language': 'python', 'interrupt_mode': self.interrupt_mode}
        with open(os.path.join(folder, 'kernel.json'), 'w', encoding='utf-8') as file:
            json.dump(spec, file)

        return KernelSpecManager(kernel_dirs=[self._spec_dir])

    def _pump(self, manager: KernelManager) -> None:
        # Drain the process output for the kernel's life: once the pipe fills, the kernel blocks on its next write.
        stream = manager.provisioner.process.stdout  # type: ignore[union-attr]

        def drain() -> None:
            with contextlib.suppress(OSError, ValueError):
                for raw in iter(stream.readline, b''):
                    line = raw.decode('utf-8', 'replace').rstrip('\n')
                    self._stderr_tail.append(line)

        threading.Thread(target=drain, name=f'bridge-{self.name}-output', daemon=True).start()

    _last_idle: bool = False

    def _messages(self, msg_id: str, deadline: float | None = None) -> Iterator[Message]:
        """Yield the iopub messages of one request until the child is idle, checking that it is still alive."""
        assert self._client is not None
        idle = False
        self._last_idle = False
        while True:
            if idle:
                self._last_idle = True
                return
            if deadline is not None and time.monotonic() > deadline:
                return

            try:
                message = self._client.get_iopub_msg(timeout=POLL_SECONDS)
            except queue.Empty:
                if not self.running:
                    self._dead = True
                    raise KernelDied(
                        f'the {self.name!r} kernel died while running the cell:\n{self.stderr_tail()}'
                    ) from None
                continue

            if message['parent_header'].get('msg_id') != msg_id:
                continue
            if message['msg_type'] == 'status':
                # Idle ends the request; the loop top returns once it has seen the flag.
                idle = message['content']['execution_state'] == 'idle'
                continue

            yield message

    def _forward(self, message: Message, result: Result, sink: Sink) -> ChildError | None:
        """Show one child message through `sink`; return its error, if any."""
        kind, content = message['msg_type'], message['content']
        assert isinstance(content, dict)
        if kind == 'stream':
            sink.stream(content['name'], content['text'])
        elif kind in ('display_data', 'update_display_data'):
            update = kind == 'update_display_data'
            result.updates += update
            result.displays += not update
            transient = content.get('transient') or {}
            sink.display(content['data'], content.get('metadata') or {}, transient, update)
        elif kind == 'execute_result':
            data = content['data']
            if data and result.value is not None:
                # A cell may send more than one result: an earlier one is shown, and the last is the cell's value.
                sink.display(result.value, result.value_metadata, {}, False)
            if data:
                result.value, result.value_metadata = data, content.get('metadata') or {}
        elif kind == 'clear_output':
            sink.clear(bool(content.get('wait', False)))
        elif kind == 'error':
            return ChildError(self.name, content['ename'], content['evalue'], content['traceback'])

        return None

    def _reply(self, msg_id: str) -> dict[str, object]:
        assert self._client is not None
        deadline = time.monotonic() + REPLY_SECONDS
        while time.monotonic() < deadline:
            try:
                reply = self._client.get_shell_msg(timeout=POLL_SECONDS)
            except queue.Empty:
                continue
            if reply['parent_header'].get('msg_id') == msg_id:
                return reply['content']

        return {}
