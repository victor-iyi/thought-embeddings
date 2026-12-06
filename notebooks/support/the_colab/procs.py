"""Records the processes a notebook session starts, and stops the ones whose owning kernel is gone.

Note:
    "Restart session" on Colab kills the host kernel without running `atexit`, so its child kernels, builds, shell
    commands and sampler live on and keep the GPU. Linux children get a parent-death signal; `reap` catches
    everything else on the next `setup`.
"""

# Deferred annotations are the default only from 3.14; this module must also import on Colab's 3.12 and 3.13.
from __future__ import annotations

import contextlib
import ctypes
import json
import logging
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Final, Literal

__all__ = ['Entry', 'entries', 'kill', 'parent_death_hook', 'reap', 'register', 'start_token', 'stop', 'unregister']

REGISTRY: Final[str] = 'pids.json'
"""The registry's file name inside a session folder."""

SCHEMA: Final[str] = 'the.notebooks.pids/1'
"""The registry's schema tag."""

MAX_ENTRIES: Final[int] = 1024
"""Entries kept per registry; the oldest dead ones go first when it is full."""

PS_TIMEOUT: Final[float] = 5.0
"""Seconds one `ps` call may take (macOS only; Linux reads `/proc`)."""

GROUP_FIELD: Final[int] = 2
"""Index of the process group id among the `/proc/<pid>/stat` fields after the command name."""

SESSION_FIELD: Final[int] = 3
"""Index of the session id among the `/proc/<pid>/stat` fields after the command name."""

STARTTIME_FIELD: Final[int] = 19
"""Index of the start time among the `/proc/<pid>/stat` fields after the command name (field 22 of the file)."""

PR_SET_PDEATHSIG: Final[int] = 1
"""The `prctl` option that sends a signal to a process when its parent dies (Linux)."""

type State = Literal['same', 'other', 'gone']
"""What a recorded pid is now: the recorded process, another process that reuses the number, or nothing."""

_log = logging.getLogger(__name__)
_guard = threading.Lock()


@dataclass(frozen=True, slots=True)
class Entry:
    """One spawned process: its pid and start time, its kind, and the kernel process that owns it."""

    pid: int
    kind: str
    owner: int
    owner_start: str
    start: str


ENTRY_FIELDS: Final = frozenset(field.name for field in fields(Entry))
"""The keys a registry row may carry."""


def register(folder: str | os.PathLike[str], pid: int, kind: str) -> Entry:
    """Record `pid` (a child kernel, a build, a shell command, the sampler) as owned by this kernel process.

    Args:
        folder (str | os.PathLike[str]): The session folder that holds the registry.
        pid (int): The process to record.
        kind (str): What it is, for messages: 'kernel:the', 'build', 'shell', 'sampler'.
    """
    entry = Entry(pid, kind, os.getpid(), _own_start(), start_token(pid))
    with _registry(Path(folder)) as current:
        current[:] = [kept for kept in current if kept.pid != pid]
        current.append(entry)
        if len(current) > MAX_ENTRIES:
            current[:] = [kept for kept in current if _alive(kept.pid, kept.start)][-MAX_ENTRIES:]

    return entry


def unregister(folder: str | os.PathLike[str], pid: int) -> None:
    """Forget `pid` (it exited, or this kernel stopped it)."""
    with _registry(Path(folder)) as current:
        current[:] = [kept for kept in current if kept.pid != pid]


def entries(folder: str | os.PathLike[str]) -> list[Entry]:
    """The processes recorded in the session folder `folder`."""
    return _read(Path(folder) / REGISTRY)


def reap(folder: str | os.PathLike[str]) -> list[Entry]:
    """Kill every recorded process whose owning kernel is gone and return what was killed.

    Note:
        `folder` is a session folder, or the folder holding every session (each subfolder's registry is read).
        A pid that now belongs to another program, or whose start time was never read, is forgotten, never killed.
    """
    root = Path(folder)
    registries = [root] if (root / REGISTRY).exists() else sorted(path.parent for path in root.glob(f'*/{REGISTRY}'))
    reaped: list[Entry] = []
    for registry in registries:
        with _registry(registry) as current:
            states: dict[int, State] = {entry.pid: _state(entry.pid, entry.start) for entry in current}
            doomed = _orphans(current, states)
            kept = []
            for entry in current:
                if entry.pid in doomed:
                    if _signal_tree(entry.pid, states[entry.pid], signal.SIGKILL):
                        reaped.append(entry)
                elif entry.start and states[entry.pid] != 'other':
                    # A live process, or a leader that exited while its owner still runs (the owner forgets it).
                    kept.append(entry)
            current[:] = kept

    if reaped:
        _log.info('reaped %d orphaned processes: %s', len(reaped), ', '.join(f'{e.kind} {e.pid}' for e in reaped))

    return reaped


def stop(pid: int, start: str, sig: int = signal.SIGKILL) -> None:
    """Signal `pid` and everything it leads, unless the pid now belongs to another process.

    Note:
        A leader that already exited still has its process group (and, on Linux, its session) signalled: a `!`
        command's children or a kernel's subprocesses outlive their leader. An empty `start` signals nothing.
    """
    if start:
        _signal_tree(pid, _state(pid, start), sig)


def kill(pid: int, *, group: bool) -> None:
    """Kill `pid` at once (and its process group when it leads one); a process already gone is not an error."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if group:
            os.killpg(pid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)


def start_token(pid: int) -> str:
    """What tells `pid` apart from a later process that reuses the number: its start time, or '' when unreadable."""
    token = _start_token(pid)

    return token or _start_token(pid)


def parent_death_hook() -> Callable[[], None] | None:
    """A `preexec_fn` that kills the child when this process dies (Linux), or None where the OS has no such signal.

    Note:
        Linux sends the signal when the *thread* that forked dies; jupyter_client forks from the kernel's main thread
        or from its long-lived event-loop thread, and cells run on the main thread, so both live as long as the host.
    """
    if not sys.platform.startswith('linux'):
        return None
    try:
        prctl = ctypes.CDLL(None, use_errno=True).prctl
    except (OSError, AttributeError):
        return None

    parent = os.getpid()

    def hook() -> None:
        prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
        # The parent may have died between fork and prctl; then nothing would ever send the signal.
        if os.getppid() != parent:
            os._exit(1)

    return hook


def _alive(pid: int, start: str) -> bool:
    """Whether `pid` runs and is the process that was recorded (any process with that pid when no start was read)."""
    state = _state(pid, start)

    return state == 'same' or (state == 'other' and not start)


def _state(pid: int, start: str) -> State:
    """'same' when `pid` runs and started at `start`, 'other' when the pid now names another process, else 'gone'."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return 'gone'
    except PermissionError:
        pass

    return 'same' if start and _start_token(pid) == start else 'other'


def _orphans(current: list[Entry], states: dict[int, State]) -> set[int]:
    """The recorded pids to kill: their owner is gone, or is itself one of them (a kernel and the `!` it started)."""
    doomed: set[int] = set()
    grew = True
    while grew:
        grew = False
        for entry in current:
            if entry.pid in doomed or not entry.start or states[entry.pid] == 'other':
                continue

            if not _alive(entry.owner, entry.owner_start) or entry.owner in doomed:
                doomed.add(entry.pid)
                grew = True

    return doomed


def _signal_tree(pid: int, state: State, sig: int) -> bool:
    """Signal `pid`, its process group and its Linux session, and say whether anything was there to signal.

    Note:
        Neither Linux nor macOS hands out a pid still in use as a group or session id, so once the leader is gone
        whatever carries its pid as group or session is its own.
    """
    if state == 'other':
        return False

    signalled = False
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if state == 'gone' or _leads_group(pid):
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
        signalled = True
    for member in _members(pid):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(member, sig)
            signalled = True

    return signalled


def _members(leader: int) -> list[int]:
    """Processes whose group or session id is `leader` (Linux, from `/proc`; elsewhere the group signal covers it)."""
    proc = Path('/proc')
    if not proc.is_dir():
        return []

    found = []
    for name in os.listdir(proc):
        if not name.isdigit():
            continue
        try:
            fields = (proc / name / 'stat').read_text(encoding='utf-8', errors='replace').rpartition(')')[2].split()
        except OSError:
            continue
        if len(fields) > SESSION_FIELD and leader in (int(fields[GROUP_FIELD]), int(fields[SESSION_FIELD])):
            found.append(int(name))

    return found


def _leads_group(pid: int) -> bool:
    try:
        return os.getpgid(pid) == pid
    except OSError:
        return False


_own: list[str] = []


def _own_start() -> str:
    if not _own:
        _own.append(start_token(os.getpid()))

    return _own[0]


def _start_token(pid: int) -> str:
    """A string that differs between two processes that held the same pid: the start time, or '' if unreadable."""
    stat = Path(f'/proc/{pid}/stat')
    if stat.exists():
        try:
            # The command name (field 2) may hold spaces and parentheses; the fields after its last ')' are plain.
            fields = stat.read_text(encoding='utf-8', errors='replace').rpartition(')')[2].split()
        except OSError:
            return ''

        return fields[STARTTIME_FIELD] if len(fields) > STARTTIME_FIELD else ''

    # A fixed locale and zone: `lstart` is a formatted date, and two kernels under different settings must agree.
    try:
        done = subprocess.run(
            ['ps', '-o', 'lstart=', '-p', str(pid)],
            capture_output=True,
            text=True,
            timeout=PS_TIMEOUT,
            check=False,
            env={**os.environ, 'LC_ALL': 'C', 'TZ': 'UTC'},
        )
    except (OSError, subprocess.TimeoutExpired):
        return ''

    return done.stdout.strip()


def _read(path: Path) -> list[Entry]:
    try:
        document = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    if not isinstance(document, dict) or document.get('schema') != SCHEMA:
        return []

    # A registry an older version wrote may hold keys this one no longer has.
    return [
        Entry(**{name: value for name, value in row.items() if name in ENTRY_FIELDS})
        for row in document.get('processes', [])
        if isinstance(row, dict)
    ]


@contextlib.contextmanager
def _registry(folder: Path) -> Iterator[list[Entry]]:
    """Read, let the caller edit, and atomically rewrite the registry, under a lock other kernels respect."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / REGISTRY
    with _guard, _file_lock(folder / f'{REGISTRY}.lock'):
        current = _read(path)
        yield current

        document = {'schema': SCHEMA, 'processes': [asdict(entry) for entry in current]}
        temporary = path.with_name(f'{REGISTRY}.{os.getpid()}.tmp')
        temporary.write_text(json.dumps(document, indent=1), encoding='utf-8')
        os.replace(temporary, path)


@contextlib.contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """An exclusive advisory lock on `path` (POSIX); two notebooks may reap the same sessions folder at once."""
    try:
        import fcntl  # noqa: PLC0415 - POSIX only; Colab is Linux
    except ImportError:
        yield
        return

    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
