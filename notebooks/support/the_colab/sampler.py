"""The session's resource sampler: `python -m the_colab.sampler <session folder>`.

It tails `stages.jsonl` and, only while at least one stage is open, appends one reading a second to `samples.jsonl`:
CPU, RAM in use, free disk, and per NVIDIA GPU utilisation, memory in use, power and temperature. Facts that do not
change (total RAM, a GPU's name and memory) are in `session.json`, not on every line. A stage whose start mark names a
process that is gone counts as closed. The sampler exits when its parent is gone.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import shutil
import sys
import time
from dataclasses import dataclass, field
from typing import Final

from the_colab import runtime

PERIOD_SECONDS: Final = 1.0
"""Time between readings while a stage is open."""

# A line is about 93 bytes without a GPU and 169 with one (a reading of this shape, measured), so the bound holds
# roughly 4.5 to 8 days of 1 Hz readings, longer than any Colab VM lives.
MAX_SAMPLE_BYTES: Final = 64 << 20
"""Largest `samples.jsonl` may grow; past it the sampler stops writing."""

SMI_PERIOD_SECONDS: Final = 5.0
"""Time between `nvidia-smi` runs when NVML does not load; the readings between repeat the last one."""

GPU_FIELDS: Final = ('index', 'util', 'mem_used', 'power_w', 'temp_c')
"""The per-GPU fields written on every line."""

MAX_LINE_BYTES: Final = 1 << 16
"""Longest stage mark read; a longer line is skipped."""

IDLE: Final = 3
"""Index of the idle ticks in a `/proc/stat` cpu line (after the label)."""

IOWAIT: Final = 4
"""Index of the I/O-wait ticks, counted as idle."""


@dataclass(slots=True)
class Stages:
    """Which stages are open, read incrementally from `stages.jsonl`."""

    path: pathlib.Path
    offset: int = 0
    partial: bytes = b''
    open: dict[str, int | None] = field(default_factory=dict)

    def read(self) -> None:
        """Read the marks written since the last call; a half-written last line waits for the next call."""
        try:
            with self.path.open('rb') as handle:
                handle.seek(self.offset)
                chunk = handle.read(MAX_LINE_BYTES * 16)
        except FileNotFoundError:
            return

        self.offset += len(chunk)
        lines = (self.partial + chunk).split(b'\n')
        self.partial = lines.pop()
        if len(self.partial) > MAX_LINE_BYTES:
            self.partial = b''

        for line in lines:
            self._apply(line)

    def _apply(self, line: bytes) -> None:
        try:
            mark = json.loads(line)
        except ValueError:
            return

        if not isinstance(mark, dict) or not isinstance(mark.get('stage'), str):
            return

        if mark.get('event') == 'start':
            pid = mark.get('pid')
            self.open[mark['stage']] = pid if isinstance(pid, int) and not isinstance(pid, bool) else None
        elif mark.get('event') == 'stop':
            self.open.pop(mark['stage'], None)

    def close_orphans(self) -> None:
        """Close every open stage whose writing process is gone (it died without its stop mark)."""
        for stage, pid in list(self.open.items()):
            if pid is not None and not _alive(pid):
                del self.open[stage]


class _Cpu:
    """CPU busy fraction between two calls, from `/proc/stat` on Linux and the Mach host counters on macOS."""

    def __init__(self) -> None:
        self._last = self._ticks()

    def _ticks(self) -> tuple[int, int] | None:
        """(busy, total) CPU ticks since boot, or `None` where they cannot be read."""
        if sys.platform == 'linux':
            try:
                fields = pathlib.Path('/proc/stat').read_text(encoding='ascii').splitlines()[0].split()[1:]
            except (OSError, IndexError):
                return None

            values = [int(value) for value in fields]
            idle = values[IDLE] + (values[IOWAIT] if len(values) > IOWAIT else 0)

            return sum(values) - idle, sum(values)

        if sys.platform == 'darwin':
            return _mach_cpu()

        return None

    def fraction(self) -> float | None:
        """Busy fraction 0..1 since the previous call."""
        now = self._ticks()
        last, self._last = self._last, now
        if now is None or last is None or now[1] <= last[1]:
            return None

        return round((now[0] - last[0]) / (now[1] - last[1]), 4)


def _mach_cpu() -> tuple[int, int] | None:
    """(busy, total) ticks from `host_statistics(HOST_CPU_LOAD_INFO)`: user, system, idle, nice."""
    try:
        system = ctypes.CDLL('/usr/lib/libSystem.dylib')
        system.mach_host_self.restype = ctypes.c_uint
        ticks = (ctypes.c_uint * 4)()
        count = ctypes.c_uint(4)
        if system.host_statistics(system.mach_host_self(), 3, ticks, ctypes.byref(count)) != 0:
            return None
    except (OSError, AttributeError):
        return None

    user, kernel, idle, nice = (int(value) for value in ticks)

    return user + kernel + nice, user + kernel + idle + nice


class _VmStatistics64(ctypes.Structure):
    """The Mach `vm_statistics64` structure."""

    _fields_ = (
        ('free_count', ctypes.c_uint),
        ('active_count', ctypes.c_uint),
        ('inactive_count', ctypes.c_uint),
        ('wire_count', ctypes.c_uint),
        ('zero_fill_count', ctypes.c_uint64),
        ('reactivations', ctypes.c_uint64),
        ('pageins', ctypes.c_uint64),
        ('pageouts', ctypes.c_uint64),
        ('faults', ctypes.c_uint64),
        ('cow_faults', ctypes.c_uint64),
        ('lookups', ctypes.c_uint64),
        ('hits', ctypes.c_uint64),
        ('purges', ctypes.c_uint64),
        ('purgeable_count', ctypes.c_uint),
        ('speculative_count', ctypes.c_uint),
        ('decompressions', ctypes.c_uint64),
        ('compressions', ctypes.c_uint64),
        ('swapins', ctypes.c_uint64),
        ('swapouts', ctypes.c_uint64),
        ('compressor_page_count', ctypes.c_uint),
        ('throttled_count', ctypes.c_uint),
        ('external_page_count', ctypes.c_uint),
        ('internal_page_count', ctypes.c_uint),
        ('total_uncompressed_pages_in_compressor', ctypes.c_uint64),
    )


def ram_used() -> int | None:
    """RAM in use in bytes: total minus available on Linux; app, wired and compressed memory on macOS."""
    if sys.platform == 'linux':
        try:
            info = dict(
                line.split(':', 1) for line in pathlib.Path('/proc/meminfo').read_text(encoding='ascii').splitlines()
            )
            total, available = (int(info[name].split()[0]) * 1024 for name in ('MemTotal', 'MemAvailable'))
        except (OSError, KeyError, ValueError):
            return None

        return total - available

    if sys.platform != 'darwin':
        return None

    try:
        system = ctypes.CDLL('/usr/lib/libSystem.dylib')
        system.mach_host_self.restype = ctypes.c_uint
        stats = _VmStatistics64()
        count = ctypes.c_uint(ctypes.sizeof(stats) // ctypes.sizeof(ctypes.c_int))
        if system.host_statistics64(system.mach_host_self(), 4, ctypes.byref(stats), ctypes.byref(count)) != 0:
            return None
    except (OSError, AttributeError):
        return None

    pages = stats.internal_page_count - stats.purgeable_count + stats.wire_count + stats.compressor_page_count

    return pages * os.sysconf('SC_PAGE_SIZE')


class Reader:
    """Takes one reading in the `samples.jsonl` shape."""

    def __init__(self, disk: pathlib.Path) -> None:
        """Prepare the counters; `disk` is the folder whose free space is read."""
        self._disk = disk
        self._cpu = _Cpu()
        self._nvml = runtime.Nvml.load()
        self._smi = self._nvml is None and shutil.which('nvidia-smi') is not None
        self._last: list[runtime.Sample] = []
        self._last_at = -SMI_PERIOD_SECONDS

    def gpus(self) -> list[runtime.Sample]:
        """One reading per NVIDIA GPU (the changing fields only), `[]` without one."""
        if self._nvml is not None:
            readings = self._nvml.samples()
        elif self._smi:
            # Each `nvidia-smi` reading is a process; between runs the last reading stands.
            if time.monotonic() - self._last_at >= SMI_PERIOD_SECONDS:
                self._last, self._last_at = runtime.smi_samples()[0], time.monotonic()

            readings = self._last
        else:
            return []

        return [{name: reading.get(name) for name in GPU_FIELDS} for reading in readings]

    def tick(self) -> None:
        """Advance the CPU counter without a reading, so a stage's first reading covers one period, not the gap."""
        self._cpu.fraction()

    def read(self) -> dict[str, object]:
        """A reading now."""
        try:
            disk_free: int | None = shutil.disk_usage(self._disk).free
        except OSError:
            disk_free = None

        return {
            't': time.time(),
            'cpu': self._cpu.fraction(),
            'ram_used': ram_used(),
            'disk_free': disk_free,
            'gpu': self.gpus(),
        }


def _alive(pid: int) -> bool:
    """Whether a process runs (one owned by another user counts as running)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True

    return True


def _parent_alive(parent: int) -> bool:
    """Whether the parent still runs and is still this process's parent (init as the parent means it is gone)."""
    if parent <= 1 or os.getppid() != parent:
        return False

    return _alive(parent)


def run(folder: pathlib.Path, parent: int, *, period: float = PERIOD_SECONDS, disk: pathlib.Path | None = None) -> int:
    """Sample while stages are open until the parent is gone; return the number of readings written."""
    stages = Stages(folder / 'stages.jsonl')
    samples = folder / 'samples.jsonl'
    reader = Reader(disk or folder)
    written = 0
    full = False
    deadline = time.monotonic()
    while _parent_alive(parent):
        stages.read()
        stages.close_orphans()
        if stages.open and not full:
            line = json.dumps(reader.read(), separators=(',', ':')) + '\n'
            size = samples.stat().st_size if samples.exists() else 0
            if size + len(line) > MAX_SAMPLE_BYTES:
                print(f'samples.jsonl reached {MAX_SAMPLE_BYTES} bytes; no more readings', file=sys.stderr)
                full = True
            else:
                with samples.open('a', encoding='utf-8') as handle:
                    handle.write(line)

                written += 1
        elif not stages.open:
            reader.tick()

        deadline += period
        time.sleep(max(deadline - time.monotonic(), 0.0))
        deadline = max(deadline, time.monotonic() - period)

    return written


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """The sampler's command line."""
    parser = argparse.ArgumentParser(
        prog='python -m the_colab.sampler', description='Append 1 Hz resource readings while a notebook stage is open.'
    )
    parser.add_argument('folder', type=pathlib.Path, help='the session folder holding stages.jsonl')
    parser.add_argument('--parent', type=int, default=os.getppid(), help='exit when this process is gone')
    parser.add_argument('--period', type=float, default=PERIOD_SECONDS, help='seconds between readings')
    parser.add_argument('--disk', type=pathlib.Path, default=None, help='the folder whose free space is read')

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the sampler from the command line."""
    arguments = parse_arguments(argv)
    run(arguments.folder, arguments.parent, period=arguments.period, disk=arguments.disk)

    return 0


if __name__ == '__main__':
    sys.exit(main())
