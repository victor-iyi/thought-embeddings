"""Facts about the machine for the runtime card, read without importing the package: GPU, CUDA, cores, memory, tools.

GPU facts come from NVML through `ctypes` when the library loads, else from `nvidia-smi`; on macOS from `ioreg`.
"""

from __future__ import annotations

import os
import pathlib
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from the_colab.runtime.card import card_html, card_text, describe, show_card
from the_colab.runtime.cuda import CUDA_ROOTS, CUDA_VERSION_ENV, NVCC_RELEASE, Cuda, cuda_toolkit
from the_colab.runtime.gpu import MIB, NVML_LIBRARY, SMI_FIELDS, Gpu, Nvml, Sample, apple_gpu, parse_smi, smi_samples
from the_colab.runtime.gpu import nvidia as _nvidia
from the_colab.runtime.probe import KIB, PROBE_TIMEOUT_SECONDS, size

__all__ = [
    'CUDA_ROOTS',
    'CUDA_VERSION_ENV',
    'KIB',
    'MIB',
    'NVCC_RELEASE',
    'NVML_LIBRARY',
    'PROBE_TIMEOUT_SECONDS',
    'SMI_FIELDS',
    'Cuda',
    'Facts',
    'Gpu',
    'Nvml',
    'Sample',
    'apple_gpu',
    'card_html',
    'card_text',
    'cargo_bin',
    'cores',
    'cuda_toolkit',
    'describe',
    'facts',
    'glibc',
    'on_colab',
    'parse_smi',
    'ram_total',
    'rustc_version',
    'show_card',
    'size',
    'smi_samples',
    'tool',
    'triple',
]


def on_colab() -> bool:
    """Whether this interpreter is a Google Colab runtime."""
    return 'google.colab' in sys.modules or bool(os.environ.get('COLAB_RELEASE_TAG'))


@dataclass(frozen=True, slots=True)
class Facts:
    """What the runtime card shows about the machine."""

    colab: bool
    system: str
    machine: str
    gpus: tuple[Gpu, ...]
    driver: str | None
    driver_cuda: str | None
    cuda: Cuda | None
    cores: int
    ram_total: int | None
    disk_free: int
    glibc: str | None
    python: str
    rustc: str | None
    triple: str
    notes: tuple[str, ...] = field(default=())

    @property
    def nvidia(self) -> bool:
        """Whether the runtime has an NVIDIA GPU."""
        return any(gpu.vendor == 'nvidia' for gpu in self.gpus)


def glibc() -> str | None:
    """The C library version ('2.39') on glibc systems, else `None`."""
    try:
        name = os.confstr('CS_GNU_LIBC_VERSION')
    except (ValueError, OSError):
        return None

    return name.split()[-1] if name else None


def triple() -> str:
    """The Rust target triple of this host, derived without `rustc` (which may not be installed yet)."""
    machine = platform.machine().lower()
    arch = {'arm64': 'aarch64', 'amd64': 'x86_64'}.get(machine, machine)
    if sys.platform == 'darwin':
        return f'{arch}-apple-darwin'

    if sys.platform == 'linux':
        return f'{arch}-unknown-linux-gnu'

    return f'{arch}-{sys.platform}'


def cargo_bin() -> pathlib.Path:
    """The folder rustup installs `cargo` and `rustc` into."""
    return pathlib.Path(os.environ.get('CARGO_HOME') or pathlib.Path.home() / '.cargo') / 'bin'


def tool(name: str) -> str | None:
    """A Rust tool on the path or in rustup's folder, or `None`."""
    found = shutil.which(name)
    if found:
        return found

    candidate = cargo_bin() / name

    return str(candidate) if candidate.is_file() else None


def rustc_version(root: pathlib.Path) -> str | None:
    """`rustc --version` as run in `root` (so the toolchain file applies), or `None` without rustc."""
    rustc = tool('rustc')
    if rustc is None:
        return None

    try:
        done = subprocess.run(
            [rustc, '--version'], capture_output=True, text=True, check=False, cwd=root, timeout=PROBE_TIMEOUT_SECONDS
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    return done.stdout.strip() if done.returncode == 0 else None


def ram_total() -> int | None:
    """Physical memory in bytes."""
    try:
        return os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    except (ValueError, OSError):
        return None


def cores() -> int:
    """CPU cores this process may use."""
    counted = getattr(os, 'process_cpu_count', os.cpu_count)()

    return counted or 1


def facts(root: pathlib.Path) -> Facts:
    """Every fact the card shows, the slow probes run at once."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        nvidia = pool.submit(_nvidia)
        apple = pool.submit(apple_gpu)
        cuda = pool.submit(cuda_toolkit)
        rustc = pool.submit(rustc_version, root)
        gpus, driver, driver_cuda = nvidia.result()
        mac_gpu = apple.result()
        notes: list[str] = []
        try:
            toolkit = cuda.result()
        except ValueError as error:
            toolkit, notes = None, [str(error)]

        return Facts(
            colab=on_colab(),
            system=platform.system(),
            machine=platform.machine(),
            gpus=gpus + ((mac_gpu,) if mac_gpu else ()),
            driver=driver,
            driver_cuda=driver_cuda,
            cuda=toolkit,
            cores=cores(),
            ram_total=ram_total(),
            disk_free=shutil.disk_usage(root).free,
            glibc=glibc(),
            python=platform.python_version(),
            rustc=rustc.result(),
            triple=triple(),
            notes=tuple(notes),
        )
