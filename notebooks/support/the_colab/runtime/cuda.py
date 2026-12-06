"""The CUDA toolkit as cudarc's build script will see it: a named version, or what `nvcc --version` reports."""

from __future__ import annotations

import os
import pathlib
import re
import shutil
from dataclasses import dataclass
from typing import Final

from the_colab.runtime.probe import run

CUDA_VERSION_ENV: Final = 'THE_NB_CUDA_VERSION'
"""Names the CUDA toolkit version ('13.0') for a build on a runtime without one, such as a CPU runtime."""

CUDA_ROOTS: Final = ('/usr/local/cuda', '/opt/cuda', '/usr/lib/cuda')
"""Where a CUDA toolkit is looked for when `nvcc` is not on the path and `CUDA_PATH` is unset."""

NVCC_RELEASE: Final = re.compile(r'release (\d+)\.(\d+)')
"""The version in `nvcc --version` ('Cuda compilation tools, release 13.0, V13.0.88')."""


@dataclass(frozen=True, slots=True)
class Cuda:
    """A CUDA toolkit as cudarc's build script will see it."""

    version: str
    root: pathlib.Path | None
    source: str

    @property
    def code(self) -> str:
        """The value `CUDARC_CUDA_VERSION` takes for this version: '13.0' -> '13000', '12.8' -> '12080'."""
        major, _, minor = self.version.partition('.')

        return f'{int(major)}0{int(minor)}0'


def _nvcc() -> pathlib.Path | None:
    """The `nvcc` cudarc's build script would run: on the path, under `CUDA_PATH`, or under a usual root."""
    found = shutil.which('nvcc')
    if found:
        return pathlib.Path(found)

    roots = [os.environ.get('CUDA_PATH', ''), os.environ.get('CUDA_HOME', ''), *CUDA_ROOTS]
    for root in filter(None, roots):
        candidate = pathlib.Path(root) / 'bin' / 'nvcc'
        if candidate.is_file():
            return candidate

    return None


def cuda_toolkit() -> Cuda | None:
    """The CUDA toolkit: `THE_NB_CUDA_VERSION` when set, else what `nvcc --version` reports; `None` without either.

    Raises:
        ValueError: When `THE_NB_CUDA_VERSION` is not a version like '13.0'.
    """
    nvcc = _nvcc()
    root = nvcc.parent.parent if nvcc is not None else None
    if root is None and os.environ.get('CUDA_PATH'):
        root = pathlib.Path(os.environ['CUDA_PATH'])

    named = os.environ.get(CUDA_VERSION_ENV, '').strip()
    if named:
        if not re.fullmatch(r'\d+\.\d+', named):
            raise ValueError(f"{CUDA_VERSION_ENV}={named!r} is not a version like '13.0'")

        return Cuda(named, root, CUDA_VERSION_ENV)

    if nvcc is None:
        return None

    match = NVCC_RELEASE.search(run([str(nvcc), '--version']) or '')
    if match is None:
        return None

    return Cuda(f'{match.group(1)}.{match.group(2)}', root, str(nvcc))
