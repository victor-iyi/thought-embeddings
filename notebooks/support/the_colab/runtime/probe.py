"""Running a probe command and printing a byte count: the two helpers every runtime fact uses."""

from __future__ import annotations

import subprocess
from typing import Final

PROBE_TIMEOUT_SECONDS: Final = 20
"""Longest one probe command (`nvidia-smi`, `nvcc`, `rustc`, `ioreg`) may take."""

KIB: Final = 1024
"""Bytes in a KiB."""


def run(argv: list[str]) -> str | None:
    """A command's stdout, or `None` when it is missing, fails or times out."""
    try:
        done = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=PROBE_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired):
        return None

    return done.stdout if done.returncode == 0 else None


def size(count: int | None) -> str:
    """Bytes as a short human figure ('12.7 GiB'), or 'unknown'."""
    if count is None:
        return 'unknown'

    value = float(count)
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if value < KIB or unit == 'TiB':
            return f'{value:.0f} {unit}' if unit == 'B' else f'{value:.1f} {unit}'

        value /= KIB

    return f'{count} B'
