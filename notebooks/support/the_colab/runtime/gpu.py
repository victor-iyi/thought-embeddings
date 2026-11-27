"""GPU facts and readings: NVML through `ctypes` when the library loads, else `nvidia-smi`; on macOS `ioreg`."""

from __future__ import annotations

import ctypes
import re
import shutil
import sys
from dataclasses import dataclass
from typing import Final

from the_colab.runtime.probe import run

NVML_LIBRARY: Final = 'libnvidia-ml.so.1'
"""The NVML library the NVIDIA driver installs on Linux."""

SMI_FIELDS: Final = 'index,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu,driver_version'
"""The `nvidia-smi --query-gpu` fields, in the order `parse_smi` reads them."""

MIB: Final = 1 << 20
"""Bytes in a MiB (`nvidia-smi` reports memory in MiB)."""

type Sample = dict[str, object]
"""One GPU's reading: index, name, util, mem_used, mem_total, power_w, temp_c."""


@dataclass(frozen=True, slots=True)
class Gpu:
    """One GPU the runtime has."""

    index: int
    name: str
    vendor: str
    memory_total: int | None = None
    cores: int | None = None


class _Utilization(ctypes.Structure):
    """NVML's `nvmlUtilization_t`."""

    _fields_ = (('gpu', ctypes.c_uint), ('memory', ctypes.c_uint))


class _Memory(ctypes.Structure):
    """NVML's `nvmlMemory_t`."""

    _fields_ = (('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong))


class Nvml:
    """NVML through `ctypes`: device readings without a subprocess per sample.

    Note:
        Untested on a real NVIDIA machine here; any failing call reads as `None` and the caller falls back to
        `nvidia-smi`.
    """

    def __init__(self, library: ctypes.CDLL) -> None:
        """Wraps an initialised NVML library."""
        self._lib = library

    @classmethod
    def load(cls) -> Nvml | None:
        """Load and initialise NVML, or `None` where there is none (no driver, macOS)."""
        if sys.platform != 'linux':
            return None

        try:
            library = ctypes.CDLL(NVML_LIBRARY)
            if library.nvmlInit_v2() != 0:
                return None
        except (OSError, AttributeError):
            return None

        return cls(library)

    def _ok(self, name: str, *args: object) -> bool:
        try:
            return getattr(self._lib, name)(*args) == 0
        except (AttributeError, OSError, ctypes.ArgumentError):
            return False

    def driver(self) -> tuple[str | None, str | None]:
        """The driver version and the newest CUDA version the driver supports ('13.0')."""
        buffer = ctypes.create_string_buffer(96)
        version = buffer.value.decode() if self._ok('nvmlSystemGetDriverVersion', buffer, ctypes.c_uint(96)) else None
        code = ctypes.c_int()
        cuda = None
        if self._ok('nvmlSystemGetCudaDriverVersion_v2', ctypes.byref(code)):
            cuda = f'{code.value // 1000}.{code.value % 1000 // 10}'

        return version, cuda

    def samples(self) -> list[Sample]:
        """One reading per device: utilisation 0..1, memory bytes, power in watts, temperature in Celsius."""
        count = ctypes.c_uint()
        if not self._ok('nvmlDeviceGetCount_v2', ctypes.byref(count)):
            return []

        readings: list[Sample] = []
        for index in range(count.value):
            handle = ctypes.c_void_p()
            if not self._ok('nvmlDeviceGetHandleByIndex_v2', ctypes.c_uint(index), ctypes.byref(handle)):
                continue

            name = ctypes.create_string_buffer(96)
            rates, memory = _Utilization(), _Memory()
            power, temperature = ctypes.c_uint(), ctypes.c_uint()
            has_memory = self._ok('nvmlDeviceGetMemoryInfo', handle, ctypes.byref(memory))
            readings.append(
                {
                    'index': index,
                    'name': name.value.decode()
                    if self._ok('nvmlDeviceGetName', handle, name, ctypes.c_uint(96))
                    else None,
                    'util': rates.gpu / 100
                    if self._ok('nvmlDeviceGetUtilizationRates', handle, ctypes.byref(rates))
                    else None,
                    'mem_used': memory.used if has_memory else None,
                    'mem_total': memory.total if has_memory else None,
                    'power_w': power.value / 1000
                    if self._ok('nvmlDeviceGetPowerUsage', handle, ctypes.byref(power))
                    else None,
                    'temp_c': temperature.value
                    if self._ok('nvmlDeviceGetTemperature', handle, ctypes.c_int(0), ctypes.byref(temperature))
                    else None,
                }
            )

        return readings


def _number(text: str, scale: float = 1.0) -> float | None:
    """A `nvidia-smi` field as a number, or `None` for '[N/A]' and the like."""
    try:
        return float(text) * scale
    except ValueError:
        return None


def parse_smi(text: str) -> tuple[list[Sample], str | None]:
    """Parse `nvidia-smi --query-gpu=SMI_FIELDS --format=csv,noheader,nounits` into readings and the driver version."""
    readings: list[Sample] = []
    driver = None
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split(',')]
        if len(cells) != len(SMI_FIELDS.split(',')):
            continue

        index, name, util, used, total, power, temperature, driver = cells
        mem_used, mem_total = _number(used, MIB), _number(total, MIB)
        utilisation = _number(util)
        readings.append(
            {
                'index': int(index),
                'name': name,
                'util': utilisation / 100 if utilisation is not None else None,
                'mem_used': int(mem_used) if mem_used is not None else None,
                'mem_total': int(mem_total) if mem_total is not None else None,
                'power_w': _number(power),
                'temp_c': _number(temperature),
            }
        )

    return readings, driver


def smi_samples() -> tuple[list[Sample], str | None]:
    """Readings from `nvidia-smi`, or `([], None)` when it is missing or fails."""
    if shutil.which('nvidia-smi') is None:
        return [], None

    text = run(['nvidia-smi', f'--query-gpu={SMI_FIELDS}', '--format=csv,noheader,nounits'])

    return parse_smi(text) if text else ([], None)


def apple_gpu() -> Gpu | None:
    """The Apple GPU on macOS (model and core count from `ioreg`), or `None` elsewhere."""
    if sys.platform != 'darwin':
        return None

    text = run(['ioreg', '-rd1', '-c', 'IOAccelerator']) or ''
    model = re.search(r'"model" = "([^"]+)"', text)
    cores = re.search(r'"gpu-core-count" = (\d+)', text)
    if model is None:
        return None

    return Gpu(0, model.group(1), 'apple', None, int(cores.group(1)) if cores else None)


def nvidia() -> tuple[tuple[Gpu, ...], str | None, str | None]:
    """The NVIDIA GPUs, the driver version and the driver's CUDA version."""
    nvml = Nvml.load()
    readings, driver, driver_cuda = [], None, None
    if nvml is not None:
        readings = nvml.samples()
        driver, driver_cuda = nvml.driver()

    if not readings:
        readings, driver = smi_samples()

    gpus = tuple(
        Gpu(int(str(reading['index'])), str(reading['name']), 'nvidia', reading['mem_total'])  # type: ignore[arg-type]
        for reading in readings
    )

    return gpus, driver, driver_cuda
