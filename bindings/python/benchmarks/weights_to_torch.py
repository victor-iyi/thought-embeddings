"""The crossings and copies of `the.weights.to_torch` over a file of `TENSORS` tensors: the row `weights/to-torch`.

PyTorch is not in the package's environment, so a stand-in `torch` module takes the arrays `to_torch` hands to
`from_numpy`. `copies` therefore stops at NumPy: one owned copy per tensor handed on, plus every tensor that reading
the file decodes into memory of its own (one that two reads of the file do not share).
"""

import json
import struct
import sys
import time
import types
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy
from numpy.typing import NDArray
from tally import Scenario, Tally, profiled

import the

NAME: Final[str] = 'weights/to-torch'
"""The row's name in the output."""

TENSORS: Final[int] = 64
"""The tensors in the file."""

HALF_EVERY: Final[int] = 8
"""Every this-many-th tensor is `float16`, which reading widens into memory of its own; the rest are `float32`."""

SIDE: Final[int] = 16
"""Each tensor is a `SIDE` by `SIDE` matrix."""

HEADER_ALIGN: Final[int] = 8
"""The header is padded so the data starts at a multiple of this, as safetensors writers do."""


@dataclass(slots=True)
class Received:
    """What the stand-in `torch.from_numpy` was handed, in order.

    Attributes:
        arrays: Each array, as handed.
    """

    arrays: list[NDArray[numpy.generic]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class State:
    """The weight file and the stand-in's record.

    Attributes:
        path: The safetensors file.
        received: What `from_numpy` was handed.
    """

    path: Path
    received: Received


def write(path: Path) -> Path:
    """Writes `TENSORS` tensors as a safetensors file, its data aligned to `HEADER_ALIGN`.

    Args:
        path (Path): The file to write.

    Returns:
        Path: `path`.
    """
    header: dict[str, object] = {}
    body = b''

    for at in range(TENSORS):
        kind, code = (numpy.float16, 'F16') if at % HALF_EVERY == 0 else (numpy.float32, 'F32')
        data = numpy.arange(SIDE * SIDE).astype(numpy.dtype(kind).newbyteorder('<')).tobytes()
        offsets = [len(body), len(body) + len(data)]
        header[f't{at:03}'] = {'dtype': code, 'shape': [SIDE, SIDE], 'data_offsets': offsets}
        body += data

    encoded = json.dumps(header).encode()
    encoded += b' ' * (-(len(encoded) + 8) % HEADER_ALIGN)
    path.write_bytes(struct.pack('<Q', len(encoded)) + encoded + body)

    return path


def prepare(folder: Path) -> State:
    """Writes the file, outside the count.

    Args:
        folder (Path): Where to write it.

    Returns:
        State: The file and an empty record.
    """
    return State(path=write(folder / 'weights.safetensors'), received=Received())


def stand_in(received: Received) -> types.ModuleType:
    """A `torch` module whose `from_numpy` records what it is handed and returns it.

    Args:
        received (Received): Where the arrays are recorded.

    Returns:
        types.ModuleType: The module.
    """
    module = types.ModuleType('torch')

    def from_numpy(array: NDArray[numpy.generic]) -> NDArray[numpy.generic]:
        """Records the array and hands it back."""
        received.arrays.append(array)

        return array

    module.from_numpy = from_numpy  # type: ignore[attr-defined]

    return module


def measure(state: State, tally: Tally) -> None:
    """Reads the file through `to_torch`.

    Args:
        state (State): What `prepare` made.
        tally (Tally): Where the crossings are counted; each native call is counted by the profile function.
    """
    del tally

    the.weights.to_torch(state.path)


def read_twice(path: Path) -> tuple[Mapping[str, NDArray[numpy.generic]], Mapping[str, NDArray[numpy.generic]]]:
    """Reads every tensor of the file twice, as `to_torch` reads it.

    Args:
        path (Path): The file.

    Returns:
        tuple[Mapping[str, NDArray[numpy.generic]], Mapping[str, NDArray[numpy.generic]]]: The two reads, by name.
    """
    weights = the.weights.load(path)

    if hasattr(weights, 'tensors'):
        return weights.tensors(), weights.tensors()

    return (
        {name: weights.tensor(name) for name in weights.names},
        {name: weights.tensor(name) for name in weights.names},
    )


def copies(state: State) -> int:
    """The copies made up to the arrays handed to `from_numpy`.

    Args:
        state (State): What `prepare` made, after `measure`.

    Returns:
        int: The owned copies handed on, plus the tensors reading decodes into memory of their own.
    """
    owned = sum(1 for array in state.received.arrays if array.flags.owndata)
    first, second = read_twice(state.path)
    decoded = sum(1 for name in first if not numpy.shares_memory(first[name], second[name]))

    return owned + decoded


def execute(folder: Path, tally: Tally, profile: bool) -> float:
    """Sets the script up, runs `to_torch` with the stand-in in place, and counts the copies after.

    Args:
        folder (Path): Where the file goes.
        tally (Tally): Where the crossings and the notes are kept.
        profile (bool): Whether the counted part runs under the profile function.

    Returns:
        float: The wall time of the counted part, in seconds.
    """
    state = prepare(folder)
    before = sys.modules.get('torch')
    sys.modules['torch'] = stand_in(state.received)

    try:
        started = time.perf_counter()

        if profile:
            profiled(tally, lambda: measure(state, tally))
        else:
            measure(state, tally)

        seconds = time.perf_counter() - started
    finally:
        if before is None:
            sys.modules.pop('torch', None)
        else:
            sys.modules['torch'] = before

    tally.notes['tensors'] = TENSORS
    tally.notes['copies'] = copies(state)

    return seconds


SCENARIO: Final[Scenario] = Scenario(NAME, execute)
"""The script as the probe runs it."""
