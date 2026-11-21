"""The weight containers: what each holds, a file's contents, a run's weights written out, and tensors read back.

Four containers are known: the native burnpack (`bpk`), `safetensors`, PyTorch state dicts (`torch`) and `onnx`. They
are read without a tensor library, so inspecting and loading need no device; an export rebuilds the run's model on the
CPU. PyTorch itself is needed only by `to_torch`, and is imported inside that call.

- `formats()`: the containers as data: what each can read, write and carry.
- `inspect(path)`: what a file holds, from its header alone, as `Contents`.
- `load(path)`: a file's tensors by name, as read-only arrays, in `Weights`.
- `export(store, run, path, format=..., naming=..., state=...)`: a finished run's weights written to any of the four
  containers; what a container cannot hold is refused before anything is written.
- `to_torch(path)`: a file's tensors as a dict of PyTorch tensors.

Example:
    >>> import the
    >>> [row.name for row in the.weights.formats()]
    ['bpk', 'safetensors', 'torch', 'onnx']
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from os import PathLike
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, cast

from .._native import weights as _native

if TYPE_CHECKING:
    from numpy.typing import NDArray

type Format = Literal['bpk', 'safetensors', 'torch', 'onnx']
"""A weight container."""

type Naming = Literal['burn', 'torch']
"""Which names a file's tensors carry: Burn's paths and layouts, or PyTorch's."""

type _Record = Mapping[str, object]

FORMATS: Final = cast('tuple[Format, ...]', tuple(_native.FORMATS))
"""The containers, by name."""

NAMINGS: Final = cast('tuple[Naming, ...]', tuple(_native.NAMINGS))
"""The tensor namings, by name."""

WeightsError = _native.WeightsError
"""Raised for a file that is no container, a bad header, a tensor of a type none holds, or a conversion refused."""

Weights = _native.Weights
"""A weight file read whole: `names`, `digest` and `tensor(name)`."""

export = _native.export
"""Writes a finished run's weights to a file in any of the four containers, with Burn's or PyTorch's names."""

load = _native.load
"""Reads a weight file and makes its tensors readable by name."""


@dataclass(frozen=True, slots=True)
class FormatInfo:
    """What one container can do.

    Attributes:
        name: The container's name.
        extension: The file extension, without the dot.
        read: Whether a module's weights are read from it.
        write: Whether a module's weights are written to it.
        namings: The tensor names it can carry.
        limits: What it cannot carry, in one sentence.
        inspect: Whether `inspect` reads it; every container is.
    """

    name: Format
    extension: str
    read: bool
    write: bool
    namings: tuple[Naming, ...]
    limits: str
    inspect: bool

    @staticmethod
    def _from(record: _Record) -> FormatInfo:
        """Reads one container record."""
        return FormatInfo(
            name=cast('Format', record['name']),
            extension=cast('str', record['extension']),
            read=cast('bool', record['read']),
            write=cast('bool', record['write']),
            namings=tuple(cast('list[Naming]', record['namings'])),
            limits=cast('str', record['limits']),
            inspect=cast('bool', record['inspect']),
        )


@dataclass(frozen=True, slots=True)
class TensorInfo:
    """One tensor a file describes.

    Attributes:
        name: Its path.
        dtype: Its element type in lowercase.
        shape: Its dimensions, outermost first.
        offset: Where its bytes start, from the start of the file.
        len: How many bytes it has.
        param_id: Its Burn parameter id; burnpack only.
    """

    name: str
    dtype: str
    shape: tuple[int, ...]
    offset: int
    len: int
    param_id: int | None

    @staticmethod
    def _from(record: _Record) -> TensorInfo:
        """Reads one tensor record."""
        return TensorInfo(
            name=cast('str', record['name']),
            dtype=cast('str', record['dtype']),
            shape=tuple(cast('list[int]', record['shape'])),
            offset=cast('int', record['offset']),
            len=cast('int', record['len']),
            param_id=cast('int | None', record['param_id']),
        )


@dataclass(frozen=True, slots=True)
class Contents:
    """What a weight file holds.

    Attributes:
        format: The container.
        tensors: The tensors, in file order; empty for a PyTorch archive, whose names live in a pickle.
        metadata: The string metadata the container carries.
        graph: The graph's summary, for ONNX; None otherwise.
        entries: The zip entries, for a PyTorch archive; empty otherwise.
    """

    format: Format
    tensors: tuple[TensorInfo, ...]
    metadata: Mapping[str, str] = field(hash=False)
    graph: _Record | None = field(hash=False)
    entries: tuple[_Record, ...] = field(hash=False)

    @staticmethod
    def _from(record: _Record) -> Contents:
        """Reads one contents record."""
        return Contents(
            format=cast('Format', record['format']),
            tensors=tuple(TensorInfo._from(tensor) for tensor in cast('list[_Record]', record['tensors'])),
            metadata=MappingProxyType(dict(cast('Mapping[str, str]', record['metadata']))),
            graph=None if (graph := cast('_Record | None', record['graph'])) is None else MappingProxyType(dict(graph)),
            entries=tuple(MappingProxyType(dict(entry)) for entry in cast('list[_Record]', record['entries'])),
        )


def formats() -> tuple[FormatInfo, ...]:
    """Lists the containers with what each can do and what it cannot carry.

    Returns:
        tuple[FormatInfo, ...]: One `FormatInfo` per container.

    Example:
        >>> import the
        >>> {row.name: row.read for row in the.weights.formats()}['onnx']
        False
    """
    return tuple(FormatInfo._from(record) for record in _native.formats())


def inspect(path: str | PathLike[str]) -> Contents:
    """Reads what a weight file holds: its container, tensors, metadata, and graph or archive entries.

    The header alone is read, never the tensors, so a file of any size inspects at once. A PyTorch archive lists its
    zip entries; the tensor names live in its pickle, which is not read.

    Args:
        path (str | PathLike[str]): The weight file.

    Returns:
        Contents: What the file holds.

    Raises:
        WeightsError: The file is unreadable, is none of the four containers, or is malformed.

    Example:
        >>> import json, pathlib, struct, tempfile
        >>> import the
        >>> header = json.dumps({'w': {'dtype': 'F32', 'shape': [2], 'data_offsets': [0, 8]}}).encode()
        >>> path = pathlib.Path(tempfile.mkdtemp()) / 'm.safetensors'
        >>> _ = path.write_bytes(struct.pack('<Q', len(header)) + header + bytes(8))
        >>> the.weights.inspect(path).tensors[0].shape
        (2,)
    """
    return Contents._from(_native.inspect(path))


def to_torch(path: str | PathLike[str]) -> dict[str, object]:
    """Reads a weight file's tensors as PyTorch tensors, by name.

    PyTorch is not a dependency of the package: it is imported here, and a missing installation raises
    `ModuleNotFoundError`. Each tensor is copied once, so the result owns its memory.

    Args:
        path (str | PathLike[str]): The weight file, as `load` takes it.

    Returns:
        dict[str, object]: Each tensor's name mapped to a `torch.Tensor`.

    Raises:
        ModuleNotFoundError: PyTorch is not installed.
        WeightsError: The file cannot be read as `load` reads it.

    Example:
        >>> the.weights.to_torch('model.safetensors')  # doctest: +SKIP
        {'linear.weight': tensor(...)}
    """
    import numpy  # noqa: PLC0415 - NumPy is imported when a tensor is wanted, never when the package loads
    import torch  # noqa: PLC0415  # pyright: ignore[reportMissingImports]  # the package's environment has no torch

    # One crossing for every tensor; `numpy.array` makes the one owned, writable copy torch keeps of each.
    arrays: Mapping[str, NDArray[numpy.generic]] = load(path).tensors()

    return {name: torch.from_numpy(numpy.array(array)) for name, array in arrays.items()}


__all__ = [
    'FORMATS',
    'NAMINGS',
    'Contents',
    'Format',
    'FormatInfo',
    'Naming',
    'TensorInfo',
    'Weights',
    'WeightsError',
    'export',
    'formats',
    'inspect',
    'load',
    'to_torch',
]
