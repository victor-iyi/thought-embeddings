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
from typing import TYPE_CHECKING, Final, TypedDict

from .._native import weights as _native

Format = _native.Format
Naming = _native.Naming

if TYPE_CHECKING:
    from numpy.typing import NDArray


class FormatInfoRecord(TypedDict):
    """One container as the native `formats` lists it: what `FormatInfo` is read from.

    Attributes:
        name (Format): The container's name.
        extension (str): The file extension, without the dot.
        read (bool): Whether a module's weights are read from it.
        write (bool): Whether a module's weights are written to it.
        namings (list[Naming]): The tensor names it can carry.
        limits (str): What it cannot carry, in one sentence.
        inspect (bool): Whether `inspect` reads it.

    Example:
        >>> from thought_embeddings.weights import FormatInfoRecord
        >>> sorted(FormatInfoRecord.__required_keys__)
        ['extension', 'inspect', 'limits', 'name', 'namings', 'read', 'write']
    """

    name: Format
    extension: str
    read: bool
    write: bool
    namings: list[Naming]
    limits: str
    inspect: bool


class TensorInfoRecord(TypedDict):
    """One tensor a file describes, as the native `inspect` returns it: what `TensorInfo` is read from.

    Attributes:
        name (str): Its path.
        dtype (str): Its element type in lowercase; a type no container here writes (`f8_e4m3`) keeps its own name.
        shape (list[int]): Its dimensions, outermost first.
        offset (int): Where its bytes start, from the start of the file.
        len (int): How many bytes it has.
        param_id (int | None): Its Burn parameter id; burnpack only.

    Example:
        >>> from thought_embeddings.weights import TensorInfoRecord
        >>> sorted(TensorInfoRecord.__required_keys__)
        ['dtype', 'len', 'name', 'offset', 'param_id', 'shape']
    """

    name: str
    dtype: str
    shape: list[int]
    offset: int
    len: int
    param_id: int | None


class ValueInfoRecord(TypedDict):
    """One input or output of an ONNX graph.

    Attributes:
        name (str): The value's name.
        dtype (str): Its element type in lowercase.

    Example:
        >>> from thought_embeddings.weights import ValueInfoRecord
        >>> value: ValueInfoRecord = {'name': 'input', 'dtype': 'f32'}
        >>> value['dtype']
        'f32'
    """

    name: str
    dtype: str


class GraphRecord(TypedDict):
    """An ONNX graph's summary, as `inspect` gives it.

    Attributes:
        ir_version (int): The ONNX IR version.
        opset (int): The operator set version.
        producer (str): What wrote the graph.
        name (str): The graph's name.
        inputs (list[ValueInfoRecord]): Its inputs.
        outputs (list[ValueInfoRecord]): Its outputs.
        nodes (int): Its nodes.
        operators (dict[str, int]): How many nodes each operator has, by the operator's name.
        initializers (int): Its initializers: the weights it carries.

    Example:
        >>> from thought_embeddings.weights import GraphRecord
        >>> 'operators' in GraphRecord.__required_keys__
        True
    """

    ir_version: int
    opset: int
    producer: str
    name: str
    inputs: list[ValueInfoRecord]
    outputs: list[ValueInfoRecord]
    nodes: int
    operators: dict[str, int]
    initializers: int


class ArchiveEntryRecord(TypedDict):
    """One zip entry of a PyTorch archive, as `inspect` gives it.

    Attributes:
        name (str): Its path in the archive.
        offset (int): Where its data starts, from the start of the file.
        len (int): Its data's length in the file.
        compressed (bool): Whether the data is compressed.

    Example:
        >>> from thought_embeddings.weights import ArchiveEntryRecord
        >>> entry: ArchiveEntryRecord = {'name': 'archive/data.pkl', 'offset': 64, 'len': 9, 'compressed': False}
        >>> entry['len']
        9
    """

    name: str
    offset: int
    len: int
    compressed: bool


class ContentsRecord(TypedDict):
    """What a weight file holds, as the native `inspect` returns it: what `Contents` is read from.

    Attributes:
        format (Format): The container.
        tensors (list[TensorInfoRecord]): The tensors, in file order.
        metadata (dict[str, str]): The string metadata the container carries, by key.
        graph (GraphRecord | None): The graph's summary, for ONNX; None otherwise.
        entries (list[ArchiveEntryRecord]): The zip entries, for a PyTorch archive; empty otherwise.

    Example:
        >>> from thought_embeddings.weights import ContentsRecord
        >>> sorted(ContentsRecord.__required_keys__)
        ['entries', 'format', 'graph', 'metadata', 'tensors']
    """

    format: Format
    tensors: list[TensorInfoRecord]
    # The container's own metadata: its keys are whatever the file's writer chose.
    metadata: dict[str, str]
    graph: GraphRecord | None
    entries: list[ArchiveEntryRecord]


FORMATS: Final = tuple(_native.FORMATS)
"""The containers, by name."""

NAMINGS: Final = tuple(_native.NAMINGS)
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
    def _from(record: FormatInfoRecord) -> FormatInfo:
        """Reads one container record."""
        return FormatInfo(
            name=record['name'],
            extension=record['extension'],
            read=record['read'],
            write=record['write'],
            namings=tuple(record['namings']),
            limits=record['limits'],
            inspect=record['inspect'],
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
    def _from(record: TensorInfoRecord) -> TensorInfo:
        """Reads one tensor record."""
        return TensorInfo(
            name=record['name'],
            dtype=record['dtype'],
            shape=tuple(record['shape']),
            offset=record['offset'],
            len=record['len'],
            param_id=record['param_id'],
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
    graph: GraphRecord | None = field(hash=False)
    entries: tuple[ArchiveEntryRecord, ...] = field(hash=False)

    @staticmethod
    def _from(record: ContentsRecord) -> Contents:
        """Reads one contents record."""
        return Contents(
            format=record['format'],
            tensors=tuple(TensorInfo._from(tensor) for tensor in record['tensors']),
            metadata=MappingProxyType(record['metadata']),
            graph=record['graph'],
            entries=tuple(record['entries']),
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


# PyTorch is optional and absent from the package's environment, so `torch.Tensor` cannot be named in the signature.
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
    'ArchiveEntryRecord',
    'Contents',
    'ContentsRecord',
    'Format',
    'FormatInfo',
    'FormatInfoRecord',
    'GraphRecord',
    'Naming',
    'TensorInfo',
    'TensorInfoRecord',
    'ValueInfoRecord',
    'Weights',
    'WeightsError',
    'export',
    'formats',
    'inspect',
    'load',
    'to_torch',
]
