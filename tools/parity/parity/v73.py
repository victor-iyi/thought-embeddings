"""MAT v7.3 (HDF5) files, loaded with h5py into the values scipy gives for a v5 file and digested by the same rules.

An HDF5 shape is MATLAB's dims reversed, so every dataset is read back as its column-major MATLAB array.

Example:
    >>> with h5py.File('memory.mat', 'w', driver='core', backing_store=False) as file:
    ...     dataset = file.create_dataset('v', data=np.arange(6.0).reshape(3, 2))
    ...     dataset.attrs['MATLAB_class'] = np.bytes_('double')
    ...     load_v73(file, dataset, 'v').shape
    (2, 3)
"""

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import h5py
import numpy as np
from scipy.io.matlab import mat_struct

from .digest import VARIABLE, Chunk, Digest, ParityError, _digest, _dims_record, _visit

V73_MAGIC: Final[bytes] = b'MATLAB 7.3 MAT-file'
"""The text a MAT v7.3 file's 512-byte header starts with."""

CANONICAL_EMPTY: Final[str] = 'canonical empty'
"""The `MATLAB_class` of a value never assigned: the zero-byte `[]` of a v5 file."""

_V73_CLASSES: Final[dict[str, str]] = {
    'double': 'f8',
    'single': 'f4',
    'int8': 'i1',
    'int16': 'i2',
    'int32': 'i4',
    'int64': 'i8',
    'uint8': 'u1',
    'uint16': 'u2',
    'uint32': 'u4',
    'uint64': 'u8',
}
"""The NumPy kind and size (`'f8'`) of each numeric MATLAB class, which a v7.3 dataset must be stored as."""

MIN_DIMS: Final[int] = 2
"""MATLAB gives every array at least two dims."""

type Node = h5py.Dataset | h5py.Group
"""An HDF5 object a MATLAB value is stored as."""


def is_v73(path: os.PathLike[str] | str) -> bool:
    """Tell whether a file is MAT v7.3 (HDF5) by its header.

    Args:
        path (os.PathLike[str] | str): The `.mat` file.

    Returns:
        bool: Whether its first bytes are the v7.3 header.

    Raises:
        OSError: The file cannot be read.

    Example:
        >>> is_v73('resultsYAC_NR.mat')  # doctest: +SKIP
        True
    """
    with Path(path).open('rb') as file:
        return file.read(len(V73_MAGIC)) == V73_MAGIC


def _attribute_text(node: Node, name: str) -> str | None:
    """Return a string attribute of an HDF5 object, or `None` if it has none."""
    value = node.attrs.get(name)

    return None if value is None else bytes(value).decode('ascii')


def _node(item: object, path: str) -> Node:
    """Return an HDF5 object as a dataset or group, refusing anything else (a named datatype, a broken link)."""
    if not isinstance(item, h5py.Dataset | h5py.Group):
        raise ParityError(f'{path}: an HDF5 object that is neither a dataset nor a group')

    return item


def _fields(group: h5py.Group) -> list[str]:
    """Return a struct group's field names, in MATLAB order (`MATLAB_fields`)."""
    names = group.attrs.get('MATLAB_fields')

    return [] if names is None else [b''.join(name).decode('ascii') for name in names]


def _struct_layout(
    file: h5py.File, group: h5py.Group, path: str
) -> tuple[tuple[int, ...], list[str], list[list[Node]]]:
    """Return a struct group's MATLAB dims, fields and, per field, each element's object (column-major)."""
    fields = _fields(group)

    if sorted(fields) != sorted(group.keys()):
        raise ParityError(f'{path}: members {sorted(group.keys())} are not the fields {fields}')

    members = [_node(group[name], f'{path}.{name}') for name in fields]

    # A struct array stores every field as a dataset of references with no class; a 1 x 1 struct its values.
    arrays = [
        member
        for member in members
        if isinstance(member, h5py.Dataset) and 'MATLAB_class' not in member.attrs and member.dtype == h5py.ref_dtype
    ]

    if fields and len(arrays) == len(fields):
        dims = tuple(reversed(arrays[0].shape))
        objects = [[_node(file[ref], path) for ref in array[()].ravel()] for array in arrays]

        return dims, fields, objects

    if arrays:
        raise ParityError(f'{path}: a struct mixing reference fields and value fields')

    return (1, 1), fields, [[member] for member in members]


def _matlab_dims(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Return MATLAB dims from an HDF5 shape: reversed, padded with ones to at least two."""
    dims = tuple(reversed(shape))

    return dims + (1,) * (MIN_DIMS - len(dims))


def _load_struct(file: h5py.File, group: h5py.Group, path: str) -> np.ndarray:
    """Load a struct group as scipy loads a struct array: an object array of `mat_struct`, MATLAB dims."""
    dims, fields, objects = _struct_layout(file, group, path)
    elements = np.empty(int(np.prod(dims)), dtype=object)

    for index in range(elements.size):
        element = mat_struct()
        # scipy sets the field order the same way; `mat_struct` declares no attributes for type checkers to see.
        setattr(element, '_fieldnames', fields)

        for name, column in zip(fields, objects, strict=True):
            setattr(element, name, load_v73(file, column[index], f'{path}({index + 1}).{name}'))

        elements[index] = element

    return elements.reshape(dims, order='F')


def _load_array(file: h5py.File, dataset: h5py.Dataset, matlab_class: str, path: str) -> np.ndarray:
    """Load a non-empty cell, char, logical or numeric dataset as a column-major array of its MATLAB dims."""
    data = dataset[()]
    dims = _matlab_dims(data.shape)
    flat = data.ravel()

    if matlab_class == 'cell':
        items = np.empty(flat.size, dtype=object)

        for index, ref in enumerate(flat):
            items[index] = load_v73(file, _node(file[ref], path), f'{path}{{{index + 1}}}')

        return items.reshape(dims, order='F')

    if matlab_class == 'char':
        return np.array([chr(unit) for unit in flat], dtype='<U1').reshape(dims, order='F')

    if matlab_class == 'logical':
        return flat.astype(np.bool_).reshape(dims, order='F')

    expected = _V73_CLASSES.get(matlab_class)

    if expected is None or f'{data.dtype.kind}{data.dtype.itemsize}' != expected:
        raise ParityError(f'{path}: unsupported value of class {matlab_class} stored as {data.dtype}')

    return flat.reshape(dims, order='F')


def load_v73(file: h5py.File, node: Node, path: str) -> np.ndarray:
    """Load one MAT v7.3 value as `scipy.io.loadmat` would load its v5 counterpart under `LOAD_OPTIONS`.

    Args:
        file (h5py.File): The open file, to follow references in.
        node (Node): The value's HDF5 object.
        path (str): Its MATLAB path, for errors.

    Returns:
        np.ndarray: The value, MATLAB dims, column-major.

    Raises:
        ParityError: A value the digest cannot represent faithfully, or HDF5 objects MATLAB would not write.

    Example:
        >>> load_v73(file, file['sentenceData'], 'sentenceData').shape  # doctest: +SKIP
        (1, 349)
    """
    matlab_class = _attribute_text(node, 'MATLAB_class')

    if matlab_class is None:
        raise ParityError(f'{path}: no MATLAB_class attribute')

    for refused in ('MATLAB_sparse', 'MATLAB_object_decode'):
        if refused in node.attrs:
            raise ParityError(f'{path}: unsupported {matlab_class} value marked {refused}')

    if isinstance(node, h5py.Group):
        if matlab_class != 'struct':
            raise ParityError(f'{path}: unsupported group of class {matlab_class}')

        return _load_struct(file, node, path)

    if node.attrs.get('MATLAB_empty', 0):
        # A value never assigned is the zero-byte `[]` of a v5 file; any other empty array holds its MATLAB dims.
        return np.zeros((1, 0)) if matlab_class == CANONICAL_EMPTY else np.zeros(tuple(int(dim) for dim in node[()]))

    return _load_array(file, node, matlab_class, path)


def digest_v73(path: os.PathLike[str] | str) -> Digest:
    """Digest one MAT v7.3 file's `sentenceData`, one struct element at a time.

    Args:
        path (os.PathLike[str] | str): The `.mat` file.

    Returns:
        Digest: The digest, as `digest_value` returns it for the same values.

    Raises:
        OSError: The file cannot be opened.
        ParityError: The file lacks `sentenceData`, holds another variable, or a value the digest cannot represent.

    Example:
        >>> digest_v73('resultsYAC_NR.mat')['sentenceData#dims']['count']  # doctest: +SKIP
        1
    """
    with h5py.File(path, 'r') as file:
        variables = sorted(name for name in file.keys() if not name.startswith('#'))

        if variables != [VARIABLE]:
            raise ParityError(f'{path}: variables {variables}, expected only {VARIABLE!r}')

        root = file[VARIABLE]

        if not isinstance(root, h5py.Group) or _attribute_text(root, 'MATLAB_class') != 'struct':
            raise ParityError(f'{path}: {VARIABLE} is not a struct')

        def visits() -> Iterator[tuple[str, tuple[Chunk, ...]]]:
            """Yield the root's dims record, then each element's fields' visits, loading one element at a time."""
            dims, fields, objects = _struct_layout(file, root, VARIABLE)
            yield f'{VARIABLE}#dims', (_dims_record(dims),)

            for index in range(int(np.prod(dims))):
                for name, column in zip(fields, objects, strict=True):
                    value = load_v73(file, column[index], f'{VARIABLE}({index + 1}).{name}')
                    yield from _visit(value, f'{VARIABLE}.{name}')

        return _digest(visits())
