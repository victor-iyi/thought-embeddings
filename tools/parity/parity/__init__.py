"""Per-field-pattern BLAKE3 digests of a ZuCo `results*.mat` file: the independent oracle the-ingest is checked against.

ZuCo 1.0's files are MAT v5, loaded with scipy; ZuCo 2.0's are MAT v7.3 (HDF5), loaded with h5py (libhdf5) into the
values scipy would give (see `load_v73`), so one specification digests both.

The digest is defined on MATLAB values, not on bytes on disk, so two readers that agree on every value agree on every
digest whatever storage types, compression or element order the file used. The specification, which the Rust side
mirrors byte for byte:

1. Load the variable `sentenceData` with `scipy.io.loadmat(path, variable_names=['sentenceData'], mat_dtype=True,
   squeeze_me=False, struct_as_record=False, chars_as_strings=False)`. Numeric values arrive in their MATLAB class
   dtype (a double stored as miUINT8 is read as float64), with their MATLAB dims (always at least two).
2. Walk the value depth-first in file order. A struct array visits its elements in column-major order and, inside
   each element, its fields in the struct's own field order. A cell array visits its elements in column-major order.
3. Every visited value has a *path pattern*: the dotted field path from `sentenceData` with every index removed, a
   cell's elements written `{}`. Examples: `sentenceData.content`, `sentenceData.word.rawEEG{}`.
4. Each pattern owns one BLAKE3 hasher and one count. Values are fed into their pattern's hasher in visit order, and
   the count is the number of values fed.
5. A *container* (a struct or cell array with at least one element) feeds, into the hasher of the pattern
   `<pattern>#dims`, its dims record (below), then recurses into its elements. Its own tag is not fed: the `#dims`
   suffix and the children's patterns already say what it is.
6. A *leaf* is any other value, or any value with zero elements. A leaf feeds, in order: its tag, its dims record,
   then its data.
   - Tag: a u64 little-endian byte length followed by the ASCII class name: `double`, `single`, `int8`, `int16`,
     `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `logical`, `char`, or `empty`.
   - Dims record: the number of dims as a u64 little-endian, then each dim as a u64 little-endian.
   - Any value with zero elements, of any class (MATLAB `[]`, a 0xN numeric, `''`, `{}`, an empty struct array), has
     tag `empty` and no data: scipy cannot tell an empty miMATRIX from a 0xN array of a class, so neither may we.
   - Numeric data: every element in the class dtype, little-endian, column-major (Fortran) order.
   - Logical data: one byte per element, 0 or 1, column-major.
   - Char data: the characters in column-major order (for the usual 1xN char, the text itself), as UTF-8 prefixed by
     its u64 little-endian byte length. A lone UTF-16 surrogate becomes U+FFFD.
   - Complex values, sparse arrays, function handles and objects are rejected: scipy's `mat_dtype=True` drops the
     imaginary part, so a complex value cannot be digested faithfully, and ZuCo holds none of the others.
7. The digest of a file is the JSON object `{pattern: {"blake3": <hex digest>, "count": <values fed>}}`, written with
   sorted keys, two-space indentation and a trailing newline.

A MAT v7.3 file is loaded with h5py instead of step 1, into the same values: a numeric, char or logical dataset's
HDF5 shape is MATLAB's dims reversed (its transpose is the column-major MATLAB array, class from `MATLAB_class`); a
char's `uint16` code units become one `<U1` each, as scipy's do; a `cell` dataset's object references and a struct
group's per-field reference datasets (or, for a `1 x 1` struct, its members) are followed, field order from
`MATLAB_fields`; a dataset marked `MATLAB_empty` holds its dims and is a zero-element array of them; MATLAB's
`canonical empty` (a value never assigned) is the zero-byte `[]` of a v5 file, which scipy loads as `1 x 0`. The root
struct array is digested one element at a time, so memory stays one sentence's worth.

`chars_as_strings=False` is deliberate: with `True`, scipy folds a char array's last dim into the string, so `''`
(0x0) reads back with shape (0,) and the MATLAB dims cannot be recovered.

Example:
    >>> digest = digest_value(np.array([[1.0, 2.0]]), 'v')
    >>> digest['v']['count'], len(digest['v']['blake3'])
    (1, 64)
    >>> digest_file('resultsZAB_TSR.mat')['sentenceData.word.rawEEG{}']['count']  # doctest: +SKIP
"""

import json
import os
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Final

import blake3
import h5py
import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import mat_struct

VARIABLE: Final[str] = 'sentenceData'
"""The one variable every ZuCo `results*.mat` file holds."""

LOAD_OPTIONS: Final[dict[str, bool]] = {
    'mat_dtype': True,
    'squeeze_me': False,
    'struct_as_record': False,
    'chars_as_strings': False,
}
"""The `scipy.io.loadmat` settings the digest is defined under."""

# Booleans are `logical` and `<U1` is `char`; they are handled before this table is consulted.
_NUMERIC_CLASSES: Final[dict[str, str]] = {
    'f8': 'double',
    'f4': 'single',
    'i1': 'int8',
    'i2': 'int16',
    'i4': 'int32',
    'i8': 'int64',
    'u1': 'uint8',
    'u2': 'uint16',
    'u4': 'uint32',
    'u8': 'uint64',
}
"""MATLAB class name of each numeric NumPy dtype, keyed by its kind and size in bytes (`'f8'` -> `'double'`)."""

_U64: Final = np.dtype('<u8')
"""The dtype of every length, dims count and dim the digest feeds: unsigned 64-bit little-endian."""

type Digest = dict[str, dict[str, str | int]]
"""Pattern -> `{'blake3': hex digest, 'count': values fed}`."""

type Chunk = bytes | memoryview
"""Bytes fed to a hasher: a small record, or a zero-copy view of a large array's data."""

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

SOURCE_SUFFIX: Final[str] = '.source.json'
"""Suffix of the sidecar naming the source a digest `<stem>.json` was computed from (`<stem>.source.json`)."""


class ParityError(ValueError):
    """A value the digest cannot represent faithfully (complex, sparse, object, missing variable)."""


@dataclass(slots=True)
class _Pattern:
    """One path pattern's running hasher and the number of values fed into it."""

    hasher: blake3.blake3 = field(default_factory=blake3.blake3)
    count: int = 0


def _u64(value: int) -> bytes:
    """Encode an unsigned integer as eight little-endian bytes."""
    return value.to_bytes(8, 'little')


def _prefixed(data: bytes) -> bytes:
    """Prefix bytes with their u64 little-endian length."""
    return _u64(len(data)) + data


def _dims_record(shape: tuple[int, ...]) -> bytes:
    """Encode dims as the number of dims followed by each dim, all u64 little-endian."""
    return np.array((len(shape), *shape), dtype=_U64).tobytes()


def _char_text(array: np.ndarray) -> bytes:
    """Return a char array's characters in column-major order as UTF-8, lone surrogates replaced by U+FFFD."""
    code_points = np.ascontiguousarray(array.ravel(order='F').astype('<U1')).view('<u4')

    return code_points.tobytes().decode('utf-32-le', errors='replace').encode('utf-8')


def _column_major(array: np.ndarray) -> memoryview:
    """Return an array's data in column-major order as a flat view, copying only if it is not Fortran-ordered."""
    # scipy returns MATLAB arrays Fortran-ordered, so for the large sample matrices this is a view, not a copy.
    return np.asfortranarray(array).ravel(order='F').view(np.uint8).data


def _leaf(array: np.ndarray, path: str) -> tuple[str, Chunk]:
    """Return a non-empty leaf's class tag and data."""
    if array.dtype == np.bool_:
        return 'logical', _column_major(array.astype(np.uint8))

    if array.dtype.kind == 'U':
        return 'char', _prefixed(_char_text(array))

    if array.dtype.kind in 'iuf':
        class_name = _NUMERIC_CLASSES.get(f'{array.dtype.kind}{array.dtype.itemsize}')

        if class_name is not None:
            little = array.astype(array.dtype.newbyteorder('<'), copy=False)

            return class_name, _column_major(little)

    raise ParityError(f'{path}: unsupported value of dtype {array.dtype}')


def _visit(value: object, path: str) -> Iterator[tuple[str, tuple[Chunk, ...]]]:
    """Yield `(pattern, chunks)` pairs, one per value, in the specification's depth-first file order."""
    if not isinstance(value, np.ndarray):
        raise ParityError(f'{path}: unsupported value of type {type(value).__name__}')

    if value.size == 0:
        yield path, (_prefixed(b'empty'), _dims_record(value.shape))

        return

    if value.dtype != np.object_:
        tag, data = _leaf(value, path)
        # Fed as separate chunks: joining them would copy every large sample matrix once more.
        yield path, (_prefixed(tag.encode('ascii')), _dims_record(value.shape), data)

        return

    yield f'{path}#dims', (_dims_record(value.shape),)

    elements = value.ravel(order='F')

    # A struct array holds `mat_struct` elements; a cell holds arrays (squeeze_me=False wraps every element).
    if all(isinstance(element, mat_struct) for element in elements):
        for element in elements:
            for name in element._fieldnames:
                yield from _visit(getattr(element, name), f'{path}.{name}')

        return

    for element in elements:
        yield from _visit(element, f'{path}{{}}')


def digest_value(value: np.ndarray, root: str = VARIABLE) -> Digest:
    """Digest a value as `scipy.io.loadmat` returns it under `LOAD_OPTIONS`, rooted at the pattern `root`.

    Args:
        value (np.ndarray): The loaded value, `sentenceData` for ZuCo files.
        root (str): The pattern of the value itself.

    Returns:
        Digest: `{pattern: {'blake3': hex digest, 'count': values fed}}`, keys sorted.

    Raises:
        ParityError: The value holds something the digest cannot represent faithfully.

    Example:
        >>> sorted(digest_value(np.ones((1, 2)), 'v'))
        ['v']
    """
    return _digest(_visit(value, root))


def _digest(visits: Iterator[tuple[str, tuple[Chunk, ...]]]) -> Digest:
    """Feed every visited value into its pattern's hasher; return the digest, keys sorted."""
    patterns: dict[str, _Pattern] = {}

    for pattern, chunks in visits:
        entry = patterns.setdefault(pattern, _Pattern())

        for chunk in chunks:
            entry.hasher.update(chunk)

        entry.count += 1

    return {
        name: {'blake3': entry.hasher.hexdigest(), 'count': entry.count} for name, entry in sorted(patterns.items())
    }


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
    with open(path, 'rb') as file:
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


def digest_file(path: os.PathLike[str] | str) -> Digest:
    """Load one `.mat` file's `sentenceData` and digest it.

    A MAT v5 file's whole variable is held in memory while it is digested (scipy has no streaming reader), so callers
    process one file at a time; a MAT v7.3 file is digested one sentence at a time (`digest_v73`).

    Args:
        path (os.PathLike[str] | str): The `.mat` file.

    Returns:
        Digest: The digest, as `digest_value` returns it.

    Raises:
        OSError: The file cannot be opened or read.
        ParityError: The file is not a readable MAT file, lacks `sentenceData`, or holds a value the digest cannot
            represent faithfully.

    Example:
        >>> digest_file('resultsZAB_TSR.mat')['sentenceData#dims']['count']  # doctest: +SKIP
        1
    """
    if is_v73(path):
        try:
            return digest_v73(path)
        except ParityError:
            raise
        # The header was just read, so the file is readable: h5py reports a truncated or malformed HDF5 file with
        # whatever its parser trips on (an OSError for a cut file, KeyError, ValueError, ...), which is this file's.
        except Exception as error:
            raise ParityError(f'{path}: not a readable MAT v7.3 file ({type(error).__name__}: {error})') from error

    with warnings.catch_warnings():
        # mat_dtype=True casts complex data to the real class dtype and only warns; a dropped imaginary part must fail.
        warnings.simplefilter('error', np.exceptions.ComplexWarning)
        try:
            loaded = loadmat(os.fspath(path), variable_names=[VARIABLE], **LOAD_OPTIONS)
        except np.exceptions.ComplexWarning as error:
            raise ParityError(f'{path}: complex values cannot be digested under mat_dtype=True') from error
        except OSError:
            raise
        # scipy reports a truncated or malformed file with whatever its parser trips on (MatReadError, ValueError,
        # IndexError, struct.error, zlib.error, ...), so any other failure to load is this file's, not the run's.
        except Exception as error:
            raise ParityError(f'{path}: not a readable MAT file ({type(error).__name__}: {error})') from error

    if VARIABLE not in loaded:
        raise ParityError(f'{path}: no variable {VARIABLE!r}')

    return digest_value(loaded[VARIABLE])


def write_digest(digest: Digest | dict[str, str | int], out: Path) -> None:
    """Write a digest (or its source record) as JSON with sorted keys, two-space indentation and a trailing newline.

    The file is written to a staging name and renamed, so a reader never sees half of it.

    Args:
        digest (Digest | dict[str, str | int]): The digest, or the source record, to write.
        out (Path): The destination file; its directory must exist.

    Example:
        >>> write_digest({'v': {'blake3': '00', 'count': 1}}, Path('v.json'))  # doctest: +SKIP
    """
    staging = out.with_name(f'.{out.name}.tmp')
    staging.write_text(json.dumps(digest, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    staging.replace(out)


def source_record(path: os.PathLike[str] | str) -> dict[str, str | int]:
    """Identify the source a digest is computed from: its BLAKE3 and size, and the library versions that read it.

    `the ingest verify` refuses a reference whose recorded source differs from the file it indexed, and a rerun of
    this tool reuses a digest only while its recorded source still matches the file.

    Args:
        path (os.PathLike[str] | str): The `.mat` file.

    Returns:
        dict[str, str | int]: `{'source', 'source_blake3', 'source_bytes', 'scipy', 'numpy', 'blake3', 'h5py'}`.

    Example:
        >>> source_record('resultsZAB_TSR.mat')['source_bytes']  # doctest: +SKIP
        1007541961
    """
    hasher = blake3.blake3(max_threads=blake3.blake3.AUTO)
    hasher.update_mmap(os.fspath(path))

    return {
        'source': Path(path).name,
        'source_blake3': hasher.hexdigest(),
        'source_bytes': Path(path).stat().st_size,
        'scipy': version('scipy'),
        'numpy': version('numpy'),
        'blake3': version('blake3'),
        'h5py': version('h5py'),
    }


def source_path(out: Path) -> Path:
    """Return the source sidecar's path for the digest file `out` (`<stem>.json` -> `<stem>.source.json`).

    Args:
        out (Path): The digest file.

    Returns:
        Path: The sidecar beside it.

    Example:
        >>> source_path(Path('d/resultsZAB_TSR.json')).name
        'resultsZAB_TSR.source.json'
    """
    return out.with_name(f'{out.stem}{SOURCE_SUFFIX}')
