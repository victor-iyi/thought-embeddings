"""Per-field-pattern BLAKE3 digests of a ZuCo `results*.mat` file: the independent oracle the-ingest is checked against.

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
    patterns: dict[str, _Pattern] = {}

    for pattern, chunks in _visit(value, root):
        entry = patterns.setdefault(pattern, _Pattern())

        for chunk in chunks:
            entry.hasher.update(chunk)

        entry.count += 1

    return {
        name: {'blake3': entry.hasher.hexdigest(), 'count': entry.count} for name, entry in sorted(patterns.items())
    }


def digest_file(path: os.PathLike[str] | str) -> Digest:
    """Load one `.mat` file's `sentenceData` and digest it.

    The whole variable is held in memory while it is digested (scipy has no streaming reader), so callers process one
    file at a time.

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
        dict[str, str | int]: `{'source', 'source_blake3', 'source_bytes', 'scipy', 'numpy', 'blake3'}`.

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
