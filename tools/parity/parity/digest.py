"""The digest of a loaded MATLAB value: one BLAKE3 hasher per path pattern, fed in the specification's order.

The specification is the package's docstring (`parity`); this module is its steps 2 to 7, over a value already loaded.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Final

import blake3
import numpy as np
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
        # Built only on a miss: a hasher per visited value would be thrown away for all but the first of a pattern.
        if (entry := patterns.get(pattern)) is None:
            entry = patterns[pattern] = _Pattern()

        for chunk in chunks:
            entry.hasher.update(chunk)

        entry.count += 1

    return {
        name: {'blake3': entry.hasher.hexdigest(), 'count': entry.count} for name, entry in sorted(patterns.items())
    }
