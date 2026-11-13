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
    >>> import numpy as np
    >>> digest = digest_value(np.array([[1.0, 2.0]]), 'v')
    >>> digest['v']['count'], len(digest['v']['blake3'])
    (1, 64)
    >>> digest_file('resultsZAB_TSR.mat')['sentenceData.word.rawEEG{}']['count']  # doctest: +SKIP
"""

from .digest import LOAD_OPTIONS, VARIABLE, Chunk, Digest, ParityError, digest_value
from .files import SOURCE_SUFFIX, digest_file, source_path, source_record, write_digest
from .v73 import CANONICAL_EMPTY, MIN_DIMS, V73_MAGIC, Node, digest_v73, is_v73, load_v73

__all__ = [
    'CANONICAL_EMPTY',
    'LOAD_OPTIONS',
    'MIN_DIMS',
    'SOURCE_SUFFIX',
    'V73_MAGIC',
    'VARIABLE',
    'Chunk',
    'Digest',
    'Node',
    'ParityError',
    'digest_file',
    'digest_v73',
    'digest_value',
    'is_v73',
    'load_v73',
    'source_path',
    'source_record',
    'write_digest',
]
