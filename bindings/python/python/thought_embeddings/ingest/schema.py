"""The schema `probe` dumps from any MAT v5 file, typed to match the records the native module returns.

Example:
    >>> from thought_embeddings.ingest import probe
    >>> schema = probe(corpus_dir / 'resultsZAA_NR.mat')
    >>> [stats['pattern'] for stats in schema['variables'][0]['paths']][:3]
    ['sentenceData', 'sentenceData.content', 'sentenceData.rawData']
"""

from os import PathLike
from typing import TypedDict, cast

from .._native import ingest as _native


class DimsRange(TypedDict):
    """The smallest and largest size seen in each dimension, for one number of dims.

    Attributes:
        min (list[int]): Per dimension, the smallest size seen.
        max (list[int]): Per dimension, the largest size seen.

    Example:
        >>> raw = probe(corpus_dir / 'resultsZAA_NR.mat')['variables'][0]['paths'][2]
        >>> raw['pattern'], raw['dims']['2']['min'], raw['dims']['2']['max']
        ('sentenceData.rawData', [1, 1], [105, 6])
    """

    min: list[int]
    max: list[int]


class PathStats(TypedDict):
    """Everything recorded about one path pattern, such as `sentenceData.word.FFD`.

    Attributes:
        pattern (str): The dotted path with indices removed; a cell's elements are written `{}`.
        present (int): Values with at least one element.
        zero (int): Values of a class with zero elements (a `0 x 0` double, `''`, an empty cell).
        empty (int): Zero-byte `[]` values, which have no class at all.
        missing (int): Struct elements of the parent pattern that lack this field.
        nan (int): NaN values (real and imaginary parts counted separately).
        with_nan (int): Values holding at least one NaN.
        non_ascii (int): Char values holding a code unit above 0x7F.
        replacement (int): Char values holding U+FFFD, the replacement character.
        classes (dict[str, int]): Values per `class/storage`, such as `double/miUINT8`, `char/miUTF8` or `struct`.
        dims (dict[str, DimsRange]): Size ranges keyed by the number of dims, as a string (`'2'`).

    Example:
        >>> content = probe(corpus_dir / 'resultsZAA_NR.mat')['variables'][0]['paths'][1]
        >>> content['pattern'], content['present'], content['missing'], sorted(content['classes'])
        ('sentenceData.content', 3, 0, ['char/miUTF8'])
    """

    pattern: str
    present: int
    zero: int
    empty: int
    missing: int
    nan: int
    with_nan: int
    non_ascii: int
    replacement: int
    classes: dict[str, int]
    dims: dict[str, DimsRange]


# `class` is a keyword, so this record needs the functional form.
VariableProbe = TypedDict(
    'VariableProbe',
    {
        'name': str,
        'class': str,
        'dims': str,
        'compressed': bool,
        'stored_bytes': int,
        'paths': list[PathStats],
        'field_sets': list[list[str]],
    },
)
"""One top-level variable's schema: its class (`empty` for a zero-byte `[]`), dims as `1x400`, and every pattern.

Keys: `name`; `class`; `dims`; `compressed` (stored `miCOMPRESSED`); `stored_bytes` (bytes after the variable's 8-byte
tag, compressed bytes when compressed); `paths` (every pattern under it in first-seen order, the variable's own first);
`field_sets` (the field lists of the struct values under it, by first appearance).
"""


class Probe(TypedDict):
    """A file's schema: the header text, the file's size in bytes, and each variable in file order.

    Attributes:
        header (str): The header text (platform, creation date), trailing spaces removed.
        bytes (int): The file's size in bytes.
        variables (list[VariableProbe]): Each top-level variable, in file order.

    Example:
        >>> schema = probe(corpus_dir / 'resultsZAA_NR.mat')
        >>> schema['header'][:10], schema['bytes'], [variable['name'] for variable in schema['variables']]
        ('MATLAB 5.0', 6565, ['sentenceData'])
    """

    header: str
    bytes: int
    variables: list[VariableProbe]


def probe(path: str | PathLike[str]) -> Probe:
    """Dumps any MAT v5 file's schema: every path pattern with its classes, storage types, dims and counts.

    Struct arrays are read one element at a time, so memory stays bounded by one element however large the file.

    Args:
        path (str | PathLike[str]): The `.mat` file.

    Returns:
        Probe: The schema; `dims` in `PathStats` is keyed by the number of dims, as a string.

    Raises:
        IngestError: The file cannot be read, is not a MAT v5 file, or is malformed.

    Example:
        >>> schema = probe(corpus_dir / 'resultsZAB_SR.mat')
        >>> variable = schema['variables'][0]
        >>> variable['name'], variable['class'], variable['dims']
        ('sentenceData', 'struct', '1x3')
    """
    # The native record is plain JSON-shaped data built from the Rust `Probe`; this module names its shape.
    return cast(Probe, _native.probe(path))


__all__ = ['DimsRange', 'PathStats', 'Probe', 'VariableProbe', 'probe']
