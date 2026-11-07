"""The schema `probe` dumps from any MAT v5 file, typed to match the records the native module returns."""

from os import PathLike
from typing import TypedDict, cast

from ..zte import ingest as _native


class DimsRange(TypedDict):
    """The smallest and largest size seen in each dimension, for one number of dims."""

    min: list[int]
    max: list[int]


class PathStats(TypedDict):
    """Everything recorded about one path pattern, such as `sentenceData.word.FFD`."""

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
"""One top-level variable's schema: its class (`empty` for a zero-byte `[]`), dims as `1x400`, and every pattern."""


class Probe(TypedDict):
    """A file's schema: the header text, the file's size in bytes, and each variable in file order."""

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
        IngestError: The file is not a MAT v5 file or is malformed.

    Example:
        >>> schema = probe('resultsZAB_NR.mat')  # doctest: +SKIP
        >>> schema['variables'][0]['name']  # doctest: +SKIP
        'sentenceData'
    """
    # The native record is plain JSON-shaped data built from the Rust `Probe`; this module names its shape.
    return cast(Probe, _native.probe(path))
