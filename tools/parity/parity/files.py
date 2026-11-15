"""Digests of files on disk: a `.mat` file of either format digested, and its digest and source record written."""

import json
import os
import warnings
from importlib.metadata import version
from pathlib import Path
from typing import Final

import blake3
import numpy as np
from scipy.io import loadmat

from .digest import LOAD_OPTIONS, VARIABLE, Digest, ParityError, digest_value
from .v73 import digest_v73, is_v73

SOURCE_SUFFIX: Final[str] = '.source.json'
"""Suffix of the sidecar naming the source a digest `<stem>.json` was computed from (`<stem>.source.json`)."""


def digest_file(path: os.PathLike[str] | str) -> Digest:
    """Load one `.mat` file's `sentenceData` and digest it.

    A MAT v5 file's whole variable is held in memory while it is digested, since scipy has no streaming reader. A MAT
    v7.3 file is digested one sentence at a time (`digest_v73`).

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
