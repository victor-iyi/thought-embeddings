"""Shared by the parity oracle's tests: the specification's encodings written independently, and a ZuCo-shaped file."""

from pathlib import Path

import blake3
import numpy as np
import pytest
from scipy.io import savemat


def _u64(value: int) -> bytes:
    """Encodes an unsigned integer as the specification does: eight little-endian bytes."""
    return value.to_bytes(8, 'little')


def _dims(*shape: int) -> bytes:
    """A dims record, written independently of the implementation's `_dims_record`."""
    return _u64(len(shape)) + b''.join(_u64(dim) for dim in shape)


def _tag(name: str) -> bytes:
    """A class tag: its length, then its ASCII name."""
    return _u64(len(name)) + name.encode('ascii')


def _blake3(*parts: bytes) -> str:
    """The BLAKE3 hex digest of the parts fed in order."""
    hasher = blake3.blake3()

    for part in parts:
        hasher.update(part)

    return hasher.hexdigest()


def _struct(fields: list[str], *records: tuple[object, ...]) -> np.ndarray:
    """Build a 1xN MATLAB struct array, fields in the given order."""
    array = np.empty((1, len(records)), dtype=[(name, object) for name in fields])

    for index, record in enumerate(records):
        array[0, index] = record

    return array


@pytest.fixture(name='fixture')
def fixture_mat(tmp_path: Path) -> Path:
    """Two sentences shaped like ZuCo's, with empties of several kinds, a cell of segments and a logical."""
    cells = np.empty((1, 2), dtype=object)
    cells[0, 0] = np.arange(6, dtype=np.float32).reshape(3, 2)
    cells[0, 1] = np.array([[np.nan]])
    no_cells = np.empty((0, 0), dtype=object)
    word_fields = ['content', 'rawEEG', 'flag']

    sentences = _struct(
        ['content', 'rawData', 'empty', 'word'],
        (
            'Hi there',
            np.arange(6, dtype=np.float32).reshape(3, 2),
            np.zeros((0, 3)),
            _struct(word_fields, ('Hi', cells, np.array([[True, False]]))),
        ),
        (
            '',
            np.array([[np.nan]]),
            np.zeros((0, 3)),
            _struct(word_fields, ('x', no_cells, np.zeros((1, 0), dtype=np.uint8))),
        ),
    )

    path = tmp_path / 'resultsTST_SR.mat'
    savemat(path, {'sentenceData': sentences}, do_compression=True)

    return path
