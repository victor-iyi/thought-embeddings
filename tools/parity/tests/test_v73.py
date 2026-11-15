"""A MAT v7.3 file digests as the v5 file of the same values, and what MATLAB would not write is refused."""

import itertools
from pathlib import Path
from typing import Final

import h5py
import numpy as np
import pytest
from scipy.io import loadmat, savemat
from scipy.io.matlab import mat_struct

import parity
from parity import ParityError, digest_file

_V73_DTYPES: Final[dict[str, str]] = {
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
"""The MATLAB class of each NumPy kind and size, as the v7.3 writer below labels a dataset."""


def _write_v73(path: Path, value: np.ndarray) -> None:
    """Write a loaded `sentenceData` as MATLAB writes a v7.3 file, with h5py.

    That is a 512-byte header, struct groups with `MATLAB_fields`, cells and struct-array fields as object references
    into `#refs#`, and empties marked `MATLAB_empty`.
    """
    names = itertools.count()
    fields_dtype = h5py.vlen_dtype(np.dtype('S1'))

    with h5py.File(path, 'w', userblock_size=512, libver='earliest') as file:
        refs = file.create_group('#refs#')

        def reference(item: np.ndarray) -> h5py.Reference:
            return place(refs, f'r{next(names)}', item).ref

        def place(parent: h5py.Group, name: str, item: np.ndarray) -> h5py.Dataset | h5py.Group:
            shape = item.shape[::-1]

            if item.size == 0:
                empty = parent.create_dataset(name, data=np.array(item.shape, dtype=np.uint64))
                empty.attrs['MATLAB_class'] = np.bytes_('double')
                empty.attrs['MATLAB_empty'] = np.uint8(1)

                return empty

            elements = item.ravel(order='F')

            if item.dtype == np.object_ and all(isinstance(element, mat_struct) for element in elements):
                group = parent.create_group(name)
                fields = list(elements[0]._fieldnames)
                group.attrs['MATLAB_class'] = np.bytes_('struct')
                # Filled one by one: `np.array` of equal-length names would stack them into a 2-D array of bytes.
                field_names = np.empty(len(fields), dtype=object)

                for index, field in enumerate(fields):
                    field_names[index] = np.array(list(field), dtype='S1')

                group.attrs.create('MATLAB_fields', field_names, dtype=fields_dtype)

                for field in fields:
                    if item.size == 1:
                        place(group, field, getattr(elements[0], field))
                    else:
                        cells = [reference(getattr(element, field)) for element in elements]
                        group.create_dataset(field, data=np.array(cells, dtype=h5py.ref_dtype).reshape(shape))

                return group

            if item.dtype == np.object_:
                cells = [reference(element) for element in elements]
                data, matlab_class = np.array(cells, dtype=h5py.ref_dtype), 'cell'
            elif item.dtype.kind == 'U':
                data, matlab_class = np.array([ord(c) for c in elements], dtype=np.uint16), 'char'
            elif item.dtype == np.bool_:
                data, matlab_class = elements.astype(np.uint8), 'logical'
            else:
                data, matlab_class = elements, _V73_DTYPES[f'{item.dtype.kind}{item.dtype.itemsize}']

            # Large arrays chunked and deflated, as MATLAB stores them; small ones contiguous.
            chunked = data.size > 4 and matlab_class != 'cell'

            dataset = parent.create_dataset(
                name, data=data.reshape(shape), chunks=chunked or None, compression='gzip' if chunked else None
            )

            dataset.attrs['MATLAB_class'] = np.bytes_(matlab_class)

            return dataset

        place(file, parity.VARIABLE, value)

    with path.open('r+b') as file:
        file.write(b'MATLAB 7.3 MAT-file, Platform: test, HDF5 schema 1.00 .'.ljust(116))


def _loaded(path: Path) -> np.ndarray:
    """A file's `sentenceData` as scipy loads it under the digest's options."""
    return loadmat(path, variable_names=[parity.VARIABLE], **parity.LOAD_OPTIONS)[parity.VARIABLE]


def test_a_v73_file_digests_as_the_v5_file_of_the_same_values(fixture: Path, tmp_path: Path) -> None:
    """Values written as v7.3 with libhdf5 digest as scipy digests the v5 file of them: a self-consistency test.

    The writer encodes the loader's own reading of MATLAB's layout, so this ties the h5py path to the scipy one, not
    to MATLAB; the real files (`the ingest verify --dataset zuco2`) are what test that reading.
    """
    v73 = tmp_path / 'resultsTST_SR.v73.mat'
    _write_v73(v73, _loaded(fixture))

    assert parity.is_v73(v73)
    assert not parity.is_v73(fixture)
    assert digest_file(v73) == digest_file(fixture)


def test_a_v73_struct_is_digested_one_element_at_a_time_in_column_major_order(tmp_path: Path) -> None:
    """A 2 x 2 struct array's elements are visited column-major, as scipy's are, through references."""
    source = tmp_path / 'grid.mat'
    grid = np.empty((2, 2), dtype=[('content', object)])

    for index, text in enumerate(['a', 'b', 'c', 'd']):
        grid[index % 2, index // 2] = (text,)

    savemat(source, {'sentenceData': grid})
    v73 = tmp_path / 'grid73.mat'
    _write_v73(v73, _loaded(source))

    assert digest_file(v73) == digest_file(source)
    assert digest_file(v73)['sentenceData.content']['count'] == 4


def test_a_never_assigned_value_digests_as_the_zero_byte_empty_of_a_v5_file(tmp_path: Path) -> None:
    """MATLAB's `canonical empty` is loaded as scipy loads a zero-byte `[]`: `1 x 0`."""
    path = tmp_path / 'canonical.mat'

    with h5py.File(path, 'w', userblock_size=512, libver='earliest') as file:
        empty = file.create_dataset('canonical', data=np.array([0, 0], dtype=np.uint64))
        empty.attrs['MATLAB_class'] = np.bytes_(parity.CANONICAL_EMPTY)
        empty.attrs['MATLAB_empty'] = np.uint8(1)

        assert parity.load_v73(file, empty, 'canonical').shape == (1, 0)


@pytest.mark.parametrize(
    ('matlab_class', 'data', 'message'),
    [
        ('double', np.arange(3, dtype=np.int32), 'stored as int32'),
        ('function_handle', np.arange(3, dtype=np.uint8), 'unsupported'),
    ],
)
def test_a_v73_value_stored_unlike_its_class_is_refused(
    tmp_path: Path, matlab_class: str, data: np.ndarray, message: str
) -> None:
    """A dataset whose HDF5 type is not its MATLAB class's, or of a class the digest cannot represent, is refused."""
    path = tmp_path / 'odd.mat'

    with h5py.File(path, 'w', userblock_size=512, libver='earliest') as file:
        dataset = file.create_dataset('v', data=data)
        dataset.attrs['MATLAB_class'] = np.bytes_(matlab_class)

        with pytest.raises(ParityError, match=message):
            parity.load_v73(file, dataset, 'v')


def test_a_cut_v73_file_is_a_parity_error(fixture: Path, tmp_path: Path) -> None:
    """A truncated v7.3 file fails as this file's error, not the run's."""
    v73 = tmp_path / 'resultsTST_SR.mat'
    _write_v73(v73, _loaded(fixture))
    v73.write_bytes(v73.read_bytes()[:2048])

    with pytest.raises(ParityError):
        digest_file(v73)
