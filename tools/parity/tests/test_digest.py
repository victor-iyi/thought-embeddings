"""The parity digest is deterministic and follows its specification on a tiny saved fixture."""

import json
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from conftest import _blake3, _dims, _tag, _u64
from scipy.io import savemat

from parity import ParityError, digest_file, digest_value, source_path, source_record, write_digest


def test_digest_is_deterministic_across_runs_and_writes(fixture: Path, tmp_path: Path) -> None:
    """Digesting a file twice gives equal digests, written as byte-identical JSON with sorted keys."""
    first, second = digest_file(fixture), digest_file(fixture)

    assert first == second

    write_digest(first, tmp_path / 'a.json')
    write_digest(second, tmp_path / 'b.json')

    assert (tmp_path / 'a.json').read_bytes() == (tmp_path / 'b.json').read_bytes()
    assert list(json.loads((tmp_path / 'a.json').read_text())) == sorted(first)


def test_patterns_drop_indices_and_mark_cells(fixture: Path) -> None:
    """Patterns name the field path without indices, cells as `{}` and containers as `#dims`, counting every value."""
    digest = digest_file(fixture)

    assert set(digest) == {
        'sentenceData#dims',
        'sentenceData.content',
        'sentenceData.rawData',
        'sentenceData.empty',
        'sentenceData.word#dims',
        'sentenceData.word.content',
        'sentenceData.word.rawEEG',
        'sentenceData.word.rawEEG#dims',
        'sentenceData.word.rawEEG{}',
        'sentenceData.word.flag',
    }

    assert digest['sentenceData.content']['count'] == 2
    # The second sentence's rawEEG is an empty cell: a leaf at the cell's own pattern, not a container.
    assert digest['sentenceData.word.rawEEG#dims']['count'] == 1


def test_leaves_hash_tag_dims_and_column_major_data(fixture: Path) -> None:
    """A leaf feeds its class tag, its dims record and its column-major data, in that order."""
    digest = digest_file(fixture)

    segment = np.arange(6, dtype=np.float32).reshape(3, 2)

    expected_cells = _blake3(
        _tag('single'),
        _dims(3, 2),
        segment.astype('<f4').tobytes(order='F'),
        _tag('double'),
        _dims(1, 1),
        np.array([np.nan], dtype='<f8').tobytes(),
    )

    assert digest['sentenceData.word.rawEEG{}'] == {'blake3': expected_cells, 'count': 2}

    expected_content = _blake3(_tag('char'), _dims(1, 8), _u64(8), b'Hi there', _tag('empty'), _dims(0, 0))

    assert digest['sentenceData.content']['blake3'] == expected_content
    assert digest['sentenceData#dims']['blake3'] == _blake3(_dims(1, 2))


def test_every_zero_element_value_hashes_as_empty_with_its_dims(fixture: Path) -> None:
    """A value with zero elements loses its class: it hashes as `empty` and its dims only."""
    digest = digest_file(fixture)

    # A 0x3 double, an empty cell and a 1x0 uint8 all lose their class: only `empty` and the dims remain.
    assert digest['sentenceData.empty']['blake3'] == _blake3(*([_tag('empty') + _dims(0, 3)] * 2))

    assert digest['sentenceData.word.flag']['blake3'] == _blake3(
        _tag('logical'), _dims(1, 2), bytes([1, 0]), _tag('empty'), _dims(1, 0)
    )

    assert digest['sentenceData.word.rawEEG{}']['count'] == 2


def test_complex_values_are_rejected(tmp_path: Path) -> None:
    """A complex value would lose its imaginary part under `mat_dtype=True`, so it is refused, not digested."""
    path = tmp_path / 'complex.mat'
    savemat(path, {'sentenceData': np.array([[1 + 2j]])})

    with pytest.raises(ParityError, match='complex'):
        digest_file(path)


# The committed digests of the bindings' fixture corpus, which `the ingest verify` is tested against there.
BINDINGS_FIXTURES: Final[Path] = Path(__file__).resolve().parents[3] / 'bindings' / 'python' / 'tests' / 'fixtures'
"""The Python package's test fixtures: the ZuCo-shaped corpus and this tool's digests of it."""


@pytest.mark.parametrize('stem', ['resultsZAA_NR', 'resultsZAB_SR'])
def test_the_committed_reference_digests_are_what_this_reader_writes(stem: str) -> None:
    """The digests the Python package verifies the Rust parse against are this reader's, byte for byte."""
    source = BINDINGS_FIXTURES / 'zuco' / f'{stem}.mat'
    reference = BINDINGS_FIXTURES / 'zuco-parity' / f'{stem}.json'

    assert json.loads(reference.read_text()) == digest_file(source)

    recorded = json.loads(source_path(reference).read_text())
    current = source_record(source)

    assert {key: recorded[key] for key in ('source', 'source_blake3', 'source_bytes')} == {
        key: current[key] for key in ('source', 'source_blake3', 'source_bytes')
    }


def test_storage_order_and_byte_order_do_not_change_a_digest() -> None:
    """The digest is defined on values: C or Fortran order and big- or little-endian storage hash alike."""
    values = np.arange(12, dtype='<f8').reshape(3, 4)
    expected = digest_value(values, 'v')

    assert expected['v']['blake3'] == _blake3(_tag('double'), _dims(3, 4), values.tobytes(order='F'))

    assert digest_value(np.ascontiguousarray(values), 'v') == expected
    assert digest_value(np.asfortranarray(values), 'v') == expected
    assert digest_value(values.astype('>f8'), 'v') == expected
    assert digest_value(values.T.copy(), 'v') != expected, 'the transpose has other dims and another order'


@pytest.mark.parametrize(
    ('dtype', 'name'),
    [
        ('f8', 'double'),
        ('f4', 'single'),
        ('i1', 'int8'),
        ('i2', 'int16'),
        ('i4', 'int32'),
        ('i8', 'int64'),
        ('u1', 'uint8'),
        ('u2', 'uint16'),
        ('u4', 'uint32'),
        ('u8', 'uint64'),
    ],
)
def test_each_numeric_class_is_tagged_with_its_matlab_name(dtype: str, name: str) -> None:
    """A numeric leaf's tag is its MATLAB class, followed by its dims and little-endian column-major data."""
    values = np.array([[1, 2, 3]], dtype=dtype)

    assert digest_value(values, 'v')['v']['blake3'] == _blake3(
        _tag(name), _dims(1, 3), values.astype(f'<{dtype}').tobytes()
    )


def test_char_data_is_utf8_with_lone_surrogates_replaced() -> None:
    """Characters are fed as length-prefixed UTF-8 in column-major order; a lone UTF-16 surrogate becomes U+FFFD."""
    text = np.array([list('héllo')], dtype='<U1')

    assert digest_value(text, 'v')['v']['blake3'] == _blake3(
        _tag('char'), _dims(1, 5), _u64(len('héllo'.encode())), 'héllo'.encode()
    )

    surrogate = np.array([['a', '\ud800']], dtype='<U1')
    replaced = 'a�'.encode()

    assert digest_value(surrogate, 'v')['v']['blake3'] == _blake3(
        _tag('char'), _dims(1, 2), _u64(len(replaced)), replaced
    )

    grid = np.array([['a', 'b'], ['c', 'd']], dtype='<U1')

    assert digest_value(grid, 'v')['v']['blake3'] == _blake3(_tag('char'), _dims(2, 2), _u64(4), b'acbd')


@pytest.mark.parametrize(
    ('value', 'message'),
    [
        (np.array([[1 + 2j]]), 'unsupported value of dtype complex128'),
        (np.array([['2020-01-01']], dtype='datetime64[D]'), 'unsupported value of dtype datetime64'),
        (np.array([[1.0]], dtype=np.float16), 'unsupported value of dtype float16'),
    ],
)
def test_a_value_the_specification_cannot_represent_is_refused(value: np.ndarray, message: str) -> None:
    """Any dtype outside the specification's classes is a `ParityError` naming the path and dtype, never a guess."""
    with pytest.raises(ParityError, match=f'v: {message}'):
        digest_value(value, 'v')


def test_a_non_array_element_is_refused_with_its_path() -> None:
    """A cell holding something other than an array (scipy never yields one under the load options) is refused."""
    cell = np.empty((1, 1), dtype=object)
    cell[0, 0] = 'loose string'

    with pytest.raises(ParityError, match=r'v\{\}: unsupported value of type str'):
        digest_value(cell, 'v')


def test_a_file_without_sentence_data_is_refused(tmp_path: Path) -> None:
    """A MAT file lacking `sentenceData` cannot be a ZuCo results file: a `ParityError`, not an empty digest."""
    path = tmp_path / 'other.mat'
    savemat(path, {'somethingElse': np.ones((1, 1))})

    with pytest.raises(ParityError, match="no variable 'sentenceData'"):
        digest_file(path)


def test_a_file_that_is_not_a_mat_file_is_a_parity_error(tmp_path: Path) -> None:
    """Whatever scipy trips on inside a malformed file surfaces as `ParityError`, the error the command line skips."""
    path = tmp_path / 'garbage.mat'
    path.write_bytes(b'MATLAB 5.0 MAT-file garbage')

    with pytest.raises(ParityError, match='not a readable MAT file'):
        digest_file(path)

    with pytest.raises(OSError):
        digest_file(tmp_path / 'missing.mat')


def test_struct_and_cell_elements_are_visited_in_column_major_order(tmp_path: Path) -> None:
    """In a 2x2 cell or a 2x3 struct array, element (1, 0) is visited before (0, 1), as MATLAB stores them."""
    cells = np.empty((2, 2), dtype=object)
    structs = np.empty((2, 3), dtype=[('v', object)])

    for row in range(2):
        for column in range(2):
            cells[row, column] = np.array([[10.0 * row + column]])

        for column in range(3):
            structs[row, column] = (np.array([[10.0 * row + column]]),)

    path = tmp_path / 'order.mat'
    savemat(path, {'sentenceData': structs, 'cells': cells})
    digest = digest_file(path)

    def scalars(*values: float) -> str:
        return _blake3(*(_tag('double') + _dims(1, 1) + np.array([value], dtype='<f8').tobytes() for value in values))

    assert digest['sentenceData#dims']['blake3'] == _blake3(_dims(2, 3))
    assert digest['sentenceData.v']['blake3'] == scalars(0, 10, 1, 11, 2, 12)

    savemat(path, {'sentenceData': cells})
    digest = digest_file(path)

    assert digest['sentenceData{}'] == {'blake3': scalars(0, 10, 1, 11), 'count': 4}


def test_write_digest_leaves_no_staging_file(tmp_path: Path) -> None:
    """The digest is renamed into place, so after a write only the target exists, ending in a newline."""
    out = tmp_path / 'v.json'
    write_digest({'v': {'blake3': '00', 'count': 1}}, out)

    assert [path.name for path in tmp_path.iterdir()] == ['v.json']
    assert out.read_text().endswith('}\n')
    assert source_path(out) == tmp_path / 'v.source.json'
