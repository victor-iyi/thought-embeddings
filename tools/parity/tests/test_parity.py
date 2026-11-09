"""The parity digest is deterministic and follows its specification on a tiny saved fixture."""

import doctest
import itertools
import json
import logging
import os
from pathlib import Path
from types import ModuleType
from typing import Final

import blake3
import h5py
import numpy as np
import pytest
from scipy.io import loadmat, savemat
from scipy.io.matlab import mat_struct

import parity
import parity.__main__ as parity_main
from parity import ParityError, digest_file, digest_value, source_path, source_record, write_digest
from parity.__main__ import main, parse_arguments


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


def test_cli_writes_one_json_per_file_and_resumes(fixture: Path, tmp_path: Path) -> None:
    """The command line writes `<stem>.json` and, rerun on the same source, leaves it untouched."""
    out = tmp_path / 'digests'
    assert main([str(fixture), '--out', str(out)]) == 0

    written = out / 'resultsTST_SR.json'
    before = written.stat().st_mtime_ns
    assert main([str(fixture), '--out', str(out)]) == 0
    assert written.stat().st_mtime_ns == before
    assert json.loads(written.read_text()) == digest_file(fixture)


def test_cli_records_the_source_and_recomputes_when_it_changes(fixture: Path, tmp_path: Path) -> None:
    """The sidecar records the source's BLAKE3 and size; a changed file under the same name is digested again."""
    out = tmp_path / 'digests'
    assert main([str(fixture), '--out', str(out)]) == 0
    sidecar = source_path(out / 'resultsTST_SR.json')
    record = json.loads(sidecar.read_text())
    assert record['source_blake3'] == blake3.blake3(fixture.read_bytes()).hexdigest()
    assert record['source_bytes'] == fixture.stat().st_size

    # Same name, other content: the old digest must not be reused.
    savemat(fixture, {'sentenceData': np.array([[1.0, 2.0]])})
    assert main([str(fixture), '--out', str(out)]) == 0
    assert json.loads((out / 'resultsTST_SR.json').read_text()) == digest_file(fixture)
    assert json.loads(sidecar.read_text())['source_blake3'] == blake3.blake3(fixture.read_bytes()).hexdigest()


def test_cli_refuses_inputs_whose_digests_would_collide(fixture: Path, tmp_path: Path) -> None:
    """Two inputs with one file name would write one digest, so the command line refuses them."""
    other = tmp_path / 'elsewhere' / fixture.name
    other.parent.mkdir()
    other.write_bytes(fixture.read_bytes())

    with pytest.raises(SystemExit):
        main([str(fixture), str(other), '--out', str(tmp_path / 'digests')])


def test_an_interrupted_rewrite_never_leaves_a_sidecar_naming_another_source(
    fixture: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted between the digest and its sidecar, a rewrite leaves no sidecar vouching for the wrong source."""
    out = tmp_path / 'digests'
    assert main([str(fixture), '--out', str(out)]) == 0
    digest = out / 'resultsTST_SR.json'
    sidecar = source_path(digest)
    savemat(fixture, {'sentenceData': np.array([[1.0, 2.0]])})

    # Stop the run after the new digest is written, before its source record is.
    def interrupted(content: dict[str, str | int], target: Path) -> None:
        if target == sidecar:
            raise KeyboardInterrupt

        write_digest(content, target)

    monkeypatch.setattr('parity.__main__.write_digest', interrupted)

    with pytest.raises(KeyboardInterrupt):
        main([str(fixture), '--out', str(out)])

    assert json.loads(digest.read_text()) == digest_file(fixture)
    assert not sidecar.exists(), 'a sidecar for the old source would vouch for the new digest'

    monkeypatch.undo()
    assert main([str(fixture), '--out', str(out)]) == 0
    assert json.loads(sidecar.read_text())['source_blake3'] == blake3.blake3(fixture.read_bytes()).hexdigest()


def test_out_defaults_to_an_absolute_the_parity_and_refuses_a_relative_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without `--out`, digests go where `the ingest verify` looks: `$THE_PARITY/zuco1`, which must be absolute."""
    monkeypatch.setenv('THE_PARITY', str(tmp_path))
    assert parse_arguments(['a.mat']).out == tmp_path / 'zuco1'
    monkeypatch.setenv('THE_PARITY', 'relative/parity')
    with pytest.raises(SystemExit):
        parse_arguments(['a.mat'])


def test_out_defaults_to_res_parity_in_the_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    """With nothing named, the default is `res/parity/zuco1` beside `experiments/catalog.toml` above the tool."""
    monkeypatch.delenv('THE_PARITY', raising=False)
    out = parse_arguments(['a.mat']).out
    assert out.parts[-3:] == ('res', 'parity', 'zuco1')
    assert (out.parents[2] / 'experiments' / 'catalog.toml').is_file()


# The committed digests of the bindings' fixture corpus, which `the ingest verify` is tested against there.
BINDINGS_FIXTURES: Final[Path] = Path(__file__).resolve().parents[3] / 'bindings' / 'python' / 'tests' / 'fixtures'
"""The Python package's test fixtures: the ZuCo-shaped corpus and this tool's digests of it."""


@pytest.mark.parametrize('stem', ['resultsZAA_NR', 'resultsZAB_SR'])
def test_the_committed_reference_digests_are_what_this_reader_writes(stem: str) -> None:
    """The digests the Python package verifies the Rust parse against are this reader's, byte for byte, for this source."""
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
    """A MAT file lacking `sentenceData` cannot be a ZuCo results file, so it is a `ParityError`, not an empty digest."""
    path = tmp_path / 'other.mat'
    savemat(path, {'somethingElse': np.ones((1, 1))})

    with pytest.raises(ParityError, match="no variable 'sentenceData'"):
        digest_file(path)


def test_cli_logs_and_skips_files_it_cannot_digest_and_exits_1(
    fixture: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A missing file and a file without `sentenceData` each fail alone; the good file is still digested."""
    missing = tmp_path / 'resultsZZZ_NR.mat'
    wrong = tmp_path / 'resultsYYY_NR.mat'
    savemat(wrong, {'somethingElse': np.ones((1, 1))})
    out = tmp_path / 'digests'

    with caplog.at_level(logging.ERROR, logger='parity'):
        assert main([str(missing), str(wrong), str(fixture), '--out', str(out)]) == 1

    assert sorted(path.name for path in out.iterdir()) == ['resultsTST_SR.json', 'resultsTST_SR.source.json']
    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert len(errors) == 2
    assert errors[0].startswith('resultsZZZ_NR.mat: ') and "no variable 'sentenceData'" in errors[1]

    # Each kind of failure alone sets the exit status.
    assert main([str(missing), str(fixture), '--out', str(out)]) == 1
    assert main([str(wrong), str(fixture), '--out', str(out)]) == 1


def test_cli_skips_a_truncated_or_malformed_file_and_still_digests_the_rest(
    fixture: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A truncated download or a file that is not a MAT file fails alone, with one ERROR line each; the run goes on."""
    truncated = tmp_path / 'resultsTRU_NR.mat'
    truncated.write_bytes(fixture.read_bytes()[: fixture.stat().st_size // 2])
    garbage = tmp_path / 'resultsGRB_NR.mat'
    garbage.write_bytes(b'MATLAB 5.0 MAT-file garbage')
    noise = tmp_path / 'resultsNOI_NR.mat'
    noise.write_bytes(bytes(range(256)) + bytes(44))
    out = tmp_path / 'digests'

    with caplog.at_level(logging.ERROR, logger='parity'):
        assert main([str(truncated), str(garbage), str(noise), str(fixture), '--out', str(out)]) == 1

    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert [error.split(':')[0] for error in errors] == [truncated.name, garbage.name, noise.name]
    assert json.loads((out / 'resultsTST_SR.json').read_text()) == digest_file(fixture)
    assert not (out / 'resultsGRB_NR.json').exists()


def test_a_file_that_is_not_a_mat_file_is_a_parity_error(tmp_path: Path) -> None:
    """Whatever scipy trips on inside a malformed file surfaces as `ParityError`, the error the command line skips."""
    path = tmp_path / 'garbage.mat'
    path.write_bytes(b'MATLAB 5.0 MAT-file garbage')

    with pytest.raises(ParityError, match='not a readable MAT file'):
        digest_file(path)

    with pytest.raises(OSError):
        digest_file(tmp_path / 'missing.mat')


def test_cli_recomputes_when_the_source_changes_but_keeps_its_size(tmp_path: Path) -> None:
    """The resume rule compares the source's BLAKE3, not just its size: a same-size edit is never served a stale digest."""
    source = tmp_path / 'resultsSAM_NR.mat'
    savemat(source, {'sentenceData': np.array([[1.0, 2.0]])})
    size = source.stat().st_size
    out = tmp_path / 'digests'
    assert main([str(source), '--out', str(out)]) == 0

    savemat(source, {'sentenceData': np.array([[1.0, 3.0]])})
    assert source.stat().st_size == size
    assert main([str(source), '--out', str(out)]) == 0

    assert json.loads((out / 'resultsSAM_NR.json').read_text()) == digest_file(source)


def test_cli_rewrites_a_deleted_digest_even_when_its_sidecar_still_matches(fixture: Path, tmp_path: Path) -> None:
    """A sidecar alone is not a digest: with `<stem>.json` gone, the next run writes it again."""
    out = tmp_path / 'digests'
    assert main([str(fixture), '--out', str(out)]) == 0
    written = out / 'resultsTST_SR.json'
    written.unlink()
    assert source_path(written).exists()

    assert main([str(fixture), '--out', str(out)]) == 0

    assert json.loads(written.read_text()) == digest_file(fixture)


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


def test_cli_force_recomputes_a_digest_of_an_unchanged_source(fixture: Path, tmp_path: Path) -> None:
    """`--force` rewrites a digest the resume rule would have kept, with the same content."""
    out = tmp_path / 'digests'
    assert main([str(fixture), '--out', str(out)]) == 0
    written = out / 'resultsTST_SR.json'
    content = written.read_bytes()
    os.utime(written, ns=(0, 0))

    assert main([str(fixture), '--out', str(out), '--force']) == 0

    assert written.stat().st_mtime_ns != 0
    assert written.read_bytes() == content


def test_cli_redigests_when_the_sidecar_is_missing_or_unreadable(fixture: Path, tmp_path: Path) -> None:
    """A digest without a readable sidecar object is not trusted: the next run recomputes it and writes the sidecar."""
    out = tmp_path / 'digests'
    assert main([str(fixture), '--out', str(out)]) == 0
    written = out / 'resultsTST_SR.json'
    sidecar = source_path(written)

    for damage in (sidecar.unlink, lambda: sidecar.write_text('{not json'), lambda: sidecar.write_text('[1]')):
        damage()
        os.utime(written, ns=(0, 0))
        assert main([str(fixture), '--out', str(out)]) == 0
        assert written.stat().st_mtime_ns != 0
        assert json.loads(sidecar.read_text())['source_blake3'] == source_record(fixture)['source_blake3']


def test_without_out_the_parity_or_a_workspace_the_cli_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no `--out`, no `$THE_PARITY` and no workspace above the tool, there is nowhere to write: an error, not a guess."""
    monkeypatch.delenv('THE_PARITY', raising=False)
    monkeypatch.setattr('parity.__main__.WORKSPACE_MARKER', 'no/such/marker.toml')

    with pytest.raises(SystemExit):
        parse_arguments(['a.mat'])


def test_write_digest_leaves_no_staging_file(tmp_path: Path) -> None:
    """The digest is renamed into place, so after a write only the target exists, ending in a newline."""
    out = tmp_path / 'v.json'
    write_digest({'v': {'blake3': '00', 'count': 1}}, out)

    assert [path.name for path in tmp_path.iterdir()] == ['v.json']
    assert out.read_text().endswith('}\n')
    assert source_path(out) == tmp_path / 'v.source.json'


@pytest.mark.parametrize('module', [parity, parity_main])
def test_every_example_in_the_tool_runs(module: ModuleType) -> None:
    """The `>>>` examples in the tool's docstrings run and print what they show (file-reading ones are skipped)."""
    results = doctest.testmod(module, optionflags=doctest.ELLIPSIS)

    assert results.failed == 0
    assert results.attempted > 0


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
    """Write a loaded `sentenceData` as MATLAB writes a v7.3 file, with h5py: a 512-byte header, struct groups with
    `MATLAB_fields`, cells and struct-array fields as object references into `#refs#`, empties marked `MATLAB_empty`.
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


def test_out_defaults_to_the_named_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--dataset zuco2` sends the digests to `$THE_PARITY/zuco2`, where `the ingest verify --dataset zuco2` looks."""
    monkeypatch.setenv('THE_PARITY', str(tmp_path))
    assert parse_arguments(['a.mat', '--dataset', 'zuco2']).out == tmp_path / 'zuco2'
    with pytest.raises(SystemExit):
        parse_arguments(['a.mat', '--dataset', 'zuco9'])
