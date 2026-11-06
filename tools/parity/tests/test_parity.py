"""The parity digest is deterministic and follows its specification on a tiny saved fixture."""

import json
from pathlib import Path

import blake3
import numpy as np
import pytest
from scipy.io import savemat

from parity import ParityError, digest_file, source_path, write_digest
from parity.__main__ import main, parse_arguments


def _u64(value: int) -> bytes:
    return value.to_bytes(8, 'little')


def _dims(*shape: int) -> bytes:
    return _u64(len(shape)) + b''.join(_u64(dim) for dim in shape)


def _tag(name: str) -> bytes:
    return _u64(len(name)) + name.encode('ascii')


def _blake3(*parts: bytes) -> str:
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
    first, second = digest_file(fixture), digest_file(fixture)
    assert first == second

    write_digest(first, tmp_path / 'a.json')
    write_digest(second, tmp_path / 'b.json')
    assert (tmp_path / 'a.json').read_bytes() == (tmp_path / 'b.json').read_bytes()
    assert list(json.loads((tmp_path / 'a.json').read_text())) == sorted(first)


def test_patterns_drop_indices_and_mark_cells(fixture: Path) -> None:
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
    digest = digest_file(fixture)

    # A 0x3 double, an empty cell and a 1x0 uint8 all lose their class: only `empty` and the dims remain.
    assert digest['sentenceData.empty']['blake3'] == _blake3(*([_tag('empty') + _dims(0, 3)] * 2))
    assert digest['sentenceData.word.flag']['blake3'] == _blake3(
        _tag('logical'), _dims(1, 2), bytes([1, 0]), _tag('empty'), _dims(1, 0)
    )
    assert digest['sentenceData.word.rawEEG{}']['count'] == 2


def test_complex_values_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / 'complex.mat'
    savemat(path, {'sentenceData': np.array([[1 + 2j]])})

    with pytest.raises(ParityError, match='complex'):
        digest_file(path)


def test_cli_writes_one_json_per_file_and_resumes(fixture: Path, tmp_path: Path) -> None:
    out = tmp_path / 'digests'
    assert main([str(fixture), '--out', str(out)]) == 0

    written = out / 'resultsTST_SR.json'
    before = written.stat().st_mtime_ns
    assert main([str(fixture), '--out', str(out)]) == 0
    assert written.stat().st_mtime_ns == before
    assert json.loads(written.read_text()) == digest_file(fixture)


def test_cli_records_the_source_and_recomputes_when_it_changes(fixture: Path, tmp_path: Path) -> None:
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
    other = tmp_path / 'elsewhere' / fixture.name
    other.parent.mkdir()
    other.write_bytes(fixture.read_bytes())

    with pytest.raises(SystemExit):
        main([str(fixture), str(other), '--out', str(tmp_path / 'digests')])


def test_an_interrupted_rewrite_never_leaves_a_sidecar_naming_another_source(
    fixture: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def test_out_defaults_to_an_absolute_zte_parity_and_refuses_a_relative_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without `--out`, digests go where `zte-rs ingest verify` looks: `$ZTE_PARITY`, which must be absolute."""
    monkeypatch.setenv('ZTE_PARITY', str(tmp_path))
    assert parse_arguments(['a.mat']).out == tmp_path
    monkeypatch.setenv('ZTE_PARITY', 'relative/parity')
    with pytest.raises(SystemExit):
        parse_arguments(['a.mat'])


def test_out_defaults_to_res_parity_in_the_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    """With nothing named, the default is `res/parity` beside `experiments/catalog.toml` above the tool."""
    monkeypatch.delenv('ZTE_PARITY', raising=False)
    out = parse_arguments(['a.mat']).out
    assert out.parts[-2:] == ('res', 'parity')
    assert (out.parents[1] / 'experiments' / 'catalog.toml').is_file()
