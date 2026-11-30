"""Tests for `thought_embeddings.weights`: the containers as data, a file's contents, its tensors, and the exports."""

import importlib.util
import json
import struct
import typing
from pathlib import Path

import numpy as np
import pytest
from conftest import Trained, ticking

import thought_embeddings
from thought_embeddings import _native, weights

CODES: typing.Final[dict[str, str]] = {
    'float32': 'F32',
    'float64': 'F64',
    'float16': 'F16',
    'int64': 'I64',
    'int32': 'I32',
    'int16': 'I16',
    'int8': 'I8',
    'uint8': 'U8',
    'bool': 'BOOL',
}
"""The safetensors name of each NumPy type a test writes."""


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> Path:
    """Writes tensors as a safetensors file, in the order given, by the format's own layout.

    Args:
        path (Path): The file to write.
        tensors (dict[str, np.ndarray]): The tensors, little-endian.
        metadata (dict[str, str] | None): The string metadata map, if any.

    Returns:
        Path: `path`.
    """
    header: dict[str, object] = {} if metadata is None else {'__metadata__': metadata}
    body = b''

    for name, array in tensors.items():
        data = array.astype(array.dtype.newbyteorder('<')).tobytes()
        header[name] = {
            'dtype': CODES[array.dtype.name],
            'shape': list(array.shape),
            'data_offsets': [len(body), len(body) + len(data)],
        }
        body += data

    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack('<Q', len(encoded)) + encoded + body)

    return path


@pytest.fixture
def table(tmp_path: Path) -> Path:
    """A safetensors file of a matrix, a vector, a scalar and an integer tensor.

    Args:
        tmp_path (Path): The test's scratch folder.

    Returns:
        Path: The file.
    """
    return write_safetensors(
        tmp_path / 'table.safetensors',
        {
            'layer.weight': np.arange(6, dtype=np.float32).reshape(2, 3),
            'layer.bias': np.array([0.5, -1.5], dtype=np.float32),
            'step': np.array(7, dtype=np.int64),
            'ids': np.array([3, 1, 2], dtype=np.int32),
        },
        {'producer': 'tests'},
    )


def test_each_closed_set_alias_equals_the_list_the_native_code_holds() -> None:
    """`Format` and `Naming` name exactly the containers and namings the native module lists."""
    assert typing.get_args(weights.Format.__value__) == weights.FORMATS == tuple(_native.weights.FORMATS)
    assert typing.get_args(weights.Naming.__value__) == weights.NAMINGS == tuple(_native.weights.NAMINGS)
    assert weights.FORMATS == ('bpk', 'safetensors', 'torch', 'onnx')


def test_the_formats_table_says_what_each_container_reads_writes_and_carries() -> None:
    """Four rows, in the order of `FORMATS`, ONNX the one that is written and never read as a module."""
    rows = {row.name: row for row in weights.formats()}

    assert tuple(rows) == weights.FORMATS
    assert {name: (row.read, row.write) for name, row in rows.items()} == {
        'bpk': (True, True),
        'safetensors': (True, True),
        'torch': (True, True),
        'onnx': (False, True),
    }
    assert rows['safetensors'].namings == ('burn', 'torch')
    assert rows['torch'].namings == ('torch',)
    assert all(row.inspect and row.limits and row.extension for row in rows.values())


def test_inspect_reads_the_header_and_never_the_tensors(table: Path) -> None:
    """The tensors, their types and shapes, and the metadata come from the header alone."""
    contents = weights.inspect(table)
    by_name = {tensor.name: tensor for tensor in contents.tensors}

    assert contents.format == 'safetensors'
    assert contents.metadata == {'producer': 'tests'}
    assert contents.graph is None
    assert contents.entries == ()
    assert by_name['layer.weight'].shape == (2, 3)
    assert by_name['layer.weight'].dtype == 'f32'
    assert by_name['layer.weight'].len == 24
    assert by_name['step'].shape == ()
    assert by_name['ids'].dtype == 'i32'
    assert by_name['layer.bias'].param_id is None


def test_the_records_have_exactly_the_keys_their_typed_dicts_declare(table: Path) -> None:
    """`FormatInfoRecord`, `ContentsRecord` and `TensorInfoRecord` name exactly the keys the native calls return."""
    rows = _native.weights.formats()
    contents = _native.weights.inspect(table)

    assert [set(row) for row in rows] == [weights.FormatInfoRecord.__required_keys__] * len(rows)
    assert set(contents) == weights.ContentsRecord.__required_keys__
    assert all(set(tensor) == weights.TensorInfoRecord.__required_keys__ for tensor in contents['tensors'])


def test_a_format_or_naming_export_does_not_know_lists_the_choices(tmp_path: Path) -> None:
    """A wrong `format` or `naming` raises `ValueError` naming every choice, before any run is looked up."""
    store = thought_embeddings.Store(tmp_path / 'store')

    with pytest.raises(ValueError, match='choose one of bpk, safetensors, torch, onnx'):
        weights.export(store, 'no-such-run', tmp_path / 'm', format='zip')  # type: ignore[arg-type]

    with pytest.raises(ValueError, match='choose one of burn, torch'):
        weights.export(store, 'no-such-run', tmp_path / 'm', naming='jax')  # type: ignore[arg-type]


def test_contents_hash_and_their_metadata_cannot_be_changed(table: Path) -> None:
    """A file's contents are hashable and equal when read again; the metadata is a read-only mapping."""
    contents = weights.inspect(table)

    assert hash(contents) == hash(weights.inspect(table))

    with pytest.raises(TypeError):
        contents.metadata['producer'] = 'other'  # type: ignore[index]


def test_a_file_that_is_no_container_raises_a_weights_error(tmp_path: Path) -> None:
    """Bytes that begin like none of the four containers, and a missing file, raise `WeightsError`."""
    junk = tmp_path / 'junk.bin'
    junk.write_bytes(b'not a weight file at all')

    for path in (junk, tmp_path / 'missing.safetensors'):
        with pytest.raises(weights.WeightsError):
            weights.inspect(path)

        with pytest.raises(weights.WeightsError):
            weights.load(path)


def test_load_gives_each_tensor_by_name_as_a_read_only_array(table: Path) -> None:
    """Names come in file order, values are exact, and no array can be written."""
    loaded = weights.load(table)

    assert loaded.format == 'safetensors'
    assert loaded.names == ['layer.weight', 'layer.bias', 'step', 'ids']
    assert len(loaded) == 4
    assert 'layer.bias' in loaded
    assert 'nothing' not in loaded

    matrix = loaded.tensor('layer.weight')

    assert matrix.dtype == np.float32
    assert matrix.tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert not matrix.flags.writeable

    with pytest.raises(ValueError, match='read-only'):
        matrix[0, 0] = 1.0

    assert loaded.tensor('layer.bias').tolist() == [0.5, -1.5]
    assert loaded.shape('layer.weight') == [2, 3]
    assert loaded.dtype('ids') == 'i32'


def test_a_scalar_is_one_element_and_a_narrow_integer_is_widened(table: Path) -> None:
    """A scalar comes back as a length-one array; `int32` comes back as `int64`, with the same values."""
    loaded = weights.load(table)

    assert loaded.shape('step') == []
    assert loaded.tensor('step').tolist() == [7]
    assert loaded.tensor('ids').dtype == np.int64
    assert loaded.tensor('ids').tolist() == [3, 1, 2]


def test_a_tensor_with_a_zero_sized_dimension_keeps_its_shape(tmp_path: Path) -> None:
    """A `[5, 0]` tensor comes back as an empty array of shape `(5, 0)`, the shape `shape` reports, as does `[0, 3]`."""
    path = write_safetensors(
        tmp_path / 'empty.safetensors',
        {'wide': np.zeros((5, 0), dtype=np.float32), 'tall': np.zeros((0, 3), dtype=np.int64)},
    )
    loaded = weights.load(path)

    for name in ('wide', 'tall'):
        assert loaded.tensor(name).shape == tuple(loaded.shape(name)), name


def test_half_precision_is_widened_to_float32_without_changing_a_value(tmp_path: Path) -> None:
    """Every `float16` value, including subnormals, infinities and signed zeros, is the same number as an `f32`."""
    every = np.arange(2**16, dtype=np.uint16).view(np.float16)
    path = write_safetensors(tmp_path / 'half.safetensors', {'h': every})

    widened = weights.load(path).tensor('h')

    # NumPy warns when it casts a NaN; the values compared are the same either way.
    with np.errstate(invalid='ignore'):
        expected = every.astype(np.float32)

    assert widened.dtype == np.float32
    assert np.array_equal(widened, expected, equal_nan=True)
    assert np.array_equal(np.signbit(widened), np.signbit(every))


def test_an_unknown_tensor_is_a_key_error(table: Path) -> None:
    """Asking for a tensor the file lacks raises `KeyError` naming it."""
    loaded = weights.load(table)

    for call in (loaded.tensor, loaded.shape, loaded.dtype):
        with pytest.raises(KeyError, match='no-such-tensor'):
            call('no-such-tensor')


def test_the_digest_names_the_tensors_whatever_their_order_in_the_file(table: Path, tmp_path: Path) -> None:
    """The same tensors in another order have one digest; changing one value changes it."""
    tensors = {
        'a': np.arange(4, dtype=np.float32),
        'b': np.ones((2, 2), dtype=np.float32),
    }
    forward = write_safetensors(tmp_path / 'forward.safetensors', tensors)
    reversed_ = write_safetensors(tmp_path / 'reversed.safetensors', dict(reversed(tensors.items())))
    changed = write_safetensors(tmp_path / 'changed.safetensors', {**tensors, 'a': np.arange(4, dtype=np.float32) + 1})

    digest = weights.load(forward).digest

    assert len(digest) == 64
    assert weights.load(reversed_).digest == digest
    assert weights.load(changed).digest != digest
    assert weights.load(table).digest != digest


def test_a_file_must_be_the_container_it_is_asked_to_be(table: Path) -> None:
    """Naming the right container loads; naming another raises, and an unknown name lists the choices."""
    assert weights.load(table, format='safetensors').format == 'safetensors'

    with pytest.raises(weights.WeightsError, match='safetensors file, not bpk'):
        weights.load(table, format='bpk')

    with pytest.raises(ValueError, match='choose one of bpk, safetensors, torch, onnx'):
        weights.load(table, format='npz')  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ('format', 'naming', 'state'),
    [
        ('bpk', 'torch', False),
        ('onnx', 'torch', False),
        ('torch', 'burn', False),
        ('torch', 'torch', True),
        ('onnx', 'burn', True),
    ],
)
def test_a_combination_a_container_cannot_hold_is_refused_before_anything_is_written(
    trained: Trained, tmp_path: Path, format: weights.Format, naming: weights.Naming, state: bool
) -> None:
    """The library's refusal names the container, comes before the run is looked up, and leaves no file behind."""
    target = tmp_path / 'out' / 'model'
    target.parent.mkdir()

    for run in (trained.run, 'no-such-run'):
        with pytest.raises(weights.WeightsError, match=f'^cannot export as {format}: '):
            weights.export(trained.store, run, target, format=format, naming=naming, state=state)

    assert list(target.parent.iterdir()) == []


EXPORTS: typing.Final[list[tuple[weights.Format, weights.Naming]]] = [
    ('bpk', 'burn'),
    ('safetensors', 'burn'),
    ('safetensors', 'torch'),
    ('torch', 'torch'),
    ('onnx', 'burn'),
]
"""Every container with each naming it can carry."""


@pytest.mark.parametrize(('format', 'naming'), EXPORTS)
def test_export_writes_each_container_and_inspect_reads_it_back(
    trained: Trained, tmp_path: Path, format: weights.Format, naming: weights.Naming
) -> None:
    """A run's weights are written whole in each container, with their card beside them and nothing staged."""
    extension = {row.name: row.extension for row in weights.formats()}[format]
    path = tmp_path / f'model.{extension}'
    before = trained.store.keys()

    with ticking() as ticks:
        written = weights.export(trained.store, trained.run, path, format=format, naming=naming)
        counted = ticks()

    contents = weights.inspect(written)

    assert written == path
    assert counted > 0, 'the interpreter was free while the run exported'
    assert contents.format == format
    assert sorted(entry.name for entry in tmp_path.iterdir()) == sorted([path.name, f'{path.name}.export.json'])
    assert trained.store.keys() == before, 'an export adds nothing to the store'

    if format in ('bpk', 'safetensors'):
        assert contents.metadata['the.run'] == trained.run
        assert contents.metadata['the.weights'] == 'selected'
        assert contents.tensors


def test_the_same_weights_have_the_same_digest_in_each_container_that_loads(trained: Trained, tmp_path: Path) -> None:
    """A burnpack and a safetensors file with Burn's names, written from one run, load to the same tensors."""
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()

    bpk = weights.load(weights.export(trained.store, trained.run, tmp_path / 'a' / 'model.bpk', format='bpk'))
    tensors = weights.load(weights.export(trained.store, trained.run, tmp_path / 'b' / 'model.safetensors'))

    assert sorted(bpk.names) == sorted(tensors.names)
    assert bpk.digest == tensors.digest


def test_the_optimiser_state_of_a_run_that_kept_none_is_refused_and_writes_nothing(
    trained: Trained, tmp_path: Path
) -> None:
    """A run that kept only its best weights has no last state, so asking for its optimiser state writes no file."""
    target = tmp_path / 'model.safetensors'

    with pytest.raises(weights.WeightsError, match='kept no last state'):
        weights.export(trained.store, trained.run, target, state=True)

    assert list(tmp_path.iterdir()) == []


def test_export_of_a_run_that_has_not_finished_names_its_key(trained: Trained, tmp_path: Path) -> None:
    """A key the store holds no finished run for raises `WeightsError` naming that key, and writes nothing."""
    key = '0' * 64

    with pytest.raises(weights.WeightsError, match=f'{key} has not finished'):
        weights.export(trained.store, key, tmp_path / 'model.safetensors')

    assert list(tmp_path.iterdir()) == []


def test_export_of_a_run_the_store_lacks_is_a_weights_error(
    shared_demo: thought_embeddings.DemoWorkspace, tmp_path: Path
) -> None:
    """An unknown run raises `WeightsError`, and a refused format or naming raises `ValueError` with the choices."""
    store = thought_embeddings.Store(shared_demo.store)
    target = tmp_path / 'model.safetensors'

    with pytest.raises(weights.WeightsError):
        weights.export(store, 'no-such-run', target)

    with pytest.raises(ValueError, match='choose one of bpk, safetensors, torch, onnx'):
        weights.export(store, 'any-run', target, format='npz')  # type: ignore[arg-type]

    with pytest.raises(ValueError, match='choose one of burn, torch'):
        weights.export(store, 'any-run', target, naming='keras')  # type: ignore[arg-type]

    assert not target.exists()


@pytest.mark.skipif(importlib.util.find_spec('torch') is not None, reason='torch is installed here')
def test_to_torch_asks_for_torch_only_when_called(table: Path) -> None:
    """Without PyTorch, `to_torch` raises `ModuleNotFoundError`; importing the package never asked for it."""
    with pytest.raises(ModuleNotFoundError, match='torch'):
        weights.to_torch(table)


def test_importing_the_weights_layer_imports_neither_numpy_nor_torch() -> None:
    """The weights package is light to import: arrays are made when a tensor is read."""
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    probe = 'import sys, the.weights, the.compute, the.nn\nprint("numpy" in sys.modules, "torch" in sys.modules)\n'
    result = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=True)

    assert result.stdout.split() == ['False', 'False']


def test_the_error_and_the_class_are_named_by_their_public_path() -> None:
    """`WeightsError` and `Weights` report the module users import them from."""
    assert weights.WeightsError.__module__ == weights.Weights.__module__ == 'thought_embeddings.weights'
    assert str(weights.WeightsError('unknown format')) == 'unknown format'
