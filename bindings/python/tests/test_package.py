"""Tests that the package, its subpackages and the native extension agree on what they export."""

import pickle
import subprocess
import sys
import tomllib
import typing
from pathlib import Path

import pytest

import thought_embeddings
import thought_embeddings.data.zuco
import thought_embeddings.ingest
import thought_embeddings.store
from thought_embeddings import _native as extension  # the one place that names the extension module

# Native names the Python layer wraps or reads internally rather than re-exporting.
WRAPPED = {
    # The buffer every view array is a NumPy view of: never used directly.
    'view': {'_Buffer'},
    'ingest': {'source_index', 'require_verified'},
    # Trains one demo run for the package's own tests; not part of the API.
    'nn': {'_train_demo'},
    # The kit a notebook's score bars are drawn with: read by the renderings and the tests.
    'dash': {'_kit'},
    'ir': {
        'DATASET_JSON',
        'EVENTS_PATH',
        'EVENT_TEXTS_PATH',
        'EXTENTS_PATH',
        'FEATURES_PATH',
        'RECORDING_JSON',
        'TEXT_BYTES_PATH',
        'TEXT_UNITS_PATH',
        'UNIT_COLUMNS',
        'dataset_index',
        'open_dataset',
        'open_recording',
        'unmet',
    },
}


def test_every_name_in_every_all_exists() -> None:
    """Each package's `__all__` names only things the package actually has."""
    for package in (
        thought_embeddings,
        thought_embeddings.store,
        thought_embeddings.ingest,
        thought_embeddings.ir,
        thought_embeddings.data,
        thought_embeddings.compute,
        thought_embeddings.models,
        thought_embeddings.text,
        thought_embeddings.nn,
        thought_embeddings.weights,
        thought_embeddings.train,
        thought_embeddings.runs,
        thought_embeddings.dash,
    ):
        missing = [name for name in package.__all__ if not hasattr(package, name)]

        assert not missing, (package.__name__, missing)


@pytest.mark.parametrize(
    'name',
    ['ingest.build', 'ingest.schema', 'ingest.source', 'ir.dataset', 'ir.layout', 'ir.recording', 'ir.stream'],
)
def test_every_module_a_shell_star_imports_says_what_it_exports(name: str) -> None:
    """Each module declares `__all__`, so `from the.<module> import *` gives its API and not what it imported."""
    module = sys.modules[f'thought_embeddings.{name}']

    assert sorted(module.__all__) == sorted(set(module.__all__)), 'no name twice'
    assert all(hasattr(module, exported) for exported in module.__all__)
    assert not {'cast', 'dataclass', 'field', 'Mapping', 'PathLike', 'Path'} & set(module.__all__)


def test_the_top_level_re_exports_the_root_extension_and_the_store() -> None:
    """`from thought_embeddings import ...` reaches every root export of the extension and every store export."""
    # `zuco` is read through `thought_embeddings.data.zuco`, not re-exported at the top; `_dotenv_values` is applied at
    # import, not exported; `CHOICES` and `AWAITABLES` are the extension's own tables (of its type aliases, and of the
    # calls `the.aio` is rendered from), read only by the tests and the renderer. The root `start_` forms are what
    # `the.aio` awaits, so the package keeps them to itself; the `Task` they return is public, as the methods of
    # `View` and `Frame` return it too.
    started = {f'start_{call}' for area, _, sync, call, _ in extension.AWAITABLES if area == '' and '.' not in sync}
    internal = {'zuco', '_dotenv_values', 'CHOICES', 'AWAITABLES'} | started

    assert set(extension.__all__) - internal <= set(thought_embeddings.__all__)
    assert not {name for name in internal if not name.startswith('_')} & set(dir(thought_embeddings)), (
        'bound at the top'
    )
    assert set(thought_embeddings.store.__all__) <= set(thought_embeddings.__all__)
    assert thought_embeddings.Store is thought_embeddings.store.Store is extension.store.Store
    assert thought_embeddings.StoreError is thought_embeddings.store.StoreError


@pytest.mark.parametrize(
    'name', ['store', 'ingest', 'ir', 'view', 'compute', 'models', 'text', 'nn', 'weights', 'train', 'runs', 'dash']
)
def test_each_subpackage_re_exports_its_native_module(name: str) -> None:
    """A subpackage exposes every export of its native submodule, apart from the few it wraps."""
    native = set(getattr(extension, name).__all__)
    public = set(getattr(thought_embeddings, name).__all__)

    # A `start_` form returns a `Task` for the awaitable form of its call to wait on: a subpackage keeps the form itself
    # private. Only the forms the awaitables list names for this area are left out, so a stray `start_` name fails.
    started = {f'start_{call}' for area, _, sync, call, _ in extension.AWAITABLES if area == name and '.' not in sync}

    assert native - public - started == WRAPPED.get(name, set())


def test_classes_name_their_public_module() -> None:
    """Native classes report the subpackage users import them from, so reprs and tracebacks name a real path."""
    assert thought_embeddings.Store.__module__ == 'thought_embeddings.store'
    assert thought_embeddings.Artifact.__module__ == 'thought_embeddings.store'
    assert thought_embeddings.StoreStatus.__module__ == 'thought_embeddings.store'
    assert thought_embeddings.ingest.IngestError.__module__ == 'thought_embeddings.ingest'
    assert thought_embeddings.ir.IrError.__module__ == 'thought_embeddings.ir'
    assert thought_embeddings.ir.Dataset.__module__ == 'thought_embeddings.ir.dataset'
    assert thought_embeddings.ir.Recording.__module__ == 'thought_embeddings.ir.recording'
    assert thought_embeddings.ir.Stream.__module__ == 'thought_embeddings.ir.stream'
    assert thought_embeddings.ir.recording.Stream is thought_embeddings.ir.Stream, 'importable from where it was'
    assert thought_embeddings.data.zuco.L2File.__module__ == 'thought_embeddings.data.zuco.file'
    assert thought_embeddings.ingest.SourceIndex.__module__ == 'thought_embeddings.ingest.source'

    for name in ('View', 'Epochs', 'Nan', 'Masks', 'Splits', 'Frame', 'Fitted', 'Batch', 'BandPower', 'ViewError'):
        assert getattr(thought_embeddings.view, name).__module__ == 'thought_embeddings.view', name

    for module, name in (
        ('compute', 'ComputeError'),
        ('models', 'ModelError'),
        ('text', 'TextError'),
        ('text', 'TextTargets'),
        ('nn', 'NnError'),
        ('nn', 'Embedded'),
        ('weights', 'WeightsError'),
        ('weights', 'Weights'),
        ('train', 'TrainError'),
        ('train', 'Recipe'),
        ('train', 'Catalog'),
        ('train', 'Plan'),
        ('train', 'PlannedRun'),
        ('train', 'RunSpec'),
        ('runs', 'RunsError'),
        ('runs', 'Run'),
        ('runs', 'Event'),
        ('runs', 'Events'),
        ('runs', 'Series'),
        ('runs', 'Summary'),
        ('dash', 'DashError'),
        ('dash', 'Dashboard'),
    ):
        owner = getattr(thought_embeddings, module)

        assert getattr(owner, name).__module__ == f'thought_embeddings.{module}', (module, name)


def test_native_errors_pickle_by_their_public_path() -> None:
    """Pickle finds `StoreError`, `IngestError` and `ViewError` where users import them from."""
    assert issubclass(thought_embeddings.StoreError, Exception)
    assert issubclass(thought_embeddings.ingest.IngestError, Exception)
    assert pickle.loads(pickle.dumps(thought_embeddings.StoreError)) is thought_embeddings.StoreError
    assert pickle.loads(pickle.dumps(thought_embeddings.ingest.IngestError)) is thought_embeddings.ingest.IngestError
    assert pickle.loads(pickle.dumps(thought_embeddings.view.ViewError)) is thought_embeddings.view.ViewError

    for module, name in (
        ('compute', 'ComputeError'),
        ('models', 'ModelError'),
        ('text', 'TextError'),
        ('nn', 'NnError'),
        ('weights', 'WeightsError'),
        ('train', 'TrainError'),
        ('runs', 'RunsError'),
        ('dash', 'DashError'),
    ):
        error = getattr(getattr(thought_embeddings, module), name)

        assert issubclass(error, Exception)
        assert pickle.loads(pickle.dumps(error)) is error


def test_layout_constants_describe_the_l2_columns() -> None:
    """The column names and kinds the readers index by come from the Rust layout, in code order."""
    zuco = thought_embeddings.data.zuco

    assert zuco.DATASETS == ('zuco1', 'zuco2')
    assert zuco.EEG_CHANNELS == 105
    assert zuco.ET_CHANNELS == 4
    assert zuco.SEGMENT_KINDS == ('absent', 'slice', 'prefix_slice', 'own', 'other')
    assert zuco.ET_KINDS == ('absent', 'samples', 'other')
    assert zuco.SENTENCE_COLUMNS == ('eeg_start', 'rows', 'has_raw')
    assert len(zuco.SEGMENT_COLUMNS) == 16
    assert zuco.SEGMENT_COLUMNS[-1] == 'prefix_start'
    assert (thought_embeddings.data.zuco1.DATASET, thought_embeddings.data.zuco2.DATASET) == zuco.DATASETS


def test_importing_the_package_does_not_import_numpy() -> None:
    """Store-only users never pay for NumPy: the first array reader imports it, not `import thought_embeddings`."""
    probe = (
        'import sys, thought_embeddings, thought_embeddings.ingest, thought_embeddings.data\n'
        'print("numpy" in sys.modules)\n'
    )

    result = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=True)

    assert result.stdout.strip() == 'False'


def test_the_rebuild_keys_cover_every_crate_the_extension_links() -> None:
    """The extension is rebuilt by uv when any crate the `the` facade depends on changes, and not for the-cli."""
    package = Path(__file__).resolve().parents[1]
    crates = package.parents[1] / 'crates'

    keys = {
        entry['file'] for entry in tomllib.loads((package / 'pyproject.toml').read_text())['tool']['uv']['cache-keys']
    }

    facade = tomllib.loads((crates / 'the' / 'Cargo.toml').read_text())['dependencies']
    linked = ['the', *(name for name in facade if name.startswith('the-'))]

    for crate in linked:
        for source in ('Cargo.toml', 'build.rs', 'src/**/*.rs'):
            assert f'../../crates/{crate}/{source}' in keys, (crate, source)

    assert not any('the-cli' in key or '/crates/*/' in key for key in keys)


def test_every_closed_set_is_a_type_alias_of_its_names_where_the_stubs_declare_it() -> None:
    """`CHOICES` lists each closed set once, and its native module holds it as a type alias of exactly its names."""
    declared: set[tuple[str, str]] = set()

    for module, alias, names in extension.CHOICES:
        holder: object = thought_embeddings

        for part in module.split('.'):
            holder = getattr(holder, part)

        value = getattr(holder, alias)

        assert isinstance(value, typing.TypeAliasType), (module, alias)
        assert value.__name__ == alias
        assert typing.get_args(value.__value__) == tuple(names), (module, alias)
        assert (module, alias) not in declared

        declared.add((module, alias))

    assert ('_native.view', 'Policy') in declared
    assert typing.get_args(thought_embeddings.store.Key.__value__) == ()
    assert thought_embeddings.store.Key.__value__ is str


def keys(record: type) -> frozenset[str]:
    """Every key a `TypedDict` declares, required or not.

    Args:
        record (type): The `TypedDict`.

    Returns:
        frozenset[str]: Its keys.
    """
    return frozenset(getattr(record, '__required_keys__') | getattr(record, '__optional_keys__'))


def test_the_root_records_have_exactly_their_typed_keys(tmp_path: Path) -> None:
    """The demo workspace's record and an obtain of nothing carry exactly the keys their `TypedDict`s declare."""
    demo = extension.demo_workspace(tmp_path / 'demo')
    obtained = extension.obtain(thought_embeddings.Store(tmp_path / 'store'), datasets=[], models=[])

    assert set(demo) == keys(thought_embeddings.DemoWorkspaceRecord)
    assert set(obtained) == keys(thought_embeddings.ObtainRecord)
    assert obtained == {'datasets': [], 'models': []}


def literal_names(hint: object) -> set[str]:
    """Every string a type admits as a literal, through aliases and unions.

    Args:
        hint (object): A type, a `type` alias, a union or a `Literal`.

    Returns:
        set[str]: The literal strings it admits; empty for a type with none.
    """
    value = getattr(hint, '__value__', hint)

    if typing.get_origin(value) is typing.Literal:
        return {name for name in typing.get_args(value) if isinstance(name, str)}

    return {name for part in typing.get_args(value) for name in literal_names(part)}


def test_every_typed_default_in_the_stubs_is_a_value_its_type_admits() -> None:
    """A default the stub generator writes for a typed argument (`device: DeviceName = 'auto'`) is one of its names."""
    import ast  # noqa: PLC0415 -- only this test parses stubs
    import importlib  # noqa: PLC0415

    stubs = Path(extension.__file__).parent / '_native'
    checked = 0

    for stub in sorted(stubs.glob('*.pyi')):
        native = extension if stub.stem == '__init__' else getattr(extension, stub.stem)
        tree = ast.parse(stub.read_text())
        imported = {
            alias.asname or alias.name: (node.module, alias.name)
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('thought_embeddings.')
            for alias in node.names
        }

        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue

            arguments = node.args
            positional = arguments.posonlyargs + arguments.args
            pairs = list(zip(positional[len(positional) - len(arguments.defaults) :], arguments.defaults, strict=True))
            pairs += [(a, d) for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True) if d is not None]

            for argument, default in pairs:
                annotation = argument.annotation

                if not (isinstance(annotation, ast.Name) and isinstance(default, ast.Constant)):
                    continue

                if not isinstance(default.value, str):
                    continue

                if annotation.id in imported:
                    module, name = imported[annotation.id]
                    hint = getattr(importlib.import_module(module), name)
                else:
                    hint = getattr(native, annotation.id, None)

                names = literal_names(hint)

                if names:
                    assert default.value in names, f'{stub.name}: {node.name}({argument.arg}={default.value!r})'
                    checked += 1

    assert checked > 20
