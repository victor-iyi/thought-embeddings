"""Tests for `the`, the short name of `thought_embeddings`: one package under two names, never two copies."""

import ast
import doctest
import importlib
import importlib.util
import pkgutil
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

import the
import thought_embeddings

ALIAS: Final[Path] = Path(__file__).resolve().parents[1] / 'python' / 'the'
"""The `the` sources: the import shim and its typing shells."""


def submodules() -> list[str]:
    """Every submodule of `thought_embeddings` on disk, dotted and relative to it, private ones included.

    Returns:
        list[str]: Names such as `'_native'`, `'ingest'` and `'ingest.schema'`, in discovery order.
    """
    return [
        info.name.removeprefix('thought_embeddings.')
        for info in pkgutil.walk_packages(thought_embeddings.__path__, 'thought_embeddings.')
    ]


def shell_text(module: str, has_all: bool) -> str:
    """The exact text of the typing shell for one `thought_embeddings` module.

    Args:
        module (str): The real module's dotted name.
        has_all (bool): Whether the module defines `__all__`, which the shell then re-exports too.

    Returns:
        str: The file's contents.
    """
    alias = 'the' + module.removeprefix('thought_embeddings')

    lines = [
        f'"""`{alias}`: the same module as `{module}` (a typing shell).',
        '',
        'At run time `import the` aliases this name to the real module, so this file never executes.',
        '"""',
        '',
        f'from {module} import *',
    ]

    if has_all:
        lines.append(f'from {module} import __all__ as __all__')

    return '\n'.join(lines) + '\n'


def test_import_the_is_the_package_itself() -> None:
    """`import the` yields the `thought_embeddings` module object, so every name is shared."""
    assert the is thought_embeddings
    assert the.Store is thought_embeddings.Store
    assert the.ingest.build is thought_embeddings.ingest.build
    assert the.data.zuco.L2File is thought_embeddings.data.zuco.L2File
    assert the.data.zuco1.parse is thought_embeddings.data.zuco1.parse


def test_importing_thought_embeddings_loads_every_submodule() -> None:
    """The shim aliases only what is loaded, so a lazily imported submodule would be run twice under `the`."""
    script = (
        'import pkgutil, sys, thought_embeddings\n'
        "names = [m.name for m in pkgutil.walk_packages(thought_embeddings.__path__, 'thought_embeddings.')]\n"
        'print(sorted(set(names) - set(sys.modules)))\n'
    )

    done = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=False)

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == '[]', f'not loaded by `import thought_embeddings`: {done.stdout.strip()}'


@pytest.mark.parametrize('name', submodules())
def test_every_the_module_is_the_thought_embeddings_module(name: str) -> None:
    """`the.<name>` imports as the very module `thought_embeddings.<name>`, keeping its own name and spec."""
    alias = importlib.import_module(f'the.{name}')
    real = importlib.import_module(f'thought_embeddings.{name}')

    assert alias is real
    assert sys.modules[f'the.{name}'] is real
    assert real.__name__ == f'thought_embeddings.{name}'
    assert real.__spec__ is not None
    assert real.__spec__.name == f'thought_embeddings.{name}'
    assert importlib.util.find_spec(f'the.{name}') is real.__spec__


def test_from_imports_through_the_give_the_same_objects() -> None:
    """`from the.<module> import <name>` hands back the object `thought_embeddings` defines."""
    from the.data.zuco import Corpus  # noqa: PLC0415
    from the.ingest import IngestError, SourceIndex  # noqa: PLC0415
    from the.ingest.schema import probe  # noqa: PLC0415

    assert Corpus is thought_embeddings.data.zuco.Corpus
    assert SourceIndex is thought_embeddings.ingest.SourceIndex
    assert IngestError is thought_embeddings.ingest.IngestError
    assert probe is thought_embeddings.ingest.schema.probe


def test_an_error_raised_under_one_name_is_caught_under_the_other(tmp_path: Path) -> None:
    """Errors are one class, so `except the.StoreError` catches what `thought_embeddings` raises."""
    store = thought_embeddings.Store(tmp_path / 'store')

    with pytest.raises(the.StoreError):
        store.pin('name', '00' * 32)


def test_a_fresh_interpreter_can_import_a_the_submodule_first() -> None:
    """With nothing imported yet, `import the.ingest.schema` loads each module once, under its real name."""
    script = (
        'import sys, the.ingest.schema as s, thought_embeddings.ingest.schema as r\n'
        'assert s is r, (s, r)\n'
        "assert r.__spec__.name == 'thought_embeddings.ingest.schema'\n"
        'copies = [n for n, m in sys.modules.items() if m is r]\n'
        "assert sorted(copies) == ['the.ingest.schema', 'thought_embeddings.ingest.schema'], copies\n"
        "print('ok')\n"
    )

    done = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=False)

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == 'ok'


def test_an_unknown_the_module_is_missing_like_any_other() -> None:
    """A name `thought_embeddings` lacks has no spec and raises `ModuleNotFoundError`, leaving nothing behind."""
    assert importlib.util.find_spec('the.nothing_here') is None

    with pytest.raises(ModuleNotFoundError, match='nothing_here'):
        importlib.import_module('the.nothing_here')

    assert 'the.nothing_here' not in sys.modules


@pytest.mark.parametrize('name', [name for name in submodules() if not name.startswith('_')])
def test_every_public_module_has_its_typing_shell(name: str) -> None:
    """Each public module has a `the` shell mirroring its place in the tree, re-exporting it whole."""
    module = importlib.import_module(f'thought_embeddings.{name}')
    relative = Path(*name.split('.'))
    path = ALIAS / relative / '__init__.py' if hasattr(module, '__path__') else (ALIAS / relative).with_suffix('.py')

    assert path.is_file(), f'no typing shell for thought_embeddings.{name} at {path}'
    assert path.read_text() == shell_text(module.__name__, hasattr(module, '__all__')), path


def test_no_typing_shell_outlives_its_module() -> None:
    """Every shell file under `the` names a module that still exists, so a removed module leaves no stale shell."""
    expected = {'__init__.py', '__init__.pyi', 'py.typed'}

    for name in submodules():
        if name.startswith('_'):
            continue

        module = importlib.import_module(f'thought_embeddings.{name}')
        relative = Path(*name.split('.'))
        expected.add(str(relative / '__init__.py') if hasattr(module, '__path__') else str(relative.with_suffix('.py')))

    present = {
        str(path.relative_to(ALIAS)) for path in ALIAS.rglob('*') if path.is_file() and '__pycache__' not in path.parts
    }

    assert present == expected


def test_the_package_stub_reexports_everything_and_the_native_module() -> None:
    """`the/__init__.pyi` re-exports `thought_embeddings` whole, plus `_native` for `the._native`."""
    imports = {
        (node.module, alias.name, alias.asname)
        for node in ast.parse((ALIAS / '__init__.pyi').read_text()).body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    assert imports == {
        ('thought_embeddings', '*', None),
        ('thought_embeddings', '__all__', '__all__'),
        ('thought_embeddings', '_native', '_native'),
    }


def test_the_shims_own_examples_run() -> None:
    """The `>>>` examples in `the`'s docstring hold (the docstring test walks only `thought_embeddings`)."""
    docstring = ast.get_docstring(ast.parse((ALIAS / '__init__.py').read_text()))

    assert docstring is not None

    test = doctest.DocTestParser().get_doctest(docstring, {}, 'the', str(ALIAS / '__init__.py'), 0)

    result = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS).run(test)

    assert result.attempted > 0
    assert result.failed == 0


@pytest.mark.parametrize('name', ['compute', 'models', 'text', 'nn', 'weights', 'train', 'runs', 'dash', 'aio'])
def test_each_model_module_is_one_module_under_both_names_with_a_typing_shell(name: str) -> None:
    """`the.<name>` is `thought_embeddings.<name>`, loaded once, and its shell holds exactly the text a shell has."""
    real = importlib.import_module(f'thought_embeddings.{name}')
    alias = importlib.import_module(f'the.{name}')

    assert alias is real
    assert getattr(the, name) is real
    assert real.__name__ == f'thought_embeddings.{name}'
    assert (ALIAS / name / '__init__.py').read_text() == shell_text(real.__name__, hasattr(real, '__all__'))


def test_the_training_classes_are_one_class_under_both_names() -> None:
    """A run, a recipe and their errors are one class each, so `except the.train.TrainError` catches what is raised."""
    from the.runs import Run, RunsError  # noqa: PLC0415
    from the.train import Recipe, TrainError  # noqa: PLC0415

    assert Run is thought_embeddings.runs.Run is thought_embeddings._native.runs.Run
    assert RunsError is thought_embeddings.runs.RunsError
    assert Recipe is thought_embeddings.train.Recipe
    assert TrainError is thought_embeddings.train.TrainError
    assert the.dash.serve is thought_embeddings.dash.serve


def test_the_demo_workspace_is_the_same_function_under_both_names() -> None:
    """`the.demo_workspace` and `thought_embeddings.demo_workspace` are one function, and its result one class."""
    assert the.demo_workspace is thought_embeddings.demo_workspace
    assert the.DemoWorkspace is thought_embeddings.DemoWorkspace
