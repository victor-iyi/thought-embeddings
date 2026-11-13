"""Tests that every `>>>` example in the package's Python modules runs and prints what it says.

Each module's examples run against a fresh store holding the committed two-file corpus, which is also the default
store (`$THE_STORE`), so `thought_embeddings.Store()` in an example never opens the owner's real store. Examples that
need the full ZuCo 1.0 extract or the network are marked `+SKIP`; every other one must pass.
"""

import doctest
import importlib
import pkgutil
from pathlib import Path
from types import ModuleType

import pytest
from conftest import CORPUS, PARITY

import thought_embeddings
from thought_embeddings.data import zuco1


def python_modules() -> list[str]:
    """Lists every pure-Python module of the package; the native module's examples are tested with it.

    Returns:
        list[str]: Dotted module names, sorted.
    """
    names = ['thought_embeddings']

    for info in pkgutil.walk_packages(thought_embeddings.__path__, 'thought_embeddings.'):
        if not info.name.startswith('thought_embeddings._native'):
            names.append(info.name)

    return sorted(names)


def namespace(module: str, store: thought_embeddings.Store) -> dict[str, object]:
    """The names a module's examples use beyond the module's own: the store, the fixture paths, and built objects.

    Args:
        module (str): The dotted module name.
        store (thought_embeddings.Store): A store holding the built fixture corpus.

    Returns:
        dict[str, object]: Extra globals for the module's examples.
    """
    names: dict[str, object] = {
        'thought_embeddings': thought_embeddings,
        'store': store,
        'corpus_dir': CORPUS,
        'references': PARITY,
    }

    if module.startswith('thought_embeddings.ir'):
        dataset = thought_embeddings.ir.dataset(store, 'zuco1')

        assert dataset is not None

        names |= {'dataset': dataset, 'recording': dataset.recording(0)}

    if module.startswith('thought_embeddings.ingest'):
        names['index'] = thought_embeddings.ingest.source(store, 'zuco1')

    if module.startswith('thought_embeddings.data'):
        corpus = zuco1.corpus(store)

        assert corpus is not None

        names |= {'corpus': corpus, 'file': corpus.file('ZAB', 'SR')}

    return names


def python_examples(module: ModuleType) -> list[doctest.DocTest]:
    """The module's doctests on objects defined in Python, leaving out re-exported native classes and functions.

    Args:
        module (ModuleType): The module.

    Returns:
        list[doctest.DocTest]: Its non-empty doctests; a native object's has no line number in the module's source.
    """
    tests = doctest.DocTestFinder(exclude_empty=True).find(module)

    return [test for test in tests if test.lineno is not None]


@pytest.mark.parametrize('name', python_modules())
def test_every_example_in_the_module_runs_as_written(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every example of the module prints exactly what its docstring shows, on the fixture corpus."""
    monkeypatch.setenv('THE_STORE', str(tmp_path / 'store'))
    monkeypatch.delenv('THE_STORE_REMOTE', raising=False)
    store = thought_embeddings.Store()
    thought_embeddings.ingest.build(store, 'zuco1', CORPUS, jobs=1)
    module = importlib.import_module(name)
    extra = namespace(name, store)

    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)

    for test in python_examples(module):
        test.globs.update(extra)
        runner.run(test)

    results = runner.summarize(verbose=False)

    assert results.failed == 0, f'{results.failed} of {results.attempted} examples in {name} failed (output above)'


def test_the_examples_cover_every_module_that_has_public_api() -> None:
    """Each module that defines public functions or classes shows at least one runnable example."""
    for name in python_modules():
        module = importlib.import_module(name)
        tests = python_examples(module)
        runnable = [example for test in tests for example in test.examples if not example.options.get(doctest.SKIP)]

        assert runnable, f'{name} has no example that runs'
