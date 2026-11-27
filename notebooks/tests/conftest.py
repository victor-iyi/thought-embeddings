"""Shared test setup: import paths, the `slow` and `needs_the` markers, a temporary workspace and a notebook factory."""

import importlib.util
import os
import pathlib
import shutil
import sys
import tempfile
from collections.abc import Callable, Sequence
from typing import Final

# Before anything can import `the`: no `.env`, no remote tier, and a throwaway default store, so a test that forgets to
# name a store, or a child process that inherits this environment, never reaches the real store or the Drive tier.
STORE: Final = pathlib.Path(tempfile.mkdtemp(prefix='the-notebooks-tests-'))
os.environ['THE_NO_DOTENV'] = '1'
os.environ['THE_STORE_REMOTE'] = ''
os.environ['THE_STORE'] = str(STORE / 'store')
# A machine that runs the suite inside a Colab image carries Colab's markers; a test that wants Colab sets them itself.
for _marker in ('COLAB_RELEASE_TAG', 'COLAB_NOTEBOOK_ID'):
    os.environ.pop(_marker, None)

import nbformat  # noqa: E402 - the environment above must be set before any import that might read it
import pytest  # noqa: E402 - as above

NOTEBOOKS: Final = pathlib.Path(__file__).resolve().parents[1]
REPO: Final = NOTEBOOKS.parent

for _folder in (NOTEBOOKS / 'support', NOTEBOOKS / 'tools'):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

HEADER: Final = """# A good notebook

| | |
| --- | --- |
| Question | What does this answer? |
| Group | walkthroughs |
| Dataset | demo |
| Engine | python |
| Needs | nothing |
| Writes | nothing |
| Time | UNKNOWN |
"""
"""A header cell that passes the shape check."""

SETUP: Final = "the_colab.setup(workspace='demo')"
"""A setup cell."""

type CellSpec = tuple[str, str]
"""A cell as (type, source)."""

type NotebookFactory = Callable[..., pathlib.Path]
"""`make_notebook(path, *, extra=())`: write a Python notebook that passes the shape check."""


def pytest_configure(config: pytest.Config) -> None:
    """Register the markers."""
    config.addinivalue_line('markers', 'slow: needs cargo and takes seconds to minutes')
    config.addinivalue_line('markers', 'needs_the: needs the `the` package importable (skipped otherwise)')


def pytest_unconfigure(config: pytest.Config) -> None:
    """Remove the throwaway default store."""
    del config
    shutil.rmtree(STORE, ignore_errors=True)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip `needs_the` tests without the package and `slow` tests without cargo."""
    del config
    no_the = pytest.mark.skip(reason='the package `the` is not importable here')
    no_cargo = pytest.mark.skip(reason='cargo is not on the path')
    has_the = importlib.util.find_spec('the') is not None
    for item in items:
        if 'needs_the' in item.keywords and not has_the:
            item.add_marker(no_the)

        if 'slow' in item.keywords and shutil.which('cargo') is None:
            item.add_marker(no_cargo)


@pytest.fixture
def workspace(tmp_path: pathlib.Path) -> pathlib.Path:
    """A temporary workspace: the catalogue marker, an empty support package and the repository's rustfmt settings."""
    root = tmp_path / 'ws'
    (root / 'experiments').mkdir(parents=True)
    (root / 'experiments' / 'catalog.toml').write_text('experiments = []\n', encoding='utf-8')
    (root / 'notebooks' / 'support' / 'the_colab').mkdir(parents=True)
    (root / 'notebooks' / 'support' / 'the_colab' / '__init__.py').write_text('"""A stand-in host package."""\n')
    shutil.copyfile(REPO / 'rustfmt.toml', root / 'rustfmt.toml')

    return root


@pytest.fixture
def make_notebook() -> NotebookFactory:
    """A factory for Python notebooks that pass the shape check, so a test breaks exactly one thing."""
    from nbtools.cells import stamp_file  # noqa: PLC0415 - the tools folder joins the path at the top of this file

    def make(path: pathlib.Path, *, extra: Sequence[CellSpec] = ()) -> pathlib.Path:
        notebook = nbformat.v4.new_notebook()
        notebook.cells = [nbformat.v4.new_markdown_cell(HEADER), nbformat.v4.new_code_cell(SETUP)]
        for kind, source in extra:
            maker = nbformat.v4.new_markdown_cell if kind == 'markdown' else nbformat.v4.new_code_cell
            notebook.cells.append(maker(source))

        notebook.cells.append(nbformat.v4.new_markdown_cell('Done.'))
        path.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, path)
        stamp_file(path)

        return path

    return make
