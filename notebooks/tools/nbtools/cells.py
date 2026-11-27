"""Notebook files: reading them and the stable normal form that `stamp` writes and `check` expects."""

import hashlib
import pathlib
from collections.abc import Iterable
from functools import cache
from typing import Final

import nbformat
from IPython.core.inputtransformer2 import leading_empty_lines, leading_indent

# nbformat's nodes are dict-like and untyped upstream; one named alias keeps every signature below honest.
type Node = nbformat.NotebookNode
"""A notebook, or one of its cells."""

TOOLS_DIR: Final = pathlib.Path(__file__).resolve().parent.parent
"""The `notebooks/tools` folder, which holds the bootstrap cell's source."""

BOOTSTRAP_SOURCE: Final = TOOLS_DIR / 'bootstrap_cell.py'
"""The single source of the bootstrap cell."""

BOOTSTRAP_MARKER: Final = '# the:bootstrap'
"""The first line of the bootstrap cell, which the host keeps for itself when routing."""

SETUP_CALL: Final = 'the_colab.setup('
"""What the setup cell contains."""

# Such a notebook has no host: no bootstrap cell, no setup cell and no Python, so it has no stamped form either.
NATIVE_KERNEL: Final = 'the-rust'
"""The kernelspec name of a notebook the Rust kernel runs, whose every code cell is Rust."""

HEADER_ROWS: Final = ('Question', 'Group', 'Dataset', 'Engine', 'Needs', 'Writes', 'Time')
"""The rows of the table in a notebook's header cell."""

# Run state and per-editor noise that has no place in a committed notebook; Colab's form keys stay.
DROPPED_CELL_METADATA: Final = frozenset({'execution', 'ExecuteTime', 'collapsed', 'scrolled', 'papermill'})
"""Cell metadata keys that `stamp` removes."""

DROPPED_NOTEBOOK_METADATA: Final = frozenset({'widgets', 'jupytext'})
"""Notebook metadata keys that `stamp` removes."""

SKIPPED_FOLDERS: Final = frozenset({'.ipynb_checkpoints', '.venv', '.git', 'target', 'node_modules', 'res'})
"""Folders that notebook discovery never enters."""


@cache
def bootstrap_source() -> str:
    """Return the text of the bootstrap cell: its source file without the closing newline."""
    return BOOTSTRAP_SOURCE.read_text(encoding='utf-8').rstrip('\n')


def is_bootstrap(cell: Node) -> bool:
    """Whether `cell` is a bootstrap cell, by its first line."""
    return cell.cell_type == 'code' and cell.source.startswith(BOOTSTRAP_MARKER)


class NativeNotebook(Exception):  # noqa: N818 - a status to report, not a failure to raise upward
    """A notebook of the Rust kernel was given to a step that writes the Python-hosted form."""


def is_native(notebook: Node) -> bool:
    """Whether the Rust kernel runs `notebook`, by its kernelspec name."""
    return notebook.get('metadata', {}).get('kernelspec', {}).get('name') == NATIVE_KERNEL


def read_notebook(path: pathlib.Path) -> Node:
    """Read a notebook exactly as stored, with no version conversion."""
    return nbformat.reads(path.read_text(encoding='utf-8'), as_version=nbformat.NO_CONVERT)


def render(notebook: Node) -> str:
    """Return the file text of `notebook`: stable key order, one space of indent, a closing newline."""
    return nbformat.writes(notebook, version=nbformat.NO_CONVERT) + '\n'


def cell_id(index: int, cell: Node) -> str:
    """A cell id from its position, type and content, so stamping the same notebook twice changes nothing."""
    digest = hashlib.sha256(f'{index}\0{cell.cell_type}\0{cell.source}'.encode()).hexdigest()

    return digest[:12]


def normalise(notebook: Node) -> Node:
    """Bring `notebook` to the committed form, in place: bootstrap as cell 2, no outputs, kernelspec, stable ids.

    Raises:
        NativeNotebook: The Rust kernel runs the notebook; it is left untouched.
    """
    if is_native(notebook):
        raise NativeNotebook

    notebook.nbformat, notebook.nbformat_minor = 4, 5
    metadata = notebook.metadata
    metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    metadata['language_info'] = {'name': 'python'}
    for key in DROPPED_NOTEBOOK_METADATA:
        metadata.pop(key, None)

    previous = next((cell for cell in notebook.cells if is_bootstrap(cell)), None)
    bootstrap = nbformat.v4.new_code_cell(source=bootstrap_source())
    if previous is not None:
        bootstrap.metadata = previous.metadata

    cells = [cell for cell in notebook.cells if not is_bootstrap(cell)]
    cells.insert(min(1, len(cells)), bootstrap)
    for index, cell in enumerate(cells):
        _clean(cell)
        cell['id'] = cell_id(index, cell)

    notebook.cells = cells

    return notebook


def trim_lead(source: str) -> str:
    """`source` without the leading blank lines and the leading indent that IPython drops before it runs a cell."""
    return ''.join(leading_indent(leading_empty_lines(source.splitlines(keepends=True))))


def _clean(cell: Node) -> None:
    """Strip outputs, execution counts, run-state metadata and a Rust language mark from one cell, in place."""
    for key in DROPPED_CELL_METADATA:
        cell.metadata.pop(key, None)

    # Ruff leaves a cell an editor marked as Rust out of its lint and format, and no cell stamped here holds Rust.
    editor = cell.metadata.get('vscode')
    if isinstance(editor, dict) and editor.get('languageId') == 'rust':
        del editor['languageId']
        if not editor:
            del cell.metadata['vscode']

    if cell.cell_type == 'code':
        cell.source = trim_lead(cell.source)
        cell['outputs'] = []
        cell['execution_count'] = None
    else:
        cell.pop('outputs', None)
        cell.pop('execution_count', None)


def stamp_text(text: str) -> str:
    """Return the stamped form of the notebook file text `text`.

    Raises:
        NativeNotebook: The Rust kernel runs the notebook, which has no stamped form.
    """
    return render(normalise(nbformat.reads(text, as_version=nbformat.NO_CONVERT)))


def stamp_file(path: pathlib.Path) -> bool:
    """Stamp one notebook file in place; return whether its text changed.

    Raises:
        NativeNotebook: The Rust kernel runs the notebook; the file is not written.
    """
    before = path.read_text(encoding='utf-8')
    after = stamp_text(before)
    if after == before:
        return False

    temporary = path.with_name(f'.{path.name}.tmp')
    temporary.write_text(after, encoding='utf-8')
    temporary.replace(path)

    return True


def discover(paths: Iterable[pathlib.Path]) -> list[pathlib.Path]:
    """Expand files and folders into the notebooks they hold, sorted, skipping caches and build folders."""
    found: set[pathlib.Path] = set()
    for path in paths:
        if path.is_dir():
            found.update(
                candidate
                for candidate in path.rglob('*.ipynb')
                if not SKIPPED_FOLDERS.intersection(candidate.relative_to(path).parts[:-1])
            )
        else:
            found.add(path)

    return sorted(found)
