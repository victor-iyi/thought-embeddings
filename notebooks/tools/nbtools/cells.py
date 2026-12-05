"""Notebook files: reading them and the stable normal form that `stamp` writes and `check` expects."""

import hashlib
import pathlib
from collections.abc import Iterable
from typing import Final

import nbformat
from IPython.core.inputtransformer2 import leading_empty_lines, leading_indent

# nbformat's nodes are dict-like and untyped upstream; one named alias keeps every signature below honest.
type Node = nbformat.NotebookNode
"""A notebook, or one of its cells."""

TOOLS_DIR: Final = pathlib.Path(__file__).resolve().parent.parent
"""The `notebooks/tools` folder, which holds the script the bootstrap cell runs."""

BOOTSTRAP_SCRIPT: Final = TOOLS_DIR / 'bootstrap.py'
"""What the bootstrap cell runs, through `bootstrap.ipy` beside it: find the workspace, load the host package."""

BOOTSTRAP_MARKER: Final = '# the:bootstrap'
"""The first line of the bootstrap cell, which the host keeps for itself when routing."""

STAMPED: Final = '(written by `notebooks/tools/nb.py stamp`; do not edit here)'
"""What every setup cell's first line says after its marker."""

REPOSITORY: Final = 'victor-iyi/thought-embeddings'
"""The repository on GitHub, as `owner/name`: where Colab opens a notebook from."""

BRANCH: Final = 'main'
"""The branch a notebook's Colab link opens, and the one its setup clones."""

# On Colab the kernel runs in /content, where the repository is fetched at THE_REF on every run (so a new push or a
# changed THE_REF arrives; ignored files such as `res/` stay); elsewhere the notebook already sits in the workspace.
# Both kinds of notebook open with these lines, so `.workspace` names the workspace in the lines after them.
WORKSPACE_LINES: Final = f"""\
# On Colab: fetch the repository at THE_REF, a branch or tag; in Colab, change it to run another. Elsewhere unused.
%env THE_REF={BRANCH}
![ -d /content ] && git init -q thought-embeddings && cd thought-embeddings && \\
  git fetch -q --depth 1 https://github.com/{REPOSITORY} "$THE_REF" && \\
  git checkout -q --detach FETCH_HEAD
# `.workspace`, where this kernel runs, points at the workspace from here on.
!ln -sfn "$(git rev-parse --show-toplevel 2>/dev/null || echo /content/thought-embeddings)" .workspace
![ -d .workspace/notebooks ] || echo "No notebooks folder in the workspace: set THE_REF to a branch that has one\""""
"""The lines that find or fetch the workspace and link it as `.workspace`."""

BOOTSTRAP_CELL: Final = f"""{BOOTSTRAP_MARKER} - the workspace {STAMPED}.
{WORKSPACE_LINES}
# Puts the notebook package on the path. The Colab secrets THE_REPO with GITHUB_TOKEN, or THE_SOURCE (all optional),
# switch the workspace to another repository or a source bundle.
%run .workspace/notebooks/tools/bootstrap.ipy"""
"""The bootstrap cell, the second cell of every Python notebook."""

SETUP_CALL: Final = 'the_colab.setup('
"""What the setup cell contains."""

NATIVE_KERNEL: Final = 'the-rust'
"""The Rust kernel's kernelspec name, which a Rust notebook carried before it had setup cells."""

RUST_MARKER: Final = '# the:rust-setup'
"""The first line of both setup cells of a Rust notebook, which run on the runtime's Python and hold no Python."""

# Colab runs only Python kernels, so a Rust notebook opens on one everywhere. Its two setup cells are shell lines and
# IPython commands: they find or clone the workspace, build the Rust kernel, and hand it every later cell.
RUST_SETUP: Final = (
    f"""{RUST_MARKER} - the workspace {STAMPED}.
{WORKSPACE_LINES}""",
    f"""{RUST_MARKER} - the Rust kernel {STAMPED}.
# Installs Rust and the kernel, then builds this project for the machine's GPU (Metal, CUDA, else the CPU): once per
# machine, which on Colab takes tens of minutes; later runs find it in seconds. Every later cell runs in that kernel.
!bash .workspace/notebooks/kernel/setup.sh --install
%run .workspace/notebooks/kernel/attach.ipy""",
)
"""The two setup cells every Rust notebook opens with, after its header."""


COLAB_BADGE: Final = 'https://colab.research.google.com/assets/colab-badge.svg'
"""Colab's own "Open in Colab" badge."""

HEADER_ROWS: Final = ('Question', 'Group', 'Dataset', 'Engine', 'Needs', 'Writes', 'Time')
"""The rows of the table in a notebook's header cell."""

# Run state and per-editor noise that has no place in a committed notebook; Colab's form keys stay.
DROPPED_CELL_METADATA: Final = frozenset({'execution', 'ExecuteTime', 'collapsed', 'scrolled', 'papermill'})
"""Cell metadata keys that `stamp` removes."""

DROPPED_NOTEBOOK_METADATA: Final = frozenset({'widgets', 'jupytext'})
"""Notebook metadata keys that `stamp` removes."""

SKIPPED_FOLDERS: Final = frozenset({'.ipynb_checkpoints', '.venv', '.git', 'target', 'node_modules', 'res'})
"""Folders that notebook discovery never enters."""


def is_bootstrap(cell: Node) -> bool:
    """Whether `cell` is a bootstrap cell, by its first line."""
    return cell.cell_type == 'code' and cell.source.startswith(BOOTSTRAP_MARKER)


class NativeNotebook(Exception):  # noqa: N818 - a status to report, not a failure to raise upward
    """A notebook of the Rust kernel was given to a step that writes the Python-hosted form."""


def is_native(notebook: Node) -> bool:
    """Whether `notebook` is a Rust notebook: it holds a Rust setup cell, or names the Rust kernel."""
    if notebook.get('metadata', {}).get('kernelspec', {}).get('name') == NATIVE_KERNEL:
        return True

    return any(is_rust_setup(cell) for cell in notebook.get('cells', []))


def is_rust_setup(cell: Node) -> bool:
    """Whether `cell` is one of a Rust notebook's setup cells, by its first line (a raw cell's source may be a list)."""
    source = cell.get('source', '')
    text = ''.join(source) if isinstance(source, list) else source

    return cell.get('cell_type') == 'code' and text.startswith(RUST_MARKER)


def colab_link(relative: pathlib.PurePosixPath) -> str:
    """The header line that opens the notebook at `relative` (from the workspace root) on Colab, from GitHub.

    Example:
        >>> colab_link(pathlib.PurePosixPath('notebooks/00_preflight.ipynb')).startswith('[![Open in Colab]')
        True
    """
    url = f'https://colab.research.google.com/github/{REPOSITORY}/blob/{BRANCH}/{relative}'

    return f'[![Open in Colab]({COLAB_BADGE})]({url})'


def with_link(notebook: Node, relative: pathlib.PurePosixPath) -> None:
    """Put the Colab link of `relative` on the line after the header's title, in place, replacing an older one."""
    if not notebook.cells or notebook.cells[0].cell_type != 'markdown':
        return

    lines = [line for line in notebook.cells[0].source.split('\n') if not line.startswith('[![Open in Colab]')]
    title = next((index for index, line in enumerate(lines) if line.startswith('# ')), None)
    if title is None:
        return

    rest = lines[title + 1 :]
    while rest and not rest[0].strip():
        rest.pop(0)

    notebook.cells[0].source = '\n'.join([*lines[: title + 1], '', colab_link(relative), '', *rest])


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

    Note:
        A Rust notebook gets its own form instead: its two setup cells after the header, every other code cell marked
        as Rust for the editor (and so left out of ruff's lint), no outputs, the Python kernelspec, stable ids.
    """
    if is_native(notebook):
        return _normalise_native(notebook)

    notebook.nbformat, notebook.nbformat_minor = 4, 5
    metadata = notebook.metadata
    metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    metadata['language_info'] = {'name': 'python'}
    for key in DROPPED_NOTEBOOK_METADATA:
        metadata.pop(key, None)

    previous = next((cell for cell in notebook.cells if is_bootstrap(cell)), None)
    bootstrap = nbformat.v4.new_code_cell(source=BOOTSTRAP_CELL)
    if previous is not None:
        bootstrap.metadata = previous.metadata

    cells = [cell for cell in notebook.cells if not is_bootstrap(cell)]
    cells.insert(min(1, len(cells)), bootstrap)
    for index, cell in enumerate(cells):
        _clean(cell)
        cell['id'] = cell_id(index, cell)

    notebook.cells = cells

    return notebook


def _normalise_native(notebook: Node) -> Node:
    """The committed form of a Rust notebook, in place."""
    notebook.nbformat, notebook.nbformat_minor = 4, 5
    metadata = notebook.metadata
    metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    metadata['language_info'] = {'name': 'python'}
    for key in DROPPED_NOTEBOOK_METADATA:
        metadata.pop(key, None)

    cells = [cell for cell in notebook.cells if not is_rust_setup(cell)]
    setup = [nbformat.v4.new_code_cell(source=source) for source in RUST_SETUP]
    at = 1 if cells and cells[0].cell_type == 'markdown' else 0
    cells[at:at] = setup
    for index, cell in enumerate(cells):
        for key in DROPPED_CELL_METADATA:
            cell.metadata.pop(key, None)

        if cell.cell_type == 'code':
            cell.source = trim_lead(cell.source)
            cell['outputs'] = []
            cell['execution_count'] = None
            if not is_rust_setup(cell):
                cell.metadata.setdefault('vscode', {})['languageId'] = 'rust'
        else:
            cell.pop('outputs', None)
            cell.pop('execution_count', None)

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
    """Return the stamped form of the notebook file text `text` (its Colab link is left as it is)."""
    return render(normalise(nbformat.reads(text, as_version=nbformat.NO_CONVERT)))


def workspace_of(path: pathlib.Path) -> pathlib.Path | None:
    """The workspace that holds `path`: the nearest folder above it with `experiments/catalog.toml`."""
    resolved = path.resolve()

    return next((folder for folder in resolved.parents if (folder / 'experiments' / 'catalog.toml').is_file()), None)


def stamp_file(path: pathlib.Path) -> bool:
    """Stamp one notebook file in place, with its Colab link when it sits in a workspace; return whether it changed."""
    before = path.read_text(encoding='utf-8')
    notebook = nbformat.reads(before, as_version=nbformat.NO_CONVERT)
    root = workspace_of(path)
    # Before the ids: each one is made from its cell's text.
    if root is not None:
        with_link(notebook, pathlib.PurePosixPath(path.resolve().relative_to(root).as_posix()))

    after = render(normalise(notebook))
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
