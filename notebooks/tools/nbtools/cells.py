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

TOOLS_DIR: Final[pathlib.Path] = pathlib.Path(__file__).resolve().parent.parent
"""The `notebooks/tools` folder, which holds the script the bootstrap cell runs."""

BOOTSTRAP_SCRIPT: Final[pathlib.Path] = TOOLS_DIR / 'bootstrap.py'
"""What the bootstrap cell runs, through `bootstrap.ipy` beside it: find the workspace, load the host package."""

BOOTSTRAP_MARKER: Final[str] = '# the:bootstrap'
"""The first line of the bootstrap cell, which the host keeps for itself when routing."""

STAMPED: Final[str] = '(written by `notebooks/tools/nb.py stamp`; do not edit here)'
"""What every setup cell's first line says after its marker."""

REPOSITORY: Final[str] = 'victor-iyi/thought-embeddings'
"""The repository on GitHub, as `owner/name`: where Colab opens a notebook from."""

BRANCH: Final[str] = 'main'
"""The branch a notebook's Colab link opens, and the one its setup clones."""

# On Colab the kernel runs in /content, where the repository is fetched at THE_REF on every run (so a new push or a
# changed THE_REF arrives; ignored files such as `res/` stay); elsewhere the notebook already sits in the workspace.
# The bootstrap cell opens with these lines, so `.workspace` names the workspace in the lines after them.
WORKSPACE_LINES: Final[str] = f"""\
# On Colab: fetch the repository at THE_REF, a branch or tag; in Colab, change it to run another. Elsewhere unused.
%env THE_REF={BRANCH}
![ -d /content ] && git init -q thought-embeddings && cd thought-embeddings && \\
  git fetch -q --depth 1 https://github.com/{REPOSITORY} "$THE_REF" && \\
  git checkout -q --detach FETCH_HEAD
# `.workspace`, where this kernel runs, points at the workspace from here on.
!ln -sfn "$(git rev-parse --show-toplevel 2>/dev/null || echo /content/thought-embeddings)" .workspace
![ -d .workspace/notebooks ] || echo "No notebooks folder in the workspace: set THE_REF to a branch that has one\""""
"""The lines that find or fetch the workspace and link it as `.workspace`."""

BOOTSTRAP_CELL: Final[str] = f"""{BOOTSTRAP_MARKER} - the workspace {STAMPED}.
{WORKSPACE_LINES}
# Puts the notebook package on the path. The Colab secrets THE_REPO with GITHUB_TOKEN, or THE_SOURCE (all optional),
# switch the workspace to another repository or a source bundle.
%run .workspace/notebooks/tools/bootstrap.ipy"""
"""The bootstrap cell, the second cell of every Python notebook."""

SETUP_CALL: Final[str] = 'the_colab.setup('
"""What the setup cell contains."""

NATIVE_KERNEL: Final[str] = 'the-rust'
"""The Rust kernel's kernelspec name: a Rust notebook opens on it, on the machine that built it."""

# A Rust notebook runs on the user's own machine only, on the kernel `notebooks/kernel/setup.sh` built there, so it
# carries that kernel's spec and no Colab link.
NATIVE_KERNELSPEC: Final[dict[str, str]] = {'display_name': 'Rust (the)', 'language': 'rust', 'name': NATIVE_KERNEL}
"""The kernelspec every Rust notebook carries."""


COLAB_BADGE: Final[str] = 'https://colab.research.google.com/assets/colab-badge.svg'
"""Colab's own "Open in Colab" badge."""

COLAB_LINK_START: Final[str] = '[![Open in Colab]'
"""How a Colab link line begins."""

COLAB_HOST: Final[str] = 'colab.research.google.com'
"""Colab's host, which every link to Colab names, badge or not."""

HEADER_ROWS: Final[tuple[str, ...]] = ('Question', 'Group', 'Dataset', 'Engine', 'Needs', 'Writes', 'Time')
"""The rows of the table in a notebook's header cell."""

# Run state and per-editor noise that has no place in a committed notebook; Colab's form keys stay.
DROPPED_CELL_METADATA: Final[frozenset[str]] = frozenset(
    {'execution', 'ExecuteTime', 'collapsed', 'scrolled', 'papermill'}
)
"""Cell metadata keys that `stamp` removes."""

DROPPED_NOTEBOOK_METADATA: Final[frozenset[str]] = frozenset({'widgets', 'jupytext'})
"""Notebook metadata keys that `stamp` removes."""

SKIPPED_FOLDERS: Final[frozenset[str]] = frozenset(
    {'.ipynb_checkpoints', '.venv', '.git', 'target', 'node_modules', 'res'}
)
"""Folders that notebook discovery never enters."""


def is_bootstrap(cell: Node) -> bool:
    """Whether `cell` is a bootstrap cell, by its first line."""
    return cell.cell_type == 'code' and cell.source.startswith(BOOTSTRAP_MARKER)


class NativeNotebook(Exception):  # noqa: N818 - a status to report, not a failure to raise upward
    """A notebook of the Rust kernel was given to a step that writes the Python-hosted form."""


def is_native(notebook: Node) -> bool:
    """Whether `notebook` is a Rust notebook: its kernelspec names the Rust kernel."""
    return notebook.get('metadata', {}).get('kernelspec', {}).get('name') == NATIVE_KERNEL


def colab_link(relative: pathlib.PurePosixPath) -> str:
    """The header line that opens the notebook at `relative` (from the workspace root) on Colab, from GitHub.

    Example:
        >>> colab_link(pathlib.PurePosixPath('notebooks/00_preflight.ipynb')).startswith('[![Open in Colab]')
        True
    """
    url = f'https://colab.research.google.com/github/{REPOSITORY}/blob/{BRANCH}/{relative}'

    return f'{COLAB_LINK_START}({COLAB_BADGE})]({url})'


def with_link(notebook: Node, relative: pathlib.PurePosixPath) -> None:
    """Put the Colab link of `relative` on the line after the header's title, in place, replacing an older one."""
    if not notebook.cells or notebook.cells[0].cell_type != 'markdown':
        return

    lines = _without_link(notebook.cells[0].source.split('\n'))
    title = next((index for index, line in enumerate(lines) if line.startswith('# ')), None)
    if title is None:
        return

    rest = lines[title + 1 :]
    while rest and not rest[0].strip():
        rest.pop(0)

    notebook.cells[0].source = '\n'.join([*lines[: title + 1], '', colab_link(relative), '', *rest])


def _without_link(lines: list[str]) -> list[str]:
    """`lines` without a Colab link line and the one blank line that followed it."""
    kept: list[str] = []
    dropped = False
    for line in lines:
        if line.startswith(COLAB_LINK_START):
            dropped = True
            continue

        if dropped and not line.strip():
            dropped = False
            continue

        dropped = False
        kept.append(line)

    return kept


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
        A Rust notebook gets its own form instead: the Rust kernel's spec, no Colab link, every code cell marked as
        Rust for the editor (and so left out of ruff's lint), no outputs, stable ids.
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
    metadata['kernelspec'] = dict(NATIVE_KERNELSPEC)
    metadata['language_info'] = {'name': 'rust'}
    for key in DROPPED_NOTEBOOK_METADATA:
        metadata.pop(key, None)

    cells = list(notebook.cells)
    if cells and cells[0].cell_type == 'markdown':
        cells[0].source = '\n'.join(_without_link(cells[0].source.split('\n')))

    for index, cell in enumerate(cells):
        for key in DROPPED_CELL_METADATA:
            cell.metadata.pop(key, None)

        if cell.cell_type == 'code':
            cell.source = trim_lead(cell.source)
            cell['outputs'] = []
            cell['execution_count'] = None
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
    """Stamp one notebook file in place, and return whether it changed. A Python notebook gets its Colab link.

    Example:
        >>> stamp_file(pathlib.Path('notebooks/00_preflight.ipynb'))  # doctest: +SKIP
        False
    """
    before = path.read_text(encoding='utf-8')
    notebook = nbformat.reads(before, as_version=nbformat.NO_CONVERT)
    root = workspace_of(path)
    # Before the ids: each one is made from its cell's text.
    if root is not None and not is_native(notebook):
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
