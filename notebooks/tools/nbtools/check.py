"""The notebook shape check: what every committed notebook must look like, one finding per violation."""

import json
import pathlib
import re
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Final

import nbformat

from . import rustfmt
from .cells import (
    BOOTSTRAP_CELL,
    COLAB_HOST,
    HEADER_ROWS,
    SETUP_CALL,
    Node,
    colab_link,
    discover,
    is_bootstrap,
    is_native,
    read_notebook,
    stamp_text,
    trim_lead,
)
from .locks import HELPER_LOCK, LockCheckUnavailable, comparer

# The same alternatives `scripts/check.sh` greps for: macOS and Linux homes, root's home, Windows homes and a tilde
# path. The pieces are joined so that this file does not itself match the pattern it describes.
HOME_PATHS: Final[re.Pattern] = re.compile(
    '|'.join(
        [
            r'/(?:Users|home)/[A-Za-z0-9._-]+/',
            '/' + 'root' + '/',
            r'[A-Za-z]:\\{1,2}Users\\',
            r'[~]/',
        ]
    )
)
"""A path that names one user's home."""

CELL_ID: Final[re.Pattern] = re.compile(r'^[A-Za-z0-9_-]{1,64}$')
"""What nbformat accepts as a cell id."""

# A word that introduces a result, then (within a short reach, not across a sentence) a decimal or a percentage.
RESULT_NUMBER: Final[re.Pattern] = re.compile(
    r'(?i)(?:\b(?:top-?\d+|accuracy|acc|mrr|recall|precision|f1|auc|chance|score|rank|ci)\b|\bp\s*[=<>])'
    r'[^.\n|]{0,24}?(\d+\.\d+|\d+(?:\.\d+)?\s*%)'
)
"""Markdown text that looks like a result number."""

NUMBERS_OK: Final[str] = 'nb-check: numbers-ok'
"""A comment in a markdown cell that tells the check its numbers are not results."""

FORMAT_VERSION: Final[tuple[int, int]] = (4, 5)
"""The nbformat version every notebook carries, as major and minor."""

BOOTSTRAP_INDEX: Final[int] = 1
"""Where the bootstrap cell sits (0-based): after the header."""

SETUP_INDEX: Final[int] = 2
"""Where the setup cell sits (0-based): after the bootstrap."""

TABLE_BARS: Final[int] = 3
"""The fewest `|` a header table row has: a leading bar, a divider and a closing bar."""

HOST_PACKAGE: Final[re.Pattern] = re.compile(r'\bthe_colab\b')
"""A cell naming the host package runs on the host, where neither `the` nor `the_notebook` is importable."""

CHILD_NAMES: Final[re.Pattern] = re.compile(
    r'^\s*(?:import|from)\s+(?:the|the_notebook|thought_embeddings)\b|\bthe_notebook\.|\bthe\.[A-Za-z_]', re.MULTILINE
)
"""An import of, or an attribute of, a package that only the Python child has."""

SESSION_END: Final[re.Pattern] = re.compile(r'\bsession\.end\(')
"""A call of the host session's `end`, which a cell that does not name `the_colab` sends to the child."""

NATIVE_OPENING: Final[str] = 'use the_notebook as nb;'
"""How the first Rust cell of a Rust notebook begins: the helper crate under its short name."""

ESCAPE_LINE: Final[re.Pattern] = re.compile(r'^[%!:]', re.MULTILINE)
"""A line that starts as a magic, a shell command or a kernel command, which no Rust cell of a Rust notebook holds."""

# `ruff format` puts a space after `#`, and Colab reads the spaced form too, so only that form stays stable.
UNSPACED_FORM: Final[re.Pattern] = re.compile(r'#@(?:title|param|markdown)\b')
"""A Colab form marker written without the space after `#`."""

WORKERS: Final[int] = 8
"""Notebooks checked at once; rustfmt dominates and each run is short."""


@dataclass(frozen=True, slots=True)
class Finding:
    """One violation: where it is, what it is and how to fix it. `cell` counts from 1; `None` means the whole file."""

    path: str
    cell: int | None
    what: str
    fix: str

    def __str__(self) -> str:
        """The one-line form the command prints."""
        where = f' cell {self.cell}:' if self.cell is not None else ''

        return f'{self.path}:{where} {self.what}. Fix: {self.fix}'


@dataclass(frozen=True, slots=True)
class Report:
    """What a check run found, what it could not run, and the lock check's notes (printed, never a failure)."""

    findings: tuple[Finding, ...]
    skipped: tuple[str, ...]
    notebooks: int
    notes: tuple[str, ...] = ()


def _version(notebook: Node, name: str, fix: str) -> list[Finding]:
    """The finding about a notebook that is not nbformat 4.5."""
    if (notebook.get('nbformat'), notebook.get('nbformat_minor')) == FORMAT_VERSION:
        return []

    return [Finding(name, None, 'not nbformat 4.5', fix)]


def _ids(raw_cells: Sequence[dict], name: str, fix: str) -> list[Finding]:
    """The findings about cell ids, read from the file itself because nbformat repairs ids as it loads."""
    found: list[Finding] = []
    seen: set[str] = set()
    for number, cell in enumerate(raw_cells, start=1):
        identifier = cell.get('id', '')
        if not isinstance(identifier, str) or not CELL_ID.match(identifier) or identifier in seen:
            found.append(Finding(name, number, 'cell id is missing, invalid or repeated', fix))

        seen.add(str(identifier))

    return found


def _shape(notebook: Node, name: str) -> list[Finding]:
    """The structural findings of a Python notebook: format version, kernel, header, bootstrap and setup cells."""
    cells = notebook.cells
    found = _version(notebook, name, f'run `nb.py stamp {name}`')

    kernel = notebook.metadata.get('kernelspec', {}).get('name')
    if kernel != 'python3':
        found.append(Finding(name, None, f"kernelspec name is {kernel!r}, not 'python3'", f'run `nb.py stamp {name}`'))

    found += _header(cells, name)

    if len(cells) <= BOOTSTRAP_INDEX or not is_bootstrap(cells[BOOTSTRAP_INDEX]):
        found.append(Finding(name, 2, 'the bootstrap cell is not the second cell', f'run `nb.py stamp {name}`'))
    elif cells[BOOTSTRAP_INDEX].source.rstrip('\n') != BOOTSTRAP_CELL:
        found.append(Finding(name, 2, 'the bootstrap cell differs from its source', f'run `nb.py stamp {name}`'))

    if (
        len(cells) <= SETUP_INDEX
        or cells[SETUP_INDEX].cell_type != 'code'
        or SETUP_CALL not in cells[SETUP_INDEX].source
    ):
        found.append(
            Finding(name, 3, 'the third cell is not the setup cell (no `the_colab.setup(`)', 'put the setup cell third')
        )

    if cells and cells[-1].cell_type not in {'markdown', 'code'}:
        found.append(Finding(name, len(cells), 'the last cell is neither markdown nor code', 'end with a closing cell'))

    return found


def _header(cells: Sequence[Node], name: str) -> list[Finding]:
    """The findings about cell 1: a markdown title and the table rows."""
    if not cells or cells[0].cell_type != 'markdown':
        return [Finding(name, 1, 'the first cell is not a markdown header', 'start with a title and the table')]

    text = cells[0].source
    found: list[Finding] = []
    if not re.search(r'^# \S', text, re.MULTILINE):
        found.append(Finding(name, 1, 'the header has no H1 title', 'start the header with `# Title`'))

    rows = {
        _plain(line.split('|')[1])
        for line in text.splitlines()
        if line.lstrip().startswith('|') and line.count('|') >= TABLE_BARS
    }
    missing = [row for row in HEADER_ROWS if row.lower() not in rows]
    if missing:
        found.append(
            Finding(name, 1, f'the header table lacks rows: {", ".join(missing)}', 'add a `| Row | value |` line each')
        )

    return found


def _link(cells: Sequence[Node], name: str) -> list[Finding]:
    """The finding about a header without the Colab link of this very notebook."""
    link = colab_link(pathlib.PurePosixPath(name))
    if cells and cells[0].cell_type == 'markdown' and link in cells[0].source.split('\n'):
        return []

    return [Finding(name, 1, 'the header lacks the Colab link of this notebook', f'run `nb.py stamp {name}`')]


def _plain(cell: str) -> str:
    """A header table cell without emphasis, backticks, surrounding space or case."""
    return cell.strip().strip('*`').strip().lower()


def _outputs(cells: Sequence[Node], name: str, fix: str) -> list[Finding]:
    """The findings about run state left in code cells."""
    return [
        Finding(name, number, 'has outputs or an execution count', fix)
        for number, cell in enumerate(cells, start=1)
        if cell.cell_type == 'code' and (cell.get('outputs') or cell.get('execution_count') is not None)
    ]


def _home_paths(notebook: Node, name: str) -> list[Finding]:
    """The findings about a home path in any source or metadata."""
    found: list[Finding] = []
    for number, cell in enumerate(notebook.cells, start=1):
        if match := HOME_PATHS.search(cell.source + json.dumps(dict(cell.metadata), ensure_ascii=False)):
            found.append(
                Finding(
                    name,
                    number,
                    f'names a home path ({match.group(0)!r})',
                    'derive the path (workspace root, `Path.home()`)',
                )
            )

    if match := HOME_PATHS.search(json.dumps(dict(notebook.metadata), ensure_ascii=False)):
        found.append(
            Finding(name, None, f'metadata names a home path ({match.group(0)!r})', 'remove it from the metadata')
        )

    return found


def _numbers(cells: Sequence[Node], name: str) -> list[Finding]:
    """The findings about markdown that holds a number that looks like a result."""
    found: list[Finding] = []
    for number, cell in enumerate(cells, start=1):
        if cell.cell_type != 'markdown' or NUMBERS_OK in cell.source:
            continue

        prose = re.sub(r'```.*?```', '', cell.source, flags=re.DOTALL)
        if match := RESULT_NUMBER.search(prose):
            found.append(
                Finding(
                    name,
                    number,
                    f'markdown holds what looks like a result number ({match.group(0)!r}); flagged for review',
                    f'print it from code, or add `<!-- {NUMBERS_OK} -->` once reviewed',
                )
            )

    return found


def _hosts(cells: Sequence[Node], name: str) -> list[Finding]:
    """The findings about code cells that the routing rules put on the wrong side or read differently from the tool."""
    found: list[Finding] = []
    for number, cell in enumerate(cells, start=1):
        if cell.cell_type != 'code' or is_bootstrap(cell):
            continue

        source = cell.source
        if match := UNSPACED_FORM.search(source):
            found.append(
                Finding(
                    name,
                    number,
                    f'writes the Colab form marker {match.group(0)!r} without a space, which `ruff format` changes',
                    f'write `# @{match.group(0)[2:]}`',
                )
            )

        if trim_lead(source) != source:
            found.append(
                Finding(
                    name,
                    number,
                    'starts with a blank line or an indent, which IPython drops before the router reads the first line',
                    f'run `nb.py stamp {name}`',
                )
            )

        if HOST_PACKAGE.search(source) and CHILD_NAMES.search(source):
            found.append(
                Finding(
                    name,
                    number,
                    'names `the_colab` and `the` or `the_notebook`; the cell runs on the host, which has neither',
                    'split it: host lines in one cell, the rest in the next (stop the child with '
                    '`the_notebook.session.stop(message)`)',
                )
            )

        if SESSION_END.search(source) and not HOST_PACKAGE.search(source):
            found.append(
                Finding(
                    name,
                    number,
                    'calls `session.end()` in a cell the router sends to the child',
                    'call `the_colab.end()`, which keeps the cell on the host',
                )
            )

    return found


def _native(
    notebook: Node, raw_cells: Sequence[dict], name: str, root: pathlib.Path, *, rust_format: bool
) -> list[Finding]:
    """The findings for a Rust notebook: the rules of any notebook, no Colab link, then every Rust cell formatted."""
    found = _version(notebook, name, f'run `nb.py stamp {name}`')
    found += _ids(raw_cells, name, f'run `nb.py stamp {name}`')
    found += _outputs(notebook.cells, name, f'run `nb.py stamp {name}`')
    found += _home_paths(notebook, name)
    found += _numbers(notebook.cells, name)

    # A Rust notebook runs on the machine that built its kernel; Colab cannot select that kernel.
    if any(COLAB_HOST in cell.source for cell in notebook.cells if cell.cell_type == 'markdown'):
        found.append(Finding(name, 1, 'a Rust notebook runs locally and carries no Colab link', 'remove the link'))

    code = [(number, cell.source) for number, cell in enumerate(notebook.cells, start=1) if cell.cell_type == 'code']
    if code and not code[0][1].startswith(NATIVE_OPENING):
        found.append(
            Finding(
                name,
                code[0][0],
                f'the first Rust cell does not begin `{NATIVE_OPENING}`',
                'put that line first, so every later cell reaches the helper as `nb`',
            )
        )

    for number, source in code:
        if ESCAPE_LINE.search(source):
            found.append(
                Finding(
                    name,
                    number,
                    'holds a line that starts with `%`, `!` or `:`, which is not Rust',
                    'write it in Rust (`std::process::Command` for a program)',
                )
            )

            # rustfmt would only say the same line does not parse.
            continue

        problem = rustfmt.problem(source, root) if rust_format else None
        if problem is not None:
            found.append(Finding(name, number, f'Rust cell {problem}', 'run `rustfmt --edition 2024` on the cell'))

    return found


def check_notebook(path: pathlib.Path, root: pathlib.Path, *, rust_format: bool) -> list[Finding]:
    """Every finding for one notebook file."""
    try:
        relative = pathlib.PurePosixPath(path.resolve().relative_to(root.resolve()).as_posix())
    except ValueError:
        relative = pathlib.PurePosixPath(path.as_posix())

    name = str(relative)
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
        with warnings.catch_warnings():
            # nbformat repairs repeated ids as it loads and says so; `_ids` reports them from the raw file instead.
            warnings.simplefilter('ignore')
            notebook = read_notebook(path)
    except (OSError, ValueError, nbformat.ValidationError) as error:
        return [
            Finding(
                name, None, f'does not parse as a notebook ({type(error).__name__}: {error})', 'repair or regenerate it'
            )
        ]

    if is_native(notebook):
        found = _native(notebook, raw.get('cells', []), name, root, rust_format=rust_format)
    else:
        found = _shape(notebook, name)
        found += _ids(raw.get('cells', []), name, f'run `nb.py stamp {name}`')
        found += _outputs(notebook.cells, name, f'run `nb.py stamp {name}`')
        found += _home_paths(notebook, name)
        found += _numbers(notebook.cells, name)
        found += _hosts(notebook.cells, name)
        found += _link(notebook.cells, name)

    if not found and stamp_text(path.read_text(encoding='utf-8')) != path.read_text(encoding='utf-8'):
        found.append(Finding(name, None, 'is not in its stamped form', f'run `nb.py stamp {name}`'))

    return found


def check_locks(root: pathlib.Path) -> tuple[list[Finding], list[str], list[str]]:
    """Run both lock checks on the helper crate's lock; its findings, skip lines and notes."""
    helper = root / HELPER_LOCK
    if not helper.is_file():
        return [], ['skipped: lock check (no helper crate lock)'], []

    try:
        found = comparer(root)(helper)
    except LockCheckUnavailable as error:
        return [], [f'skipped: lock check ({error})'], []

    findings = [
        Finding(HELPER_LOCK.as_posix(), None, line, 'run `notebooks/tools/nb.py lock`') for line in found.mismatches
    ]

    return findings, [], [f'note: {HELPER_LOCK.as_posix()}: {line}' for line in found.notes]


def run_check(paths: Sequence[pathlib.Path], root: pathlib.Path) -> Report:
    """Check `paths` (notebooks, or folders of them) and the helper lock; the notebooks are checked side by side."""
    skipped: list[str] = []
    rust_format = rustfmt.available()
    if not rust_format:
        skipped.append('skipped: no rustfmt on the path, so Rust cells are not format-checked')

    notebooks = discover(paths)
    with ThreadPoolExecutor(max_workers=min(WORKERS, max(1, len(notebooks)))) as pool:
        results = list(pool.map(lambda path: check_notebook(path, root, rust_format=rust_format), notebooks))

    findings = [finding for result in results for finding in result]
    lock_findings, lock_skipped, notes = check_locks(root)

    return Report(tuple(findings + lock_findings), tuple(skipped + lock_skipped), len(notebooks), tuple(notes))
