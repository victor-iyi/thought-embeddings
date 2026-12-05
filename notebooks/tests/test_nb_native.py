"""`nb.py` and a Rust notebook: `stamp` gives it the Rust kernel, `check` has its own rules, the rest leave it be."""

import json
import pathlib
import shutil
from collections.abc import Callable
from typing import Final

import nb
import nbformat
import pytest
from nbtools import check, rustfmt
from nbtools.cells import NATIVE_KERNELSPEC, colab_link, read_notebook, stamp_file, stamp_text

type NotebookFactory = Callable[..., pathlib.Path]

REPO: Final = pathlib.Path(__file__).resolve().parents[2]

FIRST_RUN: Final = REPO / 'notebooks' / 'rust' / 'walkthroughs' / '01_first_run.ipynb'
"""The Rust walkthrough of this repository."""

OPENING: Final = 'use the_notebook as nb;\n\nlet seed: u64 = 1;'
"""A first Rust cell that passes the check."""

FIRST_RUST: Final = 2
"""The cell number (from 1) of a stamped Rust notebook's first Rust cell: right after the header."""

SCRIPT: Final = """# ---
# jupyter:
#   kernelspec:
#     display_name: Rust (the)
#     language: rust
#     name: the-rust
# ---

# %% [markdown]
# # A Rust notebook

# %%
use the_notebook as nb;
"""
"""The percent script jupytext would write for a Rust notebook."""

needs_rustfmt = pytest.mark.skipif(shutil.which('rustfmt') is None, reason='rustfmt is not on the path')


def run(*arguments: str | pathlib.Path) -> int:
    return nb.main([str(argument) for argument in arguments])


def native(path: pathlib.Path, *cells: str, opening: str = OPENING) -> pathlib.Path:
    """Write a stamped Rust notebook: a title, the opening cell, `cells`, a closing line."""
    notebook = nbformat.v4.new_notebook()
    notebook.metadata = {'kernelspec': dict(NATIVE_KERNELSPEC)}
    notebook.cells = [
        nbformat.v4.new_markdown_cell('# A Rust notebook'),
        nbformat.v4.new_code_cell(opening),
        *(nbformat.v4.new_code_cell(source) for source in cells),
        nbformat.v4.new_markdown_cell('Done.'),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, path)
    stamp_file(path)

    return path


def findings(workspace: pathlib.Path, path: pathlib.Path) -> list[str]:
    """The finding lines `check` gives for one notebook of the temporary workspace."""
    return [str(finding) for finding in check.run_check([path], workspace).findings]


def rewrite(path: pathlib.Path, change: Callable[[dict], None]) -> None:
    """Change the notebook file's JSON in place."""
    raw = json.loads(path.read_text(encoding='utf-8'))
    change(raw)
    path.write_text(json.dumps(raw, indent=1) + '\n', encoding='utf-8')


def test_the_rust_walkthrough_of_this_repository_has_no_findings() -> None:
    found = check.check_notebook(FIRST_RUN, REPO, rust_format=rustfmt.available())

    assert [str(finding) for finding in found] == []


def test_the_rust_walkthrough_of_this_repository_is_in_its_stamped_form() -> None:
    text = FIRST_RUN.read_text(encoding='utf-8')

    assert stamp_text(text) == text


def test_stamp_gives_a_rust_notebook_the_rust_kernel_and_no_cell_of_its_own(workspace: pathlib.Path) -> None:
    path = native(workspace / 'notebooks' / 'rust' / 'a.ipynb', 'let x = 1;')

    notebook = read_notebook(path)

    assert notebook.metadata.kernelspec == NATIVE_KERNELSPEC
    assert notebook.metadata.language_info.name == 'rust'
    assert [cell.source for cell in notebook.cells[1:-1]] == [OPENING, 'let x = 1;']
    assert all(cell.metadata.vscode.languageId == 'rust' for cell in notebook.cells[1:-1])
    assert 'Open in Colab' not in notebook.cells[0].source


def test_stamp_takes_an_older_colab_link_out_of_a_rust_notebooks_header(workspace: pathlib.Path) -> None:
    path = native(workspace / 'notebooks' / 'rust' / 'a.ipynb')
    link = colab_link(pathlib.PurePosixPath('notebooks/rust/a.ipynb'))
    rewrite(path, lambda raw: raw['cells'][0].update(source=['# A Rust notebook\n', '\n', f'{link}\n', '\n', 'Text.']))

    assert stamp_file(path) is True
    assert read_notebook(path).cells[0].source == '# A Rust notebook\n\nText.'


def test_stamping_a_stamped_rust_notebook_changes_nothing(workspace: pathlib.Path) -> None:
    path = native(workspace / 'notebooks' / 'rust' / 'a.ipynb', 'let x = 1;')
    before = path.read_bytes()

    assert stamp_file(path) is False
    assert path.read_bytes() == before


def test_a_rust_notebook_passes_without_a_bootstrap_cell_a_python_setup_cell_or_a_header_table(
    workspace: pathlib.Path,
) -> None:
    path = native(workspace / 'notebooks' / 'rust' / 'a.ipynb', 'let total = 1 + 2;\n\nprintln!("{total}");\ntotal')

    assert findings(workspace, path) == []


@pytest.mark.parametrize(
    'text',
    [
        colab_link(pathlib.PurePosixPath('notebooks/a.ipynb')),
        '[Colab](https://colab.research.google.com/github/o/r/blob/main/notebooks/a.ipynb)',
    ],
)
def test_a_colab_link_in_a_rust_notebook_gets_that_finding_alone(workspace: pathlib.Path, text: str) -> None:
    path = native(workspace / 'notebooks' / 'a.ipynb')
    rewrite(path, lambda raw: raw['cells'][-1].update(source=[f'Open it here: {text}']))

    lines = findings(workspace, path)

    assert len(lines) == 1
    assert 'a Rust notebook runs locally and carries no Colab link' in lines[0]


def test_a_rust_notebook_that_is_not_nbformat_4_5_gets_that_finding_alone(workspace: pathlib.Path) -> None:
    path = native(workspace / 'notebooks' / 'a.ipynb')
    rewrite(path, lambda raw: raw.update(nbformat_minor=4))

    lines = findings(workspace, path)

    assert len(lines) == 1
    assert 'not nbformat 4.5' in lines[0]


def test_a_repeated_cell_id_in_a_rust_notebook_gets_that_finding_alone(workspace: pathlib.Path) -> None:
    path = native(workspace / 'notebooks' / 'a.ipynb', 'let x = 1;')
    rewrite(path, lambda raw: raw['cells'][FIRST_RUST].update(id=raw['cells'][FIRST_RUST - 1]['id']))

    lines = findings(workspace, path)

    assert len(lines) == 1
    assert f'cell {FIRST_RUST + 1}: cell id is missing, invalid or repeated' in lines[0]


def test_outputs_and_an_execution_count_in_a_rust_notebook_get_that_finding_alone(workspace: pathlib.Path) -> None:
    path = native(workspace / 'notebooks' / 'a.ipynb', 'println!("1");')

    def run_it(raw: dict) -> None:
        raw['cells'][FIRST_RUST]['outputs'] = [{'output_type': 'stream', 'name': 'stdout', 'text': ['1\n']}]
        raw['cells'][FIRST_RUST]['execution_count'] = 2

    rewrite(path, run_it)

    lines = findings(workspace, path)

    assert len(lines) == 1
    assert f'cell {FIRST_RUST + 1}: has outputs or an execution count' in lines[0]


def test_a_home_path_in_a_rust_notebook_gets_that_finding_alone(workspace: pathlib.Path) -> None:
    home = '/' + 'Users' + '/jane/data'
    path = native(workspace / 'notebooks' / 'a.ipynb', f'let folder = "{home}";')

    lines = findings(workspace, path)

    assert len(lines) == 1
    assert f'cell {FIRST_RUST + 1}: names a home path' in lines[0]


def test_a_result_number_in_the_markdown_of_a_rust_notebook_gets_that_finding_alone(workspace: pathlib.Path) -> None:
    path = native(workspace / 'notebooks' / 'a.ipynb')
    rewrite(path, lambda raw: raw['cells'][-1].update(source=['Top-1 reached 0.37 on the held-out subject.']))

    lines = findings(workspace, path)

    assert len(lines) == 1
    assert 'markdown holds what looks like a result number' in lines[0]


@pytest.mark.parametrize('line', ['%%time', '%env A=1', '!ls', ':dep rand = "0.9"'])
def test_a_magic_a_shell_line_or_a_kernel_command_in_a_rust_cell_gets_that_finding_alone(
    workspace: pathlib.Path, line: str
) -> None:
    path = native(workspace / 'notebooks' / 'a.ipynb', f'let x = 1;\n{line}\nlet y = 2;')

    lines = findings(workspace, path)

    assert len(lines) == 1
    assert f'cell {FIRST_RUST + 1}: holds a line that starts with `%`, `!` or `:`, which is not Rust' in lines[0]


def test_a_first_rust_cell_that_does_not_bring_in_the_helper_gets_that_finding_alone(workspace: pathlib.Path) -> None:
    path = native(workspace / 'notebooks' / 'a.ipynb', 'use the_notebook as nb;', opening='let x = 1;')

    lines = findings(workspace, path)

    assert len(lines) == 1
    assert f'cell {FIRST_RUST}: the first Rust cell does not begin `use the_notebook as nb;`' in lines[0]


@needs_rustfmt
def test_a_cell_rustfmt_would_change_in_a_rust_notebook_gets_that_finding_alone_with_its_line(
    workspace: pathlib.Path,
) -> None:
    path = native(workspace / 'notebooks' / 'a.ipynb', 'let x = 1;\nlet   y = x+2;\ny')

    lines = findings(workspace, path)

    assert len(lines) == 1
    assert (
        f'cell {FIRST_RUST + 1}: Rust cell is not rustfmt-formatted (first difference at line 2 of the cell)'
        in (lines[0])
    )


@needs_rustfmt
def test_a_cell_that_is_not_rust_in_a_rust_notebook_gets_that_finding_alone(workspace: pathlib.Path) -> None:
    path = native(workspace / 'notebooks' / 'a.ipynb', 'import polars as pl\nprint(pl.__version__)')

    lines = findings(workspace, path)

    assert len(lines) == 1
    assert f'cell {FIRST_RUST + 1}: Rust cell does not parse as Rust' in lines[0]


@needs_rustfmt
def test_a_cell_is_formatted_with_the_workspace_settings_not_the_defaults(workspace: pathlib.Path) -> None:
    # Four-space indentation is rustfmt's default, so only the repository's two-space file makes it a finding.
    body = 'if true {\n    println!("hello");\n}'

    assert rustfmt.problem(body, workspace) is not None

    (workspace / 'rustfmt.toml').unlink()

    assert rustfmt.problem(body, workspace) is None


def test_without_rustfmt_the_rust_cells_are_skipped_with_a_message(
    workspace: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = native(workspace / 'notebooks' / 'a.ipynb', 'let   y = 1+2;')
    monkeypatch.setattr(rustfmt, 'available', lambda: False)

    report = check.run_check([path], workspace)

    assert report.findings == ()
    assert any(note.startswith('skipped: no rustfmt') for note in report.skipped)


def test_a_python_notebook_is_checked_by_the_python_rules_and_by_none_of_the_rust_rules(
    workspace: pathlib.Path, make_notebook: NotebookFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(body: str, root: pathlib.Path) -> str | None:
        raise AssertionError(f'rustfmt was asked about a Python cell: {body!r}')

    monkeypatch.setattr(rustfmt, 'problem', never)
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb', extra=[('code', '%%time\n!ls\nx = 1+2')])

    passing = findings(workspace, path)
    rewrite(path, lambda raw: raw['cells'].pop(2))
    broken = findings(workspace, path)

    assert passing == []
    assert any('cell 3' in line and 'setup cell' in line for line in broken)
    assert not any('not Rust' in line or 'use the_notebook as nb;' in line for line in broken)


def test_to_explicit_copies_the_python_notebooks_of_a_tree_and_skips_a_rust_notebook(
    tmp_path: pathlib.Path, make_notebook: NotebookFactory, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / 'src'
    rust = native(source / 'rust' / 'a.ipynb', 'let x = 1;')
    make_notebook(source / 'python' / 'b.ipynb', extra=[('code', 'x = 1')])
    before = rust.read_bytes()

    assert run('to-explicit', source, '-o', tmp_path / 'out') == 0

    assert rust.read_bytes() == before
    assert not (tmp_path / 'out' / 'rust').exists()
    assert (tmp_path / 'out' / 'python' / 'b.ipynb').is_file()
    assert f'skipped {rust}: a Rust notebook' in capsys.readouterr().out


def test_to_text_writes_no_script_for_a_rust_notebook_and_keeps_the_line_out_of_standard_output(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip('jupytext')
    rust = native(tmp_path / 'a.ipynb', 'let x = 1;')
    before = rust.read_bytes()

    assert run('to-text', rust, '-o', tmp_path / 'a.py') == 0
    assert run('to-text', rust) == 0

    captured = capsys.readouterr()
    assert rust.read_bytes() == before
    assert not (tmp_path / 'a.py').exists()
    assert captured.out == ''
    assert captured.err.count(f'skipped {rust}: a Rust notebook') == 2


def test_from_text_writes_no_python_hosted_notebook_from_the_script_of_a_rust_notebook(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip('jupytext')
    script = tmp_path / 'a.py'
    script.write_text(SCRIPT, encoding='utf-8')

    assert run('from-text', script, '-o', tmp_path / 'made.ipynb') == 0

    assert not (tmp_path / 'made.ipynb').exists()
    assert f'skipped {tmp_path / "made.ipynb"}: a Rust notebook' in capsys.readouterr().out


@pytest.mark.parametrize('text', [SCRIPT, '# %% [markdown]\n# # Title\n\n# %%\nthe_colab.setup()\n'])
def test_from_text_never_overwrites_a_rust_notebook(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], text: str
) -> None:
    pytest.importorskip('jupytext')
    rust = native(tmp_path / 'a.ipynb', 'let x = 1;')
    script = tmp_path / 'a.py'
    script.write_text(text, encoding='utf-8')
    before = rust.read_bytes()

    assert run('from-text', script, '-o', rust) == 0

    assert rust.read_bytes() == before
    assert f'skipped {rust}: a Rust notebook' in capsys.readouterr().out
