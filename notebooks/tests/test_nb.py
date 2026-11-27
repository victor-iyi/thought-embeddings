"""`nb.py stamp`, the text round trip and `to-explicit`."""

import json
import os
import pathlib
import subprocess
import sys
import tempfile
from collections.abc import Callable
from typing import Final

import nb
import nbformat
import pytest
from IPython.core.inputtransformer2 import TransformerManager
from nbtools import routing
from nbtools.cells import bootstrap_source, cell_id, is_bootstrap, read_notebook, stamp_text

type NotebookFactory = Callable[..., pathlib.Path]


def run(*arguments: str | pathlib.Path) -> int:
    return nb.main([str(argument) for argument in arguments])


def messy_notebook(path: pathlib.Path) -> pathlib.Path:
    """A notebook as an editor leaves it: outputs, counts, run metadata, a stale kernel, Colab form keys."""
    notebook = nbformat.v4.new_notebook()
    header = nbformat.v4.new_markdown_cell('# Title')
    form = nbformat.v4.new_code_cell(
        'n = 3  #@param {type:"integer"}', metadata={'cellView': 'form', 'title': 'Settings'}
    )
    form.outputs = [nbformat.v4.new_output('stream', name='stdout', text='3\n')]
    form.execution_count = 7
    form.metadata['execution'] = {'iopub.execute_input': 'yesterday'}
    form.metadata['collapsed'] = True
    notebook.cells = [header, form]
    notebook.metadata = {
        'kernelspec': {'name': 'julia', 'display_name': 'Julia', 'language': 'julia'},
        'language_info': {'name': 'python', 'version': '3.9.1'},
        'colab': {'provenance': [], 'gpuType': 'T4'},
        'accelerator': 'GPU',
        'widgets': {'state': {}},
    }
    notebook.nbformat_minor = 4
    nbformat.write(notebook, path)

    return path


def test_stamp_is_a_no_op_the_second_time(tmp_path: pathlib.Path) -> None:
    path = messy_notebook(tmp_path / 'a.ipynb')
    assert run('stamp', path) == 0
    first = path.read_bytes()

    assert run('stamp', path) == 0

    assert path.read_bytes() == first


def test_stamp_reports_unchanged_for_a_stamped_notebook(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = messy_notebook(tmp_path / 'a.ipynb')
    run('stamp', path)
    capsys.readouterr()

    run('stamp', path)

    assert capsys.readouterr().out.startswith('unchanged')


def test_stamp_writes_the_bootstrap_cell_second_from_its_source(tmp_path: pathlib.Path) -> None:
    path = messy_notebook(tmp_path / 'a.ipynb')

    run('stamp', path)

    cells = read_notebook(path).cells
    assert is_bootstrap(cells[1])
    assert cells[1].source == bootstrap_source()
    assert cells[1].source.startswith('# the:bootstrap')


def test_stamp_replaces_a_stale_bootstrap_and_moves_a_misplaced_one(tmp_path: pathlib.Path) -> None:
    path = messy_notebook(tmp_path / 'a.ipynb')
    notebook = read_notebook(path)
    notebook.cells.append(nbformat.v4.new_code_cell('# the:bootstrap - an old version\nprint(1)'))
    nbformat.write(notebook, path)

    run('stamp', path)

    cells = read_notebook(path).cells
    assert [index for index, cell in enumerate(cells) if is_bootstrap(cell)] == [1]
    assert cells[1].source == bootstrap_source()


def test_stamp_strips_outputs_counts_and_run_metadata_but_keeps_colab_form_keys(tmp_path: pathlib.Path) -> None:
    path = messy_notebook(tmp_path / 'a.ipynb')

    run('stamp', path)

    notebook = read_notebook(path)
    form = notebook.cells[2]
    assert form.outputs == []
    assert form.execution_count is None
    assert 'execution' not in form.metadata
    assert 'collapsed' not in form.metadata
    assert form.metadata['cellView'] == 'form'
    assert form.metadata['title'] == 'Settings'
    assert notebook.metadata['colab'] == {'provenance': [], 'gpuType': 'T4'}
    assert notebook.metadata['accelerator'] == 'GPU'


def test_stamp_takes_a_rust_language_mark_off_a_cell_and_keeps_the_editors_other_keys(
    tmp_path: pathlib.Path, make_notebook: NotebookFactory
) -> None:
    path = make_notebook(tmp_path / 'a.ipynb', extra=[('code', 'x = 1'), ('code', 'y = 2'), ('code', 'z = 3')])
    notebook = read_notebook(path)
    notebook.cells[3].metadata['vscode'] = {'languageId': 'rust', 'other': 1}
    notebook.cells[4].metadata['vscode'] = {'languageId': 'rust'}
    notebook.cells[5].metadata['vscode'] = {'languageId': 'python'}
    nbformat.write(notebook, path, version=nbformat.NO_CONVERT)

    assert nb.main(['stamp', str(path)]) == 0

    cells = read_notebook(path).cells
    assert dict(cells[3].metadata) == {'vscode': {'other': 1}}
    assert dict(cells[4].metadata) == {}
    assert dict(cells[5].metadata) == {'vscode': {'languageId': 'python'}}


def test_stamp_normalises_the_kernelspec_and_the_format_version(tmp_path: pathlib.Path) -> None:
    path = messy_notebook(tmp_path / 'a.ipynb')

    run('stamp', path)

    notebook = read_notebook(path)
    assert notebook.metadata['kernelspec'] == {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    assert notebook.metadata['language_info'] == {'name': 'python'}
    assert 'widgets' not in notebook.metadata
    assert (notebook.nbformat, notebook.nbformat_minor) == (4, 5)
    nbformat.validate(notebook)


def test_stamp_gives_every_cell_a_unique_id_that_follows_its_content(tmp_path: pathlib.Path) -> None:
    path = messy_notebook(tmp_path / 'a.ipynb')
    run('stamp', path)
    before = [cell.id for cell in read_notebook(path).cells]

    notebook = read_notebook(path)
    notebook.cells[2].source += '\nprint(1)'
    nbformat.write(notebook, path)
    run('stamp', path)
    after = [cell.id for cell in read_notebook(path).cells]

    assert len(set(before)) == len(before)
    assert before[:2] == after[:2]
    assert before[2] != after[2]
    assert after[2] == cell_id(2, read_notebook(path).cells[2])


def test_stamp_accepts_a_folder_and_skips_checkpoints(tmp_path: pathlib.Path) -> None:
    (tmp_path / 'sub').mkdir()
    messy_notebook(tmp_path / 'sub' / 'a.ipynb')
    (tmp_path / '.ipynb_checkpoints').mkdir()
    skipped = messy_notebook(tmp_path / '.ipynb_checkpoints' / 'a-checkpoint.ipynb')
    before = skipped.read_bytes()

    assert run('stamp', tmp_path) == 0

    assert skipped.read_bytes() == before
    assert is_bootstrap(read_notebook(tmp_path / 'sub' / 'a.ipynb').cells[1])


def test_stamp_text_of_a_stamped_notebook_is_itself(tmp_path: pathlib.Path, make_notebook: NotebookFactory) -> None:
    path = make_notebook(tmp_path / 'good.ipynb')

    assert stamp_text(path.read_text(encoding='utf-8')) == path.read_text(encoding='utf-8')


REPO: Final = pathlib.Path(__file__).resolve().parents[2]

ROUTER: Final = routing.rules(REPO)
"""The host package's routing rules, as the bridge and `nb.py` both use them."""

ROUTING_CELLS: Final = (
    ('x = 1', True),
    ('import polars as pl\nprint(pl.__version__)', True),
    ('!echo hi', True),
    ('%time x = 1', True),
    ('%%time\nx = 1', True),
    ('%%capture out\nprint(1)', True),
    ('%%latex\nx^2', True),
    ('the_colabx = 1', True),
    ('    x = 1\n    y = 2', True),
    ('# the:bootstrap - the same cell\nimport os', False),
    ('import the_colab', False),
    ('x = 1\nsession = the_colab.setup()', False),
    ('%%host\nprint(1)', False),
    ('%%writefile notes.txt\nhello', False),
    ('%%html\n<b>x</b>', False),
    ('%%bash\nls', False),
    ('%%markdown\n# hi', False),
    ('%bridge status', False),
    ('\n%%writefile notes.txt\nhello', False),
    ('\n\n%%bash\nls', False),
    ('  \n%%host\nprint(1)', False),
    ('\n# the:bootstrap - the same cell\nimport os', False),
    ('\n%bridge status', False),
    ('  %%bash\n  ls', False),
    ('', False),
    ('   \n', False),
)
"""Cells with where the bridge puts them, blank first lines and indents included."""


def routed_by_ipython(source: str) -> bool:
    """Whether a real IPython input pipeline with the bridge's transform appended sends the cell to the child."""
    manager = TransformerManager()
    manager.cleanup_transforms.append(lambda lines: ROUTER.route(lines, 'routed', True))

    return "run_cell_magic('the'" in manager.transform_cell(source)


@pytest.mark.parametrize(('source', 'routed'), ROUTING_CELLS)
def test_the_tool_routes_a_cell_as_ipython_with_the_bridge_does(source: str, routed: bool) -> None:
    assert routed_by_ipython(source) is routed

    assert (routing.routed_magic(source, ROUTER) is not None) is routed


def test_an_explicit_cell_is_not_routed_again() -> None:
    assert routing.routed_magic('%%the\nx = 1', ROUTER) is None


def test_the_bootstrap_cell_starts_with_the_marker_the_bridge_keeps_on_the_host() -> None:
    assert bootstrap_source().startswith(ROUTER.BOOTSTRAP_MARKER)


def test_explicit_form_puts_the_magic_on_its_own_first_line() -> None:
    assert routing.explicit_source('x = 1\ny = 2', ROUTER) == '%%the\nx = 1\ny = 2'
    assert routing.explicit_source('%%time\nx = 1', ROUTER) == '%%the\n%%time\nx = 1'


def test_explicit_form_leaves_host_cells_and_already_explicit_cells_alone() -> None:
    for source in ('%%the\nx = 1', '%%host\nx = 1', '%%bash\nls', 'the_colab.setup()'):
        assert routing.explicit_source(source, ROUTER) == source


def test_stamp_drops_the_blank_lines_and_indent_ipython_would_drop(tmp_path: pathlib.Path) -> None:
    path = messy_notebook(tmp_path / 'a.ipynb')
    notebook = read_notebook(path)
    notebook.cells += [
        nbformat.v4.new_code_cell('\n\n%%writefile notes.txt\nhello'),
        nbformat.v4.new_code_cell('  x = 1\n  y = 2'),
    ]
    nbformat.write(notebook, path)

    run('stamp', path)

    sources = [cell.source for cell in read_notebook(path).cells]
    assert sources[-2:] == ['%%writefile notes.txt\nhello', 'x = 1\ny = 2']


def test_to_explicit_keeps_a_host_magic_after_a_blank_first_line_on_the_host(tmp_path: pathlib.Path) -> None:
    path = messy_notebook(tmp_path / 'a.ipynb')
    notebook = read_notebook(path)
    notebook.cells.append(nbformat.v4.new_code_cell('\n%%writefile notes.txt\nhello'))
    nbformat.write(notebook, path)

    assert run('to-explicit', path, '-o', tmp_path / 'out') == 0

    sources = [cell.source for cell in read_notebook(tmp_path / 'out' / 'a.ipynb').cells]
    assert '%%writefile notes.txt\nhello' in sources
    assert not any(source.startswith('%%the\n\n') for source in sources)


def test_to_explicit_copies_a_nested_tree_and_marks_only_routed_cells(
    tmp_path: pathlib.Path, make_notebook: NotebookFactory
) -> None:
    source = tmp_path / 'src'
    make_notebook(
        source / 'python' / 'walkthroughs' / 'one.ipynb',
        extra=[('code', 'x = 1'), ('code', '%%time\ny = 2'), ('code', '%%host\nprint(1)'), ('markdown', 'text')],
    )
    make_notebook(source / 'two.ipynb', extra=[('code', '%%bash\nls')])
    output = tmp_path / 'out'

    assert run('to-explicit', source, '-o', output) == 0

    one = read_notebook(output / 'python' / 'walkthroughs' / 'one.ipynb').cells
    sources = [cell.source for cell in one]
    assert '%%the\nx = 1' in sources
    assert '%%the\n%%time\ny = 2' in sources
    assert '%%host\nprint(1)' in sources
    assert one[1].source == bootstrap_source()
    assert one[2].source == "the_colab.setup(workspace='demo')"
    assert 'text' in sources
    two = [cell.source for cell in read_notebook(output / 'two.ipynb').cells]
    assert '%%bash\nls' in two
    assert not any(source.startswith('%%the') for source in two)


def test_to_explicit_is_idempotent_and_leaves_the_source_alone(
    tmp_path: pathlib.Path, make_notebook: NotebookFactory
) -> None:
    source = tmp_path / 'src'
    original = make_notebook(source / 'one.ipynb', extra=[('code', 'x = 1')])
    before = original.read_bytes()
    run('to-explicit', source, '-o', tmp_path / 'out')
    first = (tmp_path / 'out' / 'one.ipynb').read_bytes()

    run('to-explicit', tmp_path / 'out', '-o', tmp_path / 'again')

    assert original.read_bytes() == before
    assert (tmp_path / 'again' / 'one.ipynb').read_bytes() == first


def test_to_explicit_accepts_a_single_notebook(tmp_path: pathlib.Path, make_notebook: NotebookFactory) -> None:
    path = make_notebook(tmp_path / 'one.ipynb', extra=[('code', 'x = 1')])

    assert run('to-explicit', path, '-o', tmp_path / 'out') == 0

    assert '%%the\nx = 1' in [cell.source for cell in read_notebook(tmp_path / 'out' / 'one.ipynb').cells]


def test_stamped_notebook_file_is_valid_json_with_a_closing_newline(tmp_path: pathlib.Path) -> None:
    path = messy_notebook(tmp_path / 'a.ipynb')

    run('stamp', path)

    text = path.read_text(encoding='utf-8')
    assert text.endswith('}\n')
    assert json.loads(text)['nbformat_minor'] == 5


def test_the_script_runs_as_a_program_from_any_folder_and_lists_its_subcommands(tmp_path: pathlib.Path) -> None:
    script = pathlib.Path(nb.__file__)

    done = subprocess.run(
        [sys.executable, str(script), '--help'], capture_output=True, text=True, cwd=tmp_path, check=False
    )

    assert done.returncode == 0
    for command in ('stamp', 'check', 'from-text', 'to-text', 'to-explicit', 'lock', 'bundle-source'):
        assert command in done.stdout


def test_the_help_prints_the_route_magic_as_it_is_typed(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        nb.main(['--help'])

    out = ' '.join(capsys.readouterr().out.split())
    assert 'copy notebooks with `%%the` on every cell' in out


def test_the_tests_run_with_no_dotenv_no_tier_and_a_throwaway_store() -> None:
    assert os.environ['THE_NO_DOTENV'] == '1'
    assert os.environ['THE_STORE_REMOTE'] == ''
    store = pathlib.Path(os.environ['THE_STORE'])
    assert store.is_absolute()
    assert store.resolve().is_relative_to(pathlib.Path(tempfile.gettempdir()).resolve())
    assert not store.resolve().is_relative_to(REPO.resolve())


def test_the_tests_run_with_no_colab_marker_from_the_host() -> None:
    assert not {'COLAB_RELEASE_TAG', 'COLAB_NOTEBOOK_ID'} & os.environ.keys()


@pytest.mark.needs_the
def test_the_default_store_of_the_package_is_the_throwaway_one() -> None:
    import the  # noqa: PLC0415 - only this test needs the package

    assert the.Store().root.resolve() == pathlib.Path(os.environ['THE_STORE']).resolve()
