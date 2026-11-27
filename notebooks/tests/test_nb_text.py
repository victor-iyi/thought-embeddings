"""`nb.py from-text` and `to-text`: the jupytext percent round trip."""

import pathlib
from collections.abc import Callable

import nb
import pytest
from nbtools.cells import is_bootstrap, read_notebook, stamp_text

pytest.importorskip('jupytext')

type NotebookFactory = Callable[..., pathlib.Path]


def run(*arguments: str | pathlib.Path) -> int:
    return nb.main([str(argument) for argument in arguments])


def test_text_round_trip_keeps_cells_and_magics(tmp_path: pathlib.Path, make_notebook: NotebookFactory) -> None:
    written = '%%writefile notes.txt\nfirst line\n  second line'
    shell = '%%bash\nfor name in a b; do\n  echo "$name"\ndone'
    python = 'import polars as pl\n!echo done\n%time pl.DataFrame()'
    original = make_notebook(
        tmp_path / 'a.ipynb',
        extra=[('markdown', 'Some *text*.'), ('code', written), ('code', shell), ('code', python)],
    )
    script = tmp_path / 'a.py'

    assert run('to-text', original, '-o', script) == 0
    assert run('from-text', script, '-o', tmp_path / 'b.ipynb') == 0

    before = [(cell.cell_type, cell.source) for cell in read_notebook(original).cells]
    after = [(cell.cell_type, cell.source) for cell in read_notebook(tmp_path / 'b.ipynb').cells]
    assert after == before


def test_from_text_stamps_the_notebook(tmp_path: pathlib.Path) -> None:
    script = tmp_path / 'a.py'
    script.write_text('# %% [markdown]\n# # Title\n\n# %%\nthe_colab.setup()\n\n# %%\nprint(1)\n', encoding='utf-8')

    assert run('from-text', script, '-o', tmp_path / 'a.ipynb') == 0

    cells = read_notebook(tmp_path / 'a.ipynb').cells
    assert cells[0].cell_type == 'markdown'
    assert is_bootstrap(cells[1])
    assert cells[2].source == 'the_colab.setup()'
    assert stamp_text((tmp_path / 'a.ipynb').read_text(encoding='utf-8')) == (tmp_path / 'a.ipynb').read_text(
        encoding='utf-8'
    )


def test_to_text_prints_the_script_when_no_output_is_given(
    tmp_path: pathlib.Path, make_notebook: NotebookFactory, capsys: pytest.CaptureFixture[str]
) -> None:
    path = make_notebook(tmp_path / 'a.ipynb')

    assert run('to-text', path) == 0

    assert '# %%' in capsys.readouterr().out
