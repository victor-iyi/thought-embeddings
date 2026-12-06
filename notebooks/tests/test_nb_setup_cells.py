"""The setup cell every Python notebook opens with: what it runs exists, and a failure in it stops "Run all"."""

import pathlib
import re

from IPython.core.interactiveshell import InteractiveShell
from nbtools.cells import BOOTSTRAP_CELL, WORKSPACE_LINES

NOTEBOOKS = pathlib.Path(__file__).resolve().parents[1]
"""The `notebooks` folder: `.workspace/notebooks` in a cell names it."""


def test_every_file_the_bootstrap_cell_runs_is_in_the_workspace() -> None:
    for path in re.findall(r'\.workspace/notebooks/(\S+)', BOOTSTRAP_CELL):
        assert (NOTEBOOKS / path).is_file(), path


def test_the_bootstrap_cell_runs_an_ipy_file_so_its_error_stops_the_notebook() -> None:
    runs = [line for line in BOOTSTRAP_CELL.splitlines() if line.startswith('%run')]

    assert runs
    assert all(line.endswith('.ipy') for line in runs)


def test_an_error_in_a_run_ipy_file_fails_the_cell_where_a_py_file_would_not(tmp_path: pathlib.Path) -> None:
    for suffix in ('.ipy', '.py'):
        (tmp_path / f'stop{suffix}').write_text("raise RuntimeError('stopped')\n", encoding='utf-8')

    shell = InteractiveShell.instance()
    try:
        through_ipy = shell.run_cell(f'%run {tmp_path / "stop.ipy"}', silent=True)
        through_py = shell.run_cell(f'%run {tmp_path / "stop.py"}', silent=True)
    finally:
        InteractiveShell.clear_instance()

    assert not through_ipy.success
    assert through_py.success


def test_the_bootstrap_cell_fetches_the_ref_it_names_in_shell_lines() -> None:
    shell = InteractiveShell.instance()
    try:
        code = shell.transform_cell(WORKSPACE_LINES)
    finally:
        InteractiveShell.clear_instance()

    assert "run_line_magic('env', 'THE_REF=main')" in code
    assert '"$THE_REF"' in code
    assert code.count('.system(') == 3
