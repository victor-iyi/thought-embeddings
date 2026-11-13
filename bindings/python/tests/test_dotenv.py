"""Tests that importing the package fills the environment from the workspace's `.env`, and only where it is unset."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

PROBE: Final[str] = "import os, thought_embeddings; print(os.environ.get('THE_DATA'))"
"""A child program that imports the package and prints what `THE_DATA` became."""


def run_probe(workspace: Path, probe: str = PROBE, **env: str) -> subprocess.CompletedProcess[str]:
    """Runs `probe` in a child from `workspace`; by default it imports the package and prints its `THE_DATA`.

    Args:
        workspace (Path): The working directory, a scratch workspace.
        probe (str): The program the child runs.
        **env (str): Variables set on top of the cleaned environment.

    Returns:
        subprocess.CompletedProcess[str]: The finished child, its output captured as text.
    """
    clean = {name: value for name, value in os.environ.items() if name not in {'THE_DATA', 'THE_NO_DOTENV'}}

    return subprocess.run(
        [sys.executable, '-c', probe],
        cwd=workspace,
        env=clean | env,
        capture_output=True,
        text=True,
        check=False,
    )


def imported_data(workspace: Path, **env: str) -> str:
    """Imports the package in a child run from `workspace` and returns its `THE_DATA`.

    Args:
        workspace (Path): The working directory, a scratch workspace.
        **env (str): Variables set on top of the cleaned environment.

    Returns:
        str: The child's `THE_DATA`, or `None` as text when unset.
    """
    result = run_probe(workspace, **env)

    assert result.returncode == 0, result.stderr

    return result.stdout.strip()


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A scratch thought-embeddings workspace whose `.env` names a data folder.

    Args:
        tmp_path (Path): pytest's per-test scratch directory.

    Returns:
        Path: The workspace root.
    """
    (tmp_path / 'experiments').mkdir()
    (tmp_path / 'experiments' / 'catalog.toml').write_text('')
    (tmp_path / '.env').write_text(f"# the corpus, outside res/\nTHE_DATA='{tmp_path / 'from-file'}'\n")

    return tmp_path


def test_the_env_file_fills_an_unset_or_empty_variable(workspace: Path) -> None:
    """With `THE_DATA` unset or empty, the import takes it from the workspace's `.env`."""
    assert imported_data(workspace) == str(workspace / 'from-file')
    assert imported_data(workspace, THE_DATA='') == str(workspace / 'from-file')


def test_the_environment_wins_over_the_env_file(workspace: Path) -> None:
    """A variable already set is left as it is."""
    assert imported_data(workspace, THE_DATA='/from/shell') == '/from/shell'


def test_the_no_dotenv_switch_turns_the_file_off(workspace: Path) -> None:
    """A non-empty `THE_NO_DOTENV` leaves the environment untouched."""
    assert imported_data(workspace, THE_NO_DOTENV='1') == 'None'


def test_only_the_prefixed_lines_reach_os_environ(workspace: Path) -> None:
    """A line without the `THE_` prefix, and the `THE_NO_DOTENV` switch, never reach `os.environ`."""
    (workspace / '.env').write_text('DOTENV_TEST_NEVER_SET=x\nTHE_NO_DOTENV=1\n')

    probe = (
        "import os, thought_embeddings; print(os.environ.get('DOTENV_TEST_NEVER_SET'), os.environ.get('THE_NO_DOTENV'))"
    )

    result = run_probe(workspace, probe=probe)

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ['None', 'None']


def test_a_malformed_env_file_fails_the_import_naming_the_file(workspace: Path) -> None:
    """A line that is not `NAME=value` raises `OSError` at import rather than being skipped."""
    (workspace / '.env').write_text('not a pair\n')
    result = run_probe(workspace)

    assert result.returncode != 0
    assert 'OSError' in result.stderr
    assert '.env' in result.stderr
