"""Tests that every script in `examples/` runs and shows what its docstring promises."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


def run_example(name: str, tmp_path: Path, *args: str) -> str:
    """Runs one example from an unrelated folder, with any default store redirected into `tmp_path`.

    Args:
        name (str): The example's file name.
        tmp_path (Path): A scratch directory; also the working directory.
        *args (str): Command-line arguments for the example.

    Returns:
        str: The example's standard output.

    """
    env = os.environ | {'ZTE_STORE': str(tmp_path / 'default-store')}
    env.pop('ZTE_STORE_REMOTE', None)
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / name), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize('name', sorted(path.name for path in EXAMPLES.glob('*.py')))
def test_every_example_runs(tmp_path: Path, name: str) -> None:
    """Each example exits cleanly from any folder and never touches the default store."""
    run_example(name, tmp_path)
    assert not (tmp_path / 'default-store').exists()


def test_store_basics_creates_then_hits(tmp_path: Path) -> None:
    """The basics example stores once, then serves the same recipe from the store, into the root it is given."""
    out = run_example('store_basics.py', tmp_path, '--root', str(tmp_path / 'kept'))
    assert 'first put:     created' in out
    assert 'same recipe:   hit' in out
    assert (tmp_path / 'kept').is_dir()


def test_remote_tier_fetches_on_the_second_machine(tmp_path: Path) -> None:
    """The remote example's second store fetches the artifact rather than producing it."""
    out = run_example('remote_tier.py', tmp_path)
    assert 'cloud put:     fetched' in out
    assert 'cloud again:   hit' in out
