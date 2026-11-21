"""Tests that every script under `examples/` runs and shows what its docstring promises."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

EXAMPLES: Final[Path] = Path(__file__).resolve().parents[1] / 'examples'
"""The package's runnable examples."""

SCRIPTS: Final[dict[str, Path]] = {path.name: path for path in sorted(EXAMPLES.glob('*/*.py'))}
"""Every example by file name; the folders group them by area, and no two share a name."""

LISTING: Final[Path] = EXAMPLES / 'README.md'
"""The one page that lists every Python example, beside the scripts."""


def run_example(name: str, tmp_path: Path, *args: str) -> str:
    """Runs one example from an unrelated folder, with any default store redirected into `tmp_path`.

    Args:
        name (str): The example's file name.
        tmp_path (Path): A scratch directory; also the working directory.
        *args (str): Command-line arguments for the example.

    Returns:
        str: The example's standard output.
    """
    env = os.environ | {'THE_STORE': str(tmp_path / 'default-store')}
    env.pop('THE_STORE_REMOTE', None)

    result = subprocess.run(
        [sys.executable, str(SCRIPTS[name]), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr

    return result.stdout


CHECKED: Final[frozenset[str]] = frozenset({'ingest_corpus.py', 'read_ir.py', 'remote_tier.py', 'store_basics.py'})
"""Examples whose output a test below checks; each runs once, there."""


@pytest.mark.parametrize('name', sorted(name for name in SCRIPTS if name not in CHECKED))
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
    assert not (tmp_path / 'default-store').exists()


def test_remote_tier_fetches_on_the_second_machine(tmp_path: Path) -> None:
    """The remote example's second store fetches the artifact rather than producing it."""
    out = run_example('remote_tier.py', tmp_path)

    assert 'cloud put:     fetched' in out
    assert 'cloud again:   hit' in out
    assert not (tmp_path / 'default-store').exists()


def test_read_ir_walks_the_fixture_without_naming_its_dataset_format(tmp_path: Path) -> None:
    """The IR example reports the fixture's card, its unmet capability, its epochs and a text found by content id."""
    out = run_example('read_ir.py', tmp_path)

    assert 'dataset:       zuco1 (eeg, natural_reading)' in out
    assert "['neural.trial']" in out
    assert 'fixation  epochs in eeg      4, 12 sample rows, first (3, 105)' in out
    assert "first sentence: 'The cat' (sentence" in out and '= content_id: True' in out
    assert not (tmp_path / 'default-store').exists()


def test_ingest_corpus_reads_every_segment_kind_as_a_view(tmp_path: Path) -> None:
    """The corpus example builds twice with the same index and prints each slot's kind and shape."""
    out = run_example('ingest_corpus.py', tmp_path)

    assert '(rerun gives the same: True)' in out
    assert 'writeable: False' in out
    assert 'segment 0:     slice         (3, 105)' in out
    assert 'segment 1:     other         None' in out
    assert not (tmp_path / 'default-store').exists()


def test_every_example_is_listed_once_beside_the_scripts() -> None:
    """Each script has exactly one row in the table of `examples/README.md`, and the table names no other."""
    rows = [
        line for line in LISTING.read_text(encoding='utf-8').splitlines() if line.startswith('| `') and '.py`' in line
    ]

    listed = sorted(row.split('`')[1] for row in rows)

    assert listed == sorted(SCRIPTS)
