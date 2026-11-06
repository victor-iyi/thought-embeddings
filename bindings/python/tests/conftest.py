"""Shared fixtures: the tiny ZuCo-shaped corpus committed beside the tests, and the logging bridge."""

from pathlib import Path

import pytest

import zte

# Written by `cargo run -p zte-ingest --example zuco_fixture -- bindings/python/tests/fixtures/zuco`; that example's
# docstring gives the formula behind every sample, which the tests check value for value.
CORPUS = Path(__file__).resolve().parent / 'fixtures' / 'zuco'


@pytest.fixture(scope='session')
def forwarded_logging() -> None:
    """Installs zte's logging, forwarding Rust events to Python's `logging`, once for the whole test session."""
    zte.init_logging()


@pytest.fixture
def store(tmp_path: Path) -> zte.Store:
    """A fresh store in a scratch directory.

    Args:
        tmp_path (Path): pytest's per-test scratch directory.

    Returns:
        zte.Store: An empty store.

    """
    return zte.Store(tmp_path / 'store')
