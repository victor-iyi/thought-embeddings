"""Tests for `thought_embeddings.init_logging`: the Rust crates' events reach Python's `logging`."""

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import CORPUS

import thought_embeddings


def test_rust_events_reach_the_package_logger_with_their_fields(
    forwarded_logging: None, store: thought_embeddings.Store, caplog: pytest.LogCaptureFixture
) -> None:
    """A build logs its start and its summary at INFO under `thought_embeddings.ingest.engine`, fields attached to the record."""
    with caplog.at_level(logging.INFO, logger='thought_embeddings'):
        thought_embeddings.ingest.build(store, 'zuco1', CORPUS, jobs=1)

    records = [record for record in caplog.records if record.name == 'thought_embeddings.ingest.engine']
    messages = [record.getMessage() for record in records]
    assert any(message.startswith('building') for message in messages), messages
    assert any(message.startswith('dataset built') for message in messages), messages
    start = next(record for record in records if record.getMessage().startswith('building'))
    assert start.levelno == logging.INFO
    assert start.the_fields['units'] == '2'  # type: ignore[attr-defined]
    assert start.the_target == 'the_ingest::engine'  # type: ignore[attr-defined]


def test_a_second_call_changes_nothing(forwarded_logging: None) -> None:
    """`init_logging` is idempotent: once installed, later calls return False."""
    assert thought_embeddings.init_logging() is False
    assert thought_embeddings.init_logging('DEBUG', forward=False) is False


def test_an_unknown_level_is_a_value_error() -> None:
    """A level outside the closed set is refused before anything is installed."""
    with pytest.raises(ValueError, match='unknown level'):
        thought_embeddings.init_logging('LOUD')  # type: ignore[arg-type]


@pytest.mark.parametrize(('level', 'expected'), [('DEBUG', True), ('INFO', False)])
def test_the_requested_level_is_the_level_forwarded(tmp_path: Path, level: str, expected: bool) -> None:
    """`init_logging('DEBUG')` forwards thought_embeddings's DEBUG events; the default INFO does not (a fresh process for each)."""
    source = tmp_path / 'source.bin'
    source.write_bytes(b'thought_embeddings')
    script = (
        'import logging, sys, thought_embeddings\n'
        'logging.basicConfig(level=logging.DEBUG, stream=sys.stdout, format="%(levelname)s %(message)s")\n'
        f'thought_embeddings.init_logging({level!r})\n'
        f'thought_embeddings.Store({str(tmp_path / "store")!r}).fingerprint({str(source)!r})\n'
    )
    environment = {name: value for name, value in os.environ.items() if name != 'THE_LOG'}
    result = subprocess.run(
        [sys.executable, '-c', script], capture_output=True, text=True, check=True, env=environment, timeout=60
    )

    assert ('DEBUG fingerprinted a source' in result.stdout) is expected, result.stdout
