"""Tests for `init_logging` paths that need a fresh process: stderr output, colour, bad filters and failing loggers."""

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest


def run_python(script: str, tmp_path: Path, **environment: str) -> subprocess.CompletedProcess[str]:
    """Runs `script` in a fresh interpreter with `THE_LOG` and `NO_COLOR` cleared, then `environment` applied.

    Args:
        script (str): The Python source to run; `{store}` and `{source}` are replaced by scratch paths.
        tmp_path (Path): A scratch directory for the store and a small source file.
        **environment (str): Extra environment variables for the child.

    Returns:
        subprocess.CompletedProcess[str]: The finished process, with its stdout and stderr as text.
    """
    source = tmp_path / 'source.bin'
    source.write_bytes(b'thought_embeddings')
    child = {name: value for name, value in os.environ.items() if name not in {'THE_LOG', 'NO_COLOR'}}
    child.update(environment)
    code = script.replace('{store}', repr(str(tmp_path / 'store'))).replace('{source}', repr(str(source)))

    return subprocess.run(
        [sys.executable, '-c', code], check=False, capture_output=True, text=True, env=child, timeout=60
    )


# Logs to stdout through Python, so anything forwarded would show there.
FINGERPRINT = """
import logging, sys, thought_embeddings
logging.basicConfig(level=logging.DEBUG, stream=sys.stdout, format='PY %(levelname)s %(message)s')
print(thought_embeddings.init_logging({arguments}))
thought_embeddings.Store({store}).fingerprint({source})
"""


@pytest.mark.parametrize('color', [False, True])
def test_without_forwarding_events_go_to_stderr_coloured_only_on_request(tmp_path: Path, color: bool) -> None:
    """`forward=False` prints Rust events to stderr, never to Python's logging; `color` alone decides the escapes."""
    script = FINGERPRINT.replace('{arguments}', f"'DEBUG', forward=False, color={color}")
    result = run_python(script, tmp_path)

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[0] == 'True'
    assert 'fingerprinted a source' in result.stderr
    assert 'PY ' not in result.stdout
    assert ('\x1b[' in result.stderr) is color


def test_an_invalid_the_log_filter_is_a_value_error(tmp_path: Path) -> None:
    """A `THE_LOG` that cannot be parsed raises `ValueError` naming the variable, and installs nothing."""
    script = """
import os, thought_embeddings
try:
    thought_embeddings.init_logging()
except ValueError as error:
    print('refused:', error)
del os.environ['THE_LOG']
print('installed:', thought_embeddings.init_logging())
"""

    result = run_python(script, tmp_path, THE_LOG='the_store=[')

    assert result.returncode == 0, result.stderr

    refused, installed = result.stdout.splitlines()

    assert refused.startswith('refused: THE_LOG is not a valid filter'), result.stdout
    assert installed == 'installed: True', 'the refused call must not have installed anything'


def test_a_logger_that_raises_never_stops_the_rust_work(tmp_path: Path) -> None:
    """An exception from the Python logger is reported to `sys.unraisablehook`; the call that logged still returns."""
    script = """
import logging, sys, thought_embeddings

class Broken:
    def isEnabledFor(self, level):
        return True

    def log(self, *args, **kwargs):
        raise RuntimeError('handler exploded')

reported = []
sys.unraisablehook = lambda report: reported.append(type(report.exc_value).__name__)
logging.getLogger = lambda name=None: Broken()
thought_embeddings.init_logging('DEBUG')
key = thought_embeddings.Store({store}).fingerprint({source})
print(len(key), sorted(set(reported)))
"""

    result = run_python(script, tmp_path)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "64 ['RuntimeError']", result.stdout


# A stand-in for every logger: it answers `isEnabledFor` from a threshold and records what reaches `log`.
ASKED_FIRST = """
import logging, thought_embeddings

class Spy:
    asked, logged = [], []

    def isEnabledFor(self, level):
        Spy.asked.append(level)
        return level >= {threshold}

    def log(self, level, message, **kwargs):
        Spy.logged.append((level, sorted(kwargs['extra'])))

logging.getLogger = lambda name=None: Spy()
thought_embeddings.init_logging('DEBUG')
thought_embeddings.Store({store}).fingerprint({source})
print(sorted(set(Spy.asked)), Spy.logged)
"""


@pytest.mark.parametrize(
    ('threshold', 'logged'), [(logging.INFO, '[]'), (logging.DEBUG, "[(10, ['the_fields', 'the_target'])]")]
)
def test_the_logger_is_asked_before_a_record_is_built(tmp_path: Path, threshold: int, logged: str) -> None:
    """An event its logger would drop never reaches `log`: only `isEnabledFor` is called; an enabled one is logged."""
    result = run_python(ASKED_FIRST.replace('{threshold}', str(threshold)), tmp_path)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f'[10] {logged}', result.stdout


def test_trace_forwards_everything_debug_does(tmp_path: Path) -> None:
    """`'TRACE'` is the most detail: a DEBUG event is forwarded under it, with Python's DEBUG level name."""
    script = FINGERPRINT.replace('{arguments}', "'TRACE'")
    result = run_python(script, tmp_path)

    assert result.returncode == 0, result.stderr
    assert 'PY DEBUG fingerprinted a source' in result.stdout, result.stdout


# One INFO event (a sweep that removed something) and one WARN event (a status that met a corrupt manifest).
INFO_AND_WARN = """
import logging, os, sys, thought_embeddings
logging.basicConfig(level=logging.DEBUG, stream=sys.stdout, format='PY %(levelname)s %(message)s')
thought_embeddings.init_logging({level})
store = thought_embeddings.Store({store})
stale = store.root / 'tmp' / 'left-behind'
stale.mkdir()
os.utime(stale, (0, 0))
store.sweep_staging()
key, _ = store.put_bytes('test.note', 'note.txt', b'x')
manifest = store.path(key, 'note.txt').parent / 'manifest.json'
manifest.chmod(0o644)
manifest.write_text('{')
store.status()
"""


@pytest.mark.parametrize(
    ('level', 'info'), [('INFO', True), ('WARNING', False), ('ERROR', False), ('warn', False), ('info', True)]
)
def test_warning_and_its_aliases_forward_warnings_but_not_information(tmp_path: Path, level: str, info: bool) -> None:
    """`'WARNING'`, `'ERROR'` (its alias) and lower-case names forward a WARN event; only INFO forwards an INFO one."""
    result = run_python(INFO_AND_WARN.replace('{level}', repr(level)), tmp_path)

    assert result.returncode == 0, result.stderr
    assert 'PY WARNING unreadable manifest' in result.stdout, result.stdout
    assert ('PY INFO swept staging' in result.stdout) is info, result.stdout


def test_a_level_that_is_none_names_every_level() -> None:
    """An unknown level raises `ValueError` listing the levels before anything is installed, in this process too."""
    import thought_embeddings  # noqa: PLC0415 - imported here so the module's other tests start fresh interpreters

    with pytest.raises(ValueError, match='choose one of TRACE, DEBUG, INFO, WARNING, ERROR'):
        thought_embeddings.init_logging('LOUD')  # type: ignore[arg-type]
