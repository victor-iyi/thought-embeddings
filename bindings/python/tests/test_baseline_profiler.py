"""Tests for `tools/baseline/profile_python.py`, the Python-baseline profiler, in the parts that need no `zte` or torch.

The profiler runs inside the frozen Python `zte` environment; its argument handling, batch-shape helpers and report
writing are plain Python, so they are tested here, where CI runs, by loading the script from its path.
"""

import doctest
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Final

import pytest

SCRIPT: Final[Path] = Path(__file__).resolve().parents[3] / 'tools' / 'baseline' / 'profile_python.py'
"""The profiler script under test."""


@pytest.fixture(scope='module')
def profiler() -> ModuleType:
    """The profiler script, imported as a module without running it.

    Returns:
        ModuleType: The loaded `profile_python` module.
    """
    spec = importlib.util.spec_from_file_location('profile_python', SCRIPT)

    assert spec is not None and spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def test_synthetic_lengths_are_seeded_and_inside_the_observed_range(profiler: ModuleType) -> None:
    """The same seed draws the same lengths, all within ZAB SR's 3-43 words; another seed draws others."""
    lengths = profiler.synthetic_lengths(400, seed=7)

    assert len(lengths) == 400
    assert lengths == profiler.synthetic_lengths(400, seed=7)
    assert lengths != profiler.synthetic_lengths(400, seed=8)

    shortest, longest = profiler.SYNTHETIC_WORDS

    assert (shortest, longest) == (3, 43)
    assert min(lengths) >= shortest and max(lengths) <= longest
    assert {shortest, longest} <= set(lengths), 'both bounds are drawn: the range is inclusive'
    assert profiler.synthetic_lengths(0, seed=1) == []


def test_real_lengths_count_words_per_sentence_in_first_seen_order(profiler: ModuleType, tmp_path: Path) -> None:
    """Each sentence's length is the number of its rows; sentences keep the order their first word appears in."""
    table = tmp_path / 'words.csv'
    table.write_text('sentence_idx,word\n4,a\n4,b\n1,c\n4,d\n2,e\n2,f\n', encoding='utf-8')

    assert profiler.real_lengths(table) == [3, 1, 2]

    table.write_text('sentence,word\n0,a\n', encoding='utf-8')

    with pytest.raises(KeyError, match='sentence_idx'):
        profiler.real_lengths(table)


def test_the_zte_root_comes_from_the_environment_else_beside_the_repository(
    profiler: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`$THE_ZTE_ROOT` names the repository (with `~` expanded); without it, it is `zte` beside this repository."""
    monkeypatch.delenv(profiler.ZTE_ROOT_ENV, raising=False)

    assert profiler.default_zte_root() == SCRIPT.parents[2].parent / 'zte'

    monkeypatch.setenv(profiler.ZTE_ROOT_ENV, str(Path('~') / 'elsewhere' / 'zte'))

    assert profiler.default_zte_root() == Path.home() / 'elsewhere' / 'zte'


def test_only_the_frontend_probe_requires_the_zte_repository(
    profiler: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ingest probe runs without the repository; the frontend and `all` probes refuse a missing one."""
    missing = tmp_path / 'no-zte'
    monkeypatch.setenv(profiler.ZTE_ROOT_ENV, str(missing))

    arguments = profiler.parse_arguments(['--probe', 'ingest'])

    assert (arguments.probe, arguments.zte_root, arguments.sentences, arguments.steps) == ('ingest', missing, 128, 10)

    for probe in ('frontend', 'all'):
        with pytest.raises(SystemExit):
            profiler.parse_arguments(['--probe', probe])

    missing.mkdir()

    assert profiler.parse_arguments(['--probe', 'frontend', '--zte-root', str(missing)]).zte_root == missing


@pytest.mark.parametrize('argv', [['--probe', 'everything'], ['--device', 'tpu'], ['--steps', 'many']])
def test_invalid_arguments_are_refused(profiler: ModuleType, argv: list[str]) -> None:
    """A probe or device outside its closed set, or a non-integer count, stops with a usage error."""
    with pytest.raises(SystemExit):
        profiler.parse_arguments(argv)


def test_the_ingest_probe_without_a_file_reports_why_it_skipped(
    profiler: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no `--mat` the report says the probe was skipped and why; it is printed and written identically."""
    out = tmp_path / 'reports' / 'python.json'

    profiler.main(['--probe', 'ingest', '--out', str(out)])

    printed = capsys.readouterr().out
    report = json.loads(out.read_text(encoding='utf-8'))

    assert json.loads(printed) == report
    assert report['ingest'] == {'skipped': 'pass --mat <results*.mat> to time the loader'}
    assert 'frontend' not in report
    assert set(report['machine']) == {'platform', 'machine', 'processor', 'python'}
    assert report['measured_unix_ms'] > 0


# Measured in a fresh interpreter: in this one, an earlier test's peak can already sit above the allocation below,
# which would hide it from a high-water mark.
PEAK_PROBE: Final[str] = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location('profile_python', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
before = module.peak_rss_mib()
block = b'\\x01' * (256 << 20)
print(json.dumps([before, module.peak_rss_mib()]))
"""
"""Prints the peak RSS in MiB before and after touching a 256 MiB allocation, as JSON."""


def test_peak_resident_memory_is_reported_in_mib(profiler: ModuleType) -> None:
    """Touching 256 MiB raises the peak by about 256 in the reported unit, so the unit is MiB on this platform."""
    assert profiler.peak_rss_mib() > 0

    probe = subprocess.run(
        [sys.executable, '-c', PEAK_PROBE, str(SCRIPT)], capture_output=True, text=True, check=True, timeout=60
    )

    before, after = json.loads(probe.stdout)

    # A fresh interpreter peaks at tens of MiB: a KiB or byte mix-up lands far outside this range.
    assert 1 < before < 4096, before

    # The peak is a high-water mark: start-up may already have peaked above the resident size the block lands on, so
    # the rise can be less than 256. Holding 256 MiB still lifts the peak to at least 256, and to at most 256 above it.
    assert 256 <= after <= before + 256 + 64, (before, after)


def test_every_example_in_the_profiler_runs(profiler: ModuleType) -> None:
    """The profiler's `>>>` examples run and print what they show (the ones needing real files are skipped)."""
    results = doctest.testmod(profiler)

    assert results.failed == 0
    assert results.attempted > 0
