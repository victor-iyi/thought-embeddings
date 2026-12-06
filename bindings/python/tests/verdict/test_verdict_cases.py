"""Tests for the committed `.npz` fixtures of Verdict: they come from their generator, in the plain readings layout."""

import importlib.util
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Final

import numpy
import pytest

WORKSPACE: Final[Path] = Path(__file__).resolve().parents[4]
"""The workspace holding this package."""

GENERATOR: Final[Path] = WORKSPACE / 'tools' / 'verdict-cases'
"""The folder of the generator: `generate.py` and the sibling modules it imports."""

FIXTURES: Final[Path] = WORKSPACE / 'crates' / 'the-verdict' / 'tests' / 'fixtures'
"""Where the committed fixtures live."""

ARCHIVES: Final[tuple[str, ...]] = ('cases/case-main.npz', 'cases/case-ties.npz', 'npz/readings.npz', 'npz/stored.npz')
"""Every archive the generator writes, by its path under the fixture folder."""

SIBLINGS: Final[tuple[str, ...]] = ('cases', 'npz_fixtures')
"""The modules `generate.py` imports from its own folder."""


@pytest.fixture
def generator(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    """`generate.py` loaded by path, its folder on `sys.path`; its sibling modules leave `sys.modules` afterwards."""
    monkeypatch.syspath_prepend(str(GENERATOR))
    saved = {name: sys.modules.pop(name) for name in SIBLINGS if name in sys.modules}

    try:
        spec = importlib.util.spec_from_file_location('verdict_cases_generate', GENERATOR / 'generate.py')

        assert spec is not None
        assert spec.loader is not None

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        yield module
    finally:
        for name in SIBLINGS:
            sys.modules.pop(name, None)

        sys.modules.update(saved)


def test_the_committed_cases_regenerate_from_their_generator(tmp_path: Path, generator: ModuleType) -> None:
    """The generator writes every committed archive again: the same members, dtypes, shapes and values, NaN included."""
    cases = sys.modules['cases']
    npz_fixtures = sys.modules['npz_fixtures']

    written = generator.write_cases(tmp_path / 'cases', cases.SEED) + npz_fixtures.write(tmp_path / 'npz')

    assert sorted(path.relative_to(tmp_path).as_posix() for path in written) == sorted(ARCHIVES)

    for relative in ARCHIVES:
        with numpy.load(FIXTURES / relative) as committed, numpy.load(tmp_path / relative) as fresh:
            assert committed.files == fresh.files, relative

            for key in committed.files:
                old, new = committed[key], fresh[key]

                assert old.dtype == new.dtype, f'{relative}: {key}'
                assert old.shape == new.shape, f'{relative}: {key}'
                assert numpy.array_equal(old, new, equal_nan=old.dtype.kind == 'f'), f'{relative}: {key}'


def test_no_committed_readings_archive_uses_a_column_prefix() -> None:
    """Every member of the four archives is named plainly: none starts with `meta`."""
    for relative in ARCHIVES:
        with zipfile.ZipFile(FIXTURES / relative) as archive:
            names = archive.namelist()

        assert names, relative
        assert not [name for name in names if name.startswith('meta')], relative
