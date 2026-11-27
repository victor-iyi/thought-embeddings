"""Runtime facts: the CUDA version cudarc will see, `nvidia-smi` readings, the triple, and the card's two renderings."""

import os
import pathlib
import stat
import sys

import pytest
from the_colab import runtime

REPO = pathlib.Path(__file__).resolve().parents[3]

SMI = """0, Tesla T4, 37, 1024, 15360, 27.53, 61, 580.126.20
1, NVIDIA L4, [N/A], 0, 23034, [N/A], 40, 580.126.20
"""
"""Two `nvidia-smi --query-gpu` lines in the order `SMI_FIELDS` names, the second with fields the GPU cannot report."""

NVCC = """#!/bin/sh
echo 'nvcc: NVIDIA (R) Cuda compiler driver'
echo 'Copyright (c) 2005-2026 NVIDIA Corporation'
echo 'Built on Wed_Aug_20_01:58:59_PM_PDT_2026'
echo 'Cuda compilation tools, release 13.0, V13.0.88'
echo 'Build cuda_13.0.r13.0/compiler.36424714_0'
"""
"""A stand-in `nvcc` that prints what CUDA 13.0's prints."""


@pytest.mark.parametrize(('version', 'code'), [('13.0', '13000'), ('12.8', '12080'), ('11.4', '11040')])
def test_cuda_code_is_the_value_cudarc_parses(version: str, code: str) -> None:
    """The cudarc build script accepts `CUDARC_CUDA_VERSION` as major, '0', minor, '0'."""
    assert runtime.Cuda(version, None, 'test').code == code


def test_cuda_version_comes_from_nvcc_and_its_toolkit_root(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The version is what `nvcc --version` reports, and `CUDA_PATH` is the folder above its `bin/`."""
    nvcc = tmp_path / 'cuda' / 'bin' / 'nvcc'
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text(NVCC, encoding='utf-8')
    nvcc.chmod(nvcc.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv('PATH', f'{nvcc.parent}{os.pathsep}{os.environ["PATH"]}')
    monkeypatch.delenv(runtime.CUDA_VERSION_ENV, raising=False)

    found = runtime.cuda_toolkit()

    assert found is not None
    assert (found.version, found.code, found.root) == ('13.0', '13000', tmp_path / 'cuda')


def test_a_named_cuda_version_wins_over_nvcc(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CPU runtime building for a GPU one names the version; nothing is guessed."""
    monkeypatch.setenv(runtime.CUDA_VERSION_ENV, '12.8')

    found = runtime.cuda_toolkit()

    assert found is not None
    assert (found.version, found.source) == ('12.8', runtime.CUDA_VERSION_ENV)


def test_a_malformed_cuda_version_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """'13' or '13.0.88' is not what cudarc reads; it is refused, never trimmed."""
    monkeypatch.setenv(runtime.CUDA_VERSION_ENV, '13.0.88')

    with pytest.raises(ValueError, match=runtime.CUDA_VERSION_ENV):
        runtime.cuda_toolkit()


def test_smi_readings_are_parsed_into_the_sample_shape() -> None:
    """Memory in bytes, utilisation 0..1, watts, Celsius; '[N/A]' becomes None."""
    readings, driver = runtime.parse_smi(SMI)

    assert driver == '580.126.20'
    assert readings[0] == {
        'index': 0,
        'name': 'Tesla T4',
        'util': 0.37,
        'mem_used': 1024 << 20,
        'mem_total': 15360 << 20,
        'power_w': 27.53,
        'temp_c': 61.0,
    }
    assert (readings[1]['util'], readings[1]['power_w']) == (None, None)


def test_the_triple_names_this_host() -> None:
    """The triple is derived without rustc and matches the host's OS."""
    triple = runtime.triple()

    expected = {'darwin': 'apple-darwin', 'linux': 'unknown-linux-gnu'}.get(sys.platform, sys.platform)
    assert triple.endswith(expected)


def test_facts_read_this_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """The probes run here and give a card with every machine row; without Colab's marks the machine is not Colab."""
    monkeypatch.delenv('COLAB_RELEASE_TAG', raising=False)
    monkeypatch.delitem(sys.modules, 'google.colab', raising=False)

    found = runtime.facts(REPO)

    rows = dict(runtime.describe(found))

    assert found.cores >= 1
    assert found.disk_free > 0
    assert set(rows) >= {
        'gpu',
        'driver',
        'cuda toolkit',
        'cores',
        'ram',
        'disk free',
        'glibc',
        'python (host)',
        'rustc',
    }
    assert not found.colab


def test_card_text_is_aligned_and_html_is_escaped() -> None:
    """Plain text lines up the values; HTML escapes what it shows."""
    rows = [('gpu', 'T4 <16 GiB>'), ('session id', 'x&y')]

    text = runtime.card_text(rows)
    page = runtime.card_html(rows)

    assert text.splitlines() == ['gpu         T4 <16 GiB>', 'session id  x&y']
    assert 'T4 &lt;16 GiB&gt;' in page
    assert 'x&amp;y' in page


@pytest.mark.parametrize(('count', 'shown'), [(None, 'unknown'), (512, '512 B'), (13 << 30, '13.0 GiB')])
def test_size_is_short_and_human(count: int | None, shown: str) -> None:
    """Bytes read as a short figure."""
    assert runtime.size(count) == shown
