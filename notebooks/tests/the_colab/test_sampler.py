"""The sampler: it reads stage marks incrementally, samples only while a stage is open, and dies with its parent."""

import json
import os
import pathlib
import subprocess
import sys
import time
import uuid

import pytest
from the_colab import sampler

SUPPORT = pathlib.Path(__file__).resolve().parents[2] / 'support'


def _mark(folder: pathlib.Path, event: str, stage: str, **extra: object) -> None:
    """Append one stage mark in the session's `stages.jsonl` shape."""
    mark = {'t': time.time(), 'event': event, 'stage': stage, 'name': 'test', 'labels': {}, **extra}
    with (folder / 'stages.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(mark) + '\n')


def _samples(folder: pathlib.Path) -> list[dict[str, object]]:
    """The readings written so far."""
    path = folder / 'samples.jsonl'

    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []


def _start(folder: pathlib.Path, parent: int, period: float) -> subprocess.Popen[bytes]:
    """Start the sampler as the module's command line starts it."""
    argv = [sys.executable, '-m', 'the_colab.sampler', str(folder), '--parent', str(parent), '--period', str(period)]

    return subprocess.Popen(argv, env={**os.environ, 'PYTHONPATH': str(SUPPORT)})


def test_stages_are_read_incrementally_and_a_half_line_waits(tmp_path: pathlib.Path) -> None:
    """A stage opens on start, closes on stop; a line without its newline is applied once it is complete."""
    stages = sampler.Stages(tmp_path / 'stages.jsonl')
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    _mark(tmp_path, 'start', first)
    with (tmp_path / 'stages.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps({'t': 0, 'event': 'start', 'stage': second})[:20])

    stages.read()
    open_after_half = set(stages.open)
    with (tmp_path / 'stages.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps({'t': 0, 'event': 'start', 'stage': second})[20:] + '\n')

    _mark(tmp_path, 'stop', first, outcome='computed')
    stages.read()

    assert set(open_after_half) == {first}
    assert set(stages.open) == {second}


def test_a_stage_whose_process_is_gone_counts_as_closed(tmp_path: pathlib.Path) -> None:
    """A stage started by a process that died without its stop mark stops the sampling; a live one keeps it."""
    dead = subprocess.Popen([sys.executable, '-c', 'pass'])
    dead.wait()
    stages = sampler.Stages(tmp_path / 'stages.jsonl')
    orphan, live, unmarked = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
    _mark(tmp_path, 'start', orphan, pid=dead.pid)
    _mark(tmp_path, 'start', live, pid=os.getpid())
    _mark(tmp_path, 'start', unmarked)

    stages.read()
    stages.close_orphans()

    assert set(stages.open) == {live, unmarked}


def test_samples_only_carry_what_changes_and_a_line_is_small(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Total RAM and a GPU's name and size are in `session.json`; a line with one GPU stays under 200 bytes."""
    gpu = {'index': 0, 'name': 'NVIDIA L4', 'util': 0.97, 'mem_used': 21_474_836_480, 'mem_total': 24_152_899_584,
           'power_w': 71.25, 'temp_c': 66.0}  # fmt: skip
    monkeypatch.setattr(sampler.runtime.Nvml, 'load', classmethod(lambda cls: None))
    monkeypatch.setattr(sampler.shutil, 'which', lambda name: '/usr/bin/nvidia-smi')
    runs: list[int] = []
    monkeypatch.setattr(sampler.runtime, 'smi_samples', lambda: (runs.append(1) or [dict(gpu)], '580'))
    reader = sampler.Reader(tmp_path)

    readings = [reader.read() for _ in range(3)]
    line = json.dumps(readings[0], separators=(',', ':'))

    assert readings[0]['gpu'] == [{'index': 0, 'util': 0.97, 'mem_used': 21_474_836_480, 'power_w': 71.25,
                                   'temp_c': 66.0}]  # fmt: skip
    assert len(runs) == 1
    assert len(line) < 200


def test_a_reading_has_the_contract_shape(tmp_path: pathlib.Path) -> None:
    """Every field is present; this machine has no NVIDIA GPU, so `gpu` is empty."""
    reader = sampler.Reader(tmp_path)
    reader.tick()
    time.sleep(0.2)

    reading = reader.read()

    assert set(reading) == {'t', 'cpu', 'ram_used', 'disk_free', 'gpu'}
    assert reading['gpu'] == []
    assert isinstance(reading['ram_used'], int)
    assert 0 < reading['ram_used'] <= (sampler.runtime.ram_total() or 0)  # type: ignore[operator]
    assert reading['cpu'] is None or 0.0 <= reading['cpu'] <= 1.0  # type: ignore[operator]


def test_samples_are_written_only_while_a_stage_is_open(tmp_path: pathlib.Path) -> None:
    """No readings before the first mark or after the stop; readings in between, about one per period."""
    process = _start(tmp_path, os.getpid(), 0.1)
    try:
        time.sleep(0.6)
        before = len(_samples(tmp_path))
        stage = str(uuid.uuid4())
        _mark(tmp_path, 'start', stage)
        opened = time.time()
        time.sleep(1.0)
        _mark(tmp_path, 'stop', stage, outcome='computed')
        closed = time.time()
        time.sleep(0.6)
        readings = _samples(tmp_path)
    finally:
        process.terminate()
        process.wait(timeout=10)

    times = [float(str(reading['t'])) for reading in readings]

    assert before == 0
    assert len(readings) >= 5
    assert min(times) >= opened - 0.2
    assert max(times) <= closed + 0.2


def test_the_sampler_exits_when_its_parent_is_gone(tmp_path: pathlib.Path) -> None:
    """A sampler whose parent exits (or that was never that process's child) stops on its own."""
    launcher = (
        'import os, subprocess, sys\n'
        f'argv = [sys.executable, "-m", "the_colab.sampler", {str(tmp_path)!r}, "--period", "0.1"]\n'
        'child = subprocess.Popen(argv)\n'
        'print(child.pid, flush=True)\n'
    )
    done = subprocess.run(
        [sys.executable, '-c', launcher],
        env={**os.environ, 'PYTHONPATH': str(SUPPORT)},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    orphan = int(done.stdout.strip())

    deadline = time.monotonic() + 10
    alive = True
    while alive and time.monotonic() < deadline:
        try:
            os.kill(orphan, 0)
            time.sleep(0.1)
        except ProcessLookupError:
            alive = False

    assert not alive


def test_samples_stop_at_the_size_bound(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Once `samples.jsonl` would pass its bound no more readings are appended."""
    monkeypatch.setattr(sampler, 'MAX_SAMPLE_BYTES', 1)
    calls = iter([True, True, False])
    monkeypatch.setattr(sampler, '_parent_alive', lambda parent: next(calls))
    _mark(tmp_path, 'start', str(uuid.uuid4()))

    written = sampler.run(tmp_path, os.getpid(), period=0.01)

    assert written == 0
    assert not (tmp_path / 'samples.jsonl').exists()
