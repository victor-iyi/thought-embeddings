"""The resources ledger: marks and samples joined, hits never billed, interrupted stages closed, sessions summed."""

import contextlib
import json
import os
import pathlib
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field

import pytest

pytestmark = pytest.mark.needs_the

pytest.importorskip('the')

# After the skip: these import the package.
from the_notebook import resources

import the

GIB = 1024**3


@dataclass(frozen=True, slots=True)
class Read:
    """A bundle as `bundle.load` returns it, reduced to what the ledger reads: its folder and manifest."""

    path: pathlib.Path
    manifest: Mapping[str, object] = field(default_factory=dict)


SUPPORT = pathlib.Path(__file__).resolve().parents[2] / 'support'
"""The support packages' folder."""


def write_lines(path: pathlib.Path, records: list[dict[str, object]]) -> None:
    """Writes JSON lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(record) + '\n' for record in records), encoding='utf-8')


def mark(t: float, event: str, stage: str, name: str, outcome: str | None = None, **labels: str) -> dict[str, object]:
    """One stage mark."""
    record: dict[str, object] = {'t': t, 'event': event, 'stage': stage, 'name': name, 'labels': labels}
    if event == 'stop':
        record['outcome'] = outcome

    return record


def sample(t: float, util: float, power: float, mem: int, ram: int) -> dict[str, object]:
    """One sampler line with one GPU."""
    return {
        't': t,
        'cpu': 0.5,
        'ram_used': ram,
        'ram_total': 16 * GIB,
        'disk_free': 100 * GIB,
        'gpu': [
            {
                'index': 0,
                'name': 'T4',
                'util': util,
                'mem_used': mem,
                'mem_total': 16 * GIB,
                'power_w': power,
                'temp_c': 50,
            }
        ],
    }


@pytest.fixture
def ledgers(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Two sessions of one plan: one computes run A and dies inside run B; the other resumes B and hits A."""
    first, second = tmp_path / 'sessions' / 'one', tmp_path / 'sessions' / 'two'
    write_lines(
        first / 'stages.jsonl',
        [
            mark(100.0, 'start', 'm1', 'matrix', plan='P'),
            mark(100.0, 'start', 'a1', 'run', plan='P', run='A'),
            mark(110.0, 'stop', 'a1', 'run', 'computed', plan='P', run='A'),
            mark(110.0, 'start', 'b1', 'run', plan='P', run='B'),
        ],
    )
    write_lines(
        first / 'samples.jsonl',
        [sample(100.0 + step, 0.5, 100.0, GIB, 2 * GIB) for step in range(11)]
        + [sample(111.0, 1.0, 200.0, 3 * GIB, 5 * GIB), sample(114.0, 1.0, 200.0, 2 * GIB, 4 * GIB)],
    )
    write_lines(
        second / 'stages.jsonl',
        [
            mark(200.0, 'start', 'm2', 'matrix', plan='P'),
            mark(200.0, 'start', 'b2', 'run', plan='P', run='B'),
            mark(206.0, 'stop', 'b2', 'run', 'resumed', plan='P', run='B'),
            mark(206.0, 'start', 'a2', 'run', plan='P', run='A'),
            mark(206.5, 'stop', 'a2', 'run', 'hit', plan='P', run='A'),
            mark(207.0, 'stop', 'm2', 'matrix', 'computed', plan='P'),
        ],
    )
    write_lines(second / 'samples.jsonl', [sample(200.0 + step, 0.25, 50.0, GIB, GIB) for step in range(8)])

    return first, second


def test_a_stage_joins_the_samples_taken_while_it_was_open(ledgers: tuple[pathlib.Path, pathlib.Path]) -> None:
    rows = resources.stages(ledgers[0]).filter(stage='a1').to_dicts()

    assert len(rows) == 1
    assert rows[0]['wall_s'] == 10.0
    assert rows[0]['samples'] == 11
    assert rows[0]['gpu_s'] == pytest.approx(5.0)
    assert rows[0]['energy_wh'] == pytest.approx(1000.0 / 3600)
    assert rows[0]['gpu_util_mean'] == pytest.approx(0.5)
    assert rows[0]['gpu_mem_peak'] == GIB
    assert rows[0]['machine_ram_peak'] == 2 * GIB
    assert 'ram_peak' not in rows[0]


def test_a_stage_that_never_closed_ends_at_its_last_sample_and_is_marked_interrupted(
    ledgers: tuple[pathlib.Path, pathlib.Path],
) -> None:
    rows = resources.stages(ledgers[0]).filter(stage='b1').to_dicts()

    assert rows[0]['interrupted']
    assert rows[0]['stop'] == 114.0
    assert rows[0]['gpu_util_peak'] == 1.0
    assert rows[0]['gpu_mem_peak'] == 3 * GIB


def test_a_hit_is_never_counted_as_cost(ledgers: tuple[pathlib.Path, pathlib.Path]) -> None:
    rows = resources.stages(ledgers[1], rate=2.0).filter(stage='a2').to_dicts()

    assert rows[0]['outcome'] == 'hit'
    assert rows[0]['wall_s'] == 0.5
    assert rows[0]['billable_s'] == 0.0
    assert rows[0]['units'] == 0.0


def test_compute_units_exist_only_with_a_rate(ledgers: tuple[pathlib.Path, pathlib.Path]) -> None:
    without = resources.stages(ledgers[1]).filter(stage='b2')['units'].to_list()
    with_rate = resources.stages(ledgers[1], rate=3600.0).filter(stage='b2')['units'].to_list()

    assert without == [None]
    assert with_rate == [6.0]


def test_rows_are_keyed_by_plan_and_run_and_summed_across_sessions(
    ledgers: tuple[pathlib.Path, pathlib.Path],
) -> None:
    table = resources.table(list(ledgers))
    runs = {row['run']: row for row in table.filter(name='run').to_dicts()}

    assert set(runs) == {'A', 'B'}
    assert runs['A']['sessions'] == 2
    assert runs['A']['outcome'] == 'computed+hit'
    assert runs['A']['billable_s'] == 10.0
    assert runs['B']['outcome'] == 'resumed'
    assert runs['B']['interrupted']
    assert runs['B']['wall_s'] == pytest.approx(4.0 + 6.0)


def test_nested_stages_carry_their_depth(ledgers: tuple[pathlib.Path, pathlib.Path]) -> None:
    depths = {row['stage']: row['depth'] for row in resources.stages(ledgers[1]).to_dicts()}

    assert depths == {'m2': 0, 'b2': 1, 'a2': 1}


def test_a_bundle_is_read_through_its_resources_folder(
    ledgers: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path
) -> None:
    bundle = tmp_path / 'bundle'
    for folder in ledgers:
        target = bundle / 'resources' / folder.name
        target.mkdir(parents=True)
        for name in ('stages.jsonl', 'samples.jsonl'):
            (target / name).write_bytes((folder / name).read_bytes())

    table = resources.table(bundle)
    loaded = resources.table(Read(bundle))

    assert set(table['name'].to_list()) == {'matrix', 'run'}
    assert loaded.equals(table), 'a loaded bundle reads the same ledger as its folder'


def test_stage_writes_nested_start_and_stop_marks_with_its_outcome(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setenv('THE_NB_ROOT', str(tmp_path))
    monkeypatch.setenv('THE_NB_SESSION', str(tmp_path / 'session'))

    with resources.stage('outer', plan='P'), resources.stage('inner', plan='P', run='A') as inner:
        inner.outcome = 'computed'

    marks = [json.loads(line) for line in (tmp_path / 'session' / 'stages.jsonl').read_text().splitlines()]
    assert [(item['event'], item['name']) for item in marks] == [
        ('start', 'outer'),
        ('start', 'inner'),
        ('stop', 'inner'),
        ('stop', 'outer'),
    ]
    assert marks[2]['outcome'] == 'computed'
    assert marks[3]['outcome'] is None
    assert marks[1]['labels'] == {'plan': 'P', 'run': 'A'}
    assert 'outcome' not in marks[0]


def test_a_torn_last_line_is_skipped(tmp_path: pathlib.Path) -> None:
    folder = tmp_path / 'torn'
    write_lines(folder / 'stages.jsonl', [mark(1.0, 'start', 's', 'x'), mark(2.0, 'stop', 's', 'x', 'computed')])
    with (folder / 'stages.jsonl').open('a') as file:
        file.write('{"t": 3.0, "event": "sta')

    rows = resources.stages(folder)

    assert rows['stage'].to_list() == ['s']


def test_a_host_without_a_gpu_reads_as_unknown_never_as_zero(tmp_path: pathlib.Path) -> None:
    folder = tmp_path / 'cpu'
    write_lines(folder / 'stages.jsonl', [mark(1.0, 'start', 's', 'x'), mark(3.0, 'stop', 's', 'x', 'computed')])
    write_lines(folder / 'samples.jsonl', [{'t': t, 'cpu': 0.2, 'ram_used': GIB, 'gpu': []} for t in (1.0, 2.0, 3.0)])

    row = resources.table(folder).to_dicts()[0]

    assert row['samples'] == 3
    assert row['machine_ram_peak'] == GIB
    assert 'ram_peak' not in row
    assert [row[name] for name in ('gpu_s', 'gpu_util_mean', 'gpu_util_peak', 'energy_wh')] == [None] * 4


def test_the_static_costs_state_parameters_multiply_adds_and_the_plan_size_per_arm(tmp_path: pathlib.Path) -> None:
    demo = the.demo_workspace(tmp_path / 'demo')
    store = the.Store(demo.store)
    with contextlib.chdir(demo.root):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base', 'band2'], folds=['S1'], seeds=[1])

    rows = resources.static(store, plan, workspace=demo.root).to_dicts()

    assert [row['arm'] for row in rows] == ['base', 'band2']
    assert all(row['error'] is None for row in rows)
    assert all(row['params'] > 0 and row['macs'] > 0 and row['train_macs'] == 3 * row['macs'] for row in rows)
    assert rows[0]['runs'] == 1
    assert rows[0]['packed_bytes'] > 0
    assert rows[0]['batch'].startswith('8 windows of ')


def test_a_start_mark_carries_the_writing_process_and_every_stop_mirrors_the_ledger_by_appending(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    folder = tmp_path / 'sessions' / 's1'
    folder.mkdir(parents=True)
    (folder / 'session.json').write_text('{"id": "s1"}', encoding='utf-8')
    monkeypatch.setenv('THE_NB_ROOT', str(tmp_path))
    monkeypatch.setenv('THE_NB_SESSION', str(folder))
    monkeypatch.setenv('THE_NB_RESULTS', str(tmp_path / 'drive' / 'results'))
    mirrored = tmp_path / 'drive' / 'results' / 'sessions' / 's1'

    with resources.stage('first', plan='P'):
        write_lines(folder / 'samples.jsonl', [sample(1.0, 0.5, 10.0, GIB, GIB)])
    after_first = (mirrored / 'stages.jsonl').read_bytes()
    with resources.stage('second', plan='P'):
        with (folder / 'samples.jsonl').open('a', encoding='utf-8') as file:
            file.write(json.dumps(sample(2.0, 0.5, 10.0, GIB, GIB)) + '\n')

    marks = [json.loads(line) for line in (folder / 'stages.jsonl').read_text().splitlines()]
    assert all(mark['pid'] == os.getpid() for mark in marks if mark['event'] == 'start')
    assert (mirrored / 'stages.jsonl').read_bytes() == (folder / 'stages.jsonl').read_bytes()
    assert (mirrored / 'stages.jsonl').read_bytes().startswith(after_first)
    assert (mirrored / 'samples.jsonl').read_bytes() == (folder / 'samples.jsonl').read_bytes()
    assert (mirrored / 'session.json').read_text(encoding='utf-8') == '{"id": "s1"}'


def test_repeated_hits_of_one_run_in_one_session_count_once(tmp_path: pathlib.Path) -> None:
    folder = tmp_path / 'hits'
    marks = []
    for index in range(5):
        t = 10.0 * index
        marks += [
            mark(t, 'start', f'h{index}', 'run', plan='P', run='A'),
            mark(t, 'stop', f'h{index}', 'run', 'hit', plan='P', run='A'),
        ]
    write_lines(folder / 'stages.jsonl', marks)

    rows = resources.stages(folder)

    assert rows.height == 1
    assert rows['outcome'].to_list() == ['hit']


def test_a_twelve_hour_ledger_of_many_stages_is_read_in_memory_linear_in_its_size(tmp_path: pathlib.Path) -> None:
    folder = tmp_path / 'long'
    hours = 12 * 3600
    stages = 2000
    write_lines(folder / 'samples.jsonl', [sample(float(t), 0.5, 100.0, GIB, 2 * GIB) for t in range(hours)])
    span = hours / stages
    marks = [mark(0.0, 'start', 'all', 'matrix', plan='P')]
    for index in range(stages):
        marks += [
            mark(index * span, 'start', f's{index}', 'run', plan='P', run=f'R{index}'),
            mark((index + 1) * span, 'stop', f's{index}', 'run', 'computed', plan='P', run=f'R{index}'),
        ]
    marks.append(mark(float(hours), 'stop', 'all', 'matrix', 'computed', plan='P'))
    write_lines(folder / 'stages.jsonl', marks)

    script = (
        'import resource, sys\n'
        'from the_notebook import resources\n'
        'rows = resources.stages(sys.argv[1])\n'
        'peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n'
        "print(peak if sys.platform == 'darwin' else peak * 1024)\n"
    )
    variables = os.environ | {'PYTHONPATH': str(SUPPORT), 'THE_NO_DOTENV': '1'}
    done = subprocess.run(
        [sys.executable, '-c', script, str(folder)], env=variables, capture_output=True, text=True, check=True
    )
    peak = int(done.stdout.strip())

    rows = resources.stages(folder)

    whole = rows.filter(stage='all').to_dicts()[0]
    assert rows.height == stages + 1
    assert whole['samples'] == hours
    assert whole['gpu_s'] == pytest.approx(0.5 * (hours - 1))
    assert rows.filter(name='run')['depth'].to_list() == [1] * stages
    # The interpreter with polars and numpy loaded holds about 100 MiB; a join of every stage with every sample of its
    # session held gibibytes here.
    assert peak < 512 * 1024 * 1024, f'peak {peak / 2**20:.0f} MiB'
