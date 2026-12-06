"""Tests for `the_colab.procs`: the pid registry, reaping orphans, and the parent-death signal."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from the_colab import procs


def _sleeper() -> subprocess.Popen[bytes]:
    return subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)


def _dead_pid() -> int:
    finished = subprocess.Popen([sys.executable, '-c', 'pass'])
    finished.wait()

    return finished.pid


def _rewrite(folder: Path, **changes: object) -> None:
    path = folder / procs.REGISTRY
    document = json.loads(path.read_text(encoding='utf-8'))
    for row in document['processes']:
        row.update(changes)
    path.write_text(json.dumps(document), encoding='utf-8')


@pytest.fixture
def sleeper():
    """A process that runs for a minute, killed at the end of the test."""
    process = _sleeper()
    yield process
    process.kill()
    process.wait()


def test_register_records_the_process_and_unregister_forgets_it(tmp_path, sleeper):
    entry = procs.register(tmp_path, sleeper.pid, 'cargo')

    recorded = procs.entries(tmp_path)
    procs.unregister(tmp_path, sleeper.pid)

    assert recorded == [entry]
    assert entry.owner > 0 and entry.start
    assert procs.entries(tmp_path) == []


def test_registering_a_pid_twice_keeps_one_entry(tmp_path, sleeper):
    procs.register(tmp_path, sleeper.pid, 'cargo')
    procs.register(tmp_path, sleeper.pid, 'kernel:the')

    recorded = procs.entries(tmp_path)

    assert [entry.kind for entry in recorded] == ['kernel:the']


def test_reap_kills_a_process_whose_owner_is_gone(tmp_path, sleeper):
    procs.register(tmp_path, sleeper.pid, 'kernel:the')
    _rewrite(tmp_path, owner=_dead_pid(), owner_start='')

    reaped = procs.reap(tmp_path)

    assert [entry.pid for entry in reaped] == [sleeper.pid]
    assert sleeper.wait(timeout=10) != 0
    assert procs.entries(tmp_path) == []


def test_reap_keeps_the_processes_of_a_live_owner(tmp_path, sleeper):
    procs.register(tmp_path, sleeper.pid, 'kernel:the')

    reaped = procs.reap(tmp_path)

    assert reaped == []
    assert sleeper.poll() is None


def test_a_registry_an_older_version_wrote_is_still_read(tmp_path, sleeper):
    procs.register(tmp_path, sleeper.pid, 'kernel:the')
    _rewrite(tmp_path, detached=False, registered_unix=1.0)

    assert [entry.pid for entry in procs.entries(tmp_path)] == [sleeper.pid]


def test_reap_never_kills_a_pid_that_now_belongs_to_another_process(tmp_path, sleeper):
    procs.register(tmp_path, sleeper.pid, 'kernel:the')
    _rewrite(tmp_path, owner=_dead_pid(), owner_start='', start='a different start time')

    reaped = procs.reap(tmp_path)

    assert reaped == []
    assert sleeper.poll() is None
    assert procs.entries(tmp_path) == []


def test_reap_reads_every_session_under_the_sessions_folder(tmp_path, sleeper):
    session = tmp_path / 'sessions' / 'abc'
    procs.register(session, sleeper.pid, 'sampler')
    _rewrite(session, owner=_dead_pid(), owner_start='')

    reaped = procs.reap(tmp_path / 'sessions')

    assert [entry.kind for entry in reaped] == ['sampler']
    assert sleeper.wait(timeout=10) != 0


def test_reap_drops_entries_of_processes_that_already_exited(tmp_path):
    procs.register(tmp_path, _dead_pid(), 'cargo')

    reaped = procs.reap(tmp_path)

    assert reaped == []
    assert procs.entries(tmp_path) == []


@pytest.mark.skipif(sys.platform.startswith('linux'), reason='Linux has the parent-death signal')
def test_the_parent_death_hook_is_absent_where_the_os_has_no_such_signal():
    assert procs.parent_death_hook() is None


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='the parent-death signal is Linux only')
def test_a_child_with_the_parent_death_hook_dies_with_its_parent(tmp_path):
    pid_file = tmp_path / 'child.pid'
    parent = (
        'import subprocess, sys, pathlib\n'
        'sys.path.insert(0, sys.argv[1])\n'
        'from the_colab import procs\n'
        'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], '
        'preexec_fn=procs.parent_death_hook())\n'
        'pathlib.Path(sys.argv[2]).write_text(str(child.pid))\n'
    )

    subprocess.run(
        [sys.executable, '-c', parent, str(Path(procs.__file__).resolve().parents[1]), str(pid_file)],
        check=True,
        timeout=30,
    )
    child = int(pid_file.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and procs._alive(child, ''):
        time.sleep(0.05)

    assert not procs._alive(child, '')


def _rewrite_one(folder: Path, pid: int, **changes: object) -> None:
    path = folder / procs.REGISTRY
    document = json.loads(path.read_text(encoding='utf-8'))
    for row in document['processes']:
        if row['pid'] == pid:
            row.update(changes)
    path.write_text(json.dumps(document), encoding='utf-8')


def _gone(pid: int, seconds: float = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)

    return False


def test_an_entry_without_a_start_time_is_forgotten_never_killed(tmp_path, sleeper):
    procs.register(tmp_path, sleeper.pid, 'cargo')
    _rewrite(tmp_path, owner=_dead_pid(), owner_start='', start='')

    reaped = procs.reap(tmp_path)

    assert reaped == []
    assert sleeper.poll() is None
    assert procs.entries(tmp_path) == []


def test_the_start_token_does_not_depend_on_the_locale(sleeper, monkeypatch):
    plain = procs.start_token(sleeper.pid)
    monkeypatch.setenv('LC_ALL', 'de_DE.UTF-8')
    monkeypatch.setenv('LANG', 'de_DE.UTF-8')
    monkeypatch.setenv('TZ', 'Asia/Tokyo')

    assert procs.start_token(sleeper.pid) == plain != ''


def test_stop_leaves_a_pid_that_now_belongs_to_another_process_alone(sleeper):
    procs.stop(sleeper.pid, 'a different start time')

    assert sleeper.poll() is None


def test_reap_kills_what_a_dead_leader_left_running_in_its_group(tmp_path):
    shell = subprocess.Popen(
        ['/bin/sh', '-c', 'sleep 300 & echo $!; wait'], stdout=subprocess.PIPE, text=True, start_new_session=True
    )
    assert shell.stdout is not None
    left = int(shell.stdout.readline())
    procs.register(tmp_path, shell.pid, 'shell')
    _rewrite(tmp_path, owner=_dead_pid(), owner_start='')
    shell.kill()
    shell.wait()

    reaped = procs.reap(tmp_path)

    assert [entry.kind for entry in reaped] == ['shell']
    assert _gone(left)


def test_a_kernel_and_the_command_it_started_are_reaped_together(tmp_path, sleeper):
    command = _sleeper()
    try:
        procs.register(tmp_path, sleeper.pid, 'kernel:the')
        procs.register(tmp_path, command.pid, 'shell')
        _rewrite_one(tmp_path, sleeper.pid, owner=_dead_pid(), owner_start='')
        _rewrite_one(tmp_path, command.pid, owner=sleeper.pid, owner_start=procs.start_token(sleeper.pid))

        reaped = procs.reap(tmp_path)

        assert sorted(entry.kind for entry in reaped) == ['kernel:the', 'shell']
        assert command.wait(timeout=10) != 0
    finally:
        command.kill()
        command.wait()
