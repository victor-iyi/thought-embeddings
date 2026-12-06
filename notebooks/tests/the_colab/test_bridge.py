"""Tests for the bridge with real child kernels; the child is `THE_BRIDGE_TEST_CHILD`, else this interpreter.

Set `THE_BRIDGE_TEST_CHILD` to a Python 3.14 that has ipykernel when the host runs Colab's pinned 3.13 stack.
"""

import _thread
import contextlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import IPython
import pytest
from IPython.core.interactiveshell import InteractiveShell
from the_colab import bridge, procs
from the_colab.bridge import child as child_code
from the_colab.bridge import magics
from the_colab.bridge.kernel import RecordingSink, Value, environment
from the_colab.bridge.output import Result

CHILD = os.environ.get('THE_BRIDGE_TEST_CHILD') or sys.executable
ARGV = [CHILD, '-m', 'ipykernel_launcher', '-f', '{connection_file}']


def _interrupt_after(seconds: float) -> threading.Timer:
    timer = threading.Timer(seconds, _thread.interrupt_main)
    timer.start()

    return timer


def text(result: Result) -> str:
    """The plain text of the value a cell returned."""
    assert result.value is not None
    value = result.value['text/plain']
    assert isinstance(value, str)

    return value


@pytest.fixture(scope='module')
def shell():
    """An IPython shell whose display calls are recorded instead of sent anywhere."""
    instance = InteractiveShell.instance()
    published: list[tuple[dict, dict | None, dict]] = []

    def publish(data, metadata=None, **kwargs):
        published.append((data, metadata, kwargs))

    # Test doubles on a real shell: an instance attribute shadows the method, and the record rides along.
    setattr(instance.display_pub, 'publish', publish)
    setattr(instance, 'published', published)
    bridge.install(instance)
    yield instance
    instance.input_transformers_cleanup.remove(magics.transform)
    bridge.detach()
    bridge.shutdown_all()


@pytest.fixture(scope='module')
def registry(tmp_path_factory):
    """A session folder for the pid registry."""
    return tmp_path_factory.mktemp('session')


@pytest.fixture(scope='module')
def child(shell, registry):
    """A started Python child kernel."""
    kernel = bridge.ChildKernel('test', ARGV, registry=registry, interrupt_wait=20.0)
    kernel.start()
    yield kernel
    kernel.shutdown()


@pytest.fixture
def routed(shell, registry):
    """Plain cells routed to a configured 'the' child; host directory restored afterwards."""
    here = os.getcwd()
    bridge.configure('the', ARGV, env={'THE_NB_SESSION': str(registry)})
    assert bridge.attach('routed') == 'routed'
    yield shell
    bridge.detach()
    os.chdir(here)


def test_stream_output_reaches_the_host(child, capsys):
    child.execute('print("hello from the child")')

    assert 'hello from the child' in capsys.readouterr().out


def test_last_expression_comes_back_as_a_value(child):
    result = child.execute('40 + 2')

    assert result.value is not None
    assert result.value['text/plain'] == '42'
    assert Value(result.value, result.value_metadata)._repr_mimebundle_()[0]['text/plain'] == '42'


def test_an_earlier_result_of_one_cell_is_shown_and_the_last_is_its_value(child):
    sink = RecordingSink()

    result = child.execute('import sys\nsys.displayhook(1)\n2', sink=sink)

    assert [data for data, _transient, _update in sink.displays] == [{'text/plain': '1'}]
    assert result.value == {'text/plain': '2'}


def test_state_persists_between_cells(child):
    child.execute('kept = 7')

    assert child.execute('kept').value['text/plain'] == '7'


def test_display_data_keeps_display_id_and_updates(shell, child):
    shell.published.clear()

    child.execute('from IPython.display import display\nh = display("a", display_id="d1")\nh.update("b")')

    kinds = [(data['text/plain'], kw.get('transient'), kw.get('update', False)) for data, _, kw in shell.published]
    assert kinds == [("'a'", {'display_id': 'd1'}, False), ("'b'", {'display_id': 'd1'}, True)]


def test_failing_cell_raises_child_error_with_the_child_traceback(child):
    with pytest.raises(bridge.ChildError) as caught:
        child.execute('1 / 0')

    assert caught.value.ename == 'ZeroDivisionError'
    assert any('ZeroDivisionError' in line for line in caught.value._render_traceback_())
    assert "'test' kernel" in caught.value._render_traceback_()[-1]


def test_stdin_is_refused_with_a_message(child, capsys):
    child.execute('try:\n    input()\nexcept Exception as error:\n    print(type(error).__name__)')

    assert 'StdinNotImplementedError' in capsys.readouterr().out


@pytest.mark.parametrize('cell', ['import google.colab', 'from google.colab import drive', 'import google.colab.files'])
def test_a_google_colab_import_in_the_child_names_the_host_magic(child, cell):
    with pytest.raises(bridge.ChildError) as caught:
        child.execute(cell)

    assert caught.value.ename == 'ModuleNotFoundError'
    assert caught.value.evalue == child_code.HINT
    assert '%%host' in caught.value.evalue


def test_shell_commands_get_no_terminal_and_a_prompt_fails_at_once(child, capsys):
    started = time.monotonic()

    child.execute("!sh -c 'test -t 0 && echo stdin-is-a-terminal || echo stdin-is-not-a-terminal'")
    child.execute("!sh -c 'read answer; echo read-exit-$?'")

    out = capsys.readouterr().out
    assert 'stdin-is-not-a-terminal' in out
    assert 'read-exit-1' in out
    assert time.monotonic() - started < 10
    assert child.execute('_exit_code').value['text/plain'] == '0'


# IPython 7.x (Colab's pin) does not rewrite `x = !cmd` on Python 3.12 and newer; the real child is IPython 9 on 3.14.
@pytest.mark.skipif(
    CHILD == sys.executable and IPython.version_info[0] < 8 and sys.version_info >= (3, 12),
    reason='the child is this IPython 7 interpreter, which leaves `x = !cmd` unrewritten; set THE_BRIDGE_TEST_CHILD',
)
def test_captured_shell_output_is_a_list_of_lines(child):
    child.execute('lines = !printf "a\\nb\\n"')

    assert child.execute('list(lines)').value['text/plain'] == "['a', 'b']"


def test_host_interrupt_interrupts_the_child_keeps_its_state_and_says_what_stopped(child, capsys):
    child.execute('survivor = 1')
    timer = _interrupt_after(0.5)

    with pytest.raises(KeyboardInterrupt):
        child.execute('import time\ntime.sleep(30)')
    timer.cancel()

    assert 'while it ran `import time`; it stopped after' in capsys.readouterr().err
    assert child.execute('survivor').value['text/plain'] == '1'


def test_an_interrupt_that_outlasts_the_wait_says_the_child_may_still_be_stopping(shell, registry, capsys):
    kernel = bridge.ChildKernel('stubborn', ARGV, registry=registry, interrupt_wait=0.5)
    try:
        kernel.start()
        timer = _interrupt_after(0.5)
        with pytest.raises(KeyboardInterrupt):
            kernel.execute('import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\ntime.sleep(3)')
        timer.cancel()

        assert 'had not stopped after' in capsys.readouterr().err
        assert text(kernel.execute('1 + 1')) == '2'
    finally:
        kernel.shutdown()


def test_kernel_death_is_reported_and_restart_recovers(child):
    with pytest.raises(bridge.KernelDied):
        child.execute('import os\nos._exit(3)')
    with pytest.raises(bridge.KernelDied, match='restart'):
        child.execute('1')

    child.restart()

    assert child.execute('1 + 1').value['text/plain'] == '2'


def test_a_running_child_is_in_the_pid_registry_until_it_stops(shell, registry):
    kernel = bridge.ChildKernel('listed', ARGV, registry=registry)
    kernel.start()
    pid = kernel.pid

    listed = [entry.kind for entry in procs.entries(registry) if entry.pid == pid]
    kernel.shutdown()

    assert listed == ['kernel:listed']
    assert all(entry.pid != pid for entry in procs.entries(registry))


def test_child_environment_drops_host_python_variables(monkeypatch):
    monkeypatch.setenv('PYTHONPATH', '/env/python')
    monkeypatch.setenv('MPLBACKEND', 'module://matplotlib_inline.backend_inline')
    monkeypatch.setenv('COLAB_RELEASE_TAG', 'release-test')

    env = environment({'PYTHONPATH': '/mine'})

    assert env['PYTHONPATH'] == '/mine'
    assert 'MPLBACKEND' not in env
    assert env['PLOTLY_RENDERER'] == 'colab'


def test_attached_cells_run_in_the_child_and_errors_render_there(routed):
    result = routed.run_cell('routed_value = 5\nimport os\nos.getpid()')
    failed = routed.run_cell('1 / 0')

    assert result.success
    assert 'routed_value' not in routed.user_ns
    assert int(repr(result.result)) != os.getpid()
    assert isinstance(failed.error_in_exec, bridge.ChildError)


def test_timing_and_capture_magics_run_in_the_child(routed):
    timed = routed.run_cell('%%time\nimport os\nos.getpid()')
    routed.run_cell('%%capture captured\nprint("quiet")')
    captured = routed.run_cell('captured.stdout')

    assert int(repr(timed.result)) != os.getpid()
    assert 'captured' not in routed.user_ns
    assert repr(captured.result) == "'quiet\\n'"


def test_the_bootstrap_and_setup_cells_stay_on_the_host(routed):
    routed.run_cell('# the:bootstrap\nbootstrap_ran_here = 1')
    routed.run_cell('the_colab_ran_here = 1  # the_colab.setup(...) runs here')

    assert routed.user_ns['bootstrap_ran_here'] == 1
    assert routed.user_ns['the_colab_ran_here'] == 1


def test_a_silent_request_runs_on_the_host(routed):
    silent = {'header': {'msg_type': 'execute_request'}, 'content': {'silent': True, 'store_history': False}}
    routed.kernel = type('Kernel', (), {'get_parent': lambda self, channel='shell': silent})()
    try:
        routed.run_cell('front_end_internal = 1')
    finally:
        del routed.kernel

    assert routed.user_ns['front_end_internal'] == 1


def test_host_and_child_keep_one_working_directory(routed, tmp_path):
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    os.chdir(first)

    routed.run_cell(f'import os\nos.chdir({str(second)!r})')
    followed = os.getcwd()
    os.chdir(first)
    seen = routed.run_cell('os.getcwd()')

    assert Path(followed).resolve() == second.resolve()
    assert Path(eval(repr(seen.result))).resolve() == first.resolve()


def test_set_cwd_moves_the_host_and_every_child(routed, tmp_path):
    bridge.set_cwd(tmp_path)

    seen = bridge.run('import os\nos.getcwd()')

    assert Path(os.getcwd()).resolve() == tmp_path.resolve()
    assert Path(eval(text(seen))).resolve() == tmp_path.resolve()


def test_push_sets_child_globals_and_run_reads_them(routed):
    bridge.push(alpha=1, beta=[1, 2])

    result = bridge.run('alpha + sum(beta)')

    assert text(result) == '4'
    with pytest.raises(TypeError):
        bridge.push(unserialisable=object())


def test_run_raises_the_child_error(routed):
    with pytest.raises(bridge.ChildError) as caught:
        bridge.run('raise KeyError("missing")')

    assert caught.value.ename == 'KeyError'


def test_selftest_passes_on_a_working_bridge(routed, capsys):
    passed = bridge.selftest()

    assert passed is True
    assert 'bridge self-test: passed (routed' in capsys.readouterr().out


def test_selftest_names_the_explicit_switch_when_not_attached(shell, capsys):
    bridge.detach()

    passed = bridge.selftest()

    assert passed is False
    assert '%bridge explicit' in capsys.readouterr().out


def test_explicit_mode_routes_only_the_route_magic(routed):
    bridge.attach('explicit', start=False)

    routed.run_cell('explicit_host = 1')
    child_pid = routed.run_cell('%%the\nimport os\nos.getpid()')

    assert routed.user_ns['explicit_host'] == 1
    assert int(repr(child_pid.result)) != os.getpid()


def test_bridge_status_reports_the_mode_and_children(routed, capsys):
    routed.run_cell('%bridge status')

    out = capsys.readouterr().out
    assert out.startswith('mode: routed; request flags: ')
    assert 'the: running' in out


@pytest.mark.skipif(sys.version_info < (3, 14), reason='a 3.14 host is needed for the local mode')
def test_attach_is_local_on_a_host_that_imports_the(shell):
    pytest.importorskip('the')

    found = bridge.attach('auto', start=False)

    assert found == 'local'
    assert bridge.mode() == 'local'
    shell.run_cell('%%the\nlocal_value = 3')
    assert shell.user_ns['local_value'] == 3
    bridge.detach()


def test_a_python_child_ignores_the_hosts_ipython_configuration(shell, registry, tmp_path, monkeypatch):
    profile = tmp_path / 'ipython' / 'profile_default'
    profile.mkdir(parents=True)
    # What Colab's own configuration says: a kernel class only the host can import, start-up lines, an inline backend.
    (profile / 'ipython_config.py').write_text(
        "c.IPKernelApp.kernel_class = 'google.colab._kernel.Kernel'\n"
        "c.InteractiveShellApp.exec_lines = ['host_config_ran = 1']\n"
        "c.InteractiveShellApp.extensions = ['google.colab']\n",
        encoding='utf-8',
    )
    monkeypatch.setenv('IPYTHONDIR', str(tmp_path / 'ipython'))
    kernel = bridge.ChildKernel('isolated', ARGV, registry=registry, startup_timeout=30.0)
    try:
        kernel.start()
        ran = text(kernel.execute("'host_config_ran' in globals()"))
        folder = text(kernel.execute('__import__("os").environ["IPYTHONDIR"]'))
    finally:
        kernel.shutdown()

    assert ran == 'False'
    assert str(tmp_path) not in folder


def test_an_interrupted_cell_shows_its_one_line_and_no_host_traceback(routed, capsys):
    timer = _interrupt_after(1.0)

    result = routed.run_cell('import time\ntime.sleep(30)')
    timer.cancel()

    captured = capsys.readouterr()
    assert isinstance(result.error_in_exec, KeyboardInterrupt)
    # The bridge gives the interrupt a `_render_traceback_` of its own, which `KeyboardInterrupt` does not declare.
    assert result.error_in_exec._render_traceback_() == []  # pyright: ignore[reportAttributeAccessIssue]
    assert 'it stopped after' in captured.err
    assert 'run_cell_magic' not in captured.out + captured.err


def test_a_child_the_setup_cell_did_not_configure_is_refused(shell):
    bridge.stop('the')
    bridge._recipes.pop('the', None)

    with pytest.raises(bridge.BridgeError, match='run the setup cell'):
        bridge.kernel('the')


def test_after_the_session_ends_a_plain_cell_says_so_in_one_line_and_starts_no_child(shell, registry):
    bridge.configure('the', ARGV, env={'THE_NB_SESSION': str(registry)})
    bridge.attach('routed', start=False)
    try:
        bridge.end()
        plain = shell.run_cell('ended_value = 1\n', store_history=True)
        host = shell.run_cell('import the_colab\n', store_history=True)
        marked = shell.run_cell('%%the\nended_value = 2\n', store_history=True)
    finally:
        bridge._state.ended = False

    assert isinstance(plain.error_in_exec, bridge.BridgeError)
    assert plain.error_in_exec._render_traceback_() == [bridge.ENDED]
    assert 'ended_value' not in shell.user_ns
    assert host.error_in_exec is None
    assert isinstance(marked.error_in_exec, bridge.BridgeError)
    assert not bridge._kernels
    with pytest.raises(bridge.BridgeError, match='run the setup cell'):
        bridge.kernel('the')


def test_a_dead_childs_error_shows_its_message_and_last_output_lines_only():
    error = bridge.KernelDied("the 'the' kernel died while running the cell:\nKilled\nout of memory")

    assert error._render_traceback_() == ["the 'the' kernel died while running the cell:", 'Killed', 'out of memory']


def test_a_routed_shell_command_is_recorded_and_reaped_with_its_kernel(shell, registry):
    kernel = bridge.ChildKernel('commands', ARGV, env={'THE_NB_SESSION': str(registry)})
    worker = threading.Thread(target=lambda: _quietly(kernel, "!sh -c 'sleep 300; echo done'"), daemon=True)
    try:
        kernel.start()
        worker.start()
        deadline = time.monotonic() + 30
        recorded: list[procs.Entry] = []
        while time.monotonic() < deadline and not recorded:
            recorded = [entry for entry in procs.entries(registry) if entry.kind == 'shell']
            time.sleep(0.1)
        # The host kernel is gone: its child kernel's owner no longer runs.
        rows = procs.entries(registry)
        _owned_by_the_dead(registry, kernel.pid)

        reaped = procs.reap(registry)
        worker.join(timeout=30)
    finally:
        kernel.shutdown()

    assert recorded and recorded[0].owner == next(row.pid for row in rows if row.kind == 'kernel:commands')
    assert {entry.kind for entry in reaped} == {'kernel:commands', 'shell'}
    assert _gone(recorded[0].pid)


def _quietly(kernel: bridge.ChildKernel, code: str) -> None:
    # The reap kills the kernel under the running cell, which then reports it dead.
    with contextlib.suppress(bridge.KernelDied):
        kernel.execute(code, sink=RecordingSink())


def _owned_by_the_dead(folder: Path, pid: int | None) -> None:
    finished = subprocess.Popen([sys.executable, '-c', 'pass'])
    finished.wait()
    path = folder / procs.REGISTRY
    document = json.loads(path.read_text(encoding='utf-8'))
    for row in document['processes']:
        if row['pid'] == pid:
            row.update(owner=finished.pid, owner_start='')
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
