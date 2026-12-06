"""`the_colab.stop` ends "Run all" with one plain line and no traceback, in a real kernel of this interpreter."""

import os
import pathlib
import queue
import subprocess
import sys

import IPython
import pytest
from jupyter_client.manager import KernelManager

SUPPORT = pathlib.Path(__file__).resolve().parents[2] / 'support'

LINE = 'This Colab runtime has no GPU: change the runtime type.'
"""The message stopped with."""


def test_stop_in_a_kernel_sends_one_line_and_an_error_status() -> None:
    """The error message carries only the line (front ends draw it) and the reply is an error (Run all stops)."""
    manager = KernelManager(kernel_name='python3')
    manager.kernel_spec.argv[0] = sys.executable  # type: ignore[union-attr]
    manager.start_kernel(env={**os.environ, 'PYTHONPATH': str(SUPPORT)})
    client = manager.client()
    client.start_channels()
    try:
        client.wait_for_ready(timeout=60)
        msg_id = client.execute(f'import the_colab\nthe_colab.stop({LINE!r})')
        errors, streams = [], []
        while True:
            try:
                message = client.get_iopub_msg(timeout=30)
            except queue.Empty:
                pytest.fail('the kernel did not answer')

            if message['parent_header'].get('msg_id') != msg_id:
                continue

            if message['msg_type'] == 'error':
                errors.append(message['content'])
            elif message['msg_type'] == 'stream':
                streams.append(message['content']['text'])
            elif message['msg_type'] == 'status' and message['content']['execution_state'] == 'idle':
                break

        reply = client.get_shell_msg(timeout=30)
        while reply['parent_header'].get('msg_id') != msg_id:
            reply = client.get_shell_msg(timeout=30)
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)

    assert reply['content']['status'] == 'error'
    assert [error['traceback'] for error in errors] == [[LINE]]
    assert not any('Traceback' in text for text in streams)


def test_stop_in_a_terminal_shell_prints_only_the_line() -> None:
    """IPython's own shell (this interpreter's IPython version) prints the line and nothing of a traceback."""
    code = (
        'from IPython.core.interactiveshell import InteractiveShell\n'
        'shell = InteractiveShell.instance()\n'
        f'result = shell.run_cell("import the_colab\\nthe_colab.stop({LINE!r})")\n'
        'print("success:", result.success)\n'
    )

    done = subprocess.run(
        [sys.executable, '-c', code],
        env={**os.environ, 'PYTHONPATH': str(SUPPORT)},
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )

    assert done.stdout.splitlines() == [LINE, 'success: False'], IPython.__version__
    assert 'Traceback' not in done.stderr
