"""The bridge's self-test: one line saying whether state persists, a display update arrives and an error renders."""

# Deferred annotations are the default only from 3.14; this module must also import on Colab's 3.12 and 3.13.
from __future__ import annotations

import uuid
from typing import Final

from . import routing
from .kernel import BridgeError, ChildError, RecordingSink
from .state import _run_synced, _shell, _state, kernel

EXPLICIT_SWITCH: Final[str] = (
    'switch to explicit mode: `%bridge explicit` (only %%the cells go to the child; '
    '`python notebooks/tools/nb.py to-explicit NOTEBOOK -o FOLDER` writes a copy with %%the on Python cells)'
)
"""The one line printed when the self-test fails."""


def selftest() -> bool:
    """Check the bridge in this runtime and print one line: state persists, a display update arrives, an error renders.

    Note:
        On failure the line says how to switch to explicit mode; the notebook then keeps working with `%%the` cells.
    """
    if _state.mode == 'local':
        print('bridge self-test: passed (local: this Python imports `the`, no child kernel)')
        return True
    if _state.mode == 'off':
        print(f'bridge self-test: FAILED (not attached); {EXPLICIT_SWITCH}')
        return False

    failed = _failures()
    if failed:
        print(f'bridge self-test: FAILED ({", ".join(failed)}); {EXPLICIT_SWITCH}')
        return False

    child = kernel('the')
    started = child.started_seconds or 0.0
    print(f'bridge self-test: passed ({_state.mode}, child pid {child.pid}, started in {started:.2f} s)')

    return True


def _failures() -> list[str]:
    child, sink, failed = kernel('the'), RecordingSink(), []
    token = uuid.uuid4().hex
    try:
        _run_synced(child, f'__bridge_selftest = {token!r}', sink)
        kept = _run_synced(child, '__bridge_selftest', sink).value or {}
        if kept.get('text/plain') != repr(token):
            failed.append('state across cells')

        shown = _run_synced(
            child,
            'from IPython.display import display as __bridge_display\n'
            "__bridge_handle = __bridge_display('a', display_id=True)\n"
            "__bridge_handle.update('b')\n"
            'del __bridge_display, __bridge_handle, __bridge_selftest',
            sink,
        )
        ids = {transient.get('display_id') for _data, transient, _update in sink.displays}
        if shown.displays < 1 or shown.updates < 1 or len(ids) != 1:
            failed.append('display update')

        try:
            _run_synced(child, "raise ValueError('bridge self-test')", sink)
            failed.append('error not raised')
        except ChildError as error:
            if error.ename != 'ValueError' or not any(
                'bridge self-test' in line for line in error._render_traceback_()
            ):
                failed.append('error rendering')
    except BridgeError as error:
        failed.append(f'child: {error}'.splitlines()[0])

    return failed + _routing_failures()


def _routing_failures() -> list[str]:
    """A routed cell becomes a call of the `%%the` magic once IPython has transformed it."""
    if _state.mode != 'routed':
        return []

    transformed = _shell().transform_cell('x = 1\n')
    magic = routing.ROUTE_MAGIC[2:]

    return [] if f"run_cell_magic('{magic}'" in transformed else ['cells not routed']
