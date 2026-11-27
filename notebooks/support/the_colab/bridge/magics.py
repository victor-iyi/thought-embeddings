"""The bridge's IPython side: the router that sends cells to a child, the cell magics and `%bridge`."""

# Deferred annotations are the default only from 3.14; this module must also import on Colab's 3.12 and 3.13.
from __future__ import annotations

import os
from collections.abc import Callable
from typing import Final

from IPython.core.magic import Magics, cell_magic, line_magic, magics_class

from . import routing
from .kernel import Result, Value
from .state import _kernels, _paused, _run_synced, _state, kernel, python_here, stop

ENDED: Final[str] = 'the session has ended: run the setup cell again'
"""The one line a user cell shows between `end` and the next setup."""


def transform(lines: list[str]) -> list[str]:
    """Input transformer: route a user cell to the child, strip `%%host`, keep host cells (see `routing.route`)."""
    if _state.ended and not _state.paused:
        return _ended(lines)
    if _state.paused or _state.mode == 'off':
        return lines
    if _state.mode == 'routed':
        from IPython import get_ipython  # noqa: PLC0415

        return routing.route(lines, _state.mode, routing.user_cell(get_ipython()))

    return routing.route(lines, _state.mode, None)


# `check_complete` skips transformers that declare side effects, so "is this cell complete?" answers are unaffected.
transform.has_side_effects = True  # type: ignore[attr-defined]


def _ended(lines: list[str]) -> list[str]:
    """A user cell after `end` stops with one line; host cells (the setup cell among them) still run."""
    if not lines or not ''.join(lines).strip() or routing.host_cell(lines):
        return lines

    from IPython import get_ipython  # noqa: PLC0415

    if routing.user_cell(get_ipython()) is False:
        return lines

    return [f"raise __import__('the_colab.bridge', fromlist=['BridgeError']).BridgeError({ENDED!r})\n"]


def install(shell: object) -> None:
    """Register the router and the magics with `shell`, once."""
    transforms = shell.input_transformers_cleanup  # type: ignore[attr-defined]
    if transform not in transforms:
        transforms.append(transform)
        shell.register_magics(BridgeMagics)  # type: ignore[attr-defined]


def _run_here(shell: object, cell: str) -> None:
    """Run `cell` in the host with routing paused, so the nested run is not sent back to a child."""
    with _paused():
        shell.run_cell(cell, store_history=False)  # type: ignore[attr-defined]


def _value(result: Result) -> Value | None:
    """The finished cell's last expression as the host shows it, or `None` when the cell had none."""
    if result.value is None:
        return None

    return Value(result.value, result.value_metadata)


@magics_class
class BridgeMagics(Magics):
    """`%%the` and `%%host` cell magics, and `%bridge` to manage the children."""

    @cell_magic
    def the(self, line: str, cell: str) -> Value | None:
        """Run the cell in the Python 3.14 kernel that imports `the` (in the host itself when it can)."""
        if python_here():
            _run_here(self.shell, cell)
            return None

        return _value(_run_synced(kernel('the'), cell))

    @cell_magic
    def host(self, line: str, cell: str) -> None:
        """Run the cell in the host kernel even while plain cells are routed."""
        _run_here(self.shell, cell)

    @line_magic
    def bridge(self, line: str) -> None:
        """`%bridge status|explicit|auto|detach`, `%bridge restart NAME`, `%bridge stop NAME`."""
        from . import attach, detach  # noqa: PLC0415 - the package imports this module while it loads

        command, _, name = line.strip().partition(' ')
        name = name.strip() or 'the'
        actions: dict[str, Callable[[], object]] = {
            'restart': lambda: kernel(name).restart(),
            'stop': lambda: stop(name),
            'explicit': lambda: print(attach('explicit', start=False)),
            'auto': lambda: print(attach('auto', start=False)),
            'detach': detach,
        }
        if command in actions:
            actions[command]()
            return

        flags = routing.user_cell(self.shell)
        readable = 'unreadable (every cell counts as a user cell)' if flags is None else 'readable'
        print(f'mode: {_state.mode}; request flags: {readable}; cwd: {os.getcwd()}')
        for child in _kernels.values():
            state = f'running (pid {child.pid})' if child.running else 'stopped'
            print(f'  {child.name}: {state}, started in {child.started_seconds or 0.0:.2f} s, cwd {child.known_cwd}')
