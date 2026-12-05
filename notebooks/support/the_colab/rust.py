"""The host side of a Rust notebook: after its two setup cells, every cell runs in the Rust kernel `the-rust`.

Colab runs only Python kernels, so a Rust notebook opens on one, as it does anywhere else. Its setup cells build the
Rust kernel; `attach` then starts that kernel as a child and hands it every later cell, which stays plain Rust.
"""

# Deferred annotations are the default only from 3.14; this module must also import on Colab's 3.12 and 3.13.
from __future__ import annotations

import atexit
from pathlib import Path
from typing import Final

from IPython.core.magic import Magics, cell_magic, magics_class

from .bridge import routing
from .bridge.kernel import BridgeError, ChildKernel, Value

NAME: Final[str] = 'rust'
"""The child's name in the messages it prints."""

MAGIC: Final[str] = '%%rust'
"""The cell magic a routed cell runs behind; a cell may also start with it by hand."""

# A start clones the kernel's build folder: seconds where the file system shares blocks (a Mac), a whole copy of
# several GiB elsewhere (Colab's disk).
START_SECONDS: Final[float] = 900.0
"""How long the Rust kernel may take to answer its first request."""

LAUNCHER: Final[str] = 'notebooks/kernel/launch.sh'
"""The kernel's launcher, from the workspace root: it refuses with one line when the kernel is not built."""

_child: list[ChildKernel] = []


def route(lines: list[str], user_cell: bool | None) -> list[str]:
    r"""Return the cell's lines as the host must run them: behind `%%rust`, or unchanged.

    Note:
        A cell that opens with a cell magic (`%%time`, `%%rust` by hand) is that magic's, and a cell of line magics,
        shell commands and `#` comments only stays on the host (the setup cells among them); so does a front end's
        own silent request (`user_cell` False). Everything else is Rust: a Rust cell always holds a line that starts
        otherwise, an attribute such as `#[derive(Debug)]` being followed by its item.

    Example:
        >>> route(['let x = 1;'], True)
        ['%%rust\n', 'let x = 1;']
        >>> route(['# list the folder\n', '!ls \\\n', '  -a'], True)
        ['# list the folder\n', '!ls \\\n', '  -a']
    """
    # A shell line may go on over several, each but the last ending in a backslash.
    written = ''.join(lines).replace('\\\n', ' ').splitlines()
    written = [line.lstrip() for line in written if line.strip()]
    host = bool(written) and written[0].startswith('%%')
    host = host or all(line.startswith(('%', '!', '#')) for line in written)
    if host or user_cell is False:
        return lines

    return [f'{MAGIC}\n', *lines]


def _transform(lines: list[str]) -> list[str]:
    """Input transformer: send a user cell to the Rust kernel."""
    from IPython import get_ipython  # noqa: PLC0415

    return route(lines, routing.user_cell(get_ipython()))


# `check_complete` skips transformers that declare side effects, so "is this cell complete?" answers are unaffected.
_transform.has_side_effects = True  # type: ignore[attr-defined]


@magics_class
class RustMagics(Magics):
    """The `%%rust` cell magic: run the cell in the Rust kernel and show its output here."""

    @cell_magic
    def rust(self, line: str, cell: str) -> Value | None:
        """Run the cell in the Rust kernel; a cell that does not compile or panics fails here too."""
        if not _child:
            raise BridgeError('no Rust kernel: run the setup cells at the top of the notebook')

        result = _child[0].execute(cell)
        if result.value is None:
            return None

        return Value(result.value, result.value_metadata)


def attach(root: Path) -> None:
    """Start the Rust kernel of the workspace at `root` and send it every later cell; a second call starts it anew.

    Raises:
        KernelDied: When the kernel does not start; its launcher's one line says why (most often: not built yet).

    Example:
        >>> attach(Path('/content/thought-embeddings'))  # doctest: +SKIP
    """
    from IPython import get_ipython  # noqa: PLC0415

    shell = get_ipython()
    if shell is None:
        raise BridgeError('a Rust notebook runs in a Jupyter kernel')

    for old in _child:
        old.shutdown()
    _child.clear()

    child = ChildKernel(
        NAME,
        ['bash', str(root / LAUNCHER), '{connection_file}'],
        cwd=root,
        startup_timeout=START_SECONDS,
        interrupt_mode='message',
    )
    child.start()
    _child.append(child)

    if _transform not in shell.input_transformers_cleanup:
        shell.input_transformers_cleanup.append(_transform)
        shell.register_magics(RustMagics)

    print(f'Rust kernel ready in {child.started_seconds or 0.0:.1f} s: every cell from here on is Rust')


def _shutdown() -> None:
    for child in _child:
        child.shutdown()


atexit.register(_shutdown)
