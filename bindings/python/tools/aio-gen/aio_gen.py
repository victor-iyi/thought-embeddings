"""Renders `the.aio` from `_native.AWAITABLES` and the sync wrappers; the renderer itself is the `aio_render` package.

Run it from `bindings/python` after a change to the list or to a sync wrapper it copies:

    uv run python tools/aio-gen/aio_gen.py --write

`--check` writes nothing and fails, naming the command, when a file differs from what it would write.

Example:
    >>> COMMAND
    'uv run python tools/aio-gen/aio_gen.py --write'
"""

import sys
from pathlib import Path
from typing import Final

HERE: Final[str] = str(Path(__file__).resolve().parent)
"""This folder, which holds the `aio_render` package."""

# Run as a script, Python puts this folder on the path; loaded from its path, as the tests load it, it is not there.
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from aio_render.cli import main  # noqa: E402
from aio_render.model import COMMAND  # noqa: E402
from aio_render.modules import expected, stale  # noqa: E402

__all__ = ['COMMAND', 'expected', 'main', 'stale']

if __name__ == '__main__':
    main()
