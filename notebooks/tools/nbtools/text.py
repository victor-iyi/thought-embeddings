"""The text form of a notebook: the jupytext percent round trip."""

import json
import pathlib
from typing import Final

from .cells import NativeNotebook, is_native, normalise, render

# Magics stay as written in the notebook and are commented in the text form, so `%%the` and `%%bash` survive.
PERCENT: Final = {'extension': '.py', 'format_name': 'percent', 'comment_magics': True}
"""The jupytext format of the text form."""


def _native_at(path: pathlib.Path) -> bool:
    """Whether `path` holds a notebook of the Rust kernel; a missing file or one that does not parse holds none."""
    try:
        return is_native(json.loads(path.read_text(encoding='utf-8')))
    except OSError, ValueError, AttributeError:
        return False


def from_text(source: pathlib.Path, destination: pathlib.Path) -> None:
    """Read a percent-format script and write the stamped notebook.

    Raises:
        NativeNotebook: The script, or the notebook already at `destination`, belongs to the Rust kernel.
    """
    import jupytext  # noqa: PLC0415 - needed only here, so every other command runs without it

    if _native_at(destination):
        raise NativeNotebook

    notebook = jupytext.read(source, fmt=PERCENT)
    if is_native(notebook):
        raise NativeNotebook

    stamped = render(normalise(notebook))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(stamped, encoding='utf-8')


def to_text(notebook: pathlib.Path) -> str:
    """Return the percent-format script of a notebook.

    Raises:
        NativeNotebook: The Rust kernel runs the notebook; its cells are no Python script.
    """
    import jupytext  # noqa: PLC0415 - needed only here, so every other command runs without it

    read = jupytext.read(notebook, fmt='ipynb')
    if is_native(read):
        raise NativeNotebook

    return jupytext.writes(read, fmt=PERCENT)
