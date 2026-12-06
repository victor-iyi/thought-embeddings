"""The formatting check for the cells of a Rust-kernel notebook, with the repository's rustfmt settings."""

import pathlib
import shutil
import subprocess
import textwrap
from typing import Final

TIMEOUT_SECONDS: Final = 60
"""Longest a single rustfmt run may take; a cell is a few dozen lines."""

WRAPPER_OPEN: Final = 'fn cell() {\n'
"""Opens the function that holds a cell's statements while they are formatted."""

WRAPPER_CLOSE: Final = '\n}\n'
"""Closes that function."""


class RustfmtUnavailable(Exception):  # noqa: N818 - a status to report, not a failure to raise upward
    """rustfmt is not on the path."""


def available() -> bool:
    """Whether `rustfmt` can be run."""
    return shutil.which('rustfmt') is not None


def _format(code: str, root: pathlib.Path) -> tuple[str | None, str]:
    """Run rustfmt on `code`: the formatted text, or `None` and the first line of its complaint."""
    command = ['rustfmt', '--edition', '2024']
    if (root / 'rustfmt.toml').is_file():
        command += ['--config-path', str(root)]

    try:
        done = subprocess.run(
            command, input=code, capture_output=True, text=True, timeout=TIMEOUT_SECONDS, check=False, cwd=root
        )
    except FileNotFoundError as error:
        raise RustfmtUnavailable from error
    except subprocess.TimeoutExpired:
        return None, f'rustfmt did not finish in {TIMEOUT_SECONDS} s'

    if done.returncode != 0:
        lines = [line for line in done.stderr.splitlines() if line.strip()]

        return None, lines[0] if lines else f'rustfmt exited with {done.returncode}'

    return done.stdout, ''


def _unwrap(formatted: str) -> str:
    """Take the statements back out of the wrapper function and undo the indent rustfmt gave them."""
    lines = formatted.rstrip('\n').split('\n')

    return textwrap.dedent('\n'.join(lines[1:-1]))


def _lines(text: str) -> list[str]:
    """The lines of `text` without trailing space on each and without trailing blank lines."""
    return [line.rstrip() for line in text.rstrip().split('\n')]


def first_difference(actual: str, expected: str) -> int:
    """The 1-based line of the first difference between two texts, ignoring trailing space."""
    left, right = _lines(actual), _lines(expected)
    for number, (a, b) in enumerate(zip(left, right, strict=False), start=1):
        if a != b:
            return number

    return min(len(left), len(right)) + 1


def problem(body: str, root: pathlib.Path) -> str | None:
    """Return what is wrong with a Rust cell's formatting, or `None` when rustfmt is satisfied.

    Note:
        A cell holds statements and may end in an expression, which is no whole file: it is formatted inside a
        function and unwrapped again.
    """
    if not body.strip():
        return None

    formatted, complaint = _format(WRAPPER_OPEN + body + WRAPPER_CLOSE, root)
    if formatted is None:
        return f'does not parse as Rust ({complaint})'

    formatted = _unwrap(formatted)
    if _lines(formatted) == _lines(body):
        return None

    return f'is not rustfmt-formatted (first difference at line {first_difference(formatted, body)} of the cell)'
