"""Which cells run in the host and which go to the Python child: the routing rules and the request check."""

# Deferred annotations are the default only from 3.14; this module must also import on Colab's 3.12 and 3.13.
from __future__ import annotations

import re
from typing import Final, Literal

type Mode = Literal['off', 'routed', 'explicit', 'local']
"""'routed': plain cells go to the child; 'explicit': only `%%the` cells do; 'local': the host runs everything."""

BOOTSTRAP_MARKER: Final[str] = '# the:bootstrap'
"""The first line of the bootstrap cell, which always runs on the host."""

HOST_CELL_MAGICS: Final[frozenset[str]] = frozenset(
    {'%%host', '%%bash', '%%sh', '%%shell', '%%writefile', '%%html', '%%javascript', '%%markdown'}
)
"""Cell magics that keep a cell on the host; every other cell magic (`%%time`, `%%capture`, ...) is routed."""

HOST_MODULE: Final[re.Pattern[str]] = re.compile(r'\bthe_colab\b')
"""A cell that names the host package runs on the host (the setup cell, `the_colab.stop`, ...)."""

ROUTE_MAGIC: Final[str] = '%%the'
"""The cell magic that sends one cell to the Python child; a routed plain cell is run behind it."""


def route(lines: list[str], mode: Mode, user_cell: bool | None) -> list[str]:
    """Return the cell's lines as the host must run them: unchanged, `%%host` stripped, or behind `%%the`.

    Note:
        `user_cell` is False for a silent or history-free execute request (front-end internals), which always
        passes through untouched; None means the request could not be read, and the cell is treated as a user cell.
    """
    if not lines or not ''.join(lines).strip():
        return lines

    first = lines[0].strip()
    magic = first.split(maxsplit=1)[0] if first.startswith('%') else ''
    if magic == '%%host':
        return lines[1:]
    if magic == ROUTE_MAGIC:
        return lines[1:] if mode == 'local' else lines
    if mode == 'routed' and user_cell is not False and not host_cell(lines):
        return [f'{ROUTE_MAGIC}\n', *lines]

    return lines


def host_cell(lines: list[str]) -> bool:
    """Whether a cell always runs on the host: the bootstrap, a host magic, `%bridge`, or a cell naming `the_colab`."""
    first = lines[0].strip()
    magic = first.split(maxsplit=1)[0] if first.startswith('%') else ''
    if first.startswith(BOOTSTRAP_MARKER) or magic in HOST_CELL_MAGICS or magic == '%bridge':
        return True

    return any(HOST_MODULE.search(line) for line in lines)


def user_cell(shell: object) -> bool | None:
    """Whether the shell is running a user's execute request (not silent, stored in history); None if unknown.

    Note:
        ipykernel 6 and 7 keep the request being handled on the kernel (`get_parent`); a plain IPython shell has no
        kernel, and then the answer is unknown.
    """
    kernel = getattr(shell, 'kernel', None)
    get_parent = getattr(kernel, 'get_parent', None)
    if not callable(get_parent):
        return None
    try:
        parent = get_parent('shell')
    except Exception:  # noqa: BLE001 - a front end's kernel may differ; unknown is the safe answer
        return None
    if not isinstance(parent, dict):
        return None

    header = parent.get('header') or {}
    content = parent.get('content') or {}
    if not isinstance(header, dict) or not isinstance(content, dict) or header.get('msg_type') != 'execute_request':
        return None

    return not content.get('silent', False) and bool(content.get('store_history', True))
