"""The runtime card: the machine's rows, and the card shown once as plain text and HTML."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING

from the_colab.runtime.probe import size

if TYPE_CHECKING:
    from the_colab.runtime import Facts


def describe(found: Facts) -> list[tuple[str, str]]:
    """The machine rows of the runtime card."""
    gpus = ', '.join(
        gpu.name
        + (f' ({size(gpu.memory_total)})' if gpu.memory_total else '')
        + (f' ({gpu.cores} cores)' if gpu.cores else '')
        for gpu in found.gpus
    )
    cuda = 'none'
    if found.cuda is not None:
        cuda = f'{found.cuda.version} (CUDARC_CUDA_VERSION={found.cuda.code}, from {found.cuda.source})'

    driver = found.driver or 'none'
    if found.driver_cuda:
        driver += f' (supports CUDA {found.driver_cuda})'

    return [
        ('runtime', ('Colab' if found.colab else 'local') + f', {found.system} {found.machine}'),
        ('gpu', gpus or 'none'),
        ('driver', driver),
        ('cuda toolkit', cuda),
        ('cores', str(found.cores)),
        ('ram', size(found.ram_total)),
        ('disk free', size(found.disk_free)),
        ('glibc', found.glibc or 'none'),
        ('python (host)', found.python),
        ('rustc', found.rustc or 'not installed'),
    ]


def card_text(rows: list[tuple[str, str]]) -> str:
    """The card as aligned plain text."""
    width = max((len(name) for name, _ in rows), default=0)

    return '\n'.join(f'{name.ljust(width)}  {value}' for name, value in rows)


def card_html(rows: list[tuple[str, str]]) -> str:
    """The card as a small self-contained HTML table."""
    body = ''.join(
        f'<tr><th style="text-align:left;padding:1px 12px 1px 0">{html.escape(name)}</th>'
        f'<td style="text-align:left;font-family:monospace">{html.escape(value)}</td></tr>'
        for name, value in rows
    )

    return f'<table style="border-collapse:collapse;font-size:12px">{body}</table>'


def show_card(rows: list[tuple[str, str]]) -> None:
    """Show the card once: one output that carries both the plain text and the HTML."""
    try:
        from IPython import get_ipython  # noqa: PLC0415 - the card also prints outside IPython
        from IPython.display import display  # noqa: PLC0415
    except ImportError:
        print(card_text(rows))

        return

    if get_ipython() is None:
        print(card_text(rows))

        return

    display({'text/plain': card_text(rows), 'text/html': card_html(rows)}, raw=True)
