"""Which cells the host kernel keeps and which it routes to the Python child, and the explicit form of that routing."""

import pathlib
from types import ModuleType

import nbformat
from IPython.core.inputtransformer2 import TransformerManager

from .cells import NativeNotebook, Node, is_native, normalise, render
from .support import SupportUnavailable, import_support, support


class RoutingUnavailable(Exception):  # noqa: N818 - a status to report, not a failure to raise upward
    """The host package's routing rules could not be imported; the message says why."""


def rules(root: pathlib.Path) -> ModuleType:
    """The host package's routing rules from `root`, the one definition both the bridge and this tool apply."""
    with support(root):
        try:
            return import_support('the_colab.bridge.routing')
        except SupportUnavailable as error:
            raise RoutingUnavailable(str(error)) from error


def host_lines(source: str) -> list[str]:
    """The cell's lines as the bridge's input transformer receives them: after IPython's own cleanup transforms."""
    lines = (source if source.endswith('\n') else source + '\n').splitlines(keepends=True)
    for transform in TransformerManager().cleanup_transforms:
        lines = transform(lines)

    return lines


def routed_magic(source: str, router: ModuleType) -> str | None:
    """The magic line the bridge, in routed mode, puts above a user cell with this source, or `None` (kept as is)."""
    lines = host_lines(source)
    routed = router.route(lines, 'routed', True)

    return routed[0] if len(routed) == len(lines) + 1 and routed[1:] == lines else None


def explicit_source(source: str, router: ModuleType) -> str:
    """Return `source` behind the `%%the` line the router would route it with, else as is."""
    magic = routed_magic(source, router)

    return source if magic is None else f'{magic}{source}'


def to_explicit(notebook: Node, router: ModuleType) -> int:
    """Stamp `%%the` on every routed code cell, in place; count them."""
    changed = 0
    for cell in notebook.cells:
        if cell.cell_type != 'code':
            continue

        stamped = explicit_source(cell.source, router)
        if stamped != cell.source:
            cell.source = stamped
            changed += 1

    return changed


def explicit_text(text: str, router: ModuleType) -> tuple[str, int]:
    """Return the explicit form of the notebook file text `text`, stamped, and the number of cells it changed.

    Raises:
        NativeNotebook: The Rust kernel runs the notebook, which has no host to route from.
    """
    read = nbformat.reads(text, as_version=nbformat.NO_CONVERT)
    if is_native(read):
        raise NativeNotebook

    # Stamped first, so no cell starts with the blank lines or indent that would put `%%the` above a host magic.
    notebook = normalise(read)
    changed = to_explicit(notebook, router)

    return render(normalise(notebook)), changed
