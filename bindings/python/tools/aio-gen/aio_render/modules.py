"""The files the tool writes: one module of `the.aio` per area, each with its `the` typing shell.

Example:
    >>> print(import_block(Imports(runtime=['import asyncio'], typing_only=[]), []))
    import asyncio
    from ._task import started
"""

import importlib
import inspect
import textwrap
from collections.abc import Iterator
from pathlib import Path

from .docstrings import module_docstring
from .formatting import formatted
from .imports import Imports, imports_for
from .model import AIO, HEADER, HELPER, PACKAGE, SHELLS, Entry, Rendered, RenderError, areas, entries, native_module
from .splicing import from_python
from .stubs import from_stub


def render_entry(entry: Entry) -> Rendered:
    """Renders one entry, from the sync function's source or from its stub.

    Args:
        entry (Entry): The entry.

    Returns:
        Rendered: The awaitable form.
    """
    if '.' in entry.sync:
        return from_stub(entry)

    public = importlib.import_module(entry.public)
    function = getattr(public, entry.sync)

    if function is getattr(native_module(entry.module), entry.native, None) or not inspect.isfunction(function):
        return from_stub(entry)

    return from_python(entry, function)


def import_block(imports: Imports, areas_here: list[str]) -> str:
    """The module's imports: those it runs, then those only type checkers read, under `if TYPE_CHECKING:`.

    Args:
        imports (Imports): The imports the functions need.
        areas_here (list[str]): The areas the module imports as its submodules.

    Returns:
        str: The block, unsorted.

    Example:
        >>> print(import_block(Imports(runtime=[], typing_only=['import numpy.typing']), ['store']))
        from typing import TYPE_CHECKING
        from ._task import started
        from . import store
        <BLANKLINE>
        if TYPE_CHECKING:
            import numpy.typing
    """
    helper = f'from .{HELPER} import started'
    gate = ['from typing import TYPE_CHECKING'] if imports.typing_only else []
    lines = '\n'.join([*imports.runtime, *gate, helper, *(f'from . import {area}' for area in areas_here)])

    if not imports.typing_only:
        return lines

    return lines + '\n\nif TYPE_CHECKING:\n' + textwrap.indent('\n'.join(imports.typing_only), '    ')


def raw(module: str) -> str:
    """An area's module before formatting.

    Args:
        module (str): The area; empty for the top level.

    Returns:
        str: The source.

    Raises:
        RenderError: Two entries of the area share a name.
    """
    chosen = [entry for entry in entries() if entry.module == module]
    names = sorted(entry.name for entry in chosen)

    if duplicates := sorted({name for name in names if names.count(name) > 1}):
        raise RenderError(f'the.aio.{module or ""}: two entries are named {", ".join(duplicates)}')

    rendered = [render_entry(entry) for entry in sorted(chosen, key=lambda entry: entry.name)]
    areas_here = [area for area in areas() if area] if not module else []
    exported = sorted(names + areas_here)

    parts = [
        HEADER + '\n' + module_docstring(module, names or areas_here),
        import_block(imports_for(rendered, set()), areas_here),
        *(function.source for function in rendered),
        '__all__ = [' + ', '.join(repr(name) for name in exported) + ']',
    ]

    return '\n\n\n'.join(parts) + '\n'


def path_of(module: str) -> Path:
    """Where one module of `the.aio` lives.

    Args:
        module (str): The area; empty for the top level.

    Returns:
        Path: The file.
    """
    return AIO / f'{module or "__init__"}.py'


def render(module: str) -> str:
    """The text of one module of `the.aio`, as `--write` writes it.

    Args:
        module (str): The area, such as `models`; empty for `aio/__init__.py`.

    Returns:
        str: The module's source.
    """
    return formatted(raw(module), path_of(module))


def shell_text(module: str) -> str:
    """The `the` typing shell of one module of `the.aio`, as the alias test requires it.

    Args:
        module (str): The dotted name below `thought_embeddings.aio`, such as `models` or `_task`; empty for the
            package.

    Returns:
        str: The shell's text.
    """
    real = f'{PACKAGE}.aio.{module}' if module else f'{PACKAGE}.aio'
    alias = 'the' + real.removeprefix(PACKAGE)
    lines = [
        f'"""`{alias}`: the same module as `{real}` (a typing shell).',
        '',
        'At run time `import the` aliases this name to the real module, so this file never executes.',
        '"""',
        '',
        f'from {real} import *',
        f'from {real} import __all__ as __all__',
    ]

    return '\n'.join(lines) + '\n'


def expected() -> Iterator[tuple[Path, str]]:
    """Every file the tool writes, with its text.

    Yields:
        tuple[Path, str]: Each file and what it should hold.
    """
    for module in areas():
        yield path_of(module), render(module)
        yield SHELLS / f'{module or "__init__"}.py', shell_text(module)

    yield SHELLS / f'{HELPER}.py', shell_text(HELPER)


def stale(files: dict[Path, str]) -> list[Path]:
    """The rendered modules and shells on disk that no entry asks for any more.

    Args:
        files (dict[Path, str]): Every file the tool writes.

    Returns:
        list[Path]: The files to remove.
    """
    present = [path for folder in (AIO, SHELLS) if folder.is_dir() for path in folder.glob('*.py')]

    return sorted(path for path in present if path not in files and path != AIO / f'{HELPER}.py')
