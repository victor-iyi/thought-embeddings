"""Where the renderer reads and writes, and the entries, functions and modules it works on.

Example:
    >>> AIO.relative_to(ROOT).as_posix()
    'python/thought_embeddings/aio'
"""

import ast
import functools
import importlib
import inspect
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Final

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
"""The Python package's project folder, `bindings/python`."""

PACKAGE: Final[str] = 'thought_embeddings'
"""The package `the.aio` is part of."""

AIO: Final[Path] = ROOT / 'python' / PACKAGE / 'aio'
"""The folder the rendered modules go to."""

SHELLS: Final[Path] = ROOT / 'python' / 'the' / 'aio'
"""The folder their `the` typing shells go to."""

STUBS: Final[Path] = ROOT / 'python' / PACKAGE / '_native'
"""The generated stubs of the native module."""

COMMAND: Final[str] = 'uv run python tools/aio-gen/aio_gen.py --write'
"""The command that renders every file again, run from `bindings/python`."""

HELPER: Final[str] = '_task'
"""The hand-written module of `the.aio` that holds `started`."""

HEADER: Final[str] = (
    '# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.\n'
    f'# Render again with `{COMMAND}` in bindings/python.\n'
)
"""The first lines of every rendered module."""


class RenderError(Exception):
    """Raised for an entry the tool refuses to render, naming it and why."""


@dataclass(frozen=True, slots=True)
class Entry:
    """One awaitable call, as `_native.AWAITABLES` lists it.

    Attributes:
        module: The area of `the.aio`; empty for the package's top level.
        name: The name in `the.aio`.
        sync: The sync name it mirrors: a function's name, or `Class.method`.
        native: The native call inside the sync name; the rendered form awaits `start_<native>`.
        form: How the `start_` twin runs: `core`, `thread` or `either`.
    """

    module: str
    name: str
    sync: str
    native: str
    form: str

    @property
    def public(self) -> str:
        """The dotted name of the sync name's module, such as `thought_embeddings.models`."""
        return f'{PACKAGE}.{self.module}' if self.module else PACKAGE

    @property
    def spelled(self) -> str:
        """The sync name as a user writes it, such as `the.models.fetch`."""
        return f'the.{self.module}.{self.sync}' if self.module else f'the.{self.sync}'


@dataclass(frozen=True, slots=True)
class Context:
    """A module the tool copies from: its dotted name, its package and its source.

    Attributes:
        name: The module's dotted name; for a stub, the native module's.
        package: The package its relative imports resolve against.
        tree: Its parsed source.
    """

    name: str
    package: str
    tree: ast.Module


@dataclass(frozen=True, slots=True)
class Rendered:
    """One function's source and the names it needs from elsewhere.

    Attributes:
        source: The `async def`, unformatted.
        needs: The names it reads that are not its own.
        runtime: Those of `needs` it evaluates when it is defined or called, rather than only in annotations.
        context: The module whose bindings those names resolve against.

    Example:
        >>> context = Context('thought_embeddings.store', 'thought_embeddings', ast.parse(''))
        >>> Rendered('async def f(): ...', frozenset({'Key'}), frozenset(), context).needs
        frozenset({'Key'})
    """

    source: str
    needs: frozenset[str]
    runtime: frozenset[str]
    context: Context


@functools.cache
def entries() -> tuple[Entry, ...]:
    """Every awaitable call the native module lists.

    Returns:
        tuple[Entry, ...]: The entries, in the list's order; read once per run.

    Example:
        >>> entries() is entries()
        True
    """
    native = importlib.import_module(f'{PACKAGE}._native')

    return tuple(Entry(*row) for row in native.AWAITABLES)


def areas() -> tuple[str, ...]:
    """The areas of `the.aio`, the top level first.

    Returns:
        tuple[str, ...]: Each area once, sorted, `''` first.
    """
    return tuple(sorted({entry.module for entry in entries()} | {''}))


def native_module(module: str) -> types.ModuleType:
    """The native submodule of an area, or the native module itself for the top level.

    Args:
        module (str): The area.

    Returns:
        types.ModuleType: The module.
    """
    native = importlib.import_module(f'{PACKAGE}._native')

    return getattr(native, module) if module else native


@functools.cache
def context_of(module: types.ModuleType) -> Context:
    """A Python module as the tool reads it.

    Args:
        module (types.ModuleType): The module.

    Returns:
        Context: Its name, package and parsed source; each module is parsed once per run.

    Example:
        >>> import thought_embeddings
        >>> context_of(thought_embeddings) is context_of(thought_embeddings)
        True
    """
    package = module.__name__ if hasattr(module, '__path__') else module.__name__.rpartition('.')[0]

    return Context(name=module.__name__, package=package, tree=ast.parse(inspect.getsource(module)))
