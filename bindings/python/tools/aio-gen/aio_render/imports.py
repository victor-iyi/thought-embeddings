"""The imports a rendered module needs: each name bound once, as the module it was copied from binds it.

Example:
    >>> [third_party(line) for line in ('import numpy.typing', 'from typing import Any', 'from ..store import Key')]
    [True, False, False]
"""

import ast
import builtins
import collections.abc
import importlib
import importlib.util
import sys
import typing
from dataclasses import dataclass

from .model import PACKAGE, Context, Rendered, RenderError


@dataclass(frozen=True, slots=True)
class Imports:
    """The import lines of a rendered module, split by when they must run.

    Attributes:
        runtime: The lines the module runs when it is imported.
        typing_only: The lines only type checkers need, written under `if TYPE_CHECKING:`.

    Example:
        >>> Imports(runtime=['import asyncio'], typing_only=['import numpy.typing']).typing_only
        ['import numpy.typing']
    """

    runtime: list[str]
    typing_only: list[str]


def relative(name: str) -> str:
    """A dotted module name as `the.aio`'s modules import it: relative inside the package, absolute outside.

    Args:
        name (str): The absolute dotted name.

    Returns:
        str: The name to write after `from`.
    """
    if name == PACKAGE:
        return '..'

    if name.startswith(f'{PACKAGE}.'):
        return '..' + name.removeprefix(f'{PACKAGE}.')

    return name


def bindings(context: Context) -> dict[str, str]:
    """The import line each top-level name of a module is bound by, written as `the.aio` imports it.

    Args:
        context (Context): The module.

    Returns:
        dict[str, str]: Each imported name and the import that binds it.
    """
    found: dict[str, str] = {}

    for node in context.tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.partition('.')[0]
                found[bound] = f'import {alias.name}' + (f' as {alias.asname}' if alias.asname else '')
        elif isinstance(node, ast.ImportFrom):
            source = importlib.util.resolve_name('.' * node.level + (node.module or ''), context.package)

            for alias in node.names:
                bound = alias.asname or alias.name
                suffix = f' as {alias.asname}' if alias.asname else ''
                found[bound] = f'from {relative(source)} import {alias.name}{suffix}'

    return found


def defined(context: Context) -> set[str]:
    """The names a module defines at its top level: functions, classes, assignments and type aliases.

    Args:
        context (Context): The module.

    Returns:
        set[str]: The names.
    """
    names: set[str] = set()

    for node in context.tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.TypeAlias):
            names.add(node.name.id)

    return names


def line_for(function: Rendered, name: str, imported: dict[str, str], local: set[str]) -> str | None:
    """The import line that binds one name a rendered function reads, as its source module binds it.

    Args:
        function (Rendered): The function.
        name (str): The name.
        imported (dict[str, str]): The import line of each name the source module imports.
        local (set[str]): The names the source module defines.

    Returns:
        str | None: The line, or None for a builtin, which needs none.

    Raises:
        RenderError: The name is bound to nothing the tool can import.

    Example:
        >>> context = Context('thought_embeddings.store', 'thought_embeddings', ast.parse('from typing import Any'))
        >>> function = Rendered('', frozenset({'Any'}), frozenset(), context)
        >>> line_for(function, 'Any', bindings(context), defined(context))
        'from typing import Any'
    """
    if name == '_native' and function.context.package == f'{PACKAGE}._native':
        return native_import(function.context.name)

    if name in imported:
        return imported[name]

    if name in local:
        return f'from {relative(function.context.name)} import {name}'

    return standard_line(function, name)


def standard_line(function: Rendered, name: str) -> str | None:
    """The import line of a name its source module leaves to the language: a builtin or a standard-library name.

    Args:
        function (Rendered): The function that reads it.
        name (str): The name.

    Returns:
        str | None: The line, or None for a builtin, which needs none.

    Raises:
        RenderError: The name is bound to nothing the tool can import.

    Example:
        >>> function = Rendered('', frozenset(), frozenset(), Context('m', '', ast.parse('')))
        >>> standard_line(function, 'len'), standard_line(function, 'Sequence')
        (None, 'from collections.abc import Sequence')
    """
    if hasattr(builtins, name):
        return None

    if name == 'asyncio':
        return 'import asyncio'

    if hasattr(collections.abc, name):
        return f'from collections.abc import {name}'

    if hasattr(typing, name):
        return f'from typing import {name}'

    raise RenderError(f'{function.context.name}: `{name}` is bound to nothing the tool can import')


def third_party(line: str) -> bool:
    """Whether an import line reaches outside both the package and the standard library.

    Args:
        line (str): The line, as `the.aio` writes it.

    Returns:
        bool: True for a module such as `numpy.typing`, or one that exists for type checkers only (`_typeshed`).

    Example:
        >>> third_party('from _typeshed import StrPath'), third_party('import asyncio')
        (True, False)
    """
    statement = ast.parse(line).body[0]

    if isinstance(statement, ast.Import):
        top = statement.names[0].name.partition('.')[0]
    else:
        assert isinstance(statement, ast.ImportFrom)

        if statement.level:
            return False

        top = (statement.module or '').partition('.')[0]

    return top != PACKAGE and top not in sys.stdlib_module_names


def same(first: object, second: object, *, gated: bool) -> bool:
    """Whether two bindings of a name are one: the same object, or for a line never run, the same text.

    Args:
        first (object): What the name was bound to first.
        second (object): What another function binds it to.
        gated (bool): Whether the line is for type checkers alone, so each is the line's text.

    Returns:
        bool: True when they agree.

    Example:
        >>> same('import numpy', 'import numpy', gated=True), same([], [], gated=False)
        (True, False)
    """
    return first == second if gated else first is second


def imports_for(rendered: list[Rendered], extra: set[str]) -> Imports:
    """The import lines a module of rendered functions needs, each name bound once.

    Note:
        A name from outside the package and the standard library that no function evaluates (one read only in
        annotations) is imported for type checkers alone, so importing `the.aio` never loads a library such as NumPy.

    Args:
        rendered (list[Rendered]): The functions.
        extra (set[str]): Names bound elsewhere in the module, which need no import.

    Returns:
        Imports: The lines, unsorted, split by when they run.

    Raises:
        RenderError: A name the functions read is bound to two different objects, or to nothing.

    Example:
        >>> source = ast.parse('import numpy.typing; from typing import Any')
        >>> context = Context('thought_embeddings.verdict', 'thought_embeddings', source)
        >>> function = Rendered('', frozenset({'numpy', 'Any', 'len'}), frozenset({'Any'}), context)
        >>> imports_for([function], set())
        Imports(runtime=['from typing import Any'], typing_only=['import numpy.typing'])
    """
    evaluated = set().union(*(function.runtime for function in rendered))
    lines: dict[str, tuple[str, object, bool]] = {}

    for function in rendered:
        imported = bindings(function.context)
        local = defined(function.context)

        for name in sorted(function.needs - extra):
            line = line_for(function, name, imported, local)

            if line is None:
                continue

            # A line for type checkers alone is never run, so it is compared by its text, not by what it binds.
            gated = name not in evaluated and third_party(line)
            target: object = line if gated else resolve(line)

            if not gated:
                line = importable(line, name, target)

            if name in lines and not same(lines[name][1], target, gated=gated):
                raise RenderError(f'`{name}` is bound to two different objects: `{lines[name][0]}` and `{line}`')

            lines.setdefault(name, (line, target, gated))

    return Imports(
        runtime=[line for line, _, gated in lines.values() if not gated],
        typing_only=[line for line, _, gated in lines.values() if gated],
    )


def importable(line: str, name: str, target: object) -> str:
    """An import line that runs: a name of a native submodule, which Python cannot import from, comes from its area.

    Args:
        line (str): The import line, as the stub would bind the name.
        name (str): The name it binds.
        target (object): The object it binds.

    Returns:
        str: The line, or the same name imported from the public module of the same area.

    Raises:
        RenderError: The area's public module does not hand out the same object under that name.
    """
    prefix = 'from .._native.'

    if not line.startswith(prefix):
        return line

    area = line.removeprefix(prefix).partition(' ')[0]
    public = importlib.import_module(f'{PACKAGE}.{area}')

    if getattr(public, name, None) is not target:
        raise RenderError(f'`{name}` of the native `{area}` is not `{PACKAGE}.{area}.{name}`')

    return f'from ..{area} import {name}'


def native_import(name: str) -> str:
    """The import that binds `_native` to a native module, as a form rendered from its stub calls it.

    Args:
        name (str): The native module's dotted name, such as `thought_embeddings._native.runs`.

    Returns:
        str: The import line.
    """
    area = name.removeprefix(f'{PACKAGE}._native').removeprefix('.')

    return f'from .._native import {area} as _native' if area else 'from .. import _native'


def resolve(line: str) -> object:
    """The object an import line written for `the.aio` binds.

    Args:
        line (str): The line.

    Returns:
        object: The module or the object it imports.
    """
    statement = ast.parse(line).body[0]

    if isinstance(statement, ast.Import):
        return importlib.import_module(statement.names[0].name)

    assert isinstance(statement, ast.ImportFrom)
    source = importlib.util.resolve_name('.' * statement.level + (statement.module or ''), f'{PACKAGE}.aio')
    name = statement.names[0].name

    return getattr(module_named(source), name)


def module_named(name: str) -> object:
    """A module by its dotted name, a submodule of the native extension (not importable by name) included.

    Args:
        name (str): The dotted name.

    Returns:
        object: The module.
    """
    if name in sys.modules:
        return sys.modules[name]

    head, _, rest = name.partition(f'{PACKAGE}._native.')

    if head or not rest:
        return importlib.import_module(name)

    found: object = importlib.import_module(f'{PACKAGE}._native')

    for part in rest.split('.'):
        found = getattr(found, part)

    return found
