"""The names a rendered function reads, binds itself, and evaluates at run time rather than only in annotations.

Example:
    >>> sorted(read_names(ast.parse("cast('list[Key]', value)")))
    ['Key', 'cast', 'list', 'value']
"""

import ast
from typing import Final

STARTED: Final[str] = 'started'
"""The helper every rendered function awaits through, imported by the module itself."""


def read_names(node: ast.AST) -> set[str]:
    """The names a piece of code reads, those in the string type of a `cast` included.

    Args:
        node (ast.AST): The code.

    Returns:
        set[str]: The names read.
    """
    names: set[str] = set()

    for inner in ast.walk(node):
        if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Load):
            names.add(inner.id)
        elif (
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Name)
            and inner.func.id == 'cast'
            and inner.args
            and isinstance(inner.args[0], ast.Constant)
            and isinstance(inner.args[0].value, str)
        ):
            names |= read_names(ast.parse(inner.args[0].value, mode='eval'))

    return names


def own_names(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """The names a function binds itself: its parameters, and whatever its body assigns.

    Args:
        function (ast.FunctionDef | ast.AsyncFunctionDef): The function.

    Returns:
        set[str]: The names.
    """
    arguments = function.args
    names = {argument.arg for argument in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
    names |= {argument.arg for argument in (arguments.vararg, arguments.kwarg) if argument is not None}

    for inner in ast.walk(function):
        if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store | ast.Del):
            names.add(inner.id)
        elif isinstance(inner, ast.arg):
            names.add(inner.arg)

    return names


def runtime_names(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """The names a function evaluates: in its body, its defaults and its decorators, its annotations left out.

    Note:
        Annotations are evaluated only on request (PEP 649), and the type string of a `cast` never, so a name read
        nowhere else can be imported for type checkers alone.

    Args:
        function (ast.FunctionDef | ast.AsyncFunctionDef): The function.

    Returns:
        set[str]: The names, those a `cast`'s type string reads left out.

    Example:
        >>> function = ast.parse('def f(x: Path = DEFAULT) -> None: return go(x)').body[0]
        >>> sorted(runtime_names(function))
        ['DEFAULT', 'go', 'x']
    """
    arguments = function.args
    defaults = [*arguments.defaults, *(default for default in arguments.kw_defaults if default is not None)]
    names: set[str] = set()

    for node in [*function.body, *defaults, *function.decorator_list]:
        for inner in ast.walk(node):
            if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Load):
                names.add(inner.id)

    return names


def needs_of(function: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[frozenset[str], frozenset[str]]:
    """The names a rendered function reads that are not its own, and those of them it evaluates at run time.

    Args:
        function (ast.FunctionDef | ast.AsyncFunctionDef): The rendered function.

    Returns:
        tuple[frozenset[str], frozenset[str]]: Every name it needs, and the subset it evaluates.

    Example:
        >>> function = ast.parse('async def f(x: Path = DEFAULT) -> None: return await started(go, x)').body[0]
        >>> [sorted(names) for names in needs_of(function)]
        [['DEFAULT', 'Path', 'go'], ['DEFAULT', 'go']]
    """
    foreign = own_names(function) | {STARTED}
    needs = frozenset(read_names(function) - foreign)

    return needs, frozenset(runtime_names(function) & needs)
