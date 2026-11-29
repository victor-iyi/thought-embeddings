"""Renders an entry from its sync wrapper's own source: its native call spliced into an await of the `start_` twin.

Example:
    >>> offset('é = 1', 1, 2)
    1
"""

import ast
import inspect
import sys
import textwrap
import types
import webbrowser
from collections.abc import Callable
from typing import Final

from .docstrings import docstring_of
from .model import Entry, Rendered, RenderError, context_of, native_module
from .names import needs_of

# A sync wrapper may call these after its native call; on an event loop's thread they would hold the loop while they
# wait (`webbrowser.open` starts a helper process and waits for it), so the awaitable form runs them on a thread.
OFF_LOOP: Final[tuple[Callable[..., object], ...]] = (webbrowser.open,)
"""Calls that wait, which an awaitable form makes `await asyncio.to_thread(<call>, <arguments>)`."""


def offset(text: str, line: int, column: int) -> int:
    """The index into `text` of a position as `ast` gives it: a 1-based line and a UTF-8 byte column.

    Args:
        text (str): The source.
        line (int): The line, from 1.
        column (int): The byte offset in that line.

    Returns:
        int: The character index.
    """
    lines = text.splitlines(keepends=True)
    start = sum(len(before) for before in lines[: line - 1])

    return start + len(lines[line - 1].encode()[:column].decode())


def span(text: str, node: ast.AST) -> tuple[int, int]:
    """Where a node lies in its source, as character indices.

    Args:
        text (str): The source.
        node (ast.AST): The node.

    Returns:
        tuple[int, int]: Its start and end.
    """
    start = offset(text, node.lineno, node.col_offset)  # type: ignore[attr-defined]
    end = offset(text, node.end_lineno, node.end_col_offset)  # type: ignore[attr-defined]

    return start, end


def segment(text: str, node: ast.AST) -> str:
    """The source text of a node.

    Args:
        text (str): The source.
        node (ast.AST): The node.

    Returns:
        str: Its text.
    """
    start, end = span(text, node)

    return text[start:end]


def splice(text: str, node: ast.AST, replacement: str) -> str:
    """The source with one node's text replaced.

    Args:
        text (str): The source.
        node (ast.AST): The node.
        replacement (str): Its new text.

    Returns:
        str: The new source.
    """
    start, end = span(text, node)

    return text[:start] + replacement + text[end:]


def calls_of(function: ast.AST, matches: Callable[[ast.expr], bool]) -> list[ast.Call]:
    """The calls in a function whose callee `matches` accepts.

    Args:
        function (ast.AST): The function.
        matches (Callable[[ast.expr], bool]): Says whether a callee is the one sought.

    Returns:
        list[ast.Call]: The calls, in source order.
    """
    return [node for node in ast.walk(function) if isinstance(node, ast.Call) and matches(node.func)]


def passes_cancel(call: ast.Call) -> bool:
    """Whether a call passes `cancel=cancel`, directly or inside a `**helper(..., cancel=cancel)` it unpacks.

    Args:
        call (ast.Call): The call.

    Returns:
        bool: True when the call's own `cancel` reaches the native.
    """
    for keyword in call.keywords:
        value = keyword.value

        if keyword.arg == 'cancel' and isinstance(value, ast.Name) and value.id == 'cancel':
            return True

        if keyword.arg is None and isinstance(value, ast.Call) and passes_cancel(value):
            return True

    return False


def awaited_call(call: str, callee: str, start: str) -> str:
    """The text of a native call made an await of its `start_` twin through `started`, its arguments as written.

    Args:
        call (str): The call's text.
        callee (str): Its callee's text, which the call starts with.
        start (str): The `start_` twin's text.

    Returns:
        str: The await.
    """
    inside = call.removeprefix(callee).removeprefix('(')
    joiner = '' if inside.lstrip().startswith(')') else ', '

    return f'await started({start}{joiner}{inside}'


def off_loop(call: str, callee: str) -> str:
    """The text of a call that waits, made an await of it on a worker thread, its arguments as written.

    Args:
        call (str): The call's text.
        callee (str): Its callee's text, which the call starts with.

    Returns:
        str: The await.
    """
    inside = call.removeprefix(callee).removeprefix('(')
    joiner = '' if inside.lstrip().startswith(')') else ', '

    return f'await asyncio.to_thread({callee}{joiner}{inside}'


def needs_parentheses(function: ast.AST, call: ast.Call) -> bool:
    """Whether the call, made an await, must be parenthesised where it stands.

    Args:
        function (ast.AST): The function the call is in.
        call (ast.Call): The call.

    Returns:
        bool: True when it is the object of an attribute, a subscript or a call, which bind tighter than `await`.
    """
    for node in ast.walk(function):
        if isinstance(node, ast.Attribute | ast.Subscript) and node.value is call:
            return True

        if isinstance(node, ast.Call) and node.func is call:
            return True

    return False


def bound(module: types.ModuleType, callee: ast.expr) -> object:
    """What a callee of a module's code is bound to: a name of the module, or an attribute of one.

    Args:
        module (types.ModuleType): The module the code is in.
        callee (ast.expr): The callee.

    Returns:
        object: The object, or None when it is neither form or is not bound.
    """
    if isinstance(callee, ast.Name):
        return getattr(module, callee.id, None)

    if isinstance(callee, ast.Attribute) and isinstance(callee.value, ast.Name):
        return getattr(getattr(module, callee.value.id, None), callee.attr, None)

    return None


def start_callee(module: types.ModuleType, callee: ast.expr, start: object) -> ast.expr:
    """The expression that names the `start_` twin where the native callee was.

    Args:
        module (types.ModuleType): The sync function's module.
        callee (ast.expr): The native callee.
        start (object): The `start_` twin.

    Returns:
        ast.expr: `X.start_<native>` for `X.<native>`, else a name of the module bound to the twin.

    Raises:
        RenderError: The callee is a bare name and the module binds no name to the twin.
    """
    if isinstance(callee, ast.Attribute):
        return ast.Attribute(value=callee.value, attr=f'start_{callee.attr}')

    for name, value in vars(module).items():
        if value is start:
            return ast.Name(name)

    raise RenderError(f'{module.__name__} binds no name to the native `start_` twin it would await')


def from_python(entry: Entry, function: Callable[..., object]) -> Rendered:
    """Renders an entry whose sync name is a Python function, from that function's source.

    Args:
        entry (Entry): The entry.
        function (Callable[..., object]): The sync function.

    Returns:
        Rendered: The awaitable form.

    Raises:
        RenderError: The function calls its native other than once, or without passing `cancel=cancel`.
    """
    module = sys.modules[function.__module__]
    source_text = textwrap.dedent(inspect.getsource(function))
    definition = ast.parse(source_text).body[0]

    if not isinstance(definition, ast.FunctionDef):
        raise RenderError(f'{entry.spelled}: not a plain function')

    native = getattr(native_module(entry.module), entry.native)
    start = getattr(native_module(entry.module), f'start_{entry.native}')

    def is_native(callee: ast.expr) -> bool:
        """Whether a callee is bound to the entry's native call."""
        return bound(module, callee) is native

    calls = calls_of(definition, is_native)

    if len(calls) != 1:
        raise RenderError(f'{entry.spelled}: calls its native `{entry.native}` {len(calls)} times, not once')

    if not passes_cancel(calls[0]):
        raise RenderError(f'{entry.spelled}: its call of `{entry.native}` does not pass `cancel=cancel`')

    text = source_text
    call = calls[0]
    callee = ast.unparse(start_callee(module, call.func, start))
    awaited = awaited_call(segment(text, call), segment(text, call.func), callee)

    if needs_parentheses(definition, call):
        awaited = f'({awaited})'

    docstring = docstring_of(entry, ast.get_docstring(definition), None)
    first = definition.body[0]
    has_docstring = isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
    replacements: list[tuple[ast.AST, str]] = [(call, awaited)]

    for waiting in calls_of(definition, lambda callee: any(bound(module, callee) is off for off in OFF_LOOP)):
        replacements.append((waiting, off_loop(segment(text, waiting), segment(text, waiting.func))))

    if has_docstring:
        replacements.append((first, docstring.lstrip()))

    # From the end back, so each span's offsets still hold when it is replaced.
    for node, replacement in sorted(replacements, key=lambda pair: span(text, pair[0]), reverse=True):
        text = splice(text, node, replacement)

    head = f'def {definition.name}('

    if not text.startswith(head):
        raise RenderError(f'{entry.spelled}: its source does not start with `{head}`')

    source = f'async def {entry.name}(' + text.removeprefix(head)

    if not has_docstring:
        raise RenderError(f'{entry.spelled}: has no docstring to keep its `Args`, `Returns` and `Raises` from')

    rendered = ast.parse(source).body[0]

    assert isinstance(rendered, ast.AsyncFunctionDef)
    needs, runtime = needs_of(rendered)

    return Rendered(source=source, needs=needs, runtime=runtime, context=context_of(module))
