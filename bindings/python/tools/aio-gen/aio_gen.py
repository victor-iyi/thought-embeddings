"""Renders `the.aio`, the awaitable form of every long call, from `_native.AWAITABLES` and the sync wrappers.

Each entry of the list names an area of `the.aio`, the name there, the sync name it mirrors and the native call inside
that sync name. The area's file gets one `async def` per entry: the sync function's own source, its `def` made
`async def` and its one call of the native replaced by `await started(<the start_ twin>, ..., cancel=cancel)`, so
argument handling and result conversion exist once, in the sync wrapper. A sync name that is the native itself, or a
method of a native class, is rendered from its definition in the generated stub `_native/<area>.pyi`. The tool also
writes the `the` typing shell of every file it renders.

Run it from `bindings/python` after a change to the list or to a sync wrapper it copies:

    uv run python tools/aio-gen/aio_gen.py --write

`--check` writes nothing and fails, naming the command, when a file differs from what it would write.
"""

import argparse
import ast
import builtins
import collections.abc
import importlib
import importlib.util
import inspect
import subprocess
import sys
import textwrap
import types
import typing
import webbrowser
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

ROOT: Final[Path] = Path(__file__).resolve().parents[2]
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

MAX_ARGUMENTS: Final[int] = 5
"""The most arguments the linter lets a function take without a waiver (`PLR0913`)."""

# A sync wrapper may call these after its native call; on an event loop's thread they would hold the loop while they
# wait (`webbrowser.open` starts a helper process and waits for it), so the awaitable form runs them on a thread.
OFF_LOOP: Final[tuple[Callable[..., object], ...]] = (webbrowser.open,)
"""Calls that wait, which an awaitable form makes `await asyncio.to_thread(<call>, <arguments>)`."""

KEPT: Final[tuple[str, ...]] = ('Args', 'Returns', 'Raises')
"""The docstring sections an awaitable form keeps from its sync name."""

SECTIONS: Final[frozenset[str]] = frozenset(
    {'Args', 'Arguments', 'Attributes', 'Example', 'Examples', 'Note', 'Notes', 'Raises', 'Returns', 'Warns', 'Yields'}
)
"""The Google-style section headers a docstring may hold."""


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
class Rendered:
    """One function's source and the names it needs from elsewhere.

    Attributes:
        source: The `async def`, unformatted.
        needs: The names it reads that are not its own.
        context: The module whose bindings those names resolve against.
    """

    source: str
    needs: frozenset[str]
    context: Context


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


def entries() -> tuple[Entry, ...]:
    """Every awaitable call the native module lists.

    Returns:
        tuple[Entry, ...]: The entries, in the list's order.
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


def context_of(module: types.ModuleType) -> Context:
    """A Python module as the tool reads it.

    Args:
        module (types.ModuleType): The module.

    Returns:
        Context: Its name, package and parsed source.
    """
    package = module.__name__ if hasattr(module, '__path__') else module.__name__.rpartition('.')[0]

    return Context(name=module.__name__, package=package, tree=ast.parse(inspect.getsource(module)))


def stub_context(module: str) -> Context:
    """The generated stub of an area's native module, as the tool reads it.

    Args:
        module (str): The area.

    Returns:
        Context: The stub's module name, package and parsed source.
    """
    path = STUBS / f'{module or "__init__"}.pyi'
    name = f'{PACKAGE}._native.{module}' if module else f'{PACKAGE}._native'

    return Context(name=name, package=f'{PACKAGE}._native', tree=ast.parse(path.read_text()))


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


def sections(docstring: str) -> dict[str, list[str]]:
    """A Google-style docstring's sections, by header, each as its indented lines.

    Args:
        docstring (str): The cleaned docstring.

    Returns:
        dict[str, list[str]]: Each section's lines below its header, the summary and prose left out.
    """
    found: dict[str, list[str]] = {}
    current: list[str] | None = None

    for line in docstring.splitlines():
        header = line.strip().removesuffix(':')

        if not line.startswith(' ') and line.endswith(':') and header in SECTIONS:
            current = found.setdefault(header, [])
        elif current is not None:
            current.append(line)

    return {header: lines_of(lines) for header, lines in found.items()}


def lines_of(lines: list[str]) -> list[str]:
    """A section's lines with the blank lines that end it dropped.

    Args:
        lines (list[str]): The lines.

    Returns:
        list[str]: The lines up to the last one with text.
    """
    while lines and not lines[-1].strip():
        lines = lines[:-1]

    return lines


def docstring_of(entry: Entry, docstring: str | None, receiver: tuple[str, str] | None) -> str:
    """The awaitable form's docstring: a fixed summary, then the sync name's `Args`, `Returns` and `Raises`.

    Args:
        entry (Entry): The entry.
        docstring (str | None): The sync name's docstring.
        receiver (tuple[str, str] | None): For a method, the receiver's parameter name and class.

    Returns:
        str: The docstring's text, indented for a function body, quotes included.
    """
    kept = sections(inspect.cleandoc(docstring or ''))

    if receiver is not None:
        parameter, owner = receiver
        kept['Args'] = [
            f'    {parameter} ({owner}): The `{owner}` whose `{entry.sync.partition(".")[2]}` this awaits.'
        ] + kept.get('Args', [])

    # The summary carries the sync name, whose length nothing bounds: what does not depend on the name goes below it.
    lines = [
        f'Awaits `{entry.spelled}`: the same arguments and result.',
        '',
        'Cancelling the awaiting task stops this call only.',
    ]

    for header in KEPT:
        if header in kept:
            lines += ['', f'{header}:', *kept[header]]

    body = '\n'.join(lines)

    return textwrap.indent(f'"""{body}\n"""', '    ')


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


def function_text(
    name: str, arguments: ast.arguments, returns: ast.expr | None, docstring: str, body: list[ast.stmt]
) -> str:
    """An `async def` as source text, its docstring written out whole.

    Args:
        name (str): The function's name.
        arguments (ast.arguments): Its parameters.
        returns (ast.expr | None): Its return annotation.
        docstring (str): Its docstring, indented, quotes included.
        body (list[ast.stmt]): Its statements after the docstring.

    Returns:
        str: The source.
    """
    arrow = f' -> {ast.unparse(returns)}' if returns is not None else ''
    statements = '\n'.join(textwrap.indent(ast.unparse(statement), '    ') for statement in body)
    counted = len(arguments.posonlyargs) + len(arguments.args) + len(arguments.kwonlyargs)

    # The sync name's own signature, copied: the linter's argument limit is the native call's to answer, not this one's.
    waiver = '  # noqa: PLR0913\n    ' if counted > MAX_ARGUMENTS else ''

    return f'async def {name}({waiver}{ast.unparse(arguments)}){arrow}:\n{docstring}\n{statements}\n'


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

    return Rendered(
        source=source,
        needs=frozenset(read_names(rendered) - own_names(rendered) - {'started'}),  # type: ignore[arg-type]
        context=context_of(module),
    )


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


def stub_definition(context: Context, sync: str) -> tuple[ast.FunctionDef, str | None, bool]:
    """A function or method of a stub, with the class it belongs to and whether it is a static method.

    Args:
        context (Context): The stub.
        sync (str): The function's name, or `Class.method`.

    Returns:
        tuple[ast.FunctionDef, str | None, bool]: The definition, its class (None for a function), and whether it is
            a `@staticmethod`.

    Raises:
        RenderError: The stub has no such definition.
    """
    owner, _, method = sync.rpartition('.')
    scope: list[ast.stmt] = context.tree.body

    if owner:
        classes = [node for node in scope if isinstance(node, ast.ClassDef) and node.name == owner]

        if not classes:
            raise RenderError(f'{context.name} has no class `{owner}`')

        scope = classes[0].body

    for node in scope:
        if isinstance(node, ast.FunctionDef) and node.name == method:
            static = any(isinstance(item, ast.Name) and item.id == 'staticmethod' for item in node.decorator_list)

            return node, owner or None, static

    raise RenderError(f'{context.name} has no `{sync}`')


def snake(name: str) -> str:
    """A class name in snake case, as its receiver parameter is named.

    Args:
        name (str): The class name, such as `RunLog`.

    Returns:
        str: The name in snake case, such as `run_log`.
    """
    return ''.join(f'_{char.lower()}' if char.isupper() and at else char.lower() for at, char in enumerate(name))


class Unqualified(ast.NodeTransformer):
    """Writes `typing.X` in an annotation as `X`, as the sync wrappers and their docstrings spell it."""

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:  # noqa: N802
        """Drops the `typing.` of an annotation's name.

        Args:
            node (ast.Attribute): An attribute.

        Returns:
            ast.AST: The bare name, or the attribute visited.
        """
        if isinstance(node.value, ast.Name) and node.value.id == 'typing':
            return ast.Name(node.attr)

        return self.generic_visit(node)


def from_stub(entry: Entry) -> Rendered:
    """Renders an entry whose sync name is native (a function or a method), from its stub's definition.

    Args:
        entry (Entry): The entry.

    Returns:
        Rendered: The awaitable form.

    Raises:
        RenderError: The definition takes no `cancel`.
    """
    context = stub_context(entry.module)
    definition, owner, static = stub_definition(context, entry.sync)
    definition = Unqualified().visit(definition)
    arguments = definition.args
    positional = list(arguments.posonlyargs + arguments.args)
    receiver = None

    if owner is not None and not static:
        receiver = (snake(owner), owner)
        first = positional[0]
        replacement = ast.arg(arg=receiver[0], annotation=ast.Name(owner))
        posonly = [replacement if argument is first else argument for argument in arguments.posonlyargs]
        plain = [replacement if argument is first else argument for argument in arguments.args]
        arguments = ast.arguments(
            posonlyargs=posonly,
            args=plain,
            vararg=arguments.vararg,
            kwonlyargs=arguments.kwonlyargs,
            kw_defaults=arguments.kw_defaults,
            kwarg=arguments.kwarg,
            defaults=arguments.defaults,
        )
        positional = positional[1:]

    if 'cancel' not in {argument.arg for argument in arguments.kwonlyargs}:
        raise RenderError(f'{entry.spelled}: takes no keyword-only `cancel`')

    if receiver is not None:
        start: ast.expr = ast.Attribute(value=ast.Name(receiver[0]), attr=f'start_{entry.native}')
    elif owner is not None:
        start = ast.Attribute(value=ast.Name(owner), attr=f'start_{entry.native}')
    else:
        start = ast.Attribute(value=ast.Name('_native'), attr=f'start_{entry.native}')

    call_arguments: list[ast.expr] = [ast.Name(argument.arg) for argument in positional]

    if arguments.vararg is not None:
        call_arguments.append(ast.Starred(ast.Name(arguments.vararg.arg)))

    keywords = [ast.keyword(arg=argument.arg, value=ast.Name(argument.arg)) for argument in arguments.kwonlyargs]

    if arguments.kwarg is not None:
        keywords.append(ast.keyword(arg=None, value=ast.Name(arguments.kwarg.arg)))

    call = ast.Await(ast.Call(func=ast.Name('started'), args=[start, *call_arguments], keywords=keywords))
    docstring = docstring_of(entry, ast.get_docstring(definition), receiver)
    source = function_text(entry.name, arguments, definition.returns, docstring, [ast.Return(call)])
    rendered = ast.parse(source).body[0]

    return Rendered(
        source=source,
        needs=frozenset(read_names(rendered) - own_names(rendered) - {'started'}),  # type: ignore[arg-type]
        context=context,
    )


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


def imports_for(rendered: list[Rendered], extra: set[str]) -> list[str]:
    """The import lines a module of rendered functions needs, each name bound once.

    Args:
        rendered (list[Rendered]): The functions.
        extra (set[str]): Names bound elsewhere in the module, which need no import.

    Returns:
        list[str]: The import lines, unsorted.

    Raises:
        RenderError: A name the functions read is bound to two different objects, or to nothing.
    """
    lines: dict[str, tuple[str, object]] = {}

    for function in rendered:
        imported = bindings(function.context)
        local = defined(function.context)

        for name in sorted(function.needs - extra):
            if name == '_native' and function.context.package == f'{PACKAGE}._native':
                line = native_import(function.context.name)
            elif name in imported:
                line = imported[name]
            elif name in local:
                line = f'from {relative(function.context.name)} import {name}'
            elif hasattr(builtins, name):
                continue
            elif name == 'asyncio':
                line = 'import asyncio'
            elif hasattr(collections.abc, name):
                line = f'from collections.abc import {name}'
            elif hasattr(typing, name):
                line = f'from typing import {name}'

            else:
                raise RenderError(f'{function.context.name}: `{name}` is bound to nothing the tool can import')

            target = resolve(line)
            line = importable(line, name, target)

            if name in lines and lines[name][1] is not target:
                raise RenderError(f'`{name}` is bound to two different objects: `{lines[name][0]}` and `{line}`')

            lines.setdefault(name, (line, target))

    return [line for line, _ in lines.values()]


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


def module_docstring(module: str, names: list[str]) -> str:
    """The docstring of an area's module, with an example that runs.

    Args:
        module (str): The area; empty for the top level.
        names (list[str]): The area's names, sorted.

    Returns:
        str: The docstring, quotes included.
    """
    if not module:
        return '\n'.join(
            [
                '"""Awaitable forms of the long calls: each takes its sync call\'s arguments and gives its result.',
                '',
                'A call awaited here holds no thread while it waits, and cancelling the awaiting task stops that',
                'call only: a `Cancel` passed as `cancel=` is never fired by it. The areas mirror the package:',
                '`the.aio.ingest`, `the.aio.models`, `the.aio.runs` and so on; `demo_workspace` and `obtain` sit here.',
                '',
                'Example:',
                '    >>> import asyncio, tempfile',
                '    >>> import the',
                '    >>> asyncio.run(the.aio.demo_workspace(tempfile.mkdtemp())).model',
                "    'tiny-bert'",
                '"""',
            ]
        )

    return '\n'.join(
        [
            f'"""Awaitable forms of `the.{module}`: each takes its sync call\'s arguments and gives its result.',
            '',
            'A call awaited here holds no thread while it waits; cancelling the awaiting task stops that call only.',
            '',
            'Example:',
            '    >>> import inspect',
            '    >>> import the',
            f'    >>> inspect.iscoroutinefunction(the.aio.{module}.{names[0]})',
            '    True',
            '"""',
        ]
    )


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
    imports = imports_for(rendered, set())
    helper = f'from .{HELPER} import started'
    exported = sorted(names + areas_here)

    parts = [
        HEADER + '\n' + module_docstring(module, names or areas_here),
        '\n'.join([*imports, helper, *(f'from . import {area}' for area in areas_here)]),
        *(function.source for function in rendered),
        '__all__ = [' + ', '.join(repr(name) for name in exported) + ']',
    ]

    return '\n\n\n'.join(parts) + '\n'


def formatted(source: str, path: Path) -> str:
    """Source as the repository's ruff sorts and formats it.

    Args:
        source (str): The source.
        path (Path): Where the file goes, so ruff reads the project's settings for it.

    Returns:
        str: The formatted source.
    """
    name = str(path.relative_to(ROOT))

    for arguments in (['check', '--select', 'I', '--fix', '--quiet'], ['format', '--quiet']):
        done = subprocess.run(
            [sys.executable, '-m', 'ruff', *arguments, '--stdin-filename', name, '-'],
            input=source,
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
        )
        source = done.stdout

    return source


def render(module: str) -> str:
    """The text of one module of `the.aio`, as `--write` writes it.

    Args:
        module (str): The area, such as `models`; empty for `aio/__init__.py`.

    Returns:
        str: The module's source.
    """
    return formatted(raw(module), path_of(module))


def path_of(module: str) -> Path:
    """Where one module of `the.aio` lives.

    Args:
        module (str): The area; empty for the top level.

    Returns:
        Path: The file.
    """
    return AIO / f'{module or "__init__"}.py'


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


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `write` or `check`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write', action='store_true', help='render every module of the.aio and its typing shell')
    mode.add_argument('--check', action='store_true', help='fail when a file differs from what --write would write')

    return parser.parse_args()


def main() -> None:
    """Renders `the.aio`, or checks that it is up to date."""
    arguments = parse_arguments()

    # The package imports `the.aio` last; a placeholder keeps a stale or missing rendering from being imported while
    # the tool reads the sync wrappers it renders from.
    sys.modules[f'{PACKAGE}.aio'] = types.ModuleType(f'{PACKAGE}.aio')

    files = dict(expected())
    differing = [path for path, text in files.items() if not path.is_file() or path.read_text() != text]
    removed = stale(files)

    if arguments.check:
        if differing or removed:
            for path in differing + removed:
                print(f'stale: {path.relative_to(ROOT)}')

            print(f'run `{COMMAND}` in bindings/python')
            sys.exit(1)

        return

    for path in differing:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(files[path])
        print(f'wrote {path.relative_to(ROOT)}')

    for path in removed:
        path.unlink()
        print(f'removed {path.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
