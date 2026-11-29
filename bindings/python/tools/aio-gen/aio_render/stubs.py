"""Renders an entry whose sync name is native, a function or a method, from its definition in the generated stub.

Example:
    >>> snake('RunLog')
    'run_log'
"""

import ast
import functools
import textwrap
from typing import Final

from .docstrings import docstring_of
from .model import PACKAGE, STUBS, Context, Entry, Rendered, RenderError
from .names import needs_of

MAX_ARGUMENTS: Final[int] = 5
"""The most arguments the linter lets a function take without a waiver (`PLR0913`)."""


@functools.cache
def stub_context(module: str) -> Context:
    """The generated stub of an area's native module, as the tool reads it.

    Args:
        module (str): The area.

    Returns:
        Context: The stub's module name, package and parsed source; each stub is parsed once per run.

    Example:
        >>> stub_context('store').name
        'thought_embeddings._native.store'
    """
    path = STUBS / f'{module or "__init__"}.pyi'
    name = f'{PACKAGE}._native.{module}' if module else f'{PACKAGE}._native'

    return Context(name=name, package=f'{PACKAGE}._native', tree=ast.parse(path.read_text()))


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


def with_receiver(arguments: ast.arguments, owner: str) -> tuple[ast.arguments, tuple[str, str]]:
    """A method's parameters with its `self` renamed and typed as the receiver a rendered function takes first.

    Args:
        arguments (ast.arguments): The method's parameters, `self` first.
        owner (str): The method's class.

    Returns:
        tuple[ast.arguments, tuple[str, str]]: The parameters, and the receiver's name and class.

    Example:
        >>> method = ast.parse('def verify(self, key: str) -> bool: ...').body[0]
        >>> arguments, receiver = with_receiver(method.args, 'RunLog')
        >>> ast.unparse(arguments), receiver
        ('run_log: RunLog, key: str', ('run_log', 'RunLog'))
    """
    receiver = (snake(owner), owner)
    first = (arguments.posonlyargs + arguments.args)[0]
    replacement = ast.arg(arg=receiver[0], annotation=ast.Name(owner))
    posonly = [replacement if argument is first else argument for argument in arguments.posonlyargs]
    plain = [replacement if argument is first else argument for argument in arguments.args]

    renamed = ast.arguments(
        posonlyargs=posonly,
        args=plain,
        vararg=arguments.vararg,
        kwonlyargs=arguments.kwonlyargs,
        kw_defaults=arguments.kw_defaults,
        kwarg=arguments.kwarg,
        defaults=arguments.defaults,
    )

    return renamed, receiver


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
        arguments, receiver = with_receiver(arguments, owner)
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

    assert isinstance(rendered, ast.AsyncFunctionDef)
    needs, runtime = needs_of(rendered)

    return Rendered(source=source, needs=needs, runtime=runtime, context=context)
