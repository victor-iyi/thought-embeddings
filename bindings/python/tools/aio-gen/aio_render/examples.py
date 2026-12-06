r"""The `Example:` of each awaitable form: its sync name's example made to await, or one that shows the call's shape.

The rule, applied the same way to every entry:

1. A sync function's example is derived when it runs on its own: it has no `+SKIP`, every name it reads is a builtin
   or bound by an earlier line of it, it is ASCII with no backslash and no triple quote (the rendered docstring is not
   raw), and it calls the sync name, spelled through `import the` or `import thought_embeddings`, at least once.
   Each such call `the.<area>.<sync>(...)` becomes `asyncio.run(the.aio.<area>.<name>(...))`, every other line and
   every expected output stays as written, and `>>> import asyncio` opens the example unless it imports `asyncio`.
   A line the rewrite would take past the rendered file's width is not wrapped: the entry gets the fallback.
2. Anything else gets the fallback, which shows only what holds for every entry: the name is a coroutine function.
   A method's example is never derived, since its receiver's class cannot be read from the example's text.

Example:
    >>> from aio_render.model import Entry
    >>> entry = Entry('', 'obtain', 'obtain', 'obtain', 'core')
    >>> example_of(entry, '>>> import the\n>>> the.obtain(the.Store(x))\n')[-2:]  # reads `x` unbound
    ['>>> inspect.iscoroutinefunction(the.aio.obtain)', 'True']
"""

import ast
import builtins
import doctest
import textwrap
from typing import Final

from .model import Entry

PACKAGES: Final[frozenset[str]] = frozenset({'the', 'thought_embeddings'})
"""The names the package is imported under; a call of the sync name is recognised through one of them."""

BUILTINS: Final[frozenset[str]] = frozenset(dir(builtins))
"""The names an example may read without binding them."""

# The repository's line limit less the eight columns of a function docstring's `Example:` body.
WIDTH: Final[int] = 112
"""The longest example line the rendered docstring holds."""


def example_of(entry: Entry, example: str | None) -> list[str]:
    r"""The awaitable form's `Example:` lines, unindented: the sync example made to await, else the fallback.

    Args:
        entry (Entry): The entry.
        example (str | None): The sync name's `Example:` section, if it has one.

    Returns:
        list[str]: The lines, without the section's indent.

    Example:
        >>> from aio_render.model import Entry
        >>> entry = Entry('dash', 'serve', 'serve', 'serve', 'thread')
        >>> sync = '>>> import the\n>>> served = the.dash.serve(the.Store(), port=0)\n>>> served.running\nTrue\n'
        >>> example_of(entry, sync)[:3]
        ['>>> import asyncio', '>>> import the', '>>> served = asyncio.run(the.aio.dash.serve(the.Store(), port=0))']
    """
    derived = derive(entry, example) if example is not None else None

    return derived if derived is not None else fallback(entry)


def fallback(entry: Entry) -> list[str]:
    """The example every entry can run: its awaitable form is a coroutine function.

    Args:
        entry (Entry): The entry.

    Returns:
        list[str]: The lines.

    Example:
        >>> from aio_render.model import Entry
        >>> fallback(Entry('verdict', 'score', 'score', 'score', 'thread'))[-2:]
        ['>>> inspect.iscoroutinefunction(the.aio.verdict.score)', 'True']
    """
    name = awaitable('the', entry)

    return ['>>> import inspect', '>>> import the', f'>>> inspect.iscoroutinefunction({name})', 'True']


def awaitable(package: str, entry: Entry) -> str:
    """The awaitable form's dotted name through one spelling of the package.

    Args:
        package (str): The name the example imports the package under.
        entry (Entry): The entry.

    Returns:
        str: The dotted name.

    Example:
        >>> from aio_render.model import Entry
        >>> awaitable('thought_embeddings', Entry('', 'obtain', 'obtain', 'obtain', 'core'))
        'thought_embeddings.aio.obtain'
    """
    return '.'.join(part for part in (package, 'aio', entry.module, entry.name) if part)


def derive(entry: Entry, section: str) -> list[str] | None:
    r"""The sync example with each call of the sync name awaited, or `None` when the rule does not derive it.

    Args:
        entry (Entry): The entry.
        section (str): The sync name's `Example:` section.

    Returns:
        list[str] | None: The lines, or `None` for the fallback.

    Example:
        >>> from aio_render.model import Entry
        >>> entry = Entry('models', 'verify', 'verify', 'verify', 'thread')
        >>> derive(entry, ">>> the.models.verify(store, 'x')\nTrue\n") is None  # reads `the` and `store` unbound
        True
    """
    text = textwrap.dedent(section)

    if '.' in entry.sync or not text.isascii() or '\\' in text or '"""' in text:
        return None

    pieces = doctest.DocTestParser().parse(text)
    examples = [piece for piece in pieces if isinstance(piece, doctest.Example)]

    if not examples or any(example.options.get(doctest.SKIP) for example in examples):
        return None

    try:
        trees = [ast.parse(example.source) for example in examples]
    except SyntaxError:
        return None

    bound = set(BUILTINS)
    packages: set[str] = set()
    sources: list[str] = []

    for example, tree in zip(examples, trees, strict=True):
        here = bindings(tree)
        packages |= {name for name, module in imported(tree) if module in PACKAGES}

        if reads(tree) - bound - here:
            return None

        bound |= here
        sources.append(awaited(entry, example.source, tree, packages))

    if sources == [example.source for example in examples]:
        return None

    rewritten = iter(sources)
    body = ''.join(piece if isinstance(piece, str) else prompted(next(rewritten), piece) for piece in pieces)
    opening = [] if 'asyncio' in bound - BUILTINS else ['>>> import asyncio']
    lines = opening + [line.rstrip() for line in body.strip('\n').splitlines()]

    return lines if all(len(line) <= WIDTH for line in lines) else None


def prompted(source: str, example: doctest.Example) -> str:
    r"""One doctest example's text: its source behind `>>>` and `...`, then its expected output, at its indent.

    Args:
        source (str): The example's source, rewritten or not.
        example (doctest.Example): The example, for its expected output and its indent.

    Returns:
        str: The text, each line ending in a newline.

    Example:
        >>> prompted('with x:\n    y\n', doctest.Example('x\n', 'z\n'))
        '>>> with x:\n...     y\nz\n'
    """
    first, *rest = source.rstrip('\n').splitlines()
    lines = [f'>>> {first}', *(f'... {line}' for line in rest), *example.want.rstrip('\n').splitlines()]

    return ''.join(' ' * example.indent + line + '\n' for line in lines)


def awaited(entry: Entry, source: str, tree: ast.Module, packages: set[str]) -> str:
    r"""One example's source with each call of the sync name wrapped in `asyncio.run` of the awaitable form.

    Args:
        entry (Entry): The entry.
        source (str): The example's source.
        tree (ast.Module): The source, parsed.
        packages (set[str]): The names the package is imported under so far.

    Returns:
        str: The source, unchanged when it does not call the sync name.

    Example:
        >>> from aio_render.model import Entry
        >>> entry = Entry('text', 'pieces', 'pieces', 'piece_table', 'thread')
        >>> source = 'c = the.text.pieces(s, d)\n'
        >>> awaited(entry, source, ast.parse(source), {'the'})
        'c = asyncio.run(the.aio.text.pieces(s, d))\n'
    """
    starts = [0]

    for line in source.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))

    spelled = '.'.join(part for part in (entry.module, entry.sync) if part)
    spans: list[tuple[int, int, int, str]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        package, _, name = dotted(node.func).partition('.')

        if package in packages and name == spelled:
            begin, middle, end = (
                offset(starts, node, False),
                offset(starts, node.func, True),
                offset(starts, node, True),
            )
            spans.append((begin, middle, end, package))

    # From the end back, so each span's offsets still hold when it is replaced.
    for begin, middle, end, package in sorted(spans, reverse=True):
        source = f'{source[:begin]}asyncio.run({awaitable(package, entry)}{source[middle:end]}){source[end:]}'

    return source


def offset(starts: list[int], node: ast.expr, end: bool) -> int:
    r"""Where a node starts or ends, as an offset into its ASCII source.

    Args:
        starts (list[int]): The offset each line of the source starts at.
        node (ast.expr): The node.
        end (bool): Whether to give its end rather than its start.

    Returns:
        int: The offset.

    Example:
        >>> node = ast.parse('x\nf(y)').body[1].value
        >>> offset([0, 2], node, False), offset([0, 2], node, True)
        (2, 6)
    """
    if not end:
        return starts[node.lineno - 1] + node.col_offset

    assert node.end_lineno is not None and node.end_col_offset is not None

    return starts[node.end_lineno - 1] + node.end_col_offset


def dotted(node: ast.expr) -> str:
    """An attribute chain on a name as its dotted text, such as `the.text.pieces`; empty for anything else.

    Args:
        node (ast.expr): The expression.

    Returns:
        str: The dotted text.

    Example:
        >>> dotted(ast.parse('the.text.pieces', mode='eval').body), dotted(ast.parse('f()', mode='eval').body)
        ('the.text.pieces', '')
    """
    parts: list[str] = []

    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value

    if not isinstance(node, ast.Name):
        return ''

    return '.'.join([node.id, *reversed(parts)])


def imported(tree: ast.Module) -> list[tuple[str, str]]:
    """The names an example's `import` lines bind, each with the top-level module it binds.

    Args:
        tree (ast.Module): The example's source, parsed.

    Returns:
        list[tuple[str, str]]: Each bound name and its module.

    Example:
        >>> imported(ast.parse('import the, thought_embeddings as te'))
        [('the', 'the'), ('te', 'thought_embeddings')]
    """
    return [
        (alias.asname or alias.name.partition('.')[0], alias.name.partition('.')[0])
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    ]


def bindings(tree: ast.Module) -> set[str]:
    r"""Every name one example binds: assigned, imported, a loop or `with` target, a caught error, a definition.

    Args:
        tree (ast.Module): The example's source, parsed.

    Returns:
        set[str]: The names.

    Example:
        >>> sorted(bindings(ast.parse('import os\nwith f() as g:\n    h = [i for i in g]')))
        ['g', 'h', 'i', 'os']
    """
    names = {name for name, _ in imported(tree)}

    for node in ast.walk(tree):
        match node:
            case ast.Name(id=name, ctx=ast.Store() | ast.Del()):
                names.add(name)
            case ast.ImportFrom(names=aliases):
                names |= {alias.asname or alias.name for alias in aliases}
            case ast.ExceptHandler(name=str(name)) | ast.FunctionDef(name=name) | ast.ClassDef(name=name):
                names.add(name)
            case ast.arg(arg=name):
                names.add(name)
            case _:
                pass

    return names


def reads(tree: ast.Module) -> set[str]:
    """Every name one example reads.

    Args:
        tree (ast.Module): The example's source, parsed.

    Returns:
        set[str]: The names.

    Example:
        >>> sorted(reads(ast.parse('x = len(y)')))
        ['len', 'y']
    """
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
