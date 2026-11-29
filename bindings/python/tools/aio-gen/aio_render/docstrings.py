r"""The docstrings the renderer writes: each function's, built from its sync name's, and each module's.

Example:
    >>> sections('Summary.\n\nArgs:\n    x (int): A value.\n')
    {'Args': ['    x (int): A value.']}
"""

import inspect
import textwrap
from typing import Final

from .examples import example_of
from .model import Entry

KEPT: Final[tuple[str, ...]] = ('Args', 'Returns', 'Raises')
"""The docstring sections an awaitable form keeps from its sync name; its `Example:` is made from the sync one's."""

SECTIONS: Final[frozenset[str]] = frozenset(
    {'Args', 'Arguments', 'Attributes', 'Example', 'Examples', 'Note', 'Notes', 'Raises', 'Returns', 'Warns', 'Yields'}
)
"""The Google-style section headers a docstring may hold."""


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
    """The awaitable form's docstring: a fixed summary, the sync name's `Args`, `Returns` and `Raises`, an `Example`.

    Args:
        entry (Entry): The entry.
        docstring (str | None): The sync name's docstring.
        receiver (tuple[str, str] | None): For a method, the receiver's parameter name and class.

    Returns:
        str: The docstring's text, indented for a function body, quotes included.

    Example:
        >>> entry = Entry('verdict', 'score', 'score', 'score', 'thread')
        >>> docstring_of(entry, 'Scores.', None).splitlines()[-3:-1]
        ['        >>> inspect.iscoroutinefunction(the.aio.verdict.score)', '        True']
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

    # Every awaitable form shows one, whether its sync name's example could be made to await or not.
    section = kept.get('Example', kept.get('Examples'))
    example = example_of(entry, '\n'.join(section) if section is not None else None)
    lines += ['', 'Example:', *(f'    {line}' if line else '' for line in example)]

    body = '\n'.join(lines)

    return textwrap.indent(f'"""{body}\n"""', '    ')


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
