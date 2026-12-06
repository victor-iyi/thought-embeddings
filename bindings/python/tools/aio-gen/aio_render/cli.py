"""The command line: render `the.aio` with `--write`, or check that it is up to date with `--check`.

Example:
    >>> from unittest import mock
    >>> with mock.patch('sys.argv', ['aio_gen.py', '--check']):
    ...     parse_arguments().check
    True
"""

import argparse
import sys
import types

from . import __doc__ as DESCRIPTION  # noqa: N812
from .model import COMMAND, PACKAGE, ROOT
from .modules import expected, stale


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `write` or `check`.
    """
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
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
