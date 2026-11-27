"""The command line of `nb.py`: argument parsing and one function per subcommand."""

import argparse
import logging
import pathlib
import sys
from collections.abc import Callable, Sequence
from typing import Final

import nbformat

from . import text
from .cells import NATIVE_KERNEL, TOOLS_DIR, NativeNotebook, discover, stamp_file
from .check import run_check
from .routing import RoutingUnavailable, explicit_text, rules
from .sources import SourceError, bundle_source, derive_lock

DEFAULT_ROOT: Final = TOOLS_DIR.parents[1]
"""The workspace this tool lives in: `notebooks/tools` sits two folders below the root."""


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(prog='nb.py', description='Tooling for the notebooks of this workspace.')
    parser.add_argument(
        '--root', type=pathlib.Path, default=DEFAULT_ROOT, help='the workspace root (default: this one)'
    )
    commands = parser.add_subparsers(dest='command', required=True)

    stamp = commands.add_parser('stamp', help='write the bootstrap cell, normalise metadata, strip outputs')
    stamp.add_argument('paths', nargs='+', type=pathlib.Path, help='notebooks, or folders that hold them')

    check = commands.add_parser('check', help='check the notebook shape; exit 1 on any finding')
    check.add_argument(
        'paths', nargs='*', type=pathlib.Path, help='notebooks or folders (default: every one under notebooks/)'
    )
    check.add_argument(
        '--allow-skips', action='store_true', help='exit 0 even when a check could not run (default: that fails)'
    )

    from_text = commands.add_parser('from-text', help='make a stamped notebook from a jupytext percent script')
    from_text.add_argument('source', type=pathlib.Path)
    from_text.add_argument('-o', '--output', type=pathlib.Path, required=True)

    to_text = commands.add_parser('to-text', help='write a notebook as a jupytext percent script (stdout by default)')
    to_text.add_argument('notebook', type=pathlib.Path)
    to_text.add_argument('-o', '--output', type=pathlib.Path)

    # argparse %-formats help text, so a literal `%` is written `%%` there.
    explicit = commands.add_parser(
        'to-explicit',
        help='copy notebooks with `%%%%the` on every cell the router would route',
    )
    explicit.add_argument('source', type=pathlib.Path, help='a notebook or a folder of them')
    explicit.add_argument('-o', '--output', type=pathlib.Path, required=True)

    lock = commands.add_parser('lock', help="derive the helper crate's Cargo.lock from the root lock")
    lock.add_argument(
        '--fresh', action='store_true', help="resolve from the root lock even when the helper's own lock agrees with it"
    )

    bundle = commands.add_parser(
        'bundle-source', help='pack the workspace source (no .git, no res/) for a Colab runtime'
    )
    bundle.add_argument('-o', '--output', type=pathlib.Path, required=True, help='the .tar.gz to write')

    return parser.parse_args(argv)


def _skipped(path: pathlib.Path) -> str:
    """The one line a command prints for a Rust-kernel notebook, which it leaves exactly as it is."""
    return f'skipped {path}: a {NATIVE_KERNEL} notebook has no Python-hosted form and is left as it is'


def _stamp(arguments: argparse.Namespace) -> int:
    """`stamp`: normalise every notebook given."""
    notebooks = discover(arguments.paths)
    if not notebooks:
        print('no notebooks found', file=sys.stderr)

        return 1

    for path in notebooks:
        try:
            changed = stamp_file(path)
        except NativeNotebook:
            print(_skipped(path))

            continue

        print(f'{"stamped" if changed else "unchanged"} {path}')

    return 0


def _check(arguments: argparse.Namespace) -> int:
    """`check`: one line per finding; exit 1 on a finding, or on a skipped check unless `--allow-skips`."""
    root = arguments.root.resolve()
    report = run_check(arguments.paths or [root / 'notebooks'], root)
    for line in (*report.skipped, *report.notes):
        print(line)

    for finding in report.findings:
        print(finding)

    print(f'{report.notebooks} notebook(s) checked, {len(report.findings)} finding(s), {len(report.skipped)} skipped')
    if report.skipped and not arguments.allow_skips:
        print('a skipped check fails the run; fix what it names, or pass --allow-skips')

        return 1

    return 1 if report.findings else 0


def _from_text(arguments: argparse.Namespace) -> int:
    """`from-text`: percent script to stamped notebook."""
    try:
        text.from_text(arguments.source, arguments.output)
    except NativeNotebook:
        print(_skipped(arguments.output))

        return 0

    print(f'wrote {arguments.output}')

    return 0


def _to_text(arguments: argparse.Namespace) -> int:
    """`to-text`: notebook to percent script."""
    try:
        script = text.to_text(arguments.notebook)
    except NativeNotebook:
        # Standard output is where the script goes, so the line is kept out of it.
        print(_skipped(arguments.notebook), file=sys.stderr)

        return 0

    if arguments.output is None:
        sys.stdout.write(script)
    else:
        arguments.output.write_text(script, encoding='utf-8')
        print(f'wrote {arguments.output}')

    return 0


def _to_explicit(arguments: argparse.Namespace) -> int:
    """`to-explicit`: copy notebooks with `%%the` stamped on the cells the router would route."""
    source = arguments.source
    router = rules(arguments.root.resolve())
    notebooks = discover([source])
    if not notebooks:
        print('no notebooks found', file=sys.stderr)

        return 1

    for path in notebooks:
        destination = arguments.output / (path.relative_to(source) if source.is_dir() else path.name)
        try:
            explicit, changed = explicit_text(path.read_text(encoding='utf-8'), router)
        except NativeNotebook:
            print(_skipped(path))

            continue

        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(explicit, encoding='utf-8')
        print(f'wrote {destination} ({changed} cell(s) marked %%the)')

    return 0


def _lock(arguments: argparse.Namespace) -> int:
    """`lock`: derive the helper crate's lock; a mismatch or a check that cannot run exits 1 and writes nothing."""
    for line in derive_lock(arguments.root.resolve(), fresh=arguments.fresh):
        print(line)

    return 0


def _bundle_source(arguments: argparse.Namespace) -> int:
    """`bundle-source`: write the source bundle and print its size and tree id."""
    result = bundle_source(arguments.root.resolve(), arguments.output)
    print(f'wrote {result.path}')
    print(f'files {result.files}, bytes {result.bytes}, archive bytes {result.archive_bytes}')
    print(f'tree id {result.tree_id}')

    return 0


COMMANDS: Final[dict[str, Callable[[argparse.Namespace], int]]] = {
    'stamp': _stamp,
    'check': _check,
    'from-text': _from_text,
    'to-text': _to_text,
    'to-explicit': _to_explicit,
    'lock': _lock,
    'bundle-source': _bundle_source,
}
"""Each subcommand's function."""


def main(argv: Sequence[str] | None = None) -> int:
    """Run `nb.py`; the exit code is 0, or 1 when a check fails or a command cannot finish."""
    logging.basicConfig(level=logging.WARNING, format='%(message)s')
    arguments = parse_arguments(argv)
    try:
        return COMMANDS[arguments.command](arguments)
    except (SourceError, RoutingUnavailable) as error:
        print(f'nb.py {arguments.command}: {error}', file=sys.stderr)
    except (OSError, ValueError, nbformat.ValidationError) as error:
        print(f'nb.py {arguments.command}: {type(error).__name__}: {error}', file=sys.stderr)

    return 1
