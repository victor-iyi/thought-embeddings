"""Inspect one MAT file with the package's native reader: its header, its variables, and their shapes and classes.

`the.ingest.probe` is how a new MAT dataset is surveyed before its adapter is written. It reads struct arrays one
element at a time, so memory stays bounded however large the file is. It records every path pattern under each
variable (`sentenceData.word.content`, say) with its classes, its range of dims and its counts of NaN, empty and
missing values.

By default it probes the synthetic ZuCo-shaped file the tests use, so it runs anywhere in well under a second.

Run it from `bindings/python`:

    uv run python examples/data/probe_mat.py
    uv run python examples/data/probe_mat.py "$THE_DATA/zuco1/Matlab files/resultsZAB_NR.mat" --paths 40

The native probe reads MAT v5 (MATLAB's `-v7` and older). A v7.3 file is HDF5 inside: the script recognises its
header and says so, but has no Python schema dump for it yet. ZuCo 2.0's v7.3 files are read by its adapter during
`the ingest build --dataset zuco2`.
"""

import argparse
import sys
from pathlib import Path
from typing import Final

import the
from the.ingest import PathStats, Probe

FIXTURE: Final[Path] = Path(__file__).resolve().parents[2] / 'tests' / 'fixtures' / 'zuco' / 'resultsZAA_NR.mat'
"""One file of the two-file synthetic ZuCo-shaped corpus the tests use (MAT v5)."""

HEADER_BYTES: Final[int] = 128
"""Every MAT file, v5 or v7.3, opens with a 128-byte header: 116 bytes of text, then subsystem, version and endian."""

V73_MARKER: Final[str] = 'MATLAB 7.3 MAT-file'
"""How a v7.3 (HDF5) file's header text begins."""


def main() -> None:
    """Checks the file's header, then prints the native probe's schema of a v5 file or explains a v7.3 one."""
    args = parse_arguments()

    # 1. Make sure the file is there.
    if not args.file.is_file():
        sys.exit(
            f'no such file: {args.file}\n'
            'real MAT files live under res/data/<id> (or $THE_DATA/<id>); `the ingest fetch --dataset zuco1` '
            'downloads ZuCo 1.0 there'
        )

    # 2. Read the header text, which names the format version.
    header = header_text(args.file)

    print(f'file:       {args.file.name}')
    print(f'header:     {header}')

    if header.startswith(V73_MARKER):
        sys.exit(
            'this is a MAT v7.3 file (HDF5 inside); the native probe reads MAT v5 only, and the package has no '
            'Python v7.3 schema dump yet'
        )

    # 3. Probe the file: one pass, one struct element at a time.
    try:
        schema = the.ingest.probe(args.file)
    except the.ingest.IngestError as error:
        sys.exit(f'not a readable MAT v5 file: {error}')

    # 4. Print each variable and its first path patterns.
    show(schema, args.paths)


def header_text(file: Path) -> str:
    """Reads the text part of a MAT file's header, which names its version and the platform that wrote it.

    Args:
        file (Path): The .mat file.

    Returns:
        str: The header text, trailing spaces and NULs removed.
    """
    with file.open('rb') as handle:
        head = handle.read(HEADER_BYTES)

    return head[:116].decode('latin-1').rstrip(' \x00')


def show(schema: Probe, paths: int) -> None:
    """Prints each variable, then its first `paths` path patterns with classes, sizes and value counts.

    Args:
        schema (Probe): The file's schema, as `probe` returns it.
        paths (int): Path patterns printed per variable.
    """
    print(f'bytes:      {schema["bytes"]}')
    print(f'variables:  {len(schema["variables"])}')

    for variable in schema['variables']:
        packing = 'compressed' if variable['compressed'] else 'plain'

        print(
            f'\n{variable["name"]}: {variable["class"]} {variable["dims"]}, {packing}, '
            f'{variable["stored_bytes"]} stored bytes, {len(variable["paths"])} path patterns, '
            f'{len(variable["field_sets"])} field set(s)'
        )

        print(f'  {"pattern":<34} {"present":>7} {"nan":>5} {"empty":>5} {"missing":>7}  {"dims":<18} classes')

        for stats in variable['paths'][:paths]:
            classes = ', '.join(f'{name} x{count}' for name, count in stats['classes'].items())

            print(
                f'  {stats["pattern"]:<34} {stats["present"]:>7} {stats["nan"]:>5} {stats["empty"]:>5} '
                f'{stats["missing"]:>7}  {shape(stats):<18} {classes}'
            )

        if (hidden := len(variable['paths']) - paths) > 0:
            print(f'  ... {hidden} more (pass --paths {len(variable["paths"])} to see them all)')


def shape(stats: PathStats) -> str:
    """Formats a pattern's size range: `1x3` when every value has the same dims, else `1x7..1x17`.

    Args:
        stats (PathStats): One path pattern's record.

    Returns:
        str: Each number of dims seen, as `min..max` (or one size when they agree), joined by `, `.
    """
    ranges = []

    for extent in stats['dims'].values():
        low, high = 'x'.join(map(str, extent['min'])), 'x'.join(map(str, extent['max']))
        ranges.append(low if low == high else f'{low}..{high}')

    return ', '.join(ranges) or '-'


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `file`, `paths`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument(
        'file', type=Path, nargs='?', default=FIXTURE, help='The .mat file (default: the synthetic test fixture).'
    )

    parser.add_argument('--paths', type=int, default=12, help='Path patterns printed per variable (default: 12).')

    return parser.parse_args()


if __name__ == '__main__':
    main()
