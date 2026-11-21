r"""Writes the `.npz` fixtures of Verdict's tests: the two synthetic cases and the two reader archives.

The cases (`cases/case-main.npz`, `cases/case-ties.npz`) are built by `cases.py` from a fixed seed; the reader
archives (`npz/readings.npz`, `npz/stored.npz`) by `npz_fixtures.py` from literal values. Nothing is downloaded and
nothing outside numpy and the standard library is imported. Run it in the Python package's environment:

    uv run --no-sync --project bindings/python python tools/verdict-cases/generate.py
"""

import argparse
from pathlib import Path
from typing import Final

import numpy as np
from cases import SEED, make_case, save_case, specs
from npz_fixtures import write

WORKSPACE: Final[Path] = Path(__file__).resolve().parents[2]
"""The workspace holding this script."""

FIXTURE_DIR: Final[Path] = WORKSPACE / 'crates' / 'the-verdict' / 'tests' / 'fixtures'
"""Where the fixtures are written by default."""


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Write the .npz fixtures of Verdict's tests.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--out', type=Path, default=FIXTURE_DIR, help='The fixture directory to write into.')
    parser.add_argument('--seed', type=int, default=SEED, help='Base seed of the cases.')

    return parser.parse_args()


def write_cases(directory: Path, seed: int) -> list[Path]:
    """Builds every case and writes it, checking that the embeddings read back as written.

    Args:
        directory (Path): Where the cases go; created if missing.
        seed (int): The base seed.

    Returns:
        list[Path]: The files written.

    Raises:
        SystemExit: If an archive reads back other embeddings than the ones written.
    """
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for spec in specs(seed):
        case = make_case(spec)
        path = directory / f'case-{spec.name}.npz'
        save_case(case, path)

        # A dtype lost in the file shows up here, not in a test.
        with np.load(path) as archive:
            if not np.array_equal(archive['embeddings'], case.embeddings):
                raise SystemExit(f'{path}: the embeddings read back differ from the ones written.')

        written.append(path)

    return written


def main() -> None:
    """Writes the cases and the reader archives and prints each file written."""
    args = parse_arguments()
    written = write_cases(args.out / 'cases', args.seed) + write(args.out / 'npz')

    for path in written:
        print(f'wrote {path} ({path.stat().st_size} bytes)')


if __name__ == '__main__':
    main()
