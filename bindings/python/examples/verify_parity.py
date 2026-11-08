"""Check a dataset's native parse against an independent reader, as `the ingest verify` does, per file.

Each unit's native artifact is digested once (a store artifact, so a rerun digests nothing) and compared, pattern by
pattern, with a reference digest that an independent reader (`tools/parity`, scipy and h5py) wrote from the same
source file. The source and dataset indexes are then republished, marked verified only if every unit passed.

By default it builds the two-file synthetic corpus the tests use into a scratch store and checks it against the
committed reference digests, so it runs anywhere in about a second. `--real` uses the dataset's own folders instead
(`$THE_DATA/<id>` or `res/data/<id>`, and `$THE_PARITY/<id>` or `res/parity/<id>`) and the default store, so the
build is kept and a later run is all store hits:

    uv run python examples/verify_parity.py
    uv run python examples/verify_parity.py --real --dataset zuco1 --jobs 8

`--real` needs the dataset's files (`the ingest fetch --dataset <id>`) and its reference digests (`tools/parity`).
The first real build parses every file once; later runs only compare.

"""

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Final

import the
from the.ingest import IngestError, SourceIndex

TESTS: Final[Path] = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures'
"""The package's committed test fixtures."""

FIXTURE: Final[Path] = TESTS / 'zuco'
"""The two-file synthetic ZuCo-shaped corpus the tests use."""

FIXTURE_PARITY: Final[Path] = TESTS / 'zuco-parity'
"""The independent reader's reference digests of that corpus."""


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `dataset`, `real`, `root`, `jobs`, `allow_missing`.

    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', default='zuco1', choices=the.ingest.DATASETS, help='Dataset id (default: zuco1).')
    parser.add_argument(
        '--real', action='store_true', help="Use the dataset's own source and reference folders, not the fixture."
    )
    parser.add_argument(
        '--root',
        type=Path,
        default=None,
        help='Store directory (default: a temporary one, or with --real the default).',
    )
    parser.add_argument('--jobs', type=int, default=None, help='Units parsed and digested at once (default: cores).')
    parser.add_argument(
        '--allow-missing', action='store_true', help='Accept units with no reference digest (left unverified).'
    )
    return parser.parse_args()


def report(index: SourceIndex) -> None:
    """Prints one row per unit (its parity state and how many patterns matched), then the index's verdict.

    Args:
        index (SourceIndex): The republished source index.

    """
    print(f'{"unit":<24} {"state":<9} {"patterns":>8} {"mismatched":>10}  source bytes')
    for unit in index:
        print(
            f'{unit.name:<24} {unit.parity.state:<9} {unit.parity.patterns:>8} {unit.parity.mismatched:>10}  '
            f'{unit.source_bytes}'
        )

    passed = sum(unit.parity.state == 'pass' for unit in index)
    print(
        f'\n{index.dataset}: {passed} of {len(index)} units pass, verified: {index.verified}, index {index.key[:16]}...'
    )


def run(store: the.Store, args: argparse.Namespace) -> int:
    """Builds the dataset (a store hit when it is already built), verifies it, and prints the per-unit agreement.

    Args:
        store (the.Store): The store to build into and verify in.
        args (argparse.Namespace): The parsed arguments.

    Returns:
        int: The exit status: 0 when every unit passed (or was allowed to miss its reference), 1 otherwise.

    """
    if args.real:
        source, references = None, None
    elif args.dataset == 'zuco1':
        source, references = FIXTURE, FIXTURE_PARITY
    else:
        sys.exit(f'the bundled fixture is ZuCo 1.0 only; pass --real to check {args.dataset}')

    try:
        dataset = the.ingest.build(store, args.dataset, source, jobs=args.jobs)
    except IngestError as error:
        sys.exit(
            f'cannot build {args.dataset}: {error}\n(download it first: `the ingest fetch --dataset {args.dataset}`)'
        )

    print(f'built:         {args.dataset}, {len(dataset.recordings)} recording(s)\n')

    try:
        index = the.ingest.verify(store, args.dataset, references, jobs=args.jobs, allow_missing=args.allow_missing)
    except IngestError as error:
        # A failed or partial check still records every comparison it made: show them before the refusal.
        if (partial := the.ingest.source(store, args.dataset)) is not None:
            report(partial)
        print(f'\nnot verified: {error}', file=sys.stderr)

        return 1

    report(index)

    return 0


def main() -> None:
    """Runs on `--root`, on the default store with `--real`, or else on a scratch store deleted afterwards."""
    args = parse_arguments()
    with tempfile.TemporaryDirectory() as scratch:
        if args.root is not None:
            store = the.Store(args.root)
        elif args.real:
            store = the.Store()
        else:
            store = the.Store(Path(scratch) / 'store')

        sys.exit(run(store, args))


if __name__ == '__main__':
    main()
