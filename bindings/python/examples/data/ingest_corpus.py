"""Build ZuCo 1.0 into the store once, then read its L2 EEG back as NumPy arrays without copying.

By default it builds the two-file synthetic corpus the tests use, into a scratch store, so it runs anywhere in a
second. Point it at the real extract to build that instead. That takes about a minute, once; later runs are store hits.

Run it from `bindings/python`:

    uv run python examples/data/ingest_corpus.py
    uv run python examples/data/ingest_corpus.py --corpus "$THE_DATA/zuco1" --root /path/to/store

Press Ctrl-C during a long build: it stops within a sentence and keeps the files that finished. A rerun parses only
the rest.
"""

import argparse
import logging
import tempfile
from pathlib import Path
from typing import Final

import the
from the.data.zuco1 import parse

FIXTURE: Final[Path] = Path(__file__).resolve().parents[2] / 'tests' / 'fixtures' / 'zuco'
"""The two-file synthetic ZuCo-shaped corpus the tests use."""


def main() -> None:
    """Builds the corpus twice (the second time is all store hits) and reads one file's arrays."""
    args = parse_arguments()

    # 1. Send the Rust crates' progress (one line per file) to Python's `logging`.
    logging.basicConfig(level=logging.INFO, format='%(name)s: %(message)s')
    the.init_logging()

    with tempfile.TemporaryDirectory() as scratch:
        store = the.Store(args.root or Path(scratch) / 'store')

        # 2. Build the corpus, then ask again: the second build finds everything in the store.
        corpus = parse(store, args.corpus, jobs=args.jobs)
        again = parse(store, args.corpus, jobs=args.jobs)

        print(
            f'built:         {len(corpus)} files, index {corpus.key[:16]}... (rerun gives the same: {again == corpus})'
        )

        # 3. What each file holds.
        for file in corpus:
            print(
                f'{file.name:<22} {file.subject} {file.task:<3} {file.sentences:>4} sentences '
                f'{file.samples.eeg_rows:>9} EEG rows  {file.samples.dedup_fraction:6.1%} of segment rows deduplicated'
            )

        # 4. A file's EEG is a read-only memory map; one sentence is a view into it.
        file = corpus.files[0]
        eeg = file.eeg()

        print(f'eeg():         {type(eeg).__name__} {eeg.shape} {eeg.dtype}, writeable: {eeg.flags.writeable}')
        print(f'sentence 0:    {file.sentence_eeg(0).shape}')

        # 5. Each fixation slot resolves to its rows wherever they are stored, always as a view.
        for slot in range(min(file.segments.slots, 4)):
            segment = file.segment_eeg(slot)
            shape = None if segment is None else segment.shape

            print(f'segment {slot}:     {file.segment_kind(slot):<13} {shape}')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `corpus`, `root`, `jobs`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--corpus', type=Path, default=FIXTURE, help='Corpus folder (default: the test fixture).')
    parser.add_argument('--root', type=Path, default=None, help='Store directory (default: a temporary one).')

    parser.add_argument(
        '--jobs',
        type=int,
        default=None,
        help='Files parsed at once (default: the available cores, fewer on a small-memory machine).',
    )

    return parser.parse_args()


if __name__ == '__main__':
    main()
