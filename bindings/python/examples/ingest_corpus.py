"""Build ZuCo 1.0 into the store once, then read its L2 EEG back as NumPy arrays without copying.

By default it builds the two-file synthetic corpus the tests use, into a scratch store, so it runs anywhere in a
second. Point it at the real extract to build that instead (about a minute, once; later runs are store hits):

    uv run python examples/ingest_corpus.py
    uv run python examples/ingest_corpus.py --corpus "$THE_DATA/zuco1" --root /path/to/store

Press Ctrl-C during a long build: it stops within a sentence, keeps the files that finished, and a rerun parses only
the rest.

"""

import argparse
import logging
import tempfile
from pathlib import Path
from typing import Final

import the
from the.data.zuco1 import parse

FIXTURE: Final[Path] = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'zuco'
"""The two-file synthetic ZuCo-shaped corpus the tests use."""


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments.

    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--corpus', type=Path, default=FIXTURE, help='Corpus folder (default: the test fixture).')
    parser.add_argument('--root', type=Path, default=None, help='Store directory (default: a temporary one).')
    parser.add_argument('--jobs', type=int, default=4, help='Files parsed at once.')
    return parser.parse_args()


def run(root: Path, corpus: Path, jobs: int) -> None:
    """Builds the corpus twice (the second time is all store hits) and reads one file's arrays.

    Args:
        root (Path): The store directory; created if it does not exist.
        corpus (Path): The corpus folder.
        jobs (int): Files parsed at once.

    """
    store = the.Store(root)
    index = parse(store, corpus, jobs=jobs)
    again = parse(store, corpus, jobs=jobs)
    print(f'built:         {len(index)} files, index {index.key[:16]}... (rerun gives the same: {again == index})')

    for file in index:
        print(
            f'{file.name:<22} {file.subject} {file.task:<3} {file.sentences:>4} sentences '
            f'{file.samples.eeg_rows:>9} EEG rows  {file.samples.dedup_fraction:6.1%} of segment rows deduplicated'
        )

    file = index.files[0]
    eeg = file.eeg()
    print(f'eeg():         {type(eeg).__name__} {eeg.shape} {eeg.dtype}, writeable: {eeg.flags.writeable}')
    print(f'sentence 0:    {file.sentence_eeg(0).shape}')

    # Each fixation slot resolves to its rows wherever they are stored, always as a view: nothing is copied.
    for slot in range(min(file.segments.slots, 4)):
        segment = file.segment_eeg(slot)
        shape = None if segment is None else segment.shape
        print(f'segment {slot}:     {file.segment_kind(slot):<13} {shape}')


def main() -> None:
    """Forwards the Rust crates' progress to `logging`, then runs on `--root` or a scratch store."""
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format='%(name)s: %(message)s')
    the.init_logging()
    with tempfile.TemporaryDirectory() as scratch:
        run(args.root or Path(scratch) / 'store', args.corpus, args.jobs)


if __name__ == '__main__':
    main()
