"""Read a dataset as THE-IR: its card and capabilities, each recording's streams, epochs of any event kind, its texts.

THE-IR is what every stage after ingest reads, whatever the dataset, so the code below never names ZuCo. By default
it builds the two-file synthetic corpus the tests use into a scratch store, so it runs anywhere in a second.

Run it from `bindings/python`:

    uv run python examples/data/read_ir.py
    uv run python examples/data/read_ir.py --dataset zuco1 --source "$THE_DATA/zuco1" --root /path/to/store
"""

import argparse
import tempfile
from collections import Counter
from pathlib import Path
from typing import Final

import the
from the import ir

FIXTURE: Final[Path] = Path(__file__).resolve().parents[2] / 'tests' / 'fixtures' / 'zuco'
"""The two-file synthetic ZuCo-shaped corpus the tests use."""

KIND: Final[int] = ir.EVENT_COLUMNS.index('kind')
"""The event table's `kind` column."""


def main() -> None:
    """Builds the dataset into the store (once) and walks through it as THE-IR."""
    args = parse_arguments()

    with tempfile.TemporaryDirectory() as scratch:
        store = the.Store(args.root or Path(scratch) / 'store')

        # 1. Build the dataset, or find it already built: either way the answer is THE-IR.
        dataset = the.ingest.build(store, args.dataset, args.source)

        # 2. What the dataset is, and what experiments its data allows.
        describe(dataset)

        # 3. One recording: its streams, its events and the epochs of each kind.
        recording = dataset.recording(0)
        walk(recording)

        # 4. A text, found by the content id the event names.
        show_first_sentence(dataset, recording)


def describe(dataset: ir.Dataset) -> None:
    """Prints what the dataset is and what it allows, from its card and computed capabilities.

    Args:
        dataset (ir.Dataset): The dataset.
    """
    print(f'dataset:       {dataset.id} ({dataset.card["modality"]}, {dataset.card["paradigm"]})')

    print(
        f'recordings:    {len(dataset.recordings)} of {len(dataset.subjects)} subject(s), tasks {list(dataset.tasks)}'
    )

    print(f'verified:      {dataset.verified} ({dataset.verification})')
    print(f'capabilities:  {", ".join(sorted(dataset.capabilities))}')

    # An experiment lists the capabilities it needs; `a|b` is met by either.
    needs = ['neural.sentence', 'neural.word_onset|neural.fixation', 'neural.trial']
    print(f'missing for {needs}: {dataset.missing(needs)}')


def walk(recording: ir.Recording) -> None:
    """Prints one recording's streams, its events by kind, and the epochs of each kind in each stream.

    Args:
        recording (ir.Recording): The recording.
    """
    print(f'\nrecording:     {recording.subject} {recording.task}')

    for stream in recording.streams:
        print(
            f'  stream {stream.name:<6} {stream.kind:<8} {stream.rate_hz:g} Hz, {len(stream.channels)} channels, '
            f'{stream.spans} spans in {len(stream.parts)} part(s)'
        )

    codes = Counter(recording.events()[:, KIND].tolist())
    print(f'  events:      { ({ir.EVENT_KINDS[code]: count for code, count in sorted(codes.items())}) }')

    # Each epoch is a read-only view into a memory-mapped part. Only an event stored in several extents is a copy,
    # its pieces laid end to end.
    for stream in recording.streams:
        for kind in ir.EVENT_KINDS:
            shapes = [samples.shape for _, samples in recording.epochs(kind, stream.name)]

            if shapes:
                rows = sum(shape[0] for shape in shapes)
                print(f'  {kind:<9} epochs in {stream.name:<5} {len(shapes):>4}, {rows} sample rows, first {shapes[0]}')


def show_first_sentence(dataset: ir.Dataset, recording: ir.Recording) -> None:
    """Prints the text the recording's first sentence event presents, found through its content id.

    Args:
        dataset (ir.Dataset): The dataset, which holds every text.
        recording (ir.Recording): One of its recordings.
    """
    sentence = ir.EVENT_KINDS.index('sentence')

    for event, kind in enumerate(recording.events()[:, KIND].tolist()):
        # `text` is the content id of what the event presents: the same id wherever the same sentence is read.
        if kind == sentence and (text_id := recording.text(event)) != ir.NO_TEXT:
            level, text = dataset.texts()[text_id]
            same = ir.content_id(level, text) == text_id

            print(f'\nfirst sentence: {text!r} ({level}, id {text_id}, = content_id: {same})')

            return


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `dataset`, `source`, `root`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', default='zuco1', help='Dataset id (default: zuco1).')
    parser.add_argument('--source', type=Path, default=FIXTURE, help='Source folder (default: the test fixture).')
    parser.add_argument('--root', type=Path, default=None, help='Store directory (default: a temporary one).')

    return parser.parse_args()


if __name__ == '__main__':
    main()
