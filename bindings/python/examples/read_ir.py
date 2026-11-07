"""Read a dataset as THE-IR: its card and capabilities, each recording's streams, epochs of any event kind, its texts.

THE-IR is what every stage after ingest reads, whatever the dataset: the code below never names ZuCo. By default it
builds the two-file synthetic corpus the tests use into a scratch store, so it runs anywhere in a second:

    uv run python examples/read_ir.py
    uv run python examples/read_ir.py --dataset zuco1 --source "$THE_DATA/zuco1" --root /path/to/store

"""

import argparse
import tempfile
from collections import Counter
from pathlib import Path
from typing import Final

import the
from the import ir

FIXTURE: Final[Path] = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'zuco'
"""The two-file synthetic ZuCo-shaped corpus the tests use."""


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

    codes = Counter(recording.events()[:, ir.EVENT_COLUMNS.index('kind')].tolist())
    print(f'  events:      { ({ir.EVENT_KINDS[code]: count for code, count in sorted(codes.items())}) }')

    # Each epoch is a read-only view into a memory-mapped part: nothing is copied however many there are.
    for stream in recording.streams:
        for kind in ir.EVENT_KINDS:
            shapes = [samples.shape for _, samples in recording.epochs(kind, stream.name)]
            if shapes:
                rows = sum(shape[0] for shape in shapes)
                print(f'  {kind:<9} epochs in {stream.name:<5} {len(shapes):>4}, {rows} sample rows, first {shapes[0]}')


def show_texts(dataset: ir.Dataset, recording: ir.Recording) -> None:
    """Prints the text the recording's first sentence event presents, found through its content id.

    Args:
        dataset (ir.Dataset): The dataset, which holds every text.
        recording (ir.Recording): One of its recordings.
    """
    texts = dataset.texts()
    sentence = ir.EVENT_KINDS.index('sentence')
    events = recording.events()
    for row, (text_id, _) in enumerate(recording.event_texts().tolist()):
        if events[row, 0] == sentence and text_id != ir.NO_TEXT:
            level, text = texts[text_id]
            print(
                f'\nfirst sentence: {text!r} ({level}, id {text_id}, = content_id: {ir.content_id(level, text) == text_id})'
            )
            return


def run(root: Path, dataset_id: str, source: Path) -> None:
    """Builds the dataset into the store at `root` (once) and walks through it as THE-IR.

    Args:
        root (Path): The store directory; created if it does not exist.
        dataset_id (str): The dataset id.
        source (Path): The dataset's source folder.
    """
    store = the.Store(root)
    dataset = the.ingest.build(store, dataset_id, source)
    describe(dataset)

    recording = dataset.recording(0)
    walk(recording)
    show_texts(dataset, recording)


def main() -> None:
    """Runs on `--root`, or on a scratch store that is deleted afterwards."""
    args = parse_arguments()
    with tempfile.TemporaryDirectory() as scratch:
        run(args.root or Path(scratch) / 'store', args.dataset, args.source)


if __name__ == '__main__':
    main()
