"""Log one sentence of a dataset: its text, the signal recorded while it was read, and each word's fixation samples.

It reads only THE-IR, so any dataset with sentence events works. Three calls do the reading: `Recording.epoch` (one
event's samples), `Recording.children` (a sentence's words, a word's fixations) and `Recording.text` (what an event
presents). `--stream` picks the recording's first stream of a kind; `neural` is the EEG or MEG.

Without `--real` it builds the two-file synthetic fixture into a scratch store, so it runs anywhere. With `--real` it
opens the dataset pinned in the default store (`the ingest build --dataset <id>` made it). Everything goes to the
`thought_embeddings` logger, beside the Rust crates' own events.

Run it from `bindings/python`:

    uv run python examples/data/sentence_eeg.py
    uv run python examples/data/sentence_eeg.py --real --dataset zuco2 --recording 3 --sentence 7 --stream gaze
"""

import argparse
import logging
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Final, cast

import numpy as np

import the
from the import ir

FIXTURE: Final[Path] = Path(__file__).resolve().parents[2] / 'tests' / 'fixtures' / 'zuco'
"""The two-file synthetic ZuCo-shaped corpus the tests use."""

LOGGER: Final[logging.Logger] = logging.getLogger('thought_embeddings.examples.sentence_eeg')
"""This example's logger, under the package's own, so one handler sees it and the Rust crates' events."""

KIND: Final[int] = ir.EVENT_COLUMNS.index('kind')
"""The event table's `kind` column."""

SENTENCE: Final[int] = ir.EVENT_KINDS.index('sentence')
"""The code of a sentence event."""

WORD: Final[int] = ir.EVENT_KINDS.index('word')
"""The code of a word event."""

FIXATION: Final[int] = ir.EVENT_KINDS.index('fixation')
"""The code of a fixation event."""

LEVELS: Final[str] = '▁▂▃▄▅▆▇█'
"""A sparkline's levels, lowest first."""

SPARK_WIDTH: Final[int] = 72
"""The sparkline's width in characters: each one is the mean of an equal share of the sentence's samples."""


def main() -> None:
    """Logs one sentence, its samples in the chosen stream, and its words' fixation samples."""
    args = parse_arguments()

    # 1. One handler for this example's lines and the Rust crates' events (a build's progress, say).
    level = 'DEBUG' if args.verbose else 'WARNING' if args.quiet else 'INFO'
    logging.basicConfig(level=level, format='%(levelname)s %(name)s: %(message)s')
    the.init_logging(level)

    with tempfile.TemporaryDirectory() as scratch:
        # 2. Open the dataset, and in it one recording and its first stream of the kind asked for.
        dataset = open_dataset(args, Path(scratch))
        recording = dataset.recording(args.recording)
        stream = next((s for s in recording.streams if s.kind == args.stream), None)

        if stream is None:
            sys.exit(f'{recording.subject} {recording.task} has no {args.stream} stream')

        # 3. Find the sentence and log its text. An event names its text by content id; `texts()` maps the id.
        kinds = recording.events()[:, KIND]
        sentences = np.flatnonzero(kinds == SENTENCE)

        if not 0 <= args.sentence < len(sentences):
            sys.exit(f'--sentence {args.sentence} is out of range: the recording has {len(sentences)} sentences')

        sentence = int(sentences[args.sentence])
        texts = dataset.texts()

        LOGGER.info(
            'sentence: %r (%s, recording %d: %s %s, sentence %d of %d, event row %d)',
            texts[recording.text(sentence)][1],
            dataset.id,
            args.recording,
            recording.subject,
            recording.task,
            args.sentence,
            len(sentences),
            sentence,
        )

        # 4. The sentence's samples: a view of the memory-mapped stream. Nothing else of the recording is read.
        if (block := recording.epoch(sentence, stream.name)) is not None:
            LOGGER.info('%s', block_report(stream, block, args.channels, args.rows))
        else:
            LOGGER.warning('%s: no samples for this sentence (the source left them out)', stream.name)

        # 5. A sentence's children are its words, and a word's children are the fixations on it.
        words = [word for word in recording.children(sentence) if kinds[word] == WORD]
        lines = [f"{len(words)} words, each with its fixations' {stream.name} samples:"]

        for position, word in enumerate(words):
            fixations = [fixation for fixation in recording.children(word) if kinds[fixation] == FIXATION]
            epochs = [recording.epoch(fixation, stream.name) for fixation in fixations]
            lengths = [len(samples) for samples in epochs if samples is not None]

            detail = (
                f'{len(lengths)} fixation(s): {" + ".join(map(str, lengths))} samples' if lengths else 'not fixated'
            )

            lines.append(f'{position:>3}  {texts[recording.text(word)][1]:<16}{detail}')

        LOGGER.info('%s', '\n'.join(lines))


def open_dataset(args: argparse.Namespace, scratch: Path) -> ir.Dataset:
    """The dataset pinned in the default store with `--real`, else the fixture built into a store under `scratch`.

    Args:
        args (argparse.Namespace): The parsed arguments.
        scratch (Path): A folder that is deleted when the example ends.

    Returns:
        ir.Dataset: The dataset, with `--recording` checked against it.
    """
    if args.real:
        dataset = ir.dataset(the.Store(), args.dataset)

        if dataset is None:
            sys.exit(f'no pinned {args.dataset} in the default store: run `the ingest build --dataset {args.dataset}`')
    elif args.dataset == 'zuco1':
        dataset = the.ingest.build(the.Store(scratch / 'store'), 'zuco1', FIXTURE)
    else:
        sys.exit(f'the bundled fixture is ZuCo 1.0 only; pass --real to read {args.dataset}')

    if not 0 <= args.recording < len(dataset.recordings):
        sys.exit(f'--recording {args.recording} is out of range: {dataset.id} has {len(dataset.recordings)}')

    return dataset


def block_report(stream: ir.Stream, samples: ir.Float32Array, channels: int, rows: int) -> str:
    """The sentence's block: shape, a table of its first rows, per-channel statistics and a sparkline.

    Args:
        stream (ir.Stream): The stream the samples come from.
        samples (ir.Float32Array): The block, `(time, channels)`, a read-only view.
        channels (int): Channels to show.
        rows (int): Sample rows to show.

    Returns:
        str: The report, one line per row.
    """
    channel_records = cast(list[Mapping[str, object]], stream.montage['channels'])
    units = ', '.join(sorted({str(channel['unit']) for channel in channel_records}))
    seconds = samples.shape[0] / stream.rate_hz

    lines = [
        f'{stream.name} block: {samples.shape[0]} samples x {samples.shape[1]} channels at {stream.rate_hz:g} Hz '
        f'= {seconds:.3f} s ({units})'
    ]

    # The first rows of the first channels, one row per time step.
    shown = stream.channels[:channels]
    lines.append(f'{"t (s)":>8}' + ''.join(f'{name:>9}' for name in shown))

    for row, values in enumerate(samples[:rows, : len(shown)]):
        lines.append(f'{row / stream.rate_hz:>8.3f}' + ''.join(f'{value:>9.3f}' for value in values))

    lines.append(
        f'{"...":>8}  ({max(samples.shape[0] - rows, 0)} more rows, {samples.shape[1] - len(shown)} more channels)'
    )

    # NaN-aware: a source can mark bad samples as NaN.
    block = samples[:, : len(shown)]
    stats = zip(np.nanmean(block, 0), np.nanstd(block, 0), np.nanmin(block, 0), np.nanmax(block, 0), strict=True)
    lines.append(f'\n{"channel":<8}{"mean":>10}{"std":>10}{"min":>10}{"max":>10}')

    for name, (mean, std, low, high) in zip(shown, stats, strict=True):
        lines.append(f'{name:<8}{mean:>10.3f}{std:>10.3f}{low:>10.3f}{high:>10.3f}')

    lines.append(f'\n{stream.channels[0]} over the sentence:\n{sparkline(samples[:, 0])}')

    return '\n'.join(lines)


def sparkline(column: ir.Float32Array) -> str:
    """One channel as a line of block characters, each the mean of its share of the samples, scaled min to max.

    Args:
        column (ir.Float32Array): One channel's samples.

    Returns:
        str: The sparkline; a bin with no finite sample is a space.
    """
    bins = np.array_split(column, min(SPARK_WIDTH, max(len(column), 1)))
    means = np.array([np.nanmean(b) if np.isfinite(b).any() else np.nan for b in bins])
    low, high = np.nanmin(means), np.nanmax(means)
    scaled = np.round((means - low) / max(high - low, np.finfo(np.float32).eps) * (len(LEVELS) - 1))

    return ''.join(' ' if np.isnan(level) else LEVELS[int(level)] for level in scaled)


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `dataset`, `real`, `recording`, `sentence`, `stream`, `channels`,
            `rows`, `verbose` and `quiet`.
    """
    datasets = the.ingest.DATASETS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('--dataset', choices=datasets, default=datasets[0], help='Dataset id (default: %(default)s).')
    parser.add_argument('--real', action='store_true', help='Read the build pinned in the default store.')
    parser.add_argument('--recording', type=int, default=0, metavar='N', help='Recording position, from 0.')
    parser.add_argument('--sentence', type=int, default=0, metavar='N', help='Sentence position, from 0.')

    parser.add_argument(
        '--stream',
        choices=ir.STREAM_KINDS,
        default='neural',
        help="Stream kind; the recording's first of that kind (default: %(default)s).",
    )

    parser.add_argument('--channels', type=int, default=8, metavar='N', help='Channels in the tables (default: 8).')
    parser.add_argument('--rows', type=int, default=5, metavar='N', help='Sample rows shown (default: 5).')

    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument('-v', '--verbose', action='store_true', help='Log debug detail too.')
    verbosity.add_argument('-q', '--quiet', action='store_true', help='Log warnings and errors only.')

    args = parser.parse_args()

    if min(args.channels, args.rows) < 1:
        parser.error('--channels and --rows must be at least 1')

    return args


if __name__ == '__main__':
    main()
