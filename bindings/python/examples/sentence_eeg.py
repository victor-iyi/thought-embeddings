"""Log one sentence of a dataset: its text, the signal recorded while it was read, and each word's fixation samples.

It reads only THE-IR, so any dataset with sentence events works, and `--stream` picks the recording's first stream of a
kind (`neural` is the EEG or MEG). With `--real` it opens the dataset pinned in the default store (`the ingest build
--dataset <id>` made it); without, it builds the two-file synthetic fixture into a scratch store, so it runs anywhere.
Everything goes to the `thought_embeddings` logger, beside the Rust crates' own events:

    uv run python examples/sentence_eeg.py
    uv run python examples/sentence_eeg.py --real --dataset zuco2 --recording 3 --sentence 7 --stream gaze

"""

import argparse
import logging
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, cast, get_args

import numpy as np

import the
from the import ir

type StreamKind = Literal['neural', 'gaze', 'audio', 'auxiliary']
"""What a stream carries: the closed set of THE-IR's stream kinds."""

type LogLevel = Literal['DEBUG', 'INFO', 'WARNING']
"""How much the example and the Rust crates log."""

STREAM_KINDS: Final[tuple[StreamKind, ...]] = get_args(StreamKind.__value__)
"""Every stream kind, in `StreamKind` order: `--stream`'s choices."""

DATASETS: Final[tuple[str, ...]] = the.ingest.DATASETS
"""Every dataset with an adapter: `--dataset`'s choices."""

FIXTURE: Final[Path] = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'zuco'
"""The two-file synthetic ZuCo-shaped corpus the tests use."""

LOGGER: Final[logging.Logger] = logging.getLogger('thought_embeddings.examples.sentence_eeg')
"""This example's logger, under the package's own, so one handler sees it and the Rust crates' events."""

LEVELS: Final[str] = '▁▂▃▄▅▆▇█'
"""A sparkline's levels, lowest first."""

SPARK_WIDTH: Final[int] = 72
"""The sparkline's width in characters: each one is the mean of an equal share of the sentence's samples."""

KIND: Final[int] = ir.EVENT_COLUMNS.index('kind')
"""The events table's kind column."""

PARENT: Final[int] = ir.EVENT_COLUMNS.index('parent')
"""The events table's parent column."""


@dataclass(frozen=True, slots=True)
class Arguments:
    """The command line, typed: each closed set is a `Literal`, each count already checked.

    Attributes:
        dataset (str): One of `DATASETS`.
        real (bool): Read the build pinned in the default store, not the fixture.
        recording (int): The recording's position in the dataset index, from 0.
        sentence (int): The sentence's position among the recording's sentence events, from 0.
        stream (StreamKind): The kind of stream to show.
        channels (int): Channels in the table and the statistics, at least 1.
        rows (int): Sample rows in the table, at least 1.
        level (LogLevel): How much to log.
    """

    dataset: str
    real: bool
    recording: int
    sentence: int
    stream: StreamKind
    channels: int
    rows: int
    level: LogLevel


def at_least(minimum: int) -> Callable[[str], int]:
    """An argparse `type` that accepts an integer no smaller than `minimum`.

    Args:
        minimum (int): The smallest value accepted.

    Returns:
        Callable[[str], int]: The parser; it raises `argparse.ArgumentTypeError` for anything else.
    """

    def parse(text: str) -> int:
        """Parses `text` as an integer of at least `minimum`."""
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f'{text!r} is not an integer') from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f'{value} is below {minimum}')

        return value

    parse.__name__ = f'integer >= {minimum}'

    return parse


def parse_arguments() -> Arguments:
    """Defines and parses the command-line arguments.

    Returns:
        Arguments: The parsed arguments, typed.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', choices=DATASETS, default=DATASETS[0], help='Dataset id (default: %(default)s).')
    parser.add_argument('--real', action='store_true', help='Read the build pinned in the default store.')
    parser.add_argument(
        '--recording', type=at_least(0), default=0, metavar='N', help='Recording position, from 0 (default: 0).'
    )
    parser.add_argument(
        '--sentence', type=at_least(0), default=0, metavar='N', help='Sentence position, from 0 (default: 0).'
    )
    parser.add_argument(
        '--stream',
        choices=STREAM_KINDS,
        default='neural',
        help="Stream kind; the recording's first of that kind (default: %(default)s).",
    )
    parser.add_argument(
        '--channels', type=at_least(1), default=8, metavar='N', help='Channels in the tables (default: 8).'
    )
    parser.add_argument('--rows', type=at_least(1), default=5, metavar='N', help='Sample rows shown (default: 5).')
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument('-v', '--verbose', action='store_true', help='Log debug detail too.')
    verbosity.add_argument('-q', '--quiet', action='store_true', help='Log warnings and errors only.')
    args = parser.parse_args()

    return Arguments(
        dataset=args.dataset,
        real=args.real,
        recording=args.recording,
        sentence=args.sentence,
        stream=cast(StreamKind, args.stream),
        channels=args.channels,
        rows=args.rows,
        level='DEBUG' if args.verbose else 'WARNING' if args.quiet else 'INFO',
    )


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


def show(dataset: ir.Dataset, args: Arguments) -> None:
    """Logs one sentence of `dataset` with its samples in the chosen stream and its words' fixation samples.

    Args:
        dataset (ir.Dataset): The dataset.
        args (Arguments): The parsed arguments.
    """
    if not 0 <= args.recording < len(dataset.recordings):
        sys.exit(f'--recording {args.recording} is out of range: {dataset.id} has {len(dataset.recordings)}')

    recording = dataset.recording(args.recording)
    stream = next((s for s in recording.streams if s.kind == args.stream), None)
    if stream is None:
        sys.exit(f'{recording.subject} {recording.task} has no {args.stream} stream')

    events, texts = recording.events(), recording.event_texts()
    text_of = dataset.texts()

    sentences = np.flatnonzero(events[:, KIND] == ir.EVENT_KINDS.index('sentence'))
    if not 0 <= args.sentence < len(sentences):
        sys.exit(f'--sentence {args.sentence} is out of range: the recording has {len(sentences)} sentences')

    row = int(sentences[args.sentence])
    LOGGER.info(
        'sentence: %r (%s, recording %d of %d: %s %s, sentence %d of %d, event row %d)',
        text_of[int(texts[row, 0])][1],
        dataset.id,
        args.recording,
        len(dataset.recordings),
        recording.subject,
        recording.task,
        args.sentence,
        len(sentences),
        row,
    )

    # One pass over each table instead of a scan per word: every event's samples in the stream, and every event's
    # children (words are children of a sentence, fixations of a word), in event order.
    epochs = dict(recording.epochs('sentence', stream.name)) | dict(recording.epochs('fixation', stream.name))
    children: defaultdict[int, list[int]] = defaultdict(list)
    for child, parent in enumerate(events[:, PARENT].tolist()):
        children[parent].append(child)

    if (block := epochs.get(row)) is not None:
        LOGGER.info('%s', block_report(stream, block, args.channels, args.rows))
    else:
        LOGGER.warning('%s: no samples for this sentence (the source left them out)', stream.name)

    word_code, fixation_code = ir.EVENT_KINDS.index('word'), ir.EVENT_KINDS.index('fixation')
    words = [w for w in children[row] if events[w, KIND] == word_code]
    lines = [f"{len(words)} words, each with its fixations' {stream.name} samples:"]
    for position, word in enumerate(words):
        lengths = [len(epochs[f]) for f in children[word] if events[f, KIND] == fixation_code and f in epochs]
        detail = f'{len(lengths)} fixation(s): {" + ".join(map(str, lengths))} samples' if lengths else 'not fixated'
        lines.append(f'{position:>3}  {text_of[int(texts[word, 1])][1]:<16}{detail}')
    LOGGER.info('%s', '\n'.join(lines))


def main() -> None:
    """Reads the pinned build with `--real`, else builds the fixture into a scratch store deleted afterwards."""
    args = parse_arguments()
    logging.basicConfig(level=args.level, format='%(levelname)s %(name)s: %(message)s')
    # The Rust crates' events (a build's progress, say) go to the same handler, under `thought_embeddings.<crate>`.
    the.init_logging(args.level)

    if args.real:
        dataset = ir.dataset(the.Store(), args.dataset)
        if dataset is None:
            sys.exit(f'no pinned {args.dataset} in the default store: run `the ingest build --dataset {args.dataset}`')
        show(dataset, args)
        return

    if args.dataset != 'zuco1':
        sys.exit(f'the bundled fixture is ZuCo 1.0 only; pass --real to read {args.dataset}')
    with tempfile.TemporaryDirectory() as scratch:
        show(the.ingest.build(the.Store(Path(scratch) / 'store'), 'zuco1', FIXTURE), args)


if __name__ == '__main__':
    main()
