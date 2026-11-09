"""Digest ZuCo `.mat` files one at a time and write one JSON per file.

Usage:
    uv run --project tools/parity python -m parity <file.mat>... [--dataset ID] [--out DIR]

`DIR` defaults to the dataset id (`zuco1`, or `zuco2` for ZuCo 2.0's v7.3 files) under an absolute `$THE_PARITY`,
else `res/parity/<ID>` in the thought-embeddings workspace, where `the ingest verify --dataset <ID>` looks for it. Each
`<stem>.mat` becomes `DIR/<stem>.json`, with `DIR/<stem>.source.json` naming the source it was computed from (BLAKE3,
size, library versions). Files are processed sequentially because scipy loads a whole variable into memory (up to
about 2 GB for the largest ZuCo 1.0 file). A digest is reused only while its recorded source still matches the file (unless `--force`), so an interrupted run resumes where
it stopped and a changed file is never served a stale digest. A file that cannot be read or digested is logged and
skipped; the exit status is 1 if any was.

Example:
    >>> parse_arguments(['a.mat', '--out', 'digests']).out.name
    'digests'
"""

import argparse
import gc
import json
import logging
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Final

from parity import ParityError, digest_file, source_path, source_record, write_digest

logger = logging.getLogger('parity')
"""This tool's logger: one INFO line per file digested or skipped, one ERROR line per file that failed."""

PARITY_ENV: Final[str] = 'THE_PARITY'
"""The environment variable naming the root of the per-dataset reference-digest folders; it must be absolute."""

DATASETS: Final[tuple[str, ...]] = ('zuco1', 'zuco2')
"""The datasets these digests check, each a folder under the reference root (`zuco1` is the default)."""

WORKSPACE_MARKER: Final[str] = 'experiments/catalog.toml'
"""A file only the thought-embeddings workspace has; finding it above this tool locates the workspace."""


def default_out(dataset: str = DATASETS[0]) -> Path | None:
    """Return the digest folder `the ingest verify` reads by default, or `None` if there is none to name.

    Args:
        dataset (str): The dataset id the digests are for.

    Returns:
        Path | None: `dataset` under an absolute `$THE_PARITY`, else `res/parity/<dataset>` in the workspace holding
            this tool, else `None`.

    Raises:
        ValueError: `$THE_PARITY` is set to a relative path.

    Example:
        >>> default_out()  # doctest: +SKIP
        PosixPath('.../thought-embeddings/res/parity/zuco1')
    """
    if named := os.environ.get(PARITY_ENV):
        # A relative value would name a different folder in every directory the variable follows the user into.
        if not Path(named).is_absolute():
            raise ValueError(f'{PARITY_ENV} must be an absolute path, not {named}')

        return Path(named) / dataset

    workspace = next((dir for dir in Path(__file__).resolve().parents if (dir / WORKSPACE_MARKER).is_file()), None)

    return None if workspace is None else workspace / 'res' / 'parity' / dataset


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv (list[str] | None): The arguments, without the program name; `None` reads `sys.argv`.

    Returns:
        argparse.Namespace: The parsed namespace: `files`, `dataset`, `out`, `force`.

    Example:
        >>> [path.name for path in parse_arguments(['a.mat', '--out', 'd']).files]
        ['a.mat']
    """
    parser = argparse.ArgumentParser(prog='python -m parity', description=(__doc__ or '').split('\n\n')[0])
    parser.add_argument('files', nargs='+', type=Path, help='the .mat files to digest')
    parser.add_argument(
        '--dataset',
        choices=DATASETS,
        default=DATASETS[0],
        help='the dataset the files belong to, naming the default --out [default: zuco1]',
    )
    parser.add_argument(
        '--out',
        type=Path,
        help='directory for the <stem>.json digests [default: $THE_PARITY/<dataset>, else res/parity/<dataset>]',
    )
    parser.add_argument('--force', action='store_true', help='recompute digests that already exist')
    arguments = parser.parse_args(argv)

    if arguments.out is None:
        try:
            arguments.out = default_out(arguments.dataset)
        except ValueError as error:
            parser.error(str(error))

        if arguments.out is None:
            parser.error(f'no --out given, {PARITY_ENV} is unset and no thought-embeddings workspace holds this tool')

    # Two inputs with one stem would write the same `<stem>.json`, the second silently replacing the first.
    duplicates = sorted(stem for stem, n in Counter(path.stem for path in arguments.files).items() if n > 1)

    if duplicates:
        parser.error(f'several inputs share a file name, so their digests would collide: {", ".join(duplicates)}')

    return arguments


def _recorded_source(out: Path) -> dict[str, object] | None:
    """Return the source record beside the digest `out`, or `None` if there is no readable one."""
    try:
        loaded = json.loads(source_path(out).read_text(encoding='utf-8'))
    except OSError, ValueError:
        return None

    # Valid JSON that is not an object (`[1]`, `null`) names no source either.
    return loaded if isinstance(loaded, dict) else None


def main(argv: list[str] | None = None) -> int:
    """Digest every file named on the command line.

    Args:
        argv (list[str] | None): The arguments, without the program name; `None` reads `sys.argv`.

    Returns:
        int: The exit status: 0 when every file was digested, 1 when any failed.

    Example:
        >>> main(['resultsZAB_TSR.mat', '--out', 'digests'])  # doctest: +SKIP
        0
    """
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    arguments = parse_arguments(argv)
    arguments.out.mkdir(parents=True, exist_ok=True)
    failed = 0
    started = time.perf_counter()

    for path in arguments.files:
        out = arguments.out / f'{path.stem}.json'
        begin = time.perf_counter()

        try:
            source = source_record(path)
        except OSError as error:
            logger.error('%s: %s', path.name, error)
            failed += 1
            continue

        recorded = _recorded_source(out)
        same_source = recorded is not None and all(
            recorded.get(key) == source[key] for key in ('source_blake3', 'source_bytes')
        )

        if out.exists() and same_source and not arguments.force:
            logger.info('%s: digest of this exact source exists, skipped', path.name)
            continue

        try:
            digest = digest_file(path)
        except (OSError, ParityError) as error:
            logger.error('%s: %s', path.name, error)
            failed += 1
            continue

        # The old source record goes first, then the digest, then the new record: at no point does a sidecar name a
        # source other than the digest beside it, and a digest left without one is recomputed by the next run.
        source_path(out).unlink(missing_ok=True)
        write_digest(digest, out)
        write_digest(source, source_path(out))
        logger.info('%s: %d patterns in %.1f s -> %s', path.name, len(digest), time.perf_counter() - begin, out)

        # Release the loaded variable before the next file, so peak memory stays one file's worth.
        del digest
        gc.collect()

    logger.info('%d file(s), %d failed, %.1f s total', len(arguments.files), failed, time.perf_counter() - started)

    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
