"""Digest ZuCo `.mat` files one at a time and write one JSON per file.

Usage:
    uv run --project tools/parity python -m parity <file.mat>... --out DIR

Each `<stem>.mat` becomes `DIR/<stem>.json`, with `DIR/<stem>.source.json` naming the source it was computed from
(BLAKE3, size, library versions). Files are processed sequentially because scipy loads a whole variable into memory (up
to about 2 GB for the largest ZuCo file). A digest is reused only while its recorded source still matches the file
(unless `--force`), so an interrupted run resumes where it stopped and a changed file is never served a stale digest.

Example:
    >>> parse_arguments(['a.mat', '--out', 'digests']).out  # doctest: +SKIP
    PosixPath('digests')
"""

import argparse
import gc
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

from parity import ParityError, digest_file, source_path, source_record, write_digest

logger = logging.getLogger('parity')


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv (list[str] | None): The arguments, without the program name; `None` reads `sys.argv`.

    Returns:
        argparse.Namespace: The parsed namespace: `files`, `out`, `force`.

    Example:
        >>> parse_arguments(['a.mat', '--out', 'd']).files  # doctest: +SKIP
        [PosixPath('a.mat')]
    """
    parser = argparse.ArgumentParser(prog='python -m parity', description=(__doc__ or '').split('\n\n')[0])
    parser.add_argument('files', nargs='+', type=Path, help='the .mat files to digest')
    parser.add_argument('--out', type=Path, required=True, help='directory for the <stem>.json digests')
    parser.add_argument('--force', action='store_true', help='recompute digests that already exist')
    arguments = parser.parse_args(argv)

    # Two inputs with one stem would write the same `<stem>.json`, the second silently replacing the first.
    duplicates = sorted(stem for stem, n in Counter(path.stem for path in arguments.files).items() if n > 1)

    if duplicates:
        parser.error(f'several inputs share a file name, so their digests would collide: {", ".join(duplicates)}')

    return arguments


def _recorded_source(out: Path) -> dict[str, object] | None:
    """Return the source record beside the digest `out`, or `None` if there is no readable one."""
    try:
        return json.loads(source_path(out).read_text(encoding='utf-8'))
    except OSError, ValueError:
        return None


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
