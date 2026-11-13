"""Digest ZuCo `.mat` files and write one JSON per file.

Usage:
    uv run --project tools/parity python -m parity <file.mat>... [--dataset ID] [--out DIR] [--jobs N]

`DIR` defaults to the dataset id (`zuco1`, or `zuco2` for ZuCo 2.0's v7.3 files) under an absolute `$THE_PARITY`,
else `res/parity/<ID>` in the thought-embeddings workspace, where `the ingest verify --dataset <ID>` looks for it. Each
`<stem>.mat` becomes `DIR/<stem>.json`, with `DIR/<stem>.source.json` naming the source it was computed from (BLAKE3,
size, library versions).

Files are digested one at a time unless `--jobs N` says otherwise: scipy loads a whole variable of a MAT v5 file into
memory (up to about 2 GB for the largest ZuCo 1.0 file), so the default keeps peak memory at one file's worth. With
`--jobs N`, `N` files are digested at once, each in a process of its own that ends with its file, so peak memory is
about `N` files' worth; a v7.3 file is read one struct element at a time and costs far less. The digests written
are the same either way. Ctrl-C stops every worker and starts no other file; a file stopped half-way is digested
again by the next run.

A digest is reused only while its recorded source still matches the file (unless `--force`), so an interrupted run
resumes where it stopped and a changed file is never served a stale digest. A file that cannot be read or digested
is logged and skipped; the exit status is 1 if any was.

Example:
    >>> parse_arguments(['a.mat', '--out', 'digests']).out.name
    'digests'
"""

import argparse
import gc
import json
import logging
import multiprocessing
import os
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from functools import partial
from pathlib import Path
from typing import Final, Literal, cast

from parity import ParityError, digest_file, source_path, source_record, write_digest

logger = logging.getLogger('parity')
"""This tool's logger: one INFO line per file digested or skipped, one ERROR line per file that failed."""

PARITY_ENV: Final[str] = 'THE_PARITY'
"""The environment variable naming the root of the per-dataset reference-digest folders; it must be absolute."""

DATASETS: Final[tuple[str, ...]] = ('zuco1', 'zuco2')
"""The datasets these digests check, each a folder under the reference root (`zuco1` is the default)."""

WORKSPACE_MARKER: Final[str] = 'experiments/catalog.toml'
"""A file only the thought-embeddings workspace has; finding it above this tool locates the workspace."""

_END: Final[object] = object()
"""Marks the end of the items handed to the worker pool, since an item may be any value."""

type Outcome = Literal['skipped', 'digested', 'failed']
"""What became of one file: its digest was already there, was written now, or could not be made."""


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
        argparse.Namespace: The parsed namespace: `files`, `dataset`, `out`, `force`, `jobs`.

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

    parser.add_argument(
        '--jobs',
        type=int,
        default=1,
        metavar='N',
        help="files digested at once, each in its own process; peak memory is about N files' worth [default: 1]",
    )

    arguments = parser.parse_args(argv)

    if arguments.jobs < 1:
        parser.error(f'--jobs must be at least 1, not {arguments.jobs}')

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


def _digest_one(path: Path, out_dir: Path, force: bool) -> tuple[Outcome, str]:
    """Digest one file into `out_dir`, unless a digest of this exact source is already there.

    It logs nothing itself, so it reads the same run in this process or in a worker process.

    Args:
        path (Path): The `.mat` file.
        out_dir (Path): The folder for `<stem>.json` and its `<stem>.source.json`.
        force (bool): Digest the file even when a digest of this exact source exists.

    Returns:
        tuple[Outcome, str]: What became of the file, and the line to log about it.
    """
    out = out_dir / f'{path.stem}.json'
    begin = time.perf_counter()

    try:
        source = source_record(path)
    except OSError as error:
        return 'failed', f'{path.name}: {error}'

    recorded = _recorded_source(out)

    same_source = recorded is not None and all(
        recorded.get(key) == source[key] for key in ('source_blake3', 'source_bytes')
    )

    if out.exists() and same_source and not force:
        return 'skipped', f'{path.name}: digest of this exact source exists, skipped'

    try:
        digest = digest_file(path)
    except (OSError, ParityError) as error:
        return 'failed', f'{path.name}: {error}'

    # The old source record goes first, then the digest, then the new record: at no point does a sidecar name a
    # source other than the digest beside it, and a digest left without one is recomputed by the next run.
    source_path(out).unlink(missing_ok=True)
    write_digest(digest, out)
    write_digest(source, source_path(out))

    return 'digested', f'{path.name}: {len(digest)} patterns in {time.perf_counter() - begin:.1f} s -> {out}'


def _outcomes(files: list[Path], out_dir: Path, force: bool, jobs: int) -> Iterable[tuple[Outcome, str]]:
    """Digest every file, `jobs` at a time, and yield each one's outcome in the order the files were given.

    Args:
        files (list[Path]): The `.mat` files.
        out_dir (Path): The folder the digests go to.
        force (bool): Digest files whose digest already exists.
        jobs (int): Files digested at once; 1 digests them in this process.

    Yields:
        tuple[Outcome, str]: What became of each file, and the line to log about it.
    """
    if jobs == 1:
        for path in files:
            yield _digest_one(path, out_dir, force)

            # Release the loaded variable before the next file, so peak memory stays one file's worth.
            gc.collect()

        return

    # Processes, not threads: scipy and h5py hold the interpreter's lock while they read. A fresh process per file
    # gives back all of that file's memory when it ends.
    yield from _in_workers(partial(_digest_one, out_dir=out_dir, force=force), files, min(jobs, len(files)))


def _in_workers[T, R](work: Callable[[T], R], items: Iterable[T], workers: int) -> Generator[R]:
    """Run `work` on each item in its own worker process, `workers` at a time, and yield the results in input order.

    Note:
        At most one item per worker is handed to the pool, so none waits in its queue. When this generator stops
        early (Ctrl-C, or the caller stops reading), items not yet started never start and the running ones are
        terminated: `work` must leave nothing half-done when killed.

    Args:
        work (Callable[[T], R]): What to run on each item; it must be picklable, as a module-level function is.
        items (Iterable[T]): The items, in the order their results are yielded.
        workers (int): Worker processes at once, at least 1.

    Yields:
        R: Each item's result, in the order the items were given.
    """
    # `spawn` starts each worker clean on every platform; one task per worker gives back its memory when it ends.
    pool = ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context('spawn'), max_tasks_per_child=1
    )
    queue = iter(items)

    # Every future handed over and not yet yielded, in input order, and the subset still running.
    waiting: deque[Future[R]] = deque()
    running: set[Future[R]] = set()

    try:
        while True:
            while len(running) < workers and (item := next(queue, _END)) is not _END:
                future = pool.submit(work, cast(T, item))
                waiting.append(future)
                running.add(future)

            # Results go out in input order, so the log reads the same whichever item finishes first.
            while waiting and waiting[0].done():
                yield waiting.popleft().result()

            if not waiting:
                return

            running = wait(running, return_when=FIRST_COMPLETED).not_done
    except BaseException:
        pool.terminate_workers()

        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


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

    for outcome, line in _outcomes(arguments.files, arguments.out, arguments.force, arguments.jobs):
        if outcome == 'failed':
            logger.error('%s', line)
            failed += 1
        else:
            logger.info('%s', line)

    logger.info('%d file(s), %d failed, %.1f s total', len(arguments.files), failed, time.perf_counter() - started)

    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
