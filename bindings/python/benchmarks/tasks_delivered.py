"""Times how fast the completer hands two thousand gathered Tasks back to one event loop, and how long it stalls it.

Two rows, each two thousand calls gathered on one event loop, five times: `tasks/2000-delivered/source-index`, a
`start_source_index` on a built store of the two-file fixture corpus (a Task thread's lookup), and
`tasks/2000-delivered/obtain-empty`, a `start_obtain` of nothing (the async runtime, almost no work: the cost of the
Task itself). A watcher on the loop yields with `asyncio.sleep(0)` and records the longest
gap between two of its turns: the worst stall the deliveries caused. The medians of the wall time and of that stall are
printed, with Python's peak RSS growth.

Run it from `bindings/python`, with a store of its own:

    THE_NO_DOTENV=1 uv run python benchmarks/tasks_delivered.py --out delivered.json
"""

import argparse
import asyncio
import json
import resource
import statistics
import sys
import tempfile
import time
from collections.abc import Awaitable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal

import thought_embeddings
from thought_embeddings import _native

ROW: Final[str] = 'tasks/2000-delivered'
"""The prefix of the rows' names."""

type Call = Literal['source-index', 'obtain-empty']
"""The call a row gathers."""

CALLS: Final[tuple[Call, ...]] = ('source-index', 'obtain-empty')
"""Every row's call, in the order they run."""

GATHERED: Final[int] = 2000
"""Calls in one batch."""

REPEATS: Final[int] = 5
"""Batches timed; the medians are reported."""

CORPUS: Final[Path] = Path(__file__).resolve().parent.parent / 'tests' / 'fixtures' / 'zuco'
"""The two-file synthetic corpus the package's tests build."""

# `ru_maxrss` is in bytes on macOS and in KiB on Linux.
RSS_UNIT: Final[int] = 1 if sys.platform == 'darwin' else 1024
"""Bytes per unit of `ru_maxrss` on this platform."""


@dataclass(frozen=True, slots=True)
class Result:
    """The medians of the timed batches.

    Attributes:
        row: The row's name.
        call: The call gathered.
        wall_ms: Milliseconds from the first start to the last result.
        stall_ms: The longest gap between two turns of the watcher, in milliseconds.
        rss_mib: Peak RSS growth over the timed batches, in MiB.
    """

    row: str
    call: Call
    wall_ms: float
    stall_ms: float
    rss_mib: float


def started(store: thought_embeddings.Store, call: Call) -> Awaitable[object]:
    """Starts one call as a Task and returns the awaitable of its result.

    Args:
        store (thought_embeddings.Store): The built store.
        call (Call): The call to start.

    Returns:
        Awaitable[object]: The Task's result.
    """
    match call:
        case 'source-index':
            return _native.ingest.start_source_index(store, 'zuco1').result()
        case 'obtain-empty':
            return _native.start_obtain(store, datasets=[], models=[]).result()


async def batch(store: thought_embeddings.Store, call: Call) -> tuple[float, float]:
    """Gathers one batch while a watcher measures the loop's longest stall.

    Args:
        store (thought_embeddings.Store): The built store.
        call (Call): The call gathered.

    Returns:
        tuple[float, float]: The wall time and the longest stall, in seconds.
    """
    stall, running = 0.0, True

    async def watch() -> None:
        nonlocal stall

        while running:
            tick = time.perf_counter()
            await asyncio.sleep(0)
            stall = max(stall, time.perf_counter() - tick)

    watcher = asyncio.create_task(watch())
    start = time.perf_counter()
    await asyncio.gather(*(started(store, call) for _ in range(GATHERED)))
    wall = time.perf_counter() - start

    running = False
    await watcher

    return wall, stall


def probe(store: thought_embeddings.Store, call: Call) -> Result:
    """Warms the Task machinery with one batch, then times the batches of one call.

    Args:
        store (thought_embeddings.Store): The built store.
        call (Call): The call gathered.

    Returns:
        Result: The medians.
    """
    asyncio.run(batch(store, call))

    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    timed = [asyncio.run(batch(store, call)) for _ in range(REPEATS)]
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    return Result(
        f'{ROW}/{call}',
        call,
        statistics.median(wall for wall, _ in timed) * 1e3,
        statistics.median(stall for _, stall in timed) * 1e3,
        (after - before) * RSS_UNIT / 2**20,
    )


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `out`, the file the JSON goes to.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True, help='the file to write one JSON object per row to')

    return parser.parse_args()


def main() -> None:
    """Builds the corpus, runs every row, writes the JSON and prints the medians."""
    arguments = parse_arguments()

    with tempfile.TemporaryDirectory() as folder:
        store = thought_embeddings.Store(Path(folder) / 'store')
        _native.ingest.build(store, 'zuco1', CORPUS, jobs=1)
        results = [probe(store, call) for call in CALLS]

    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(''.join(json.dumps(asdict(result)) + '\n' for result in results))

    for result in results:
        print(
            f'{result.row:<38}{result.wall_ms:>8.1f} ms wall{result.stall_ms:>8.2f} ms longest stall'
            f'   RSS +{result.rss_mib:.1f} MiB'
        )


if __name__ == '__main__':
    main()
