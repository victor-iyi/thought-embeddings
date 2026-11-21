"""Counts the threads two hundred gathered Task-thread calls start, and the threads a second batch adds.

Row `tasks/200-gathered`: two hundred `start_source_index` calls on a built store of the two-file fixture corpus,
gathered on one event loop, twice. A Task thread starts only when no idle one exists, so the first batch starts at most
one per core and the second none. On Linux the Task threads are counted by name (`/proc/self/task/*/comm`); macOS
names no thread to another process, so there every thread of the process is counted (`ps -M`) and only the growth
between the batches is exact.

Run it from `bindings/python`, with a store of its own:

    THE_NO_DOTENV=1 uv run python benchmarks/tasks_gathered.py --out tasks.json
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import thought_embeddings
from thought_embeddings import _native

ROW: Final[str] = 'tasks/200-gathered'
"""The row's name."""

GATHERED: Final[int] = 200
"""Calls in one batch."""

CORPUS: Final[Path] = Path(__file__).resolve().parent.parent / 'tests' / 'fixtures' / 'zuco'
"""The two-file synthetic corpus the package's tests build."""


@dataclass(frozen=True, slots=True)
class Result:
    """The thread counts of the two batches.

    Attributes:
        row: The row's name.
        counted: `task threads` on Linux, `process threads` elsewhere.
        first: The count after the first batch.
        second: The count after the second batch.
        python: The growth of Python's own thread count over both batches.
        cores: The cores of this machine.
    """

    row: str
    counted: str
    first: int
    second: int
    python: int
    cores: int


def threads() -> tuple[str, int]:
    """The threads to compare: the Task threads by name on Linux, else every thread of the process.

    Returns:
        tuple[str, int]: What was counted, and the count.
    """
    if sys.platform == 'linux':
        names = [path.read_text().strip() for path in Path('/proc/self/task').glob('*/comm')]

        return 'task threads', sum(1 for name in names if name.startswith('the-task'))

    listed = subprocess.run(['ps', '-M', '-p', str(os.getpid())], capture_output=True, text=True, check=True)

    return 'process threads', len(listed.stdout.splitlines()) - 1


async def batch(store: thought_embeddings.Store) -> None:
    """Gathers one batch of lookups.

    Args:
        store (thought_embeddings.Store): The built store.
    """
    await asyncio.gather(*(_native.ingest.start_source_index(store, 'zuco1').result() for _ in range(GATHERED)))


def probe(folder: Path) -> Result:
    """Builds the corpus, then runs two batches and counts the threads after each.

    Args:
        folder (Path): A scratch folder for the store.

    Returns:
        Result: The counts.
    """
    store = thought_embeddings.Store(folder / 'store')
    _native.ingest.build(store, 'zuco1', CORPUS, jobs=1)

    python = threading.active_count()
    asyncio.run(batch(store))
    counted, first = threads()
    asyncio.run(batch(store))
    _, second = threads()

    return Result(ROW, counted, first, second, threading.active_count() - python, os.cpu_count() or 1)


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `out`, the file the JSON goes to.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True, help='the file to write the JSON object to')

    return parser.parse_args()


def main() -> None:
    """Runs the probe, writes the JSON and prints the counts."""
    arguments = parse_arguments()

    with tempfile.TemporaryDirectory() as folder:
        result = probe(Path(folder))

    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(asdict(result)) + '\n')

    print(
        f'{result.row}: {result.counted} {result.first} after the first batch, {result.second} after the second; '
        f'Python threads +{result.python}; {result.cores} cores'
    )


if __name__ == '__main__':
    main()
