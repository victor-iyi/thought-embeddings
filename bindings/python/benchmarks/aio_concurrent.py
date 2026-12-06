"""Counts the Python threads three concurrent awaited builds park: through `start_build`, and through `to_thread`.

Row `aio/3-concurrent`: three builds of the two-file fixture corpus, each into a store of its own, gathered on one
event loop. A sampler on the loop records `threading.active_count()` while they run; the growth over the count before
is the number of Python threads parked on the calls. A native Task parks none, since its body runs on a thread of the
extension; `asyncio.to_thread` parks one per call.

Run it from `bindings/python`, with a store of its own:

    THE_NO_DOTENV=1 uv run python benchmarks/aio_concurrent.py --out aio.json
"""

import argparse
import asyncio
import json
import tempfile
import threading
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import thought_embeddings
from thought_embeddings import _native

ROW: Final[str] = 'aio/3-concurrent'
"""The row's name."""

CONCURRENT: Final[int] = 3
"""Builds gathered at once."""

CORPUS: Final[Path] = Path(__file__).resolve().parent.parent / 'tests' / 'fixtures' / 'zuco'
"""The two-file synthetic corpus the package's tests build."""

SAMPLE_EVERY: Final[float] = 0.001
"""Seconds between two samples of the thread count."""


@dataclass(frozen=True, slots=True)
class Result:
    """What one way of awaiting the builds parked.

    Attributes:
        row: The row's name.
        form: `start_build` or `to_thread`.
        parked: The most Python threads alive at once beyond those alive before the builds.
    """

    row: str
    form: str
    parked: int


async def peak_growth(builds: list[Callable[[], Awaitable[object]]]) -> int:
    """Runs `builds` gathered while sampling the Python thread count, and returns its peak growth.

    Args:
        builds (list[Callable[[], Awaitable[object]]]): Each starts one build when called.

    Returns:
        int: The most threads alive at once, minus those alive before.
    """
    before = threading.active_count()
    peak = before
    running = asyncio.gather(*(build() for build in builds))

    while not running.done():
        peak = max(peak, threading.active_count())
        await asyncio.sleep(SAMPLE_EVERY)

    await running

    return peak - before


def stores(folder: Path, form: str) -> list[thought_embeddings.Store]:
    """One fresh store per build, so each build does its work.

    Args:
        folder (Path): The scratch folder.
        form (str): The form's name, which names the stores' folders.

    Returns:
        list[thought_embeddings.Store]: The stores.
    """
    return [thought_embeddings.Store(folder / f'{form}-{index}') for index in range(CONCURRENT)]


def probe(folder: Path) -> list[Result]:
    """Measures both forms, the native one first.

    Args:
        folder (Path): A scratch folder for the stores.

    Returns:
        list[Result]: One result per form.
    """

    def native(store: thought_embeddings.Store) -> Callable[[], Awaitable[object]]:
        return lambda: _native.ingest.start_build(store, 'zuco1', CORPUS, jobs=1).result()

    def threaded(store: thought_embeddings.Store) -> Callable[[], Awaitable[object]]:
        return lambda: asyncio.to_thread(_native.ingest.build, store, 'zuco1', CORPUS, 1)

    started = asyncio.run(peak_growth([native(store) for store in stores(folder, 'start')]))
    threads = asyncio.run(peak_growth([threaded(store) for store in stores(folder, 'thread')]))

    return [Result(ROW, 'start_build', started), Result(ROW, 'to_thread', threads)]


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `out`, the file the JSON goes to.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True, help='the file to write one JSON object per form to')

    return parser.parse_args()


def main() -> None:
    """Runs the probe, writes the JSON and prints one line per form."""
    arguments = parse_arguments()

    with tempfile.TemporaryDirectory() as folder:
        results = probe(Path(folder))

    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text('\n'.join(json.dumps(asdict(result)) for result in results) + '\n')

    for result in results:
        print(f'{result.row:<20}{result.form:<14}{result.parked:>4} Python threads parked')


if __name__ == '__main__':
    main()
