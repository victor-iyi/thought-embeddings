"""The worker pool behind `--jobs`: results in input order, and nothing started or left running once it stops."""

import time
from functools import partial
from pathlib import Path

from parity.__main__ import _in_workers


def _mark(name: str, folder: Path, delay: float) -> str:
    """Waits `delay` seconds, then leaves a file named `name` in `folder`: proof the work ran to the end.

    Args:
        name (str): The item.
        folder (Path): Where the mark goes.
        delay (float): Seconds to wait first.

    Returns:
        str: The item, handed back.
    """
    time.sleep(delay)
    (folder / name).touch()

    return name


def test_results_come_back_in_input_order_and_each_item_runs_once(tmp_path: Path) -> None:
    """The results are yielded in the order the items were given, and each item runs once."""
    names = ['a', 'b', 'c']
    work = partial(_mark, folder=tmp_path, delay=0.0)

    assert list(_in_workers(work, names, 2)) == names
    assert sorted(path.name for path in tmp_path.iterdir()) == names


def test_stopping_early_starts_nothing_more_and_ends_the_running_work(tmp_path: Path) -> None:
    """Once the caller stops reading, no further item starts and the running ones are ended before they finish."""
    names = [f'item-{index}' for index in range(8)]
    work = partial(_mark, folder=tmp_path, delay=1.0)
    results = _in_workers(work, names, 2)

    first = next(results)
    results.close()

    # Long enough for any item still running, or started after the stop, to leave its mark.
    time.sleep(2.5)

    marked = sorted(path.name for path in tmp_path.iterdir())

    assert first == 'item-0'
    assert len(marked) <= 2, f'at most the first item and one finishing beside it ran to the end, not {marked}'
