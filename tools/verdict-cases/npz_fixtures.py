r"""The two archives Verdict's `.npz` reader is tested on, written by numpy itself.

`readings.npz` (`np.savez_compressed`: every member deflated) proves the reader decodes every dtype it takes (float32,
float64, int16, int64, uint16, bool, fixed-width strings and a 0-d scalar) and turns the readings archive `the embed`
writes into readings with piece counts. `stored.npz` (`np.savez`: every member stored) holds the same arrays without
`content_id`, and proves stored members read and that an archive which cannot say which readings share a text is
refused.

Example:
    >>> sorted(readings_arrays()) == sorted([*stored_arrays(), 'content_id'])
    True
"""

from pathlib import Path

import numpy as np


def stored_arrays() -> dict[str, np.ndarray]:
    """The arrays of `stored.npz`: six readings by three subjects of two texts, plus one array per remaining dtype.

    Returns:
        dict[str, np.ndarray]: Each member's name and value, in the order they are written.
    """
    return {
        'embeddings': np.array(
            [[0.0, 0.1, 0.2], [0.3, 0.4, 0.5], [0.6, 0.7, 0.8], [0.9, 1.0, 1.1], [1.2, 1.3, 1.4], [1.5, 1.6, 1.7]],
            dtype=np.float32,
        ),
        'subject': np.array(['ZAB', 'ZAB', 'ZDM', 'ZDM', 'ZGW', 'ZGW'], dtype='<U3'),
        'task': np.array(['SR', 'NR', 'SR', 'NR', 'SR', 'NR'], dtype='<U2'),
        'sentence_idx': np.array([0, 1, 0, 1, 0, 1], dtype=np.int64),
        'n_words': np.array([5, 9, 5, 8, 0, 9], dtype=np.int64),
        'word_pieces': np.array(
            [[1, 2, 1, 1, 0], [2, 1, 0, 0, 0], [1, 2, 1, 1, 0], [2, 1, 0, 0, 0], [1, 2, 1, 1, 0], [2, 1, 0, 0, 0]],
            dtype=np.int16,
        ),
        'flags': np.array([True, False, True], dtype=np.bool_),
        'weights': np.array([0.5, -1.25], dtype=np.float64),
        'small': np.array([1, 65535], dtype=np.uint16),
        'scalar': np.array(-7, dtype=np.int32),
    }


def readings_arrays() -> dict[str, np.ndarray]:
    """The arrays of `readings.npz`: those of `stored.npz` plus `content_id`, after `n_words`.

    Returns:
        dict[str, np.ndarray]: Each member's name and value, in the order they are written.
    """
    arrays: dict[str, np.ndarray] = {}

    for name, values in stored_arrays().items():
        arrays[name] = values
        if name == 'n_words':
            arrays['content_id'] = np.array([101, 202, 101, 202, 101, 202], dtype=np.int64)

    return arrays


def write(directory: Path) -> list[Path]:
    """Writes `readings.npz` (deflated) and `stored.npz` (stored) into a directory.

    Args:
        directory (Path): Where both archives go; created if missing.

    Returns:
        list[Path]: The two files written.
    """
    directory.mkdir(parents=True, exist_ok=True)
    readings, stored = directory / 'readings.npz', directory / 'stored.npz'

    # numpy types its keyword arrays loosely (`allow_pickle: bool` shares the `**` slot), which a dict of arrays trips.
    np.savez_compressed(readings, **readings_arrays())  # pyright: ignore[reportArgumentType]
    np.savez(stored, **stored_arrays())  # pyright: ignore[reportArgumentType]

    return [readings, stored]
