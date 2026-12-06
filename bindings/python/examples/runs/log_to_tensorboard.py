"""A run's events for other tools: a TensorBoard event file, long-form CSV and JSON, written from the store.

The script works in a demo workspace written into a throwaway folder: a tiny text encoder in its registry and
synthetic datasets in its store, so nothing is downloaded. The catalogue and the registry are found from the working
directory, so the calls that read them run inside the workspace.

The event file opens in TensorBoard (`tensorboard --logdir DIR`), which this script does not need.

Run it from `bindings/python`:

    uv run python examples/runs/log_to_tensorboard.py
"""

import argparse
import contextlib
import tempfile
from pathlib import Path
from typing import Final, Literal

import the

FORMATS: Final[tuple[tuple[str, Literal['csv', 'tfevents', 'json']], ...]] = (
    ('events.tfevents', 'tfevents'),
    ('run.csv', 'csv'),
    ('run.json', 'json'),
)
"""Each file the script writes and its format."""


def main() -> None:
    """Trains one demo run and writes its events in the three formats, into `--out` or a throwaway folder."""
    arguments = parse_arguments()

    with tempfile.TemporaryDirectory() as root:
        demo = the.demo_workspace(root)
        store = the.Store(demo.store)

        with contextlib.chdir(demo.root):
            plan = the.train.plan(store, demo.experiment, demo.dataset, arms=['base'], folds=['S1'], seeds=[1])
            run = the.train.run(store, plan[0], device='flex', evaluate=False)

        out = Path(arguments.out) if arguments.out else Path(root) / 'exported'
        out.mkdir(parents=True, exist_ok=True)

        # 1. The same events, three ways; none is a second log: each is written from the store.
        for name, format in FORMATS:
            written = run.export(out / name, format=format)
            print(f'1. {format}: {written.name}, {written.stat().st_size} bytes')

        # 2. The CSV's first lines.
        for line in (out / 'run.csv').read_text().splitlines()[:3]:
            print(f'2. {line}')

        print(f'3. tensorboard --logdir {out}')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `--out`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', help='the folder to write into (default: a throwaway one)')

    return parser.parse_args()


if __name__ == '__main__':
    main()
