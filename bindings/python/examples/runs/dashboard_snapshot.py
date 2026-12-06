"""The dashboard from Python: served from this process, and a snapshot of a plan as one HTML file that opens offline.

The script works in a demo workspace written into a throwaway folder: a tiny text encoder in its registry and
synthetic datasets in its store, so nothing is downloaded. The catalogue and the registry are found from the working
directory, so the calls that read them run inside the workspace.

Run it from `bindings/python`:

    uv run python examples/runs/dashboard_snapshot.py
"""

import argparse
import contextlib
import tempfile
from pathlib import Path

import the


def main() -> None:
    """Trains a one-run plan, serves the dashboard on a free port, stops it, and writes a snapshot of the plan."""
    arguments = parse_arguments()

    with tempfile.TemporaryDirectory() as root:
        demo = the.demo_workspace(root)
        store = the.Store(demo.store)

        with contextlib.chdir(demo.root):
            plan = the.train.plan(store, demo.experiment, demo.dataset, arms=['base'], folds=['S1'], seeds=[1])
            the.train.matrix(store, plan, devices=['flex'])

        # 1. A server on threads of this process; the handle stops it, here when the block ends.
        with the.dash.serve(store, port=0) as served:
            print(f'1. serving {served.url}')

            if arguments.serve:
                input('   open it in a browser, then press Enter to stop ')

        print(f'   stopped: {not served.running}')

        # 2. The plan's pages with every answer they read, in one file; a second snapshot of the same answers is the
        # stored file.
        path = Path(arguments.out) if arguments.out else Path(root) / 'plan.html'
        written = the.dash.snapshot(store, path, plan=plan.key)
        print(f'2. {written.name}: {written.stat().st_size} bytes')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `--serve` and `--out`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--serve', action='store_true', help='keep the server up until Enter is pressed')
    parser.add_argument('--out', help='where to write the snapshot (default: a throwaway folder)')

    return parser.parse_args()


if __name__ == '__main__':
    main()
