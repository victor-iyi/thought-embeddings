"""Watch a run while it trains: start it without waiting, follow its events, then stop it with its state kept.

The script works in a demo workspace written into a throwaway folder: a tiny text encoder in its registry and
synthetic datasets in its store, so nothing is downloaded. The catalogue and the registry are found from the working
directory, so the calls that read them run inside the workspace.

Run it from `bindings/python`:

    uv run python examples/runs/watch_a_run.py
"""

import argparse
import contextlib
import tempfile
from typing import cast

import the


def main() -> None:
    """Starts a long scratch run in the background, follows its loss, pauses, resumes and stops it."""
    arguments = parse_arguments()

    with tempfile.TemporaryDirectory() as root:
        demo = the.demo_workspace(root)
        store = the.Store(demo.store)

        with contextlib.chdir(demo.root):
            recipe = the.train.catalog().recipe(demo.experiment).replace({'budget.epochs': 500})
            spec = the.train.scratch(recipe, dataset=demo.dataset, held_out='S1', seed=1)

            # 1. The call returns once the run's key is known; training goes on in the extension.
            run = the.train.run(store, spec, device='flex', evaluate=False, wait=False)
            print(f'1. started {run.name} ({run.key[:8]})')

            # 2. Follow the loss as the run writes it; the iterator waits without holding the interpreter.
            seen = 0

            for event in run.events(kinds=['scalars'], follow=True, timeout=60):
                values = cast('dict[str, float]', event.data['v'])
                print(f'2. update {event.u}: loss {values["loss/total"]:.4f}')
                seen += 1

                if seen == arguments.lines:
                    break

            # 3. Pause parks it after the update in flight; resume continues; stop leaves with a state kept.
            run.pause(timeout=60)
            print(f'3. {run.state} at update {run.units[0]}')
            run.resume()
            run.stop(timeout=60)
            print(f'   then {run.wait()} at update {run.units[0]}; calling run() again would continue it')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `--lines`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lines', type=int, default=3, help='loss lines to print before stopping (default: 3)')

    return parser.parse_args()


if __name__ == '__main__':
    main()
