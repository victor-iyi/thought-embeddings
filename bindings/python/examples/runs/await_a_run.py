"""Follow a run while it trains, then await it: `train.run(..., wait=False)`, `async for` over its events, `await run`.

The script works in a demo workspace written into a throwaway folder: a tiny text encoder in its registry and
synthetic datasets in its store, so nothing is downloaded. The catalogue and the registry are found from the working
directory, so the calls that read them run inside the workspace.

Run it from `bindings/python`:

    uv run python examples/runs/await_a_run.py
"""

import argparse
import asyncio
import contextlib
import tempfile

import the


async def follow_then_await(run: the.runs.Run, lines: int) -> tuple[list[str], str]:
    """Reads the first `lines` events of a run as they land, then awaits its end.

    Args:
        run (the.runs.Run): A run started with `wait=False`.
        lines (int): How many events to read before awaiting the run.

    Returns:
        tuple[list[str], str]: The kinds of the events read, and the run's state once it ended.
    """
    kinds: list[str] = []

    async for event in run.events(follow=True, timeout=120):
        kinds.append(event.kind)

        if len(kinds) == lines:
            break

    return kinds, await run


def main() -> None:
    """Starts the demo recipe in the background, follows its first events, then awaits its end."""
    arguments = parse_arguments()

    with tempfile.TemporaryDirectory() as root:
        demo = the.demo_workspace(root)
        store = the.Store(demo.store)

        with contextlib.chdir(demo.root):
            recipe = the.train.catalog().recipe(demo.experiment)
            spec = the.train.scratch(recipe, dataset=demo.dataset, held_out='S1', seed=1)

            # 1. The call returns once the run's key is known; training goes on in the extension.
            run = the.train.run(store, spec, device='flex', wait=False)
            print(f'1. started {run.name} ({run.key[:8]})')

            # 2. Follow the first events without holding a thread, then await the run: the wait holds none either.
            kinds, state = asyncio.run(follow_then_await(run, arguments.lines))
            print(f'2. first {len(kinds)} events: {", ".join(kinds)}')
            print(f'3. awaited: {state}')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `--lines`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lines', type=int, default=3, help='events to read before awaiting the end (default: 3)')

    return parser.parse_args()


if __name__ == '__main__':
    main()
