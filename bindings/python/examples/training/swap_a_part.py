"""Swap one part of a recipe: the same run with one field changed is another run, with its own key and score.

The script works in a demo workspace written into a throwaway folder: a tiny text encoder in its registry and
synthetic datasets in its store, so nothing is downloaded. The catalogue and the registry are found from the working
directory, so the calls that read them run inside the workspace.

Run it from `bindings/python`:

    uv run python examples/training/swap_a_part.py
"""

import argparse
import asyncio
import contextlib
import tempfile

import the


async def both(runs: list[the.runs.Run]) -> list[str]:
    """Awaits every run at once: they train side by side and the call returns when the last one ends.

    Args:
        runs (list[the.runs.Run]): Runs started with `wait=False`.

    Returns:
        list[str]: Each run's final state, in the order given.
    """
    return list(await asyncio.gather(*runs))


def main() -> None:
    """Trains the demo recipe and a copy with a wider length band at once, then compares their keys and scores."""
    parse_arguments()

    with tempfile.TemporaryDirectory() as root:
        demo = the.demo_workspace(root)
        store = the.Store(demo.store)

        with contextlib.chdir(demo.root):
            base = the.train.catalog().recipe(demo.experiment)
            wider = base.replace({'loss.band': 2})

            # 1. One path differs; nothing else does.
            for difference in wider.diff(base):
                print(f'1. {difference["path"]}: {difference["right"]} -> {difference["left"]}')

            # 2. Each recipe is its own run: a different key, trained once each. Both start at once and are
            # awaited together; the keys and scores equal those of two runs made one after the other.
            runs = []

            for recipe in (base, wider):
                spec = the.train.scratch(recipe, dataset=demo.dataset, held_out='S1', seed=1)
                runs.append(the.train.run(store, spec, device='flex', wait=False))

            asyncio.run(both(runs))

            for name, run in zip(('base', 'band 2'), runs, strict=True):
                print(f'2. {name}: run {run.key[:8]} {run.state}')

            # 3. Their held-out top-1 on the text gallery, each with its chance level and its basis.
            for name, run in zip(('base', 'band 2'), runs, strict=True):
                score, basis = str(run.report()['text']['top-1']).splitlines()[:2]
                print(f'3. {name}, held out, text gallery: {score}')
                print(f'   {basis.strip()}')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments (there are none besides `--help`).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    return parser.parse_args()


if __name__ == '__main__':
    main()
