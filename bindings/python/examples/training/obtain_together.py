"""Obtain the demo model in one awaited call: `the.aio.obtain` on the demo workspace, with nothing downloaded.

The script works in a demo workspace written into a throwaway folder: a tiny text encoder in its registry and
synthetic datasets in its store, so nothing is downloaded. The model is complete before the call, so the call finds
everything in place; it exits non-zero if it had to download anything. A real call also lists dataset ids beside
the model names, and downloads them side by side on one network budget.

Run it from `bindings/python`:

    uv run python examples/training/obtain_together.py
"""

import argparse
import asyncio
import contextlib
import sys
import tempfile

import the


async def obtain_models(store: the.Store, models: list[str]) -> the.Obtained:
    """Awaits one `obtain` call for the models, in a coroutine that holds no thread while it waits.

    Args:
        store (the.Store): The store the models are artifacts of.
        models (list[str]): The model names, as the registry lists them.

    Returns:
        the.Obtained: Each dataset's fetch and build (none here), and each model's state.
    """
    return await the.aio.obtain(store, models=models)


def main() -> int:
    """Obtains the demo model with one awaited call and checks that nothing was downloaded.

    Returns:
        int: 0 when every model was already complete and nothing was downloaded, 1 otherwise.
    """
    parse_arguments()

    with tempfile.TemporaryDirectory() as root:
        demo = the.demo_workspace(root)
        store = the.Store(demo.store)

        with contextlib.chdir(demo.root):
            # 1. The model is in the store before the call, so there is nothing to fetch.
            before = the.models.status(store, demo.model)
            print(f'1. {demo.model} before: complete {before.complete}')

            # 2. One awaited call. The loop is free while it runs; other coroutines could run beside it.
            obtained = asyncio.run(obtain_models(store, [demo.model]))
            # Two views of the same bytes: what the files now hold, and what came over the network.
            downloaded = sum(dataset.fetched.downloaded for dataset in obtained.datasets)
            transferred = sum(dataset.fetched.transferred for dataset in obtained.datasets)
            states = {state.name: state.complete for state in obtained.models}
            print(f'2. obtained {len(obtained.datasets)} datasets and models {states}')

    nothing_downloaded = before.complete and downloaded == 0 and transferred == 0 and all(states.values())
    verdict = 'nothing was downloaded' if nothing_downloaded else 'a download ran'
    print(f'3. downloaded {downloaded} bytes, transferred {transferred} bytes: {verdict}')

    return 0 if nothing_downloaded else 1


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments (there are none besides `--help`).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    return parser.parse_args()


if __name__ == '__main__':
    sys.exit(main())
