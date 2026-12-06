"""What an encoder costs before it runs: parameters module by module and the multiply-adds of one batch.

Both come from closed forms, so the script needs no device and no weights. The recipe is the demo workspace's, written
into a throwaway folder; its text encoder is the registry's tiny BERT, whose width the cost reads from the registry.

Run it from `bindings/python`:

    uv run python examples/training/encoder_cost.py
"""

import argparse
import contextlib
import pathlib
import tempfile

import the


def main() -> None:
    """Describes the demo recipe's model, then costs two batches that differ in their windows."""
    parse_arguments()

    with tempfile.TemporaryDirectory() as root:
        demo = the.demo_workspace(root)
        recipe = (pathlib.Path(demo.root) / 'experiments' / 'recipes' / 'demo.toml').read_text()
        channels = 64

        # 1. The parameters in all and by module, for the width of the demo's text encoder.
        described = the.nn.describe(recipe, channels=channels, text_dim=64)
        print(f'1. {described.kind}: {described.params} parameters')

        for name, count in described.by_module.items():
            print(f'   {name:<14}{count:>8}  ({count / described.params:.1%})')

        # 2. Only the head grows with the text encoder's width.
        wider = the.nn.describe(recipe, channels=channels, text_dim=768)
        more = wider.params - described.params
        print(f'2. the same model into a 768-wide encoder: {wider.params} parameters, {more} more')

        # 3. One batch of two windows and one reading of seven words, then twice as much.
        with contextlib.chdir(demo.root):
            small = the.nn.cost(recipe, samples=[500, 500], words=[7], channels=channels)
            large = the.nn.cost(recipe, samples=[500, 500, 500, 500], words=[7, 7], channels=channels)

        print(f'3. a batch: {small.macs} multiply-adds forward, {small.train_macs} for a training step')
        print(f'   twice the batch: {large.macs / small.macs:.2f} times the multiply-adds')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments (there are none besides `--help`).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    return parser.parse_args()


if __name__ == '__main__':
    main()
