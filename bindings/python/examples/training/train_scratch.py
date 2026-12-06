"""A scratch run: a recipe outside the catalogue, trained on one fold and scored once on its held-out subject.

The script works in a demo workspace written into a throwaway folder: a tiny text encoder in its registry and
synthetic datasets in its store, so nothing is downloaded. The catalogue and the registry are found from the working
directory, so the calls that read them run inside the workspace.

Run it from `bindings/python`:

    uv run python examples/training/train_scratch.py
"""

import argparse
import contextlib
import tempfile

import the


def main() -> None:
    """Reads the demo recipe, trains it as scratch on one fold, and prints the held-out score with its basis."""
    arguments = parse_arguments()

    with tempfile.TemporaryDirectory() as root:
        demo = the.demo_workspace(root)
        store = the.Store(demo.store)

        with contextlib.chdir(demo.root):
            # 1. The recipe file, read with the same parser the command line uses.
            recipe = the.train.Recipe.load('experiments/recipes/demo.toml')
            print(f'1. {recipe}; it needs {", ".join(recipe.requires)}')

            # 2. A scratch spec: the fold is split when the run starts, in the store it is given.
            spec = the.train.scratch(recipe, dataset=demo.dataset, held_out=arguments.held_out, seed=1)
            print(f'2. {spec.name} (scratch: {spec.scratch})')

            # 3. Train it on the CPU; the interpreter is free meanwhile, and Ctrl-C would stop it with its state kept.
            run = the.train.run(store, spec, device='flex')
            done, total = run.units
            print(f'3. {run.state} after {done} of {total} updates; key {run.key[:8]}')

            # 4. The held-out report: Verdict's own scorecards, so the score prints with its basis.
            card = run.report()['text']
            print('4. held out, text gallery:')
            print('   ' + str(card['top-1']).splitlines()[0])
            print('   ' + str(card['top-1']).splitlines()[1].strip())


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `--held-out`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--held-out', default='S1', help='the subject the run never sees (default: S1)')

    return parser.parse_args()


if __name__ == '__main__':
    main()
