"""Text targets: the vectors a frozen text encoder makes of a dataset's texts, built once and found after.

The script works in a demo workspace written into a throwaway folder: a tiny text encoder in its registry and
synthetic datasets in its store, so nothing is downloaded. The registry is found from the working directory, so the
calls that read it run inside the workspace.

Run it from `bindings/python`:

    uv run python examples/training/text_targets.py
"""

import argparse
import contextlib
import tempfile

import numpy as np

import the


def main() -> None:
    """Builds targets, finds them again, embeds a text by hand and counts word pieces."""
    parse_arguments()

    with tempfile.TemporaryDirectory() as root:
        demo = the.demo_workspace(root)
        store = the.Store(demo.store)

        with contextlib.chdir(demo.root):
            # 1. The model's files are in the store; nothing here asks the network for them.
            state = the.models.status(store, demo.model)
            print(f'1. {demo.model}: {len(state.files)} files, complete: {state.complete}')

            # 2. One unit-length vector per text of the dataset, as read-only views of the stored files.
            targets = the.text.targets(store, demo.dataset, model=demo.model)
            norms = np.linalg.norm(targets.vectors, axis=1)
            span = f'{norms.min():.6f}..{norms.max():.6f}'
            print(f'2. {len(targets)} texts of width {targets.dim}: {targets.outcome}; norms {span}')

            # 3. The same call again is a store hit and gives the same key.
            again = the.text.targets(store, demo.dataset, model=demo.model)
            print(f'3. again: {again.outcome}, same key: {again.key == targets.key}')
            print(f'   read-only: {not again.vectors.flags.writeable}')

            # 4. A text embedded by hand is the stored vector, to the last bit.
            text = the.view.View(store, demo.dataset).text(int(targets.ids[0]))
            assert text is not None
            by_hand = the.text.encode(store, [text], model=demo.model)
            print(f'4. {text!r} by hand equals row 0: {np.array_equal(by_hand[0], targets.vectors[0])}')

            # 5. Token ids and the pieces each word becomes.
            ids = the.text.tokenize(store, [text], tokenizer=demo.model)[0]
            pieces = the.text.pieces(store, demo.dataset, tokenizer=demo.model)
            counts = pieces.counts[int(targets.ids[0])]
            print(f'5. {len(ids)} ids with the two special tokens; pieces of this text: {counts}')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments (there are none besides `--help`).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    return parser.parse_args()


if __name__ == '__main__':
    main()
