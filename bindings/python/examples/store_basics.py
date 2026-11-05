"""Store bytes once, read them back by key, and see a repeat served from the store instead of redone.

The key is a BLAKE3 hash of what made the artifact (its kind, file name, content and parameters), so the same
recipe always lands on the same key and different bytes never collide.

Run it from `bindings/python`:

    uv run python examples/store_basics.py                       # a scratch store, deleted on exit
    uv run python examples/store_basics.py --root /tmp/zte-demo  # keep the store to inspect it afterwards

"""

import argparse
import json
import tempfile
from pathlib import Path

from zte import Store


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments.

    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=None, help='Store directory (default: a temporary one).')
    return parser.parse_args()


def run(root: Path) -> None:
    """Walks through putting, reading, verifying and listing artifacts.

    Args:
        root (Path): The store directory; created if it does not exist.

    """
    store = Store(root)
    print(store)

    # Parameters are part of the key: the same bytes under different parameters are a different artifact.
    params = json.dumps({'language': 'en'})
    sentence = b'The cat sat on the mat.'

    key, outcome = store.put_bytes('demo.sentence', 'sentence.txt', sentence, params)
    print(f'first put:     {outcome:<8} {key[:16]}...')

    again, outcome = store.put_bytes('demo.sentence', 'sentence.txt', sentence, params)
    print(f'same recipe:   {outcome:<8} same key: {again == key}')

    other, outcome = store.put_bytes('demo.sentence', 'sentence.txt', b'A different sentence.', params)
    print(f'other bytes:   {outcome:<8} same key: {other == key}')

    # `path` returns where the verified file lives, or None when the store does not hold the artifact.
    path = store.path(key, 'sentence.txt')
    if path is not None:
        print(f'read back:     {path.read_text(encoding="utf-8")!r}')

    # The first read hashed the files; later checks trust them while size and change time are unchanged.
    print(f'verify:        {store.verify(key)} (forced: {store.verify(key, force=True)})')

    print(f'keys:          {len(store.keys())} artifacts')
    status = store.status()
    print(f'status:        {status.artifacts} artifacts, {status.bytes} bytes in {status.root}')


def main() -> None:
    """Runs the walkthrough on `--root`, or on a scratch store that is deleted afterwards."""
    args = parse_arguments()
    with tempfile.TemporaryDirectory() as scratch:
        run(args.root or Path(scratch) / 'store')


if __name__ == '__main__':
    main()
