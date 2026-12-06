"""Store bytes once, read them back by key, and see a repeat served from the store instead of redone.

The key is a BLAKE3 hash of what made the artifact: its kind, file name, content and parameters. So the same recipe
always lands on the same key, and different bytes never collide.

Run it from `bindings/python`:

    uv run python examples/store/store_basics.py                       # a scratch store, deleted on exit
    uv run python examples/store/store_basics.py --root /tmp/the-demo  # keep the store to inspect it afterwards
"""

import argparse
import json
import tempfile
from pathlib import Path

from the import Store


def main() -> None:
    """Puts, reads, verifies, pins and counts artifacts in `--root`, or in a scratch store deleted afterwards."""
    args = parse_arguments()

    with tempfile.TemporaryDirectory() as scratch:
        store = Store(args.root or Path(scratch) / 'store')
        print(store)

        # 1. Put some bytes. The parameters are part of the key, like the bytes themselves.
        params = json.dumps({'language': 'en'})
        sentence = b'The cat sat on the mat.'

        key, outcome = store.put_bytes('demo.sentence', 'sentence.txt', sentence, params)
        print(f'first put:     {outcome:<8} {key[:16]}...')

        # 2. Put the same recipe again: the store answers with the same key and writes nothing.
        again, outcome = store.put_bytes('demo.sentence', 'sentence.txt', sentence, params)
        print(f'same recipe:   {outcome:<8} same key: {again == key}')

        # 3. Other bytes are another artifact, under another key.
        other, outcome = store.put_bytes('demo.sentence', 'sentence.txt', b'A different sentence.', params)
        print(f'other bytes:   {outcome:<8} same key: {other == key}')

        # 4. Read it back. `artifact` finds and verifies the artifact once; every file is then read through it.
        #    It answers None when the store does not hold the key.
        artifact = store.artifact(key)

        if artifact is not None:
            print(f'artifact:      {artifact.kind}, files {artifact.files}')
            print(f'read back:     {artifact.path("sentence.txt").read_text(encoding="utf-8")!r}')

        # 5. Verify it. The first read hashed the files; later checks trust them while size and change time hold.
        print(f'verify:        {store.verify(key)} (forced: {store.verify(key, force=True)})')

        # 6. Pin it by name, so `the store gc` on the command line keeps it.
        store.pin('demo-sentence', key)
        print(f'pins:          {[name for name, _ in store.pins()]}')

        # 7. Count what the store holds.
        status = store.status()

        print(f'keys:          {len(store.keys())} artifacts')
        print(f'status:        {status.artifacts} artifacts, {status.bytes} bytes in {status.root}')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `root`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=None, help='Store directory (default: a temporary one).')

    return parser.parse_args()


if __name__ == '__main__':
    main()
