"""Share work between two machines through a remote tier: the second one fetches instead of recomputing.

A remote tier is any directory both stores can reach, such as a mounted Drive folder. Here two local stores stand in
for a laptop and a short-lived cloud machine, and a third directory is the remote they share.

Run it from `bindings/python`:

    uv run python examples/store/remote_tier.py                         # a scratch folder, deleted on exit
    uv run python examples/store/remote_tier.py --root /tmp/the-remote  # keep laptop/, cloud/ and remote/ to inspect
"""

import argparse
import tempfile
from pathlib import Path

from the import Store


def main() -> None:
    """Publishes from one store and reads the same artifact from another that shares its remote."""
    args = parse_arguments()

    with tempfile.TemporaryDirectory() as scratch:
        root = args.root or Path(scratch)

        # 1. Open two stores on one remote. A remote tier is a folder that must already exist.
        remote = root / 'remote'
        remote.mkdir(parents=True, exist_ok=True)

        laptop = Store(root / 'laptop', remote)
        cloud = Store(root / 'cloud', remote)

        # 2. The laptop makes the artifact and publishes it to the remote as well as locally.
        features = bytes(range(16))

        key, outcome = laptop.put_bytes('demo.features', 'features.bin', features)
        print(f'laptop put:    {outcome:<8} {key[:16]}...')

        # 3. The cloud machine asks for the same recipe: it is copied from the remote, not made again.
        again, outcome = cloud.put_bytes('demo.features', 'features.bin', features)
        print(f'cloud put:     {outcome:<8} same key: {again == key}')

        # 4. Asked a third time, the cloud machine finds it locally.
        _, outcome = cloud.put_bytes('demo.features', 'features.bin', features)
        print(f'cloud again:   {outcome}')

        status = cloud.status()
        print(f'cloud status:  {status.artifacts} artifact(s), remote {status.remote}')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `root`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument(
        '--root',
        type=Path,
        default=None,
        help='Empty folder for both stores and the remote (default: a temporary one).',
    )

    return parser.parse_args()


if __name__ == '__main__':
    main()
