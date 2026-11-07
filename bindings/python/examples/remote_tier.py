"""Share work between two machines through a remote tier: the second one fetches instead of recomputing.

A remote tier is any directory both stores can reach, for example a mounted Drive folder. Here two local stores
stand in for a laptop and an ephemeral cloud machine, and a third directory is the remote they share.

Run it from `bindings/python`:

    uv run python examples/remote_tier.py

"""

import tempfile
from pathlib import Path

from the import Store


def run(scratch: Path) -> None:
    """Publishes from one store and reads the same artifact from another that shares its remote.

    Args:
        scratch (Path): An empty directory to hold both stores and the remote.

    """
    # A remote tier is a mount that must already exist; here it is a fresh directory.
    remote = scratch / 'remote'
    remote.mkdir(parents=True, exist_ok=True)
    laptop = Store(scratch / 'laptop', remote)
    cloud = Store(scratch / 'cloud', remote)

    # The laptop produces the artifact and publishes it to the remote as well as locally.
    key, outcome = laptop.put_bytes('demo.features', 'features.bin', bytes(range(16)))
    print(f'laptop put:    {outcome:<8} {key[:16]}...')

    # The cloud machine asks for the same recipe: it is copied from the remote, not produced again.
    again, outcome = cloud.put_bytes('demo.features', 'features.bin', bytes(range(16)))
    print(f'cloud put:     {outcome:<8} same key: {again == key}')

    # Asking a third time on the cloud machine is now a local hit.
    _, outcome = cloud.put_bytes('demo.features', 'features.bin', bytes(range(16)))
    print(f'cloud again:   {outcome}')

    status = cloud.status()
    print(f'cloud status:  {status.artifacts} artifact(s), remote {status.remote}')


def main() -> None:
    """Runs the walkthrough in a scratch directory that is deleted afterwards."""
    with tempfile.TemporaryDirectory() as scratch:
        run(Path(scratch))


if __name__ == '__main__':
    main()
